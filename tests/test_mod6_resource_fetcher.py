"""Unit and integration tests for Module 6: External Resource Fetcher (Rule 5(a)(ii) & Rule 5(b))."""

import io
from pathlib import Path
from unittest.mock import MagicMock, patch
import urllib.error

from src.auditor import InitialExtraction, audit_single_paper
from src.resource_fetcher import (
    MAX_DOWNLOAD_BYTES,
    extract_cited_resources,
    resolve_external_resources,
)
from src.schemas import (
    Citation,
    ClaimItem,
    ClaimVerification,
    DataCodeCheck,
    PaperDossier,
    Recommendation,
    ReportingGaps,
)


class _FakeHTTPResponse:
    """Minimal context-manager HTTP response mock for urllib.request.urlopen."""

    def __init__(
        self,
        body: bytes,
        status: int = 200,
        content_type: str = "text/csv; charset=utf-8",
        content_length: int | None = None,
    ) -> None:
        self._stream = io.BytesIO(body)
        self.status = status
        self.headers = {
            "Content-Type": content_type,
            "Content-Length": str(
                len(body) if content_length is None else content_length
            ),
        }

    def read(self, size: int = -1) -> bytes:
        return self._stream.read(size)

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        return False


def _base_dossier(
    paper_id: str,
    source_file: str = "paper.pdf",
    page_or_line: str = "1",
) -> PaperDossier:
    return PaperDossier(
        paper_id=paper_id,
        summary="Concise empirical audit summary.",
        main_claims=[ClaimItem(claim_id=1, statement="Total value equals 40.")],
        evidence_check=[
            ClaimVerification(
                claim_id=1,
                verdict="Verified",
                rationale="Reproduced from dataset.",
                citations=[
                    Citation(
                        paper_id=paper_id,
                        location_type="data_row" if source_file != "paper.pdf" else "page",
                        source_file=source_file,
                        page_or_line=page_or_line,
                        quote="treat,30",
                    )
                ],
            )
        ],
        data_and_code_check=DataCodeCheck(verified=[], failed=[], not_run=[]),
        reporting_gaps=ReportingGaps(
            documented_problems=[], missing_information=[]
        ),
        questions_for_authors=[],
        recommendation=Recommendation(
            verdict="Accept",
            confidence="High",
            justification="Claims verified.",
        ),
    )


def test_skips_external_fetch_when_local_data_exists(tmp_path: Path) -> None:
    """(a) Omit external fetching completely when the paper folder already has local data/code."""
    local_data_dir = tmp_path / "data"
    local_data_dir.mkdir(parents=True)
    (local_data_dir / "local.csv").write_text("a,b\n1,2\n", encoding="utf-8")

    ingested = {
        "paper_id": "paper_with_local_data",
        "formatted_evidence": (
            '<untrusted_paper_evidence paper_id="paper_with_local_data">\n'
            "=== FILE: paper.pdf ===\n[PAGE 1]\n"
            "Data also mirrored at https://github.com/org/repo/blob/main/remote.csv "
            "and dbGaP: phs000007.\n"
            "=== FILE: data/local.csv ===\nL001: a,b\nL002: 1,2\n"
            "</untrusted_paper_evidence>"
        ),
        "manifest": {
            "paper_id": "paper_with_local_data",
            "files": {
                "paper.pdf": {"type": "pdf", "total_pages": 1},
                "data/local.csv": {"type": "text", "total_lines": 2},
            },
        },
        "data_dir": local_data_dir,
    }

    with patch("src.resource_fetcher.urllib.request.urlopen") as mock_urlopen:
        res = resolve_external_resources(ingested, tmp_path / "staging")
        assert res.skipped_due_to_local_data is True
        assert mock_urlopen.call_count == 0

        mock_client = MagicMock()
        mock_client.generate_structured.side_effect = [
            InitialExtraction(
                summary="Local summary.",
                main_claims=[ClaimItem(claim_id=1, statement="Local claim.")],
                verification_script=None,
            ),
            _base_dossier("paper_with_local_data"),
        ]
        dossier = audit_single_paper(ingested, mock_client)
        assert mock_urlopen.call_count == 0
        assert dossier.paper_id == "paper_with_local_data"


def test_extracts_and_downloads_open_file_into_sandbox(tmp_path: Path) -> None:
    """(b) Extract open repo URLs (blocking search/review domains per Rule 5(b)), number lines L001:, and pass to sandbox."""
    manuscript_evidence = (
        '<untrusted_paper_evidence paper_id="paper_open_url">\n'
        "=== FILE: paper.pdf ===\n[PAGE 1]\n"
        "Code and tabular counts are deposited at "
        "https://github.com/authors/study/blob/main/cohort.csv).\n"
        " Oversized backup: https://zenodo.org/records/123/files/huge.csv.\n"
        "Commentary at https://pubpeer.com/publications/12345 and "
        "https://www.google.com/search?q=study.csv must never be fetched.\n"
        "</untrusted_paper_evidence>"
    )

    extracted = extract_cited_resources(manuscript_evidence)
    assert "https://github.com/authors/study/blob/main/cohort.csv" in extracted.urls
    assert "https://zenodo.org/records/123/files/huge.csv" in extracted.urls
    # Rule 5(b): search engines and third-party commentary sites are strictly excluded
    assert all("pubpeer" not in u and "google.com" not in u for u in extracted.urls)

    ingested = {
        "paper_id": "paper_open_url",
        "formatted_evidence": manuscript_evidence,
        "manifest": {
            "paper_id": "paper_open_url",
            "files": {"paper.pdf": {"type": "pdf", "total_pages": 1}},
        },
        "data_dir": None,
    }

    csv_bytes = b"group,val\nctrl,10\ntreat,30\n"

    def _fake_urlopen(req, timeout=10):
        assert timeout == 10
        url = req.full_url
        assert "pubpeer" not in url and "google.com" not in url
        if "raw.githubusercontent.com/authors/study/main/cohort.csv" in url:
            return _FakeHTTPResponse(csv_bytes, content_type="text/csv")
        if "huge.csv" in url:
            return _FakeHTTPResponse(
                b"too_big",
                content_type="text/csv",
                content_length=MAX_DOWNLOAD_BYTES + 1024,
            )
        raise AssertionError(f"Unexpected URL fetched: {url}")

    mock_client = MagicMock()
    mock_client.generate_structured.side_effect = [
        InitialExtraction(
            summary="Open dataset study.",
            main_claims=[ClaimItem(claim_id=1, statement="Total value equals 40.")],
            verification_script=(
                "import pandas as pd\n"
                "df = pd.read_csv('./data/cohort.csv')\n"
                "print('reproduced_total=', int(df['val'].sum()))\n"
            ),
        ),
        _base_dossier(
            "paper_open_url",
            source_file="data/cohort.csv",
            page_or_line="L003",
        ),
    ]

    with patch(
        "src.resource_fetcher.urllib.request.urlopen", side_effect=_fake_urlopen
    ) as mock_urlopen:
        final_dossier = audit_single_paper(ingested, mock_client)

    assert mock_urlopen.call_count == 2
    step1_prompt = mock_client.generate_structured.call_args_list[0].kwargs["prompt"]
    assert "L001: group,val" in step1_prompt
    assert "L002: ctrl,10" in step1_prompt
    assert "L003: treat,30" in step1_prompt

    step3_prompt = mock_client.generate_structured.call_args_list[1].kwargs["prompt"]
    assert "reproduced_total= 40" in step3_prompt

    # Citation to downloaded file data/cohort.csv L003 passes deterministic validator!
    assert final_dossier.evidence_check[0].verdict == "Verified"
    assert final_dossier.evidence_check[0].citations[0].source_file == "data/cohort.csv"
    assert any("15 MB" in item for item in final_dossier.data_and_code_check.not_run)


def test_restricted_ids_dbgap_and_synapse_logged_to_not_run_and_reporting_gaps() -> None:
    """(c) Record restricted credential-gated IDs (dbGaP, Synapse) and download errors in not_run and reporting_gaps."""
    manuscript_evidence = (
        '<untrusted_paper_evidence paper_id="paper_restricted">\n'
        "=== FILE: paper.pdf ===\n[PAGE 1]\n"
        "Individual genotypes are deposited in dbGaP: phs000007.v30.p11 and "
        "single-nucleus counts in Synapse: syn18485175 (also GEO: GSE129788, SRA: SRR887766).\n"
        "Broken script link: https://osf.io/abcde/download/analysis.R.\n"
        "</untrusted_paper_evidence>"
    )

    ingested = {
        "paper_id": "paper_restricted",
        "formatted_evidence": manuscript_evidence,
        "manifest": {
            "paper_id": "paper_restricted",
            "files": {"paper.pdf": {"type": "pdf", "total_pages": 1}},
        },
        "data_dir": None,
    }

    mock_client = MagicMock()
    mock_client.generate_structured.side_effect = [
        InitialExtraction(
            summary="Restricted dataset paper.",
            main_claims=[ClaimItem(claim_id=1, statement="Primary finding.")],
            verification_script=None,
        ),
        _base_dossier("paper_restricted"),
    ]

    with patch(
        "src.resource_fetcher.urllib.request.urlopen",
        side_effect=urllib.error.HTTPError(
            url="https://osf.io/abcde/download/analysis.R",
            code=403,
            msg="Forbidden",
            hdrs=None,
            fp=None,
        ),
    ) as mock_urlopen:
        final_dossier = audit_single_paper(ingested, mock_client)

    # Only the explicit OSF URL was attempted; dbGaP and Synapse were logged without network scraping
    assert mock_urlopen.call_count == 1

    not_run_joined = " | ".join(final_dossier.data_and_code_check.not_run)
    missing_joined = " | ".join(final_dossier.reporting_gaps.missing_information)

    assert "phs000007.v30.p11" in not_run_joined
    assert "dbGaP" in not_run_joined
    assert "syn18485175" in not_run_joined
    assert "Synapse" in not_run_joined
    assert "GSE129788" in not_run_joined
    assert "SRR887766" in not_run_joined
    assert "analysis.R" in not_run_joined

    assert "phs000007.v30.p11" in missing_joined
    assert "syn18485175" in missing_joined
    assert "analysis.R" in missing_joined
