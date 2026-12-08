"""Unit tests for Module 4: Scientific Auditor and Anti-Hallucination Citation Validator."""

from pathlib import Path
from unittest.mock import MagicMock

from src.auditor import CitationFixes, InitialExtraction, audit_single_paper
from src.schemas import (
    Citation,
    ClaimItem,
    ClaimVerification,
    DataCodeCheck,
    PaperDossier,
    Recommendation,
    ReportingGaps,
)
from src.validator import validate_and_sanitize_dossier


def _build_dossier(
    citations: list[Citation],
    verdict: str = "Verified",
    paper_id: str = "paper_01",
) -> PaperDossier:
    return PaperDossier(
        paper_id=paper_id,
        summary="Concise empirical summary of the scientific paper.",
        main_claims=[ClaimItem(claim_id=1, statement="Group B mean exceeds Group A.")],
        evidence_check=[
            ClaimVerification(
                claim_id=1,
                verdict=verdict,
                rationale="Evaluated against paper text and tabular data.",
                citations=citations,
            )
        ],
        data_and_code_check=DataCodeCheck(
            verified=["CSV sum verified"],
            failed=[],
            not_run=[],
        ),
        reporting_gaps=ReportingGaps(
            documented_problems=[],
            missing_information=[],
        ),
        questions_for_authors=["Were outliers pre-registered?"],
        recommendation=Recommendation(
            verdict="Minor revision",
            confidence="High",
            justification="Core findings are supported.",
        ),
    )


def test_valid_citations_pass_unchanged() -> None:
    manifest = {
        "paper_id": "paper_01",
        "files": {
            "paper.pdf": {"type": "pdf", "total_pages": 5},
            "data/table.csv": {"type": "text", "total_lines": 20},
        },
    }
    valid_citations = [
        Citation(
            paper_id="paper_01",
            location_type="page",
            source_file="paper.pdf",
            page_or_line="3",
            quote="Quote on page 3.",
        ),
        Citation(
            paper_id="paper_01",
            location_type="table",
            source_file="paper.pdf",
            page_or_line="Page 5",
            quote="Table 2 on page 5.",
        ),
        Citation(
            paper_id="paper_01",
            location_type="data_row",
            source_file="data/table.csv",
            page_or_line="L012",
            quote="row 12",
        ),
        Citation(
            paper_id="paper_01",
            location_type="code_line",
            source_file="data/table.csv",
            page_or_line="L012-L018",
            quote="rows 12 to 18",
        ),
    ]
    dossier = _build_dossier(valid_citations, verdict="Verified")
    fix_cb = MagicMock()

    result = validate_and_sanitize_dossier(dossier, manifest, fix_callback=fix_cb)

    assert fix_cb.call_count == 0
    assert result.evidence_check[0].verdict == "Verified"
    assert len(result.evidence_check[0].citations) == 4
    assert result.evidence_check[0].citations[1].page_or_line == "Page 5"
    assert result.evidence_check[0].citations[3].page_or_line == "L012-L018"


def test_hallucinated_page_triggers_retry_and_fix() -> None:
    manifest = {
        "paper_id": "paper_01",
        "files": {
            "paper.pdf": {"type": "pdf", "total_pages": 5},
        },
    }
    bad_citation = Citation(
        paper_id="paper_01",
        location_type="page",
        source_file="paper.pdf",
        page_or_line="Page 99",
        quote="Claimed result.",
    )
    fixed_citation = Citation(
        paper_id="paper_01",
        location_type="page",
        source_file="paper.pdf",
        page_or_line="Page 4",
        quote="Claimed result.",
    )
    dossier = _build_dossier([bad_citation], verdict="Contradicted")
    fix_cb = MagicMock(return_value=[fixed_citation])

    result = validate_and_sanitize_dossier(dossier, manifest, fix_callback=fix_cb)

    assert fix_cb.call_count == 1
    passed_failed, passed_manifest = fix_cb.call_args.args
    assert len(passed_failed) == 1
    assert passed_failed[0].page_or_line == "Page 99"
    assert "paper.pdf" in passed_manifest["files"]

    assert result.evidence_check[0].verdict == "Contradicted"
    assert len(result.evidence_check[0].citations) == 1
    assert result.evidence_check[0].citations[0].page_or_line == "Page 4"


def test_persistent_hallucination_downgrades_to_cannot_be_assessed() -> None:
    manifest = {
        "paper_id": "paper_01",
        "files": {
            "paper.pdf": {"type": "pdf", "total_pages": 5},
        },
    }
    bad_citation = Citation(
        paper_id="paper_01",
        location_type="page",
        source_file="paper.pdf",
        page_or_line="99",
        quote="Invented page.",
    )
    still_bad = Citation(
        paper_id="paper_01",
        location_type="page",
        source_file="nonexistent.csv",
        page_or_line="L002",
        quote="Invented file.",
    )
    dossier = _build_dossier([bad_citation], verdict="Verified")
    fix_cb = MagicMock(return_value=[still_bad])

    result = validate_and_sanitize_dossier(dossier, manifest, fix_callback=fix_cb)

    assert fix_cb.call_count == 2
    assert result.evidence_check[0].verdict == "Cannot be assessed"
    assert result.evidence_check[0].citations == []

    # Also verify a Verified/Contradicted verdict with 0 citations is degraded
    empty_cit_dossier = _build_dossier([], verdict="Contradicted")
    res_empty = validate_and_sanitize_dossier(empty_cit_dossier, manifest)
    assert res_empty.evidence_check[0].verdict == "Cannot be assessed"
    assert res_empty.evidence_check[0].citations == []


def test_audit_single_paper_full_flow_mocked(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "sample.csv").write_text("x\n10\n20\n", encoding="utf-8")

    ingested = {
        "paper_id": "paper_flow_01",
        "formatted_evidence": (
            '<untrusted_paper_evidence paper_id="paper_flow_01">\n'
            "=== FILE: paper.pdf ===\n[PAGE 1]\nSum of x is 30.\n"
            "</untrusted_paper_evidence>"
        ),
        "manifest": {
            "paper_id": "paper_flow_01",
            "files": {
                "paper.pdf": {"type": "pdf", "total_pages": 5},
                "data/sample.csv": {"type": "text", "total_lines": 3},
            },
        },
        "data_dir": data_dir,
    }

    step1_out = InitialExtraction(
        summary="Paper reports sum of x is 30.",
        main_claims=[ClaimItem(claim_id=1, statement="The sum of x equals 30.")],
        verification_script=(
            "import pandas as pd\n"
            "df = pd.read_csv('./data/sample.csv')\n"
            "print('reproduced_sum=', int(df['x'].sum()))\n"
        ),
    )

    hallucinated_dossier = _build_dossier(
        citations=[
            Citation(
                paper_id="paper_flow_01",
                location_type="page",
                source_file="paper.pdf",
                page_or_line="Page 42",
                quote="Sum of x is 30.",
            )
        ],
        verdict="Verified",
        paper_id="paper_flow_01",
    )

    repaired_fixes = CitationFixes(
        citations=[
            Citation(
                paper_id="paper_flow_01",
                location_type="page",
                source_file="paper.pdf",
                page_or_line="Page 1",
                quote="Sum of x is 30.",
            )
        ]
    )

    mock_client = MagicMock()
    mock_client.generate_structured.side_effect = [
        step1_out,
        hallucinated_dossier,
        repaired_fixes,
    ]

    final_dossier = audit_single_paper(ingested, mock_client)

    assert mock_client.generate_structured.call_count == 3

    # Step 1 uses tier='fast'
    assert mock_client.generate_structured.call_args_list[0].kwargs["tier"] == "fast"

    # Step 3 uses tier='reasoning', receives sandbox stdout and anti-prompt-injection rules
    step3_kwargs = mock_client.generate_structured.call_args_list[1].kwargs
    assert step3_kwargs["tier"] == "reasoning"
    assert "reproduced_sum= 30" in step3_kwargs["prompt"]
    assert "<untrusted_paper_evidence" in step3_kwargs["system_instruction"]
    assert "external knowledge" in step3_kwargs["system_instruction"].lower()

    # Step 4 fix_callback uses tier='fast' and repairs citation to Page 1
    assert mock_client.generate_structured.call_args_list[2].kwargs["tier"] == "fast"
    assert final_dossier.paper_id == "paper_flow_01"
    assert final_dossier.evidence_check[0].verdict == "Verified"
    assert final_dossier.evidence_check[0].citations[0].page_or_line == "Page 1"
