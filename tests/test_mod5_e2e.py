"""End-to-end tests for Module 5: Resilient Orchestrator, Cross-Paper Synthesis, CLI, and Notebook."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import fitz

import run_audit
from src.auditor import InitialExtraction
from src.gemini_client import TelemetryTracker
from src.schemas import (
    Citation,
    ClaimItem,
    ClaimVerification,
    CollectionSummary,
    DataCodeCheck,
    PaperDossier,
    Recommendation,
    ReportingGaps,
)


def _create_synthetic_pdf(pdf_path: Path, text: str) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 72), text)
        doc.save(pdf_path)


def _make_valid_dossier(paper_id: str) -> PaperDossier:
    return PaperDossier(
        paper_id=paper_id,
        summary=f"Empirical audit summary for {paper_id}.",
        main_claims=[
            ClaimItem(claim_id=1, statement=f"Primary finding reported in {paper_id}.")
        ],
        evidence_check=[
            ClaimVerification(
                claim_id=1,
                verdict="Verified",
                rationale="Directly verified by page 1 text.",
                citations=[
                    Citation(
                        paper_id=paper_id,
                        location_type="page",
                        source_file="paper.pdf",
                        page_or_line="1",
                        quote="Reported finding on page 1.",
                    )
                ],
            )
        ],
        data_and_code_check=DataCodeCheck(
            verified=["Checked against available artifacts"],
            failed=[],
            not_run=[],
        ),
        reporting_gaps=ReportingGaps(
            documented_problems=[],
            missing_information=[],
        ),
        questions_for_authors=["Can raw instrument logs be archived?"],
        recommendation=Recommendation(
            verdict="Accept",
            confidence="High",
            justification="Claims match anchored evidence.",
        ),
    )


def _build_mock_client_for_papers() -> MagicMock:
    mock_client = MagicMock()
    tracker = TelemetryTracker()
    mock_client.telemetry = tracker

    def _fake_generate_structured(
        prompt: str,
        system_instruction: str,
        response_schema: type,
        tier: str = "fast",
    ):
        tracker.record(
            input_tokens=400, output_tokens=150, elapsed_seconds=0.05, tier=tier
        )
        if response_schema is InitialExtraction:
            return InitialExtraction(
                summary="Draft extraction summary.",
                main_claims=[ClaimItem(claim_id=1, statement="Extracted claim 1.")],
                verification_script=None,
            )
        if response_schema is PaperDossier:
            # Determine paper_id from prompt header "Audit Paper ID: <id>"
            paper_id = "unknown_paper"
            for line in prompt.splitlines():
                if line.startswith("Audit Paper ID:"):
                    paper_id = line.split(":", 1)[1].strip()
                    break
            return _make_valid_dossier(paper_id)
        if response_schema is CollectionSummary:
            return CollectionSummary(
                conflicting_findings=["paper_a and paper_b differ on effect size."],
                shared_data_studies=["paper_a and paper_b evaluate similar cohorts."],
                further_evidence_needed=["Independent multi-site replication needed."],
            )
        raise AssertionError(f"Unexpected schema: {response_schema}")

    mock_client.generate_structured.side_effect = _fake_generate_structured
    return mock_client


def test_end_to_end_mock_collection(tmp_path: Path) -> None:
    in_dir = tmp_path / "collection"
    out_dir = tmp_path / "output"

    _create_synthetic_pdf(
        in_dir / "paper_a" / "paper.pdf", "Paper A page 1: Reported finding on page 1."
    )
    _create_synthetic_pdf(
        in_dir / "paper_b" / "paper.pdf", "Paper B page 1: Reported finding on page 1."
    )

    mock_client = _build_mock_client_for_papers()
    with patch("run_audit.GeminiAuditClient", return_value=mock_client):
        exit_code = run_audit.main(
            ["--input", str(in_dir), "--output", str(out_dir)]
        )

    assert exit_code == 0

    for pid in ("paper_a", "paper_b"):
        json_path = out_dir / f"{pid}_dossier.json"
        md_path = out_dir / f"{pid}_dossier.md"
        assert json_path.is_file()
        assert md_path.is_file()

        loaded = PaperDossier.model_validate_json(
            json_path.read_text(encoding="utf-8")
        )
        assert loaded.paper_id == pid
        assert loaded.evidence_check[0].verdict == "Verified"
        assert pid in md_path.read_text(encoding="utf-8")

    summary_md = out_dir / "collection_summary.md"
    assert summary_md.is_file()
    summary_text = summary_md.read_text(encoding="utf-8")
    assert "paper_a and paper_b differ on effect size." in summary_text

    metrics_path = out_dir / "run_metrics.json"
    assert metrics_path.is_file()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["papers_processed"] == 2
    assert metrics["calls"] == 5  # 2*(fast + reasoning) + 1 collection synthesis
    assert metrics["input_tokens"] > 0
    assert metrics["estimated_cost_usd"] > 0.0
    assert "avg_seconds_per_paper" in metrics and metrics["avg_seconds_per_paper"] >= 0.0
    assert "avg_cost_per_paper_usd" in metrics and metrics["avg_cost_per_paper_usd"] > 0.0

    # Also verify single-paper --input mode works directly on a single paper folder
    single_out = tmp_path / "single_output"
    single_mock_client = _build_mock_client_for_papers()
    with patch("run_audit.GeminiAuditClient", return_value=single_mock_client):
        single_rc = run_audit.main(
            ["--input", str(in_dir / "paper_a"), "--output", str(single_out)]
        )
    assert single_rc == 0
    assert (single_out / "paper_a_dossier.json").is_file()
    single_metrics = json.loads(
        (single_out / "run_metrics.json").read_text(encoding="utf-8")
    )
    assert single_metrics["papers_processed"] == 1

    # Also verify run_audit.ipynb is valid JSON notebook with required cells
    nb_path = Path(__file__).resolve().parents[1] / "run_audit.ipynb"
    nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb_data["nbformat"] == 4
    all_sources = "\n".join("".join(c.get("source", [])) for c in nb_data["cells"])
    assert "GEMINI_API_KEY" in all_sources
    assert "!python run_audit.py --input ./collection --output ./output" in all_sources


def test_corrupt_paper_does_not_abort_collection(tmp_path: Path) -> None:
    in_dir = tmp_path / "collection"
    out_dir = tmp_path / "output"

    corrupt_pdf = in_dir / "paper_corrupt" / "paper.pdf"
    corrupt_pdf.parent.mkdir(parents=True, exist_ok=True)
    corrupt_pdf.write_bytes(b"%PDF-1.4 CORRUPTED TRUNCATED BYTES %%%")

    _create_synthetic_pdf(
        in_dir / "paper_valid" / "paper.pdf",
        "Valid paper content: Reported finding on page 1.",
    )

    mock_client = _build_mock_client_for_papers()
    with patch("run_audit.GeminiAuditClient", return_value=mock_client):
        exit_code = run_audit.main(
            ["--input", str(in_dir), "--output", str(out_dir)]
        )

    assert exit_code == 0

    corrupt_json = out_dir / "paper_corrupt_dossier.json"
    corrupt_md = out_dir / "paper_corrupt_dossier.md"
    valid_json = out_dir / "paper_valid_dossier.json"
    valid_md = out_dir / "paper_valid_dossier.md"

    assert corrupt_json.is_file()
    assert corrupt_md.is_file()
    assert valid_json.is_file()
    assert valid_md.is_file()

    corrupt_dossier = PaperDossier.model_validate_json(
        corrupt_json.read_text(encoding="utf-8")
    )
    assert corrupt_dossier.paper_id == "paper_corrupt"
    assert len(corrupt_dossier.data_and_code_check.failed) >= 1
    assert corrupt_dossier.evidence_check[0].verdict == "Cannot be assessed"

    valid_dossier = PaperDossier.model_validate_json(
        valid_json.read_text(encoding="utf-8")
    )
    assert valid_dossier.paper_id == "paper_valid"
    assert valid_dossier.evidence_check[0].verdict == "Verified"
