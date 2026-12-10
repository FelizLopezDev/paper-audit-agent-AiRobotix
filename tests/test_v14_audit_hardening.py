"""Regression tests for v1.4 hardening: quote verification, dynamic claim coverage, model telemetry, and audit status."""

from pathlib import Path

from src.auditor import select_and_deduplicate_claims
from src.gemini_client import DEFAULT_CASCADE_MODELS, TelemetryTracker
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
from src.validator import (
    validate_and_sanitize_dossier,
    validate_quote_against_source,
)
from run_audit import (
    build_fallback_dossier,
    classify_dossier_execution_status,
    render_collection_markdown,
)


def _sample_dossier(citations: list[Citation]) -> PaperDossier:
    return PaperDossier(
        paper_id="demo_paper",
        summary="Concise empirical summary.",
        main_claims=[ClaimItem(claim_id=1, statement="Resolution rate reached 78.5% (p = 0.002).")],
        evidence_check=[
            ClaimVerification(
                claim_id=1,
                verdict="Verified",
                rationale="Confirmed directly from manuscript page.",
                citations=citations,
            )
        ],
        data_and_code_check=DataCodeCheck(verified=["run_check.py"], failed=[], not_run=[]),
        reporting_gaps=ReportingGaps(documented_problems=[], missing_information=[]),
        questions_for_authors=[],
        recommendation=Recommendation(
            verdict="Accept",
            confidence="High",
            justification="All metrics verified.",
        ),
    )


def test_p21_default_model_and_telemetry_model_tracking():
    assert DEFAULT_CASCADE_MODELS[0] == "gemini-2.5-flash"
    tracker = TelemetryTracker()
    tracker.record(1000, 250, 0.42, tier="fast", model_name="gemini-2.5-flash", fallback_used=False)
    tracker.record(800, 200, 0.35, tier="reasoning", model_name="gemini-3.5-flash", fallback_used=True)
    snap = tracker.to_dict()
    assert snap["calls"] == 2
    assert snap["models_used"] == ["gemini-2.5-flash", "gemini-3.5-flash"]
    assert snap["model_calls"] == {"gemini-2.5-flash": 1, "gemini-3.5-flash": 1}
    assert snap["fallback_count"] == 1


def test_p02_quote_validation_blocks_hallucinated_quote_and_wrong_page(tmp_path: Path):
    manifest = {
        "files": {
            "paper.pdf": {"type": "pdf", "total_pages": 2},
            "data/metrics.csv": {"type": "text", "total_lines": 3},
        }
    }
    evidence = (
        "<untrusted_paper_evidence paper_id=\"demo_paper\">\n"
        "=== FILE: paper.pdf ===\n"
        "[PAGE 1]\n"
        "In the third quarter, overall case resolution rate reached 78.5% across all districts.\n"
        "[PAGE 2]\n"
        "Budget execution totaled RD$ 120,000,000 in coastal provinces.\n"
        "=== FILE: data/metrics.csv ===\n"
        "L001: district,rate\n"
        "L002: Norte,0.785\n"
        "</untrusted_paper_evidence>"
    )

    real_cit = Citation(
        paper_id="demo_paper",
        location_type="page",
        source_file="paper.pdf",
        page_or_line="1",
        quote="overall case resolution rate reached 78.5% across all districts",
    )
    status_ok, sim_ok = validate_quote_against_source(real_cit, manifest, evidence)
    assert status_ok == "exact_match"
    assert sim_ok == 1.0

    # Fabricated quote placed on an existing valid page
    fabricated_cit = Citation(
        paper_id="demo_paper",
        location_type="page",
        source_file="paper.pdf",
        page_or_line="1",
        quote="mortality dropped by 99.4% after intervention",
    )
    status_fab, _ = validate_quote_against_source(fabricated_cit, manifest, evidence)
    assert status_fab == "not_found"

    # Real quote attributed to the wrong page
    wrong_page_cit = Citation(
        paper_id="demo_paper",
        location_type="page",
        source_file="paper.pdf",
        page_or_line="2",
        quote="overall case resolution rate reached 78.5% across all districts",
    )
    status_wp, _ = validate_quote_against_source(wrong_page_cit, manifest, evidence)
    assert status_wp == "not_found"

    sanitized = validate_and_sanitize_dossier(
        _sample_dossier([fabricated_cit]),
        manifest,
        formatted_evidence=evidence,
    )
    assert sanitized.evidence_check[0].verdict == "Cannot be assessed"
    assert sanitized.evidence_check[0].citations == []

    # (a) Approximate match is NOT accepted as Verified; degrades to Cannot be assessed with rationale note
    approx_cit = Citation(
        paper_id="demo_paper",
        location_type="page",
        source_file="paper.pdf",
        page_or_line="1",
        quote="overall case resolution rate reached 78.5% across every district",
    )
    status_approx, sim_approx = validate_quote_against_source(
        approx_cit, manifest, evidence
    )
    assert status_approx == "approximate_match"
    assert sim_approx >= 0.78

    sanitized_approx = validate_and_sanitize_dossier(
        _sample_dossier([approx_cit]),
        manifest,
        formatted_evidence=evidence,
    )
    assert sanitized_approx.evidence_check[0].verdict == "Cannot be assessed"
    assert sanitized_approx.evidence_check[0].citations == []
    assert "Approximate quote match downgraded" in sanitized_approx.evidence_check[0].rationale

    # Real on-disk verification for CSV rows > L200 truncated from formatted_evidence preview
    csv_dir = tmp_path / "data"
    csv_dir.mkdir(parents=True, exist_ok=True)
    csv_rows = [f"row_{i},{i * 10}" for i in range(1, 351)]
    (csv_dir / "large_audit.csv").write_text(
        "\n".join(csv_rows) + "\n", encoding="utf-8"
    )

    trunc_manifest = {
        "files": {
            **manifest["files"],
            "data/large_audit.csv": {"type": "text", "total_lines": 350},
        }
    }
    preview_200 = "\n".join(f"L{i:03d}: {csv_rows[i - 1]}" for i in range(1, 201))
    trunc_evidence = (
        '<untrusted_paper_evidence paper_id="demo_paper">\n'
        "=== FILE: data/large_audit.csv ===\n"
        f"{preview_200}\n"
        "</untrusted_paper_evidence>"
    )

    # (a) Real quote at L245 with paper_dir=tmp_path -> ("exact_match", 1.0) and dossier preserves Verified
    real_l245_cit = Citation(
        paper_id="demo_paper",
        location_type="data_row",
        source_file="data/large_audit.csv",
        page_or_line="L245",
        quote="row_245,2450",
    )
    status_l245_ok, sim_l245_ok = validate_quote_against_source(
        real_l245_cit, trunc_manifest, trunc_evidence, paper_dir=tmp_path
    )
    assert (status_l245_ok, sim_l245_ok) == ("exact_match", 1.0)
    sanitized_l245_ok = validate_and_sanitize_dossier(
        _sample_dossier([real_l245_cit]),
        trunc_manifest,
        formatted_evidence=trunc_evidence,
        paper_dir=tmp_path,
    )
    assert sanitized_l245_ok.evidence_check[0].verdict == "Verified"
    assert len(sanitized_l245_ok.evidence_check[0].citations) == 1

    # (b) Fabricated quote at L245 with paper_dir=tmp_path -> "not_found" and degrades to Cannot be assessed
    fake_l245_cit = Citation(
        paper_id="demo_paper",
        location_type="data_row",
        source_file="data/large_audit.csv",
        page_or_line="L245",
        quote="row_999,999990",
    )
    status_l245_fake, _ = validate_quote_against_source(
        fake_l245_cit, trunc_manifest, trunc_evidence, paper_dir=tmp_path
    )
    assert status_l245_fake == "not_found"
    sanitized_l245_fake = validate_and_sanitize_dossier(
        _sample_dossier([fake_l245_cit]),
        trunc_manifest,
        formatted_evidence=trunc_evidence,
        paper_dir=tmp_path,
    )
    assert sanitized_l245_fake.evidence_check[0].verdict == "Cannot be assessed"
    assert sanitized_l245_fake.evidence_check[0].citations == []

    # (c) Quote at L245 without file available on disk (paper_dir=None) -> "not_found" and degrades to Cannot be assessed
    status_l245_nodisk, sim_l245_nodisk = validate_quote_against_source(
        real_l245_cit, trunc_manifest, trunc_evidence, paper_dir=None
    )
    assert (status_l245_nodisk, sim_l245_nodisk) == ("not_found", 0.0)
    sanitized_l245_nodisk = validate_and_sanitize_dossier(
        _sample_dossier([real_l245_cit]),
        trunc_manifest,
        formatted_evidence=trunc_evidence,
        paper_dir=None,
    )
    assert sanitized_l245_nodisk.evidence_check[0].verdict == "Cannot be assessed"
    assert sanitized_l245_nodisk.evidence_check[0].citations == []


def test_p01_dynamic_claim_extraction_preserves_more_than_six_claims_and_deduplicates():
    raw_claims = [
        ClaimItem(claim_id=1, statement="Metric 1 increased by 12.4% (p = 0.01)."),
        ClaimItem(claim_id=2, statement="Metric 2 reached 45.0% in Cohort A."),
        ClaimItem(claim_id=3, statement="Metric 3 showed OR = 2.15 (95% CI 1.3-3.4)."),
        ClaimItem(claim_id=4, statement="Metric 4 reduced latency by 38.2%."),
        ClaimItem(claim_id=5, statement="Metric 5 achieved AUC = 0.91 across folds."),
        ClaimItem(claim_id=6, statement="Metric 6 lowered error rate to 1.8%."),
        ClaimItem(claim_id=7, statement="Metric 7 saved RD$ 85,000,000 annually."),
        ClaimItem(claim_id=8, statement="Metric 8 improved compliance to 94.2%."),
        ClaimItem(claim_id=9, statement="Metric 8 improved compliance to 94.2%."),  # exact duplicate
    ]
    selected, meta = select_and_deduplicate_claims(raw_claims)
    assert len(selected) == 8
    assert [c.claim_id for c in selected] == list(range(1, 9))
    assert meta["identified_count"] == 9
    assert meta["selected_count"] == 8
    assert meta["excluded_count"] == 1


def test_p22_collection_distinguishes_completed_partial_and_failed_dossiers():
    completed = _sample_dossier(
        [
            Citation(
                paper_id="p1",
                location_type="page",
                source_file="paper.pdf",
                page_or_line="1",
                quote="78.5%",
            )
        ]
    )
    completed.paper_id = "paper_ok"
    completed.audit_status = classify_dossier_execution_status(completed)

    partial = _sample_dossier([])
    partial.paper_id = "paper_partial"
    partial.evidence_check[0].verdict = "Cannot be assessed"
    partial.audit_status = classify_dossier_execution_status(partial)

    failed = build_fallback_dossier("paper_corrupt", "Corrupt PDF stream")

    assert completed.audit_status == "completed"
    assert partial.audit_status == "partially_completed"
    assert failed.audit_status == "failed"

    md = render_collection_markdown(
        CollectionSummary(
            conflicting_findings=[],
            shared_data_studies=[],
            further_evidence_needed=[],
        ),
        [completed, partial, failed],
    )
    assert "Completed: 1 | Partially Completed: 1 | Failed: 1" in md
    assert "Papers Requiring Manual Review" in md
    assert "`paper_corrupt`" in md
    assert "`paper_partial`" in md