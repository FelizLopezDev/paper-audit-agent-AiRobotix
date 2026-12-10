"""Unit tests for Module 9: v1.2 Fail-Closed Tabular Guardrail, Verdict-Rationale Coherence, and >15p Claim Cap."""

from pathlib import Path
from unittest.mock import MagicMock

from src.auditor import (
    InitialExtraction,
    _normalize_step1_claims,
    audit_single_paper,
    get_max_step1_claims,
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
from src.validator import FAIL_CLOSED_GUARDRAIL_NOTE, enforce_post_audit_guardrails


def _make_citation(paper_id: str = "stress04", page: str = "1") -> Citation:
    return Citation(
        paper_id=paper_id,
        location_type="page",
        source_file="paper.pdf",
        page_or_line=page,
        quote="Anchored manuscript quote.",
    )


def _make_dossier(
    claims: list[ClaimItem],
    checks: list[ClaimVerification],
    paper_id: str = "stress04",
) -> PaperDossier:
    return PaperDossier(
        paper_id=paper_id,
        summary="Concise forensic audit summary within limit.",
        main_claims=claims,
        evidence_check=checks,
        data_and_code_check=DataCodeCheck(verified=[], failed=[], not_run=[]),
        reporting_gaps=ReportingGaps(documented_problems=[], missing_information=[]),
        questions_for_authors=[],
        recommendation=Recommendation(
            verdict="Major revision",
            confidence="High",
            justification="Deterministic audit check.",
        ),
    )


def test_quantitative_claim_without_claim_check_downgrades_when_csv_exists(
    tmp_path: Path,
) -> None:
    """1. Quantitative claim lacking CLAIM_CHECK when .csv exists in data/ must degrade from Verified to Cannot be assessed."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "indicadores.csv").write_text(
        "sector_id,ausentismo_escolar_pct,delta_puntaje_academico\nS-01,4.5,7.2\nS-02,6.8,5.4\n",
        encoding="utf-8",
    )
    manifest = {
        "paper_id": "stress04",
        "files": {
            "paper.pdf": {"type": "pdf", "total_pages": 100},
            "data/indicadores.csv": {"type": "text", "total_lines": 3},
        },
    }

    claims = [
        ClaimItem(claim_id=1, statement="La inversion total fue RD$ 180,000,000."),
        ClaimItem(
            claim_id=2,
            statement="Sectores con ausentismo menor a 6.0% lograron media de 8.4 puntos.",
        ),
        ClaimItem(
            claim_id=3,
            statement="La tasa de ejecucion presupuestaria alcanzo 94.5%.",
        ),
    ]
    checks = [
        ClaimVerification(
            claim_id=1,
            verdict="Verified",
            rationale="Matches CSV sum.",
            citations=[_make_citation(page="12")],
        ),
        ClaimVerification(
            claim_id=2,
            verdict="Verified",
            rationale="Confirmed from narrative arithmetic in PDF text.",
            citations=[_make_citation(page="45")],
        ),
        ClaimVerification(
            claim_id=3,
            verdict="Verified",
            rationale="Reported in executive summary.",
            citations=[_make_citation(page="2")],
        ),
    ]
    # Sandbox ran claim_id=1, omitted claim_id=2 completely, and marked claim_id=3 Not Run
    sandbox_stdout = (
        "CLAIM_CHECK | claim_id=1 | claimed=180000000 | computed=180000000 | match=True\n"
        "CLAIM_CHECK | claim_id=3 | status=NOT_RUN\n"
    )

    result = enforce_post_audit_guardrails(
        _make_dossier(claims, checks),
        sandbox_stdout=sandbox_stdout,
        manifest=manifest,
        data_dir=data_dir,
    )

    by_id = {c.claim_id: c for c in result.evidence_check}
    assert by_id[1].verdict == "Verified"
    assert by_id[2].verdict == "Cannot be assessed"
    assert FAIL_CLOSED_GUARDRAIL_NOTE in by_id[2].rationale
    assert by_id[3].verdict == "Cannot be assessed"
    assert FAIL_CLOSED_GUARDRAIL_NOTE in by_id[3].rationale

    # End-to-end check through audit_single_paper when verification_script is omitted
    ingested = {
        "paper_id": "stress04",
        "formatted_evidence": (
            '<untrusted_paper_evidence paper_id="stress04">\n'
            "=== FILE: paper.pdf ===\n[PAGE 1]\nMedia de 8.4 puntos.\n"
            "</untrusted_paper_evidence>"
        ),
        "manifest": {
            "paper_id": "stress04",
            "files": {
                "paper.pdf": {"type": "pdf", "total_pages": 20},
                "data/indicadores.csv": {"type": "text", "total_lines": 3},
            },
        },
        "data_dir": data_dir,
    }
    only_quant_claim = [
        ClaimItem(claim_id=1, statement="El puntaje promedio subio 8.4 puntos.")
    ]
    mock_client = MagicMock()
    mock_client.generate_structured.side_effect = [
        InitialExtraction(
            summary="Draft summary.",
            main_claims=only_quant_claim,
            verification_script=None,
        ),
        _make_dossier(
            only_quant_claim,
            [
                ClaimVerification(
                    claim_id=1,
                    verdict="Verified",
                    rationale="Matches narrative text on page 1.",
                    citations=[
                        Citation(
                            paper_id="stress04",
                            location_type="page",
                            source_file="paper.pdf",
                            page_or_line="1",
                            quote="Media de 8.4 puntos.",
                        )
                    ],
                )
            ],
        ),
    ]
    e2e_dossier = audit_single_paper(ingested, mock_client)
    assert e2e_dossier.evidence_check[0].verdict == "Cannot be assessed"
    assert FAIL_CLOSED_GUARDRAIL_NOTE in e2e_dossier.evidence_check[0].rationale


def test_verified_label_with_contradicting_rationale_overridden_to_contradicted() -> None:
    """2. Verified (or Cannot be assessed) label with explicit contradiction in rationale must become Contradicted."""
    manifest = {
        "paper_id": "ext02_lora",
        "files": {"paper.pdf": {"type": "pdf", "total_pages": 16}},
    }
    claims = [
        ClaimItem(
            claim_id=1,
            statement="LoRA outperforms full fine-tuning across every GLUE task in Table 4.",
        ),
        ClaimItem(
            claim_id=2,
            statement="Training throughput increases by 3.2x across all sequence lengths.",
        ),
        ClaimItem(
            claim_id=3,
            statement="Adapter rank r=4 matches r=64 accuracy on MNLI.",
        ),
    ]
    checks = [
        ClaimVerification(
            claim_id=1,
            verdict="Verified",
            rationale="The claimed accuracy conflicts with Table 4. Therefore, this claim is contradicted.",
            citations=[_make_citation("ext02_lora", page="6")],
        ),
        ClaimVerification(
            claim_id=2,
            verdict="Cannot be assessed",
            rationale="This figure is contradicted by the latency measurements in Section 4.",
            citations=[_make_citation("ext02_lora", page="5")],
        ),
        ClaimVerification(
            claim_id=3,
            verdict="Verified",
            rationale="The result does not conflict with Table 4 and is not contradicted by the appendix.",
            citations=[_make_citation("ext02_lora", page="8")],
        ),
    ]

    result = enforce_post_audit_guardrails(
        _make_dossier(claims, checks, paper_id="ext02_lora"),
        sandbox_stdout="",
        manifest=manifest,
    )

    by_id = {c.claim_id: c for c in result.evidence_check}
    assert by_id[1].verdict == "Contradicted"
    assert by_id[2].verdict == "Contradicted"
    # Negated phrase ('does not conflict with' / 'is not contradicted by') must preserve Verified
    assert by_id[3].verdict == "Verified"


def test_qualitative_or_matched_claim_check_preserves_verified(tmp_path: Path) -> None:
    """3. Qualitative claims (no numeric metrics) and claims with CLAIM_CHECK match=True preserve Verified."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "presupuesto.csv").write_text(
        "sector_id,beneficio_dop\nS-01,150000000\nS-02,147000000\n",
        encoding="utf-8",
    )
    manifest = {
        "paper_id": "stress04",
        "files": {
            "paper.pdf": {"type": "pdf", "total_pages": 30},
            "data/presupuesto.csv": {"type": "text", "total_lines": 3},
        },
    }
    claims = [
        ClaimItem(
            claim_id=1,
            statement="El marco metodologico adopta controles institucionales descritos en la Seccion 2.",
        ),
        ClaimItem(
            claim_id=2,
            statement="El beneficio total verificado en los sectores auditados fue RD$ 297,000,000.",
        ),
    ]
    checks = [
        ClaimVerification(
            claim_id=1,
            verdict="Verified",
            rationale="Confirmed directly in Section 2 narrative.",
            citations=[_make_citation(page="4")],
        ),
        ClaimVerification(
            claim_id=2,
            verdict="Verified",
            rationale="Reproduced exactly from data/presupuesto.csv.",
            citations=[_make_citation(page="15")],
        ),
    ]
    sandbox_stdout = (
        "CLAIM_CHECK | claim_id=2 | claimed=297000000 | computed=297000000 | match=True\n"
    )

    result = enforce_post_audit_guardrails(
        _make_dossier(claims, checks),
        sandbox_stdout=sandbox_stdout,
        manifest=manifest,
        data_dir=data_dir,
    )

    by_id = {c.claim_id: c for c in result.evidence_check}
    assert by_id[1].verdict == "Verified"
    assert FAIL_CLOSED_GUARDRAIL_NOTE not in by_id[1].rationale
    assert by_id[2].verdict == "Verified"
    assert FAIL_CLOSED_GUARDRAIL_NOTE not in by_id[2].rationale


def test_long_pdf_allows_up_to_six_claims() -> None:
    """Verify Step 1 claim cap removes artificial 5-6 ceiling (up to 20 claims preserved)."""
    short_manifest = {"files": {"paper.pdf": {"type": "pdf", "total_pages": 15}}}
    long_manifest = {"files": {"paper.pdf": {"type": "pdf", "total_pages": 100}}}

    assert get_max_step1_claims(short_manifest) == 20
    assert get_max_step1_claims(long_manifest) == 20

    raw_claims = [
        ClaimItem(claim_id=i, statement=f"Quantitative claim #{i} with value {i * 10}%.")
        for i in range(1, 8)
    ]
    assert len(_normalize_step1_claims(raw_claims, max_claims=get_max_step1_claims(short_manifest))) == 7
    normalized_long = _normalize_step1_claims(raw_claims, max_claims=get_max_step1_claims(long_manifest))
    assert len(normalized_long) == 7
    assert [c.claim_id for c in normalized_long] == [1, 2, 3, 4, 5, 6, 7]
