"""Unit tests for Module 10: v1.3 Global Editorial Verdict Reconciliation, clean_num(), and Per-Claim Sandbox Isolation."""

from pathlib import Path

from src.auditor import build_step1_script_directive
from src.sandbox import run_verification_script
from src.schemas import (
    Citation,
    ClaimItem,
    ClaimVerification,
    DataCodeCheck,
    PaperDossier,
    Recommendation,
    ReportingGaps,
)
from src.validator import (
    FAIL_CLOSED_GUARDRAIL_NOTE,
    enforce_post_audit_guardrails,
    reconcile_editorial_recommendation,
)


def _cite(page: str = "1", paper_id: str = "dirty_csv_audit") -> Citation:
    return Citation(
        paper_id=paper_id,
        location_type="page",
        source_file="paper.pdf",
        page_or_line=page,
        quote="Anchored manuscript figure.",
    )


def _build_five_claim_accept_dossier(paper_id: str = "dirty_csv_audit") -> PaperDossier:
    claims = [
        ClaimItem(claim_id=1, statement="El desembolso verificado fue RD$ 240,000,000.00."),
        ClaimItem(claim_id=2, statement="El ahorro operativo alcanzo RD$ 95,000,000.00."),
        ClaimItem(claim_id=3, statement="La tasa de retorno social llego a 18.5%."),
        ClaimItem(claim_id=4, statement="El costo medio unitario bajo en 12.4%."),
        ClaimItem(claim_id=5, statement="El plazo promedio de entrega fue 24 dias."),
    ]
    checks = [
        ClaimVerification(
            claim_id=i,
            verdict="Verified",
            rationale="Confirmed against manuscript text.",
            citations=[_cite(str(i), paper_id=paper_id)],
        )
        for i in range(1, 6)
    ]
    return PaperDossier(
        paper_id=paper_id,
        summary="Audit summary with initial Accept (High) recommendation from Step 3.",
        main_claims=claims,
        evidence_check=checks,
        data_and_code_check=DataCodeCheck(verified=[], failed=[], not_run=[]),
        reporting_gaps=ReportingGaps(documented_problems=[], missing_information=[]),
        questions_for_authors=[],
        recommendation=Recommendation(
            verdict="Accept",
            confidence="High",
            justification="All five claims appear consistent with narrative tables.",
        ),
    )


def test_one_verified_and_four_unassessed_downgrades_accept_high_to_minor_revision(
    tmp_path: Path,
) -> None:
    """1. If 1 claim is Verified and 4 degrade to Cannot be assessed, global verdict must downgrade from Accept (High) to Minor revision."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "finanzas.csv").write_text(
        "item,monto\nA,\"RD$ 240,000,000.00\"\nB,N/A\n",
        encoding="utf-8",
    )
    manifest = {
        "paper_id": "dirty_csv_audit",
        "files": {
            "paper.pdf": {"type": "pdf", "total_pages": 30},
            "data/finanzas.csv": {"type": "text", "total_lines": 3},
        },
    }

    dossier = _build_five_claim_accept_dossier()
    # Only claim_id=1 executed CLAIM_CHECK; claims 2..5 were omitted / unexecuted -> fail-closed degrades 4/5 (80%)
    sandbox_stdout = (
        "CLAIM_CHECK | claim_id=1 | claimed=240000000 | computed=240000000 | match=True\n"
    )

    reconciled = enforce_post_audit_guardrails(
        dossier,
        sandbox_stdout=sandbox_stdout,
        manifest=manifest,
        data_dir=data_dir,
    )

    verdicts = [c.verdict for c in reconciled.evidence_check]
    assert verdicts == [
        "Verified",
        "Cannot be assessed",
        "Cannot be assessed",
        "Cannot be assessed",
        "Cannot be assessed",
    ]
    assert reconciled.recommendation.verdict == "Minor revision"
    assert reconciled.recommendation.confidence in ("Low", "Medium")
    assert reconciled.recommendation.confidence != "High"
    assert "4/5" in reconciled.recommendation.justification
    assert "sandbox" in reconciled.recommendation.justification.lower()


def test_at_least_one_contradicted_claim_forbids_global_accept() -> None:
    """2. If >= 1 claim is Contradicted, global verdict can never be Accept (Major revision, or Reject when majority Contradicted)."""
    single_contra = _build_five_claim_accept_dossier()
    single_contra.evidence_check[2].verdict = "Contradicted"

    res_single = reconcile_editorial_recommendation(single_contra)
    assert res_single.recommendation.verdict != "Accept"
    assert res_single.recommendation.verdict == "Major revision"
    assert "1/5" in res_single.recommendation.justification

    majority_contra = _build_five_claim_accept_dossier()
    for idx in (0, 2, 4):
        majority_contra.evidence_check[idx].verdict = "Contradicted"

    res_majority = reconcile_editorial_recommendation(majority_contra)
    assert res_majority.recommendation.verdict != "Accept"
    assert res_majority.recommendation.verdict == "Reject"
    assert "3/5" in res_majority.recommendation.justification


def test_clean_num_and_per_claim_isolation_survives_dirty_currency_and_claim_error(
    tmp_path: Path,
) -> None:
    """Verify Step 2 directive mandates clean_num + per-claim try/except, and CLAIM_ERROR in claim 2 never aborts claim 3."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "presupuesto_sucio.csv").write_text(
        "partida,monto_dop,tasa_pct\n"
        "Salud,\"RD$ 240,000,000.00\",12.5\n"
        "Energia,\"RD$ 60,000,000.00\",N/A\n"
        "Reserva,N/A,7.5\n",
        encoding="utf-8",
    )
    manifest = {
        "paper_id": "dirty_csv_audit",
        "files": {
            "paper.pdf": {"type": "pdf", "total_pages": 12},
            "data/presupuesto_sucio.csv": {"type": "text", "total_lines": 4},
        },
    }

    directive = build_step1_script_directive(
        manifest=manifest, data_dir=data_dir, has_data_or_code=True
    )
    assert "def clean_num(series):" in directive
    assert "pd.to_numeric" in directive
    assert "errors='coerce'" in directive
    assert "CLAIM_ERROR | claim_id=" in directive

    # Execute isolated per-claim script against dirty currency + N/A CSV where claim 2 fails intentionally
    script = """
import pandas as pd

def clean_num(series):
    cleaned = series.astype(str).str.replace(r'(?:RD\\$|US\\$|\\$|€|,|\\s)', '', regex=True)
    return pd.to_numeric(cleaned, errors='coerce')

df = pd.read_csv('./data/presupuesto_sucio.csv')

cid = 1
try:
    total = float(clean_num(df['monto_dop']).sum())
    print(f'CLAIM_CHECK | claim_id={cid} | claimed=300000000.0 | computed={total} | match={abs(total - 300000000.0) <= 0.01}')
except Exception as e:
    print(f'CLAIM_ERROR | claim_id={cid} | error={e}')

cid = 2
try:
    bad = float(df['columna_inexistente'].sum())
    print(f'CLAIM_CHECK | claim_id={cid} | claimed=50 | computed={bad} | match=True')
except Exception as e:
    print(f'CLAIM_ERROR | claim_id={cid} | error={e}')

cid = 3
try:
    mean_pct = float(clean_num(df['tasa_pct']).mean())
    print(f'CLAIM_CHECK | claim_id={cid} | claimed=10.0 | computed={mean_pct} | match={abs(mean_pct - 10.0) <= 0.01}')
except Exception as e:
    print(f'CLAIM_ERROR | claim_id={cid} | error={e}')
"""
    exec_res = run_verification_script(script, data_dir=data_dir)
    assert exec_res["success"] is True
    assert "CLAIM_CHECK | claim_id=1 | claimed=300000000.0 | computed=300000000.0 | match=True" in exec_res["stdout"]
    assert "CLAIM_ERROR | claim_id=2 |" in exec_res["stdout"]
    assert "CLAIM_CHECK | claim_id=3 | claimed=10.0 | computed=10.0 | match=True" in exec_res["stdout"]

    # Feed into guardrails: claims 1 and 3 stay Verified, claim 2 degrades fail-closed with CLAIM_ERROR logged
    claims = [
        ClaimItem(claim_id=1, statement="El monto total fue RD$ 300,000,000.00."),
        ClaimItem(claim_id=2, statement="El indice auxiliar fue 50 puntos."),
        ClaimItem(claim_id=3, statement="La tasa promedio fue 10.0%."),
    ]
    dossier = PaperDossier(
        paper_id="dirty_csv_audit",
        summary="Dirty CSV test.",
        main_claims=claims,
        evidence_check=[
            ClaimVerification(
                claim_id=i,
                verdict="Verified",
                rationale="Text check.",
                citations=[_cite(str(i))],
            )
            for i in (1, 2, 3)
        ],
        data_and_code_check=DataCodeCheck(verified=[], failed=[], not_run=[]),
        reporting_gaps=ReportingGaps(documented_problems=[], missing_information=[]),
        questions_for_authors=[],
        recommendation=Recommendation(
            verdict="Accept",
            confidence="High",
            justification="Initial pass.",
        ),
    )
    guarded = enforce_post_audit_guardrails(
        dossier,
        sandbox_stdout=exec_res["stdout"],
        manifest=manifest,
        data_dir=data_dir,
    )
    by_id = {c.claim_id: c for c in guarded.evidence_check}
    assert by_id[1].verdict == "Verified"
    assert by_id[2].verdict == "Cannot be assessed"
    assert FAIL_CLOSED_GUARDRAIL_NOTE in by_id[2].rationale
    assert "CLAIM_ERROR" in by_id[2].rationale
    assert by_id[3].verdict == "Verified"
    assert any("claim_id=2" in f for f in guarded.data_and_code_check.failed)
