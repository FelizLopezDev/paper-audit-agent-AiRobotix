"""Unit tests for Module 8: Multi-table CSV catalog, join-key detection, and full-coverage sandbox rules."""

from pathlib import Path

from src.auditor import build_step1_script_directive
from src.data_catalog import build_multi_table_catalog
from src.schemas import (
    Citation,
    ClaimItem,
    ClaimVerification,
    DataCodeCheck,
    PaperDossier,
    Recommendation,
    ReportingGaps,
)
from src.validator import enforce_claim_check_contradictions


def test_numeric_column_stats_sum_mean_min_max(tmp_path: Path) -> None:
    csv_path = tmp_path / "indicadores.csv"
    csv_path.write_text(
        "sector_id,ausentismo_escolar_pct,delta_puntaje_academico\n"
        "S-01,4.0,8.0\n"
        "S-02,5.0,6.0\n"
        "S-03,9.0,4.0\n",
        encoding="utf-8",
    )

    catalog = build_multi_table_catalog(tmp_path)

    assert "FILE: data/indicadores.csv | rows=3 | cols=3" in catalog
    assert "sector_id" in catalog
    assert "sample=['S-01', 'S-02', 'S-03']" in catalog
    assert "ausentismo_escolar_pct (float64): sum=18.0000, mean=6.0000, min=4.0, max=9.0" in catalog
    assert "delta_puntaje_academico (float64): sum=18.0000, mean=6.0000, min=4.0, max=8.0" in catalog
    assert "DETECTED MULTI-TABLE JOIN KEYS:" not in catalog


def test_detects_shared_join_keys_across_multiple_csvs(tmp_path: Path) -> None:
    (tmp_path / "indicadores.csv").write_text(
        "sector_id,zona_urbana,pm25_final\n"
        "S-01,Norte,21.5\n"
        "S-02,Sur,25.5\n",
        encoding="utf-8",
    )
    (tmp_path / "presupuesto.csv").write_text(
        "sector_id,inversion_total_dop,ahorro_salud_dop,ahorro_energetico_dop,valor_educativo_dop\n"
        "S-01,90000000,48000000,55500000,45000000\n"
        "S-02,90000000,48000000,55500000,45000000\n",
        encoding="utf-8",
    )

    catalog = build_multi_table_catalog(tmp_path)

    assert "FILE: data/indicadores.csv | rows=2 | cols=3" in catalog
    assert "FILE: data/presupuesto.csv | rows=2 | cols=5" in catalog
    assert "inversion_total_dop (int64): sum=180,000,000.0000" in catalog
    assert "ahorro_salud_dop (int64): sum=96,000,000.0000" in catalog
    assert "ahorro_energetico_dop (int64): sum=111,000,000.0000" in catalog
    assert "valor_educativo_dop (int64): sum=90,000,000.0000" in catalog
    assert "DETECTED MULTI-TABLE JOIN KEYS:" in catalog
    assert (
        "- data/indicadores.csv <-> data/presupuesto.csv share key(s): ['sector_id']"
        in catalog
    )


def test_empty_directory_without_csv_returns_clean_message(tmp_path: Path) -> None:
    assert build_multi_table_catalog(tmp_path) == "No tabular CSV files found in data/."

    (tmp_path / "notes.txt").write_text("only plain text here", encoding="utf-8")
    assert build_multi_table_catalog(tmp_path) == "No tabular CSV files found in data/."
    assert (
        build_multi_table_catalog(tmp_path / "nonexistent_subdir")
        == "No tabular CSV files found in data/."
    )


def test_step1_directive_and_validator_handle_multi_table_claimed_computed(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "indicadores.csv").write_text(
        "sector_id,ausentismo_escolar_pct,delta_puntaje_academico\nS-01,4.5,7.2\nS-02,6.8,5.4\n",
        encoding="utf-8",
    )
    (data_dir / "presupuesto.csv").write_text(
        "sector_id,inversion_total_dop,ahorro_salud_dop,ahorro_energetico_dop,valor_educativo_dop\n"
        "S-01,90000000,48000000,55500000,45000000\n"
        "S-02,90000000,48000000,55500000,45000000\n",
        encoding="utf-8",
    )
    manifest = {
        "paper_id": "stress04_mock",
        "files": {
            "paper.pdf": {"type": "pdf", "total_pages": 100},
            "data/indicadores.csv": {"type": "text", "total_lines": 3},
            "data/presupuesto.csv": {"type": "text", "total_lines": 3},
        },
    }

    directive = build_step1_script_directive(
        manifest=manifest, data_dir=data_dir, has_data_or_code=True
    )

    assert "DETECTED MULTI-TABLE JOIN KEYS:" in directive
    assert "['sector_id']" in directive
    assert "pd.merge" in directive
    assert "how='outer'" in directive
    assert ".astype(str).str.contains(..., case=False, na=False)" in directive
    assert "NEVER use 'assert'" in directive
    assert "CLAIM_CHECK" in directive

    # Verify validator parses claimed=... | computed=... | match=False and cites formatted RD$ 441,000,000 page
    sandbox_stdout = (
        "CLAIM_CHECK | claim_id=1 | kind=descriptive | metric=total_beneficio_dop | "
        "claimed=441000000 | computed=297000000 | match=False\n"
        "CLAIM_CHECK | claim_id=2 | kind=descriptive | metric=BCR | "
        "claimed=2.45 | computed=1.65 | match=False\n"
    )
    formatted_evidence = (
        '<untrusted_paper_evidence paper_id="stress04_mock">\n'
        "=== FILE: paper.pdf ===\n"
        "[PAGE 1]\nResumen ejecutivo.\n"
        "[PAGE 74]\nEl beneficio economico agregado alcanzo RD$ 441,000,000 con BCR = 2.45.\n"
        "</untrusted_paper_evidence>"
    )
    claims = [
        ClaimItem(
            claim_id=1,
            statement="El beneficio economico agregado alcanzo RD$ 441,000,000.",
        ),
        ClaimItem(claim_id=2, statement="La razon beneficio-costo fue BCR = 2.45."),
    ]
    dossier = PaperDossier(
        paper_id="stress04_mock",
        summary="Mock stress04 summary.",
        main_claims=claims,
        evidence_check=[
            ClaimVerification(
                claim_id=1,
                verdict="Verified",
                rationale="Initial pass.",
                citations=[
                    Citation(
                        paper_id="stress04_mock",
                        location_type="page",
                        source_file="paper.pdf",
                        page_or_line="1",
                        quote="Resumen ejecutivo.",
                    )
                ],
            ),
            ClaimVerification(
                claim_id=2,
                verdict="Verified",
                rationale="Initial pass.",
                citations=[
                    Citation(
                        paper_id="stress04_mock",
                        location_type="page",
                        source_file="paper.pdf",
                        page_or_line="1",
                        quote="Resumen ejecutivo.",
                    )
                ],
            ),
        ],
        data_and_code_check=DataCodeCheck(verified=[], failed=[], not_run=[]),
        reporting_gaps=ReportingGaps(documented_problems=[], missing_information=[]),
        questions_for_authors=[],
        recommendation=Recommendation(
            verdict="Major revision",
            confidence="High",
            justification="Mock test.",
        ),
    )

    enforced = enforce_claim_check_contradictions(
        dossier=dossier,
        sandbox_stdout=sandbox_stdout,
        manifest=manifest,
        formatted_evidence=formatted_evidence,
    )
    assert enforced.evidence_check[0].verdict == "Contradicted"
    assert enforced.evidence_check[0].citations[0].page_or_line == "74"
    assert enforced.evidence_check[1].verdict == "Contradicted"
    assert enforced.evidence_check[1].citations[0].page_or_line == "74"
