"""Unit and integration tests for Module 7: SourceAudit Real-Time FastAPI + SSE Web Application."""

from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient
import fitz
import pytest

import app as web_app
from src.auditor import InitialExtraction
from src.gemini_client import TelemetryTracker
from src.schemas import (
    Citation,
    ClaimItem,
    ClaimVerification,
    DataCodeCheck,
    PaperDossier,
    Recommendation,
    ReportingGaps,
)


def _make_pdf_bytes(pages_text: list[str]) -> bytes:
    with fitz.open() as doc:
        for text in pages_text:
            page = doc.new_page()
            page.insert_text((72, 96), text)
        return doc.tobytes()


def test_root_serves_ui() -> None:
    client = TestClient(web_app.app)
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "SourceAudit" in response.text
    assert "Iniciar Auditoría en Vivo" in response.text
    assert "Sin clave (requerida)" in response.text
    assert "Clave lista en sesión" in response.text


def test_list_papers() -> None:
    client = TestClient(web_app.app)
    response = client.get("/api/papers")

    assert response.status_code == 200
    payload = response.json()
    assert "papers" in payload
    assert isinstance(payload["papers"], list)


def test_upload_and_render_png() -> None:
    client = TestClient(web_app.app)
    pdf_bytes = _make_pdf_bytes(
        [
            "Page 1: Mean score was 17.7 ± 2.7 (P < 0.001) in Table 1.",
            "Page 2: Sensitivity reached 85.4% (95% CI).",
        ]
    )

    up_resp = client.post(
        "/api/upload",
        files=[
            ("pdf_file", ("synthetic_study.pdf", pdf_bytes, "application/pdf")),
            ("extra_files", ("counts.csv", b"group,n\nA,10\nB,20\n", "text/csv")),
        ],
    )
    assert up_resp.status_code == 200
    up_data = up_resp.json()
    session_id = up_data["session_id"]
    assert up_data["total_pages"] == 2
    assert "paper.pdf" in up_data["files"]
    assert "data/counts.csv" in up_data["files"]

    page_resp = client.get(f"/api/page/{session_id}/1")
    assert page_resp.status_code == 200
    assert page_resp.headers["content-type"] == "image/png"
    assert page_resp.content.startswith(b"\x89PNG\r\n\x1a\n")

    out_of_bounds = client.get(f"/api/page/{session_id}/99")
    assert out_of_bounds.status_code == 404


def test_missing_api_key_header_returns_401(monkeypatch: pytest.MonkeyPatch) -> None:
    client = TestClient(web_app.app)
    pdf_bytes = _make_pdf_bytes(["Page 1: Test manuscript without key."])
    up_resp = client.post(
        "/api/upload",
        files={"pdf_file": ("nokey.pdf", pdf_bytes, "application/pdf")},
    )
    session_id = up_resp.json()["session_id"]

    # Even if GEMINI_API_KEY exists in OS/.env, web endpoint MUST require explicit X-Gemini-Api-Key header
    monkeypatch.setenv("GEMINI_API_KEY", "env-key-must-not-be-used-by-web-ui")
    with patch("app._create_in_memory_client") as mock_create_client:
        resp_no_header = client.post(
            "/api/audit/stream",
            json={"session_id": session_id},
        )
        assert resp_no_header.status_code == 401
        assert (
            resp_no_header.json()["detail"]
            == "Ingresa tu GEMINI_API_KEY en la barra superior para iniciar la auditoría."
        )

        resp_blank_header = client.post(
            "/api/audit/stream",
            json={"session_id": session_id},
            headers={"X-Gemini-Api-Key": "   "},
        )
        assert resp_blank_header.status_code == 401
        assert (
            resp_blank_header.json()["detail"]
            == "Ingresa tu GEMINI_API_KEY en la barra superior para iniciar la auditoría."
        )
        assert mock_create_client.call_count == 0


def test_sse_stream_emits_normalized_bboxes_with_in_memory_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = TestClient(web_app.app)
    pdf_bytes = _make_pdf_bytes(
        ["Primary result: C statistic increased to 0.901 (P = 0.01) in Table 1."]
    )
    up_resp = client.post(
        "/api/upload",
        files={"pdf_file": ("sse_study.pdf", pdf_bytes, "application/pdf")},
    )
    session_id = up_resp.json()["session_id"]

    fake_gemini = MagicMock()
    fake_gemini.telemetry = TelemetryTracker()
    fake_gemini.generate_structured.side_effect = [
        InitialExtraction(
            summary="Study evaluates C statistic.",
            main_claims=[
                ClaimItem(
                    claim_id=1,
                    statement="C statistic increased to 0.901 (P = 0.01).",
                )
            ],
            verification_script=None,
        ),
        PaperDossier(
            paper_id="sse_study",
            summary="Study evaluates C statistic.",
            main_claims=[
                ClaimItem(
                    claim_id=1,
                    statement="C statistic increased to 0.901 (P = 0.01).",
                )
            ],
            evidence_check=[
                ClaimVerification(
                    claim_id=1,
                    verdict="Verified",
                    rationale="Matches page 1 verbatim.",
                    citations=[
                        Citation(
                            paper_id="sse_study",
                            location_type="page",
                            source_file="paper.pdf",
                            page_or_line="1",
                            quote="C statistic increased to 0.901 (P = 0.01)",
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
                justification="Verified on page 1.",
            ),
        ),
    ]

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with (
        patch("app.dotenv.load_dotenv", return_value=False),
        patch("app._create_in_memory_client", return_value=fake_gemini) as mock_factory,
    ):
        sse_resp = client.post(
            "/api/audit/stream",
            json={"session_id": session_id},
            headers={"X-Gemini-Api-Key": "in-memory-header-key-only"},
        )

    assert sse_resp.status_code == 200
    mock_factory.assert_called_once_with("in-memory-header-key-only")
    assert "GEMINI_API_KEY" not in web_app.os.environ

    stream_body = sse_resp.text
    assert "event: page_scan" in stream_body
    assert "event: log" in stream_body
    assert "event: claim_verdict" in stream_body
    assert "event: complete" in stream_body
    assert '"verdict": "Verified"' in stream_body
    assert '"bbox": {' in stream_body


def test_upload_folder_relative_paths_and_excel_to_csv_conversion() -> None:
    import io
    import json
    import openpyxl
    from src.ingestor import ingest_paper_folder

    wb = openpyxl.Workbook()
    ws1 = wb.active
    ws1.title = "Table1"
    ws1.append(["metric", "value"])
    ws1.append(["auc", 0.91])
    ws2 = wb.create_sheet("Cohort")
    ws2.append(["group", "n"])
    ws2.append(["cases", 120])
    xlsx_buf = io.BytesIO()
    wb.save(xlsx_buf)
    xlsx_bytes = xlsx_buf.getvalue()

    pdf_bytes = _make_pdf_bytes(["Folder upload study with multi-sheet Excel."])
    client = TestClient(web_app.app)

    rel_paths = [
        "Study_Alpha/paper.pdf",
        "Study_Alpha/code/analysis.R",
        "Study_Alpha/supplements/notes.md",
        "Study_Alpha/data/supp_tables.xlsx",
    ]
    resp = client.post(
        "/api/upload",
        files=[
            ("files", ("paper.pdf", pdf_bytes, "application/pdf")),
            ("files", ("analysis.R", b"x <- c(1, 2, 3)\nmean(x)\n", "text/plain")),
            ("files", ("notes.md", b"# Supplement note\n", "text/markdown")),
            (
                "files",
                (
                    "supp_tables.xlsx",
                    xlsx_bytes,
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                ),
            ),
        ],
        data={"relative_paths": json.dumps(rel_paths)},
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["paper_id"] == "Study_Alpha"
    assert "paper.pdf" in payload["files"]
    assert "code/analysis.R" in payload["files"]
    assert "supplements/notes.md" in payload["files"]
    assert "data/supp_tables_Table1.csv" in payload["files"]
    assert "data/supp_tables_Cohort.csv" in payload["files"]

    # Verify src/ingestor.py processes converted CSVs with L001: anchors untouched
    sess = web_app._get_session_or_404(payload["session_id"])
    ingested = ingest_paper_folder(sess.folder_path)
    assert "L001: metric,value" in ingested["formatted_evidence"]
    assert "L002: auc,0.91" in ingested["formatted_evidence"]
    assert ingested["manifest"]["files"]["data/supp_tables_Table1.csv"] == {
        "type": "text",
        "total_lines": 2,
    }


def test_upload_zip_archive_unpacks_and_converts_xls() -> None:
    import io
    import zipfile

    pdf_bytes = _make_pdf_bytes(["ZIP bundle study page 1."])
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("Bundle_2026/paper.pdf", pdf_bytes)
        zf.writestr("Bundle_2026/code/run.py", "print(42)\n")
        zf.writestr("Bundle_2026/data/raw.tsv", "id\tscore\n1\t9.5\n")
        zf.writestr("Bundle_2026/data/legacy.xls", "gene\tp_val\nAPOE\t0.0001\n")

    client = TestClient(web_app.app)
    resp = client.post(
        "/api/upload",
        files=[("files", ("Bundle_2026.zip", zip_buf.getvalue(), "application/zip"))],
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["paper_id"] == "Bundle_2026"
    assert "paper.pdf" in data["files"]
    assert "code/run.py" in data["files"]
    assert "data/raw.tsv" in data["files"]
    assert "data/legacy_Sheet1.csv" in data["files"]

    png_resp = client.get(f"/api/page/{data['session_id']}/1")
    assert png_resp.status_code == 200
    assert png_resp.content.startswith(b"\x89PNG")


def test_sse_503_congestion_switches_model_immediately_and_emits_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google.genai.errors import ServerError

    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash")
    monkeypatch.delenv("GEMINI_FAST_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_REASONING_MODEL", raising=False)

    client = TestClient(web_app.app)
    pdf_bytes = _make_pdf_bytes(["Page 1: Immediate 503 failover test (P = 0.02)."])
    up_resp = client.post(
        "/api/upload",
        files={"pdf_file": ("failover.pdf", pdf_bytes, "application/pdf")},
    )
    session_id = up_resp.json()["session_id"]

    real_mem_client = web_app._create_in_memory_client("test-session-key")
    err_503 = ServerError(
        503, {"error": {"message": "UNAVAILABLE", "status": "UNAVAILABLE"}}
    )
    step1_resp = MagicMock(
        parsed=InitialExtraction(
            summary="Failover summary.",
            main_claims=[ClaimItem(claim_id=1, statement="P = 0.02 reported.")],
            verification_script=None,
        ),
        text="",
        usage_metadata=MagicMock(prompt_token_count=50, candidates_token_count=20),
    )
    step3_resp = MagicMock(
        parsed=PaperDossier(
            paper_id="failover",
            summary="Failover summary.",
            main_claims=[ClaimItem(claim_id=1, statement="P = 0.02 reported.")],
            evidence_check=[
                ClaimVerification(
                    claim_id=1,
                    verdict="Verified",
                    rationale="Verified on page 1.",
                    citations=[
                        Citation(
                            paper_id="failover",
                            location_type="page",
                            source_file="paper.pdf",
                            page_or_line="1",
                            quote="P = 0.02",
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
                justification="Verified after fast failover.",
            ),
        ),
        text="",
        usage_metadata=MagicMock(prompt_token_count=80, candidates_token_count=40),
    )

    called_models: list[str] = []
    responses_queue = [err_503, step1_resp, step3_resp]

    def _fake_generate_content(**kwargs):
        called_models.append(kwargs["model"])
        nxt = responses_queue.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    with (
        patch("src.gemini_client.time.sleep") as mock_sleep,
        patch("app._create_in_memory_client", return_value=real_mem_client),
        patch.object(
            real_mem_client.client.models,
            "generate_content",
            side_effect=_fake_generate_content,
        ),
    ):
        sse_resp = client.post(
            "/api/audit/stream",
            json={"session_id": session_id},
            headers={"X-Gemini-Api-Key": "test-session-key"},
        )

    assert sse_resp.status_code == 200
    assert mock_sleep.call_count == 0
    assert called_models == [
        "gemini-3.8-flash",
        "gemini-2.5-flash",
        "gemini-2.5-flash",
    ]
    assert (
        "Modelo primario saturado (503); cambiando inmediatamente a gemini-2.5-flash..."
        in sse_resp.text
    )
    assert "event: complete" in sse_resp.text

