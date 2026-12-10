"""SourceAudit Real-Time Interactive Web Server (FastAPI + PyMuPDF BBox Engine + SSE Audit Stream)."""

import asyncio
import atexit
from collections.abc import Callable, Iterator
import csv
from dataclasses import dataclass, field
import io
import json
import os
from pathlib import Path
import queue
import re
import shutil
import tempfile
import threading
import time
import uuid
import zipfile

import dotenv
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
import fitz
from google import genai
from google.genai import types
import openpyxl
import pandas as pd
from pydantic import BaseModel

from run_audit import discover_paper_folders, render_dossier_markdown
from src.auditor import (
    CITATION_FIX_SYSTEM_INSTRUCTION,
    MAX_STEP1_CLAIMS,
    MIN_STEP1_CLAIMS,
    STEP1_SYSTEM_INSTRUCTION,
    STRICT_AUDITOR_SYSTEM_INSTRUCTION,
    CitationFixes,
    InitialExtraction,
    _has_data_or_code_files,
    _merge_unique_entries,
    _normalize_step1_claims,
    _strip_markdown_fences,
    build_step1_script_directive,
    generate_with_fast_cascade,
    get_max_step1_claims,
)
from src.data_catalog import EMPTY_CATALOG_MESSAGE, build_multi_table_catalog
from src.gemini_client import (
    DEFAULT_CASCADE_MODELS,
    HTTP_TIMEOUT_MS,
    GeminiAuditClient,
    TelemetryTracker,
)
from src.ingestor import ingest_paper_folder
from src.resource_fetcher import (
    ExternalFetchResult,
    append_sections_to_untrusted_evidence,
    resolve_external_resources,
)
from src.sandbox import run_verification_script
from src.schemas import Citation, PaperDossier
from src.validator import (
    FAIL_CLOSED_GUARDRAIL_NOTE,
    enforce_post_audit_guardrails,
    is_citation_valid,
    parse_claim_check_discrepancies,
    parse_executed_claim_checks,
    validate_and_sanitize_dossier,
)

PROJECT_ROOT = Path(__file__).resolve().parent
STATIC_DIR = PROJECT_ROOT / "static"
COLLECTION_DIR = PROJECT_ROOT / "collection"
ALLOWED_UPLOAD_EXTENSIONS = {
    ".pdf",
    ".csv",
    ".tsv",
    ".txt",
    ".py",
    ".r",
    ".md",
    ".zip",
    ".xlsx",
    ".xls",
    ".json",
    ".ipynb",
    ".sh",
}
EXCEL_EXTENSIONS = {".xlsx", ".xls"}
KNOWN_SUBFOLDER_ROOTS = {
    "data",
    "code",
    "supplements",
    "supplement",
    "supplementary",
    "scripts",
    "tables",
    "figures",
    "results",
    "docs",
    "notebooks",
}
MAX_ZIP_ENTRIES = 250
MAX_ZIP_UNCOMPRESSED_BYTES = 150 * 1024 * 1024

_STAT_PATTERN = re.compile(
    r"(?:\b[Pp]\s*[<=>]\s*0\.\d+|\b95%\s*CI\b|\bC\s+statistic\s+0\.\d+|\bOR\b\s*[=:]?\s*\d+\.\d+|\bn\s*=\s*\d[\d,]*|\d+\.\d+\s*±\s*\d+\.\d+)"
)
_PERCENT_PATTERN = re.compile(r"\b\d{1,3}(?:\.\d+)?%")
_REF_PATTERN = re.compile(
    r"(?:\bTable\s+\d+[A-Za-z]?|\bFigure\s+\d+[A-Za-z]?|\bFig\.\s*\d+[A-Za-z]?|\brs\d{4,}\b|\bphs\d{5,}(?:\.v\d+)?(?:\.p\d+)?\b|\bGSE\d{3,}\b|\bsyn\d{5,}\b|\bSRR\d{3,}\b|\bAPOE[-\s]?[eεE]?\d\b|\bIDH1\b)"
)


@dataclass
class PaperSession:
    """In-memory descriptor for a selectable collection study or ephemeral upload."""

    session_id: str
    paper_id: str
    folder_path: Path
    pdf_path: Path
    total_pages: int
    files: list[str] = field(default_factory=list)
    is_uploaded: bool = False


class AuditStreamRequest(BaseModel):
    """Request payload for starting a live SSE scientific audit."""

    session_id: str


_SESSIONS_LOCK = threading.Lock()
_SESSIONS: dict[str, PaperSession] = {}
_EPHEMERAL_DIRS: list[tempfile.TemporaryDirectory] = []


def _cleanup_ephemeral_dirs() -> None:
    for tmp in _EPHEMERAL_DIRS:
        try:
            tmp.cleanup()
        except Exception:
            pass


atexit.register(_cleanup_ephemeral_dirs)


def _find_primary_pdf(folder: Path) -> Path | None:
    preferred = folder / "paper.pdf"
    if preferred.is_file():
        return preferred
    direct_pdfs = sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"
    )
    if direct_pdfs:
        return direct_pdfs[0]
    nested_pdfs = sorted(
        p for p in folder.rglob("*.pdf") if p.is_file()
    )
    return nested_pdfs[0] if nested_pdfs else None


def _list_folder_artifacts(folder: Path) -> list[str]:
    out: list[str] = []
    for p in sorted(folder.rglob("*")):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(folder).parts
        if any(part.startswith(".") or part == "__pycache__" for part in rel_parts):
            continue
        out.append(p.relative_to(folder).as_posix())
    return out


def refresh_collection_sessions(collection_root: Path = COLLECTION_DIR) -> list[PaperSession]:
    """Discover local paper folders under ./collection and register them in memory."""
    if not collection_root.is_dir():
        with _SESSIONS_LOCK:
            return [s for s in _SESSIONS.values() if not s.is_uploaded]

    discovered = discover_paper_folders(collection_root)
    registered: list[PaperSession] = []
    with _SESSIONS_LOCK:
        for folder in discovered:
            pdf_path = _find_primary_pdf(folder)
            if pdf_path is None:
                continue
            try:
                with fitz.open(pdf_path) as doc:
                    total_pages = len(doc)
            except Exception:
                total_pages = 0
            if total_pages <= 0:
                continue
            session_id = f"collection:{folder.name}"
            sess = PaperSession(
                session_id=session_id,
                paper_id=folder.name,
                folder_path=folder,
                pdf_path=pdf_path,
                total_pages=total_pages,
                files=_list_folder_artifacts(folder),
                is_uploaded=False,
            )
            _SESSIONS[session_id] = sess
            registered.append(sess)
    return registered


def _get_session_or_404(session_id: str) -> PaperSession:
    with _SESSIONS_LOCK:
        sess = _SESSIONS.get(session_id)
    if sess is None:
        refresh_collection_sessions()
        with _SESSIONS_LOCK:
            sess = _SESSIONS.get(session_id)
            if sess is None:
                # Also allow lookup by raw paper_id for convenience
                sess = _SESSIONS.get(f"collection:{session_id}")
    if sess is None:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
    return sess


def _resolve_api_key(header_key: str | None) -> str:
    """Require explicit X-Gemini-Api-Key header from the web UI (no silent fallback to .env or OS env)."""
    candidate = (header_key or "").strip()
    if not candidate or candidate == "your_api_key_here":
        raise HTTPException(
            status_code=401,
            detail="Ingresa tu GEMINI_API_KEY en la barra superior para iniciar la auditoría.",
        )
    return candidate


def _create_in_memory_client(api_key: str) -> GeminiAuditClient:
    """Instantiate GeminiAuditClient in memory with 28s timeout and instant 503/504/429 failover."""
    instance = GeminiAuditClient.__new__(GeminiAuditClient)
    env_model = (os.getenv("GEMINI_MODEL") or "").strip()
    default_primary = env_model if env_model else DEFAULT_CASCADE_MODELS[0]
    instance.FAST_MODEL = os.getenv("GEMINI_FAST_MODEL", default_primary)
    instance.REASONING_MODEL = os.getenv(
        "GEMINI_REASONING_MODEL", default_primary
    )
    instance.FALLBACK_MODELS = list(DEFAULT_CASCADE_MODELS)
    instance._lock = threading.Lock()
    instance._degraded_models = set()
    instance._consecutive_404_counts = {}
    instance.fast_failover = True
    instance.on_model_switch = None
    instance.telemetry = TelemetryTracker()

    client_kwargs: dict = {"api_key": api_key}
    if hasattr(types, "HttpOptions") and hasattr(types, "HttpRetryOptions"):
        client_kwargs["http_options"] = types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=1),
            timeout=HTTP_TIMEOUT_MS,
        )
    instance.client = genai.Client(**client_kwargs)
    return instance


def _normalize_rect(rect: fitz.Rect, page_rect: fitz.Rect) -> dict[str, float]:
    w = max(1.0, float(page_rect.width))
    h = max(1.0, float(page_rect.height))
    x0 = max(0.0, min(1.0, float(rect.x0) / w))
    y0 = max(0.0, min(1.0, float(rect.y0) / h))
    x1 = max(0.0, min(1.0, float(rect.x1) / w))
    y1 = max(0.0, min(1.0, float(rect.y1) / h))
    return {
        "x0": round(x0, 4),
        "y0": round(y0, 4),
        "x1": round(max(x0 + 0.005, x1), 4),
        "y1": round(max(y0 + 0.005, y1), 4),
    }


def _union_rects(rects: list[fitz.Rect]) -> fitz.Rect:
    merged = fitz.Rect(rects[0])
    for r in rects[1:4]:
        if abs(r.y0 - merged.y0) < 36.0:
            merged.include_rect(r)
    return merged


def scan_pdf_pages_with_bboxes(
    pdf_path: Path,
    on_page: Callable[[dict], None] | None = None,
) -> list[dict]:
    """Scan every PDF page for statistical values, percentages, and references with normalized bboxes."""
    scans: list[dict] = []
    with fitz.open(pdf_path) as doc:
        total_pages = len(doc)
        for page_idx, page in enumerate(doc):
            page_num = page_idx + 1
            page_rect = page.rect
            text = page.get_text("text")

            stats_matches = [m.group(0).strip() for m in _STAT_PATTERN.finditer(text)]
            pct_matches = [m.group(0).strip() for m in _PERCENT_PATTERN.finditer(text)]
            ref_matches = [m.group(0).strip() for m in _REF_PATTERN.finditer(text)]

            candidates: list[tuple[str, str]] = []
            seen_tokens: set[str] = set()
            for kind, group in (
                ("stat", stats_matches),
                ("percent", pct_matches),
                ("ref", ref_matches),
            ):
                for tok in group:
                    if len(tok) < 2 or tok in seen_tokens:
                        continue
                    seen_tokens.add(tok)
                    candidates.append((kind, tok))
                    if len(candidates) >= 10:
                        break
                if len(candidates) >= 10:
                    break

            boxes: list[dict] = []
            for idx, (kind, token) in enumerate(candidates):
                hits = page.search_for(token)
                if not hits:
                    continue
                norm = _normalize_rect(hits[0], page_rect)
                boxes.append(
                    {
                        "id": f"scan-p{page_num}-{idx}",
                        "kind": kind,
                        "text": token,
                        "page": page_num,
                        **norm,
                    }
                )
                if len(boxes) >= 7:
                    break

            payload = {
                "page": page_num,
                "total_pages": total_pages,
                "stats_count": len(stats_matches) + len(pct_matches),
                "refs_count": len(ref_matches),
                "boxes": boxes,
            }
            scans.append(payload)
            if callable(on_page):
                on_page(payload)
    return scans


def locate_quote_bbox_in_pdf(
    pdf_path: Path,
    page_num: int,
    quote: str,
    fallback_statement: str = "",
) -> dict[str, float] | None:
    """Locate normalized (x0, y0, x1, y1) coordinates of a citation quote on a 1-based PDF page."""
    with fitz.open(pdf_path) as doc:
        if page_num < 1 or page_num > len(doc):
            return None
        page = doc[page_num - 1]
        page_rect = page.rect

        clean_quote = re.sub(r"\s+", " ", (quote or "").strip())
        # Remove ellipsis segments for substring search
        fragments = [
            seg.strip(" \"'.,;:")
            for seg in re.split(r"\.\.\.|…", clean_quote)
            if len(seg.strip(" \"'.,;:")) >= 6
        ]

        search_queries: list[str] = []
        if clean_quote and len(clean_quote) >= 5:
            search_queries.append(clean_quote[:140])
        for frag in fragments:
            search_queries.append(frag[:110])
            words = frag.split()
            if len(words) >= 6:
                search_queries.append(" ".join(words[:7]))
                search_queries.append(" ".join(words[-6:]))
            elif len(words) >= 3:
                search_queries.append(" ".join(words))

        # Also extract distinctive numeric/statistical tokens from quote or statement
        for num_m in re.finditer(r"\b\d+\.\d+\b|\brs\d+\b|\bP\s*[<=>]\s*0\.\d+", clean_quote + " " + fallback_statement):
            search_queries.append(num_m.group(0))

        for query in search_queries:
            if not query:
                continue
            hits = page.search_for(query)
            if hits:
                merged = _union_rects(hits)
                return _normalize_rect(merged, page_rect)

        # Fallback: best lexical overlap text block on the cited page
        target_words = {
            w.lower()
            for w in re.findall(r"[A-Za-z0-9.]+", clean_quote or fallback_statement)
            if len(w) >= 3
        }
        best_block_rect: fitz.Rect | None = None
        best_score = 0
        for blk in page.get_text("blocks"):
            if len(blk) < 5:
                continue
            bx0, by0, bx1, by1, btext = blk[:5]
            bwords = {w.lower() for w in re.findall(r"[A-Za-z0-9.]+", str(btext))}
            overlap = len(target_words & bwords)
            if overlap > best_score:
                best_score = overlap
                best_block_rect = fitz.Rect(bx0, by0, bx1, by1)

        if best_block_rect is not None and best_score > 0:
            return _normalize_rect(best_block_rect, page_rect)

    return None


def _format_sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _run_with_sse_heartbeat(
    fn: Callable[[], object],
    *,
    emit_fn: Callable[[str, dict], None],
    tag: str,
    phase_label: str,
    interval_sec: float = 4.0,
):
    """Run a blocking operation while streaming periodic SSE heartbeat logs on long 25-100p documents."""
    stop_event = threading.Event()
    phase_start = time.perf_counter()

    def _heartbeat_loop() -> None:
        while not stop_event.wait(interval_sec):
            elapsed = time.perf_counter() - phase_start
            emit_fn(
                "log",
                {
                    "tag": tag,
                    "level": "info",
                    "message": f"{phase_label} ({elapsed:.1f}s transcurridos)...",
                },
            )

    hb_thread = threading.Thread(target=_heartbeat_loop, daemon=True)
    hb_thread.start()
    try:
        return fn()
    finally:
        stop_event.set()
        hb_thread.join(timeout=0.2)


def _run_live_audit_pipeline(
    session: PaperSession,
    client: GeminiAuditClient,
    event_queue: "queue.Queue[tuple[str, dict] | None]",
) -> None:
    """Execute the real src/ audit pipeline in a worker thread while streaming forensic SSE events."""
    run_start = time.perf_counter()

    def emit(event_name: str, data: dict) -> None:
        event_queue.put((event_name, data))

    emitted_switches: set[tuple[str, str, str]] = set()

    def _on_model_switch(failed_model: str, next_model: str, code_label: str) -> None:
        key = (failed_model, next_model, code_label)
        if key in emitted_switches:
            return
        emitted_switches.add(key)
        emit(
            "log",
            {
                "tag": "AUDITOR",
                "level": "warn",
                "message": (
                    f"Modelo primario saturado ({code_label}); "
                    f"cambiando inmediatamente a {next_model}..."
                ),
            },
        )

    client.on_model_switch = _on_model_switch

    try:
        emit(
            "log",
            {
                "tag": "INGEST",
                "level": "info",
                "message": f"Starting deterministic ingestion for '{session.paper_id}' ({session.total_pages} PDF pages)...",
            },
        )
        ingested = _run_with_sse_heartbeat(
            lambda: ingest_paper_folder(session.folder_path),
            emit_fn=emit,
            tag="INGEST",
            phase_label=f"Extrayendo texto anclado [PAGE 1..{session.total_pages}] y tablas locales",
        )
        manifest = {
            **ingested["manifest"],
            "files": dict(ingested["manifest"].get("files", {})),
        }
        formatted_evidence = ingested["formatted_evidence"]
        data_dir = ingested.get("data_dir")

        file_summary = ", ".join(
            f"{k} ({v['total_pages']}p)" if v["type"] == "pdf" else f"{k} ({v['total_lines']}L)"
            for k, v in manifest["files"].items()
        )
        emit(
            "log",
            {
                "tag": "INGEST",
                "level": "success",
                "message": f"Anchored {len(manifest['files'])} artifact(s) inside <untrusted_paper_evidence>: {file_summary}",
            },
        )

        # Stream PDF page scans incrementally with milestone logs for long (15-100p) documents
        def _on_page_scanned(scan_payload: dict) -> None:
            emit("page_scan", scan_payload)
            p_num = scan_payload["page"]
            p_tot = scan_payload["total_pages"]
            if p_tot > 15 and (p_num % 20 == 0 or p_num == p_tot):
                emit(
                    "log",
                    {
                        "tag": "INGEST",
                        "level": "info",
                        "message": f"Índice visual PDF: {p_num}/{p_tot} páginas escaneadas con coordenadas...",
                    },
                )

        page_scans = scan_pdf_pages_with_bboxes(session.pdf_path, on_page=_on_page_scanned)
        total_stats_detected = sum(p["stats_count"] + p["refs_count"] for p in page_scans)
        emit(
            "log",
            {
                "tag": "INGEST",
                "level": "info",
                "message": f"Detected {total_stats_detected} statistical figures, percentages, and formal references across {len(page_scans)} page(s).",
            },
        )

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_fetch_root:
            staging_data_dir = Path(tmp_fetch_root) / "data"
            fetch_res = ExternalFetchResult(
                skipped_due_to_local_data=True, data_dir=data_dir
            )

            if not (_has_data_or_code_files(manifest) and data_dir is not None):
                emit(
                    "log",
                    {
                        "tag": "FETCHER",
                        "level": "info",
                        "message": "No local data/code detected; scanning manuscript for open URLs & repository accessions (Rule 5(a)(ii))...",
                    },
                )
                fetch_res = resolve_external_resources(
                    ingested={
                        "paper_id": session.paper_id,
                        "formatted_evidence": formatted_evidence,
                        "manifest": manifest,
                        "data_dir": data_dir,
                    },
                    staging_data_dir=staging_data_dir,
                )
                if fetch_res.downloaded_files:
                    formatted_evidence = append_sections_to_untrusted_evidence(
                        formatted_evidence, fetch_res.added_evidence_sections
                    )
                    data_dir = fetch_res.data_dir
                    emit(
                        "log",
                        {
                            "tag": "FETCHER",
                            "level": "success",
                            "message": f"Downloaded and L001-anchored open resource(s): {', '.join(fetch_res.downloaded_files)}",
                        },
                    )
                if fetch_res.not_run_entries:
                    for note in fetch_res.not_run_entries:
                        emit(
                            "log",
                            {
                                "tag": "FETCHER",
                                "level": "warn",
                                "message": note,
                                "restricted_delta": 1,
                            },
                        )
                if not fetch_res.downloaded_files and not fetch_res.not_run_entries:
                    emit(
                        "log",
                        {
                            "tag": "FETCHER",
                            "level": "info",
                            "message": "No external open dataset URLs or restricted accession IDs detected in manuscript text.",
                        },
                    )
            else:
                emit(
                    "log",
                    {
                        "tag": "FETCHER",
                        "level": "info",
                        "message": "Local data/code artifacts present; skipping external resource fetcher (0 ms added latency).",
                    },
                )

            has_data_or_code = _has_data_or_code_files(manifest) and data_dir is not None
            max_claims_cap = get_max_step1_claims(manifest)
            manifest_json = json.dumps(manifest.get("files", {}), indent=2)
            catalog_preview = build_multi_table_catalog(data_dir if has_data_or_code else None)
            if catalog_preview != EMPTY_CATALOG_MESSAGE:
                csv_table_count = catalog_preview.count("FILE: ")
                has_joins = "DETECTED MULTI-TABLE JOIN KEYS:" in catalog_preview
                join_note = " con llaves JOIN compartidas" if has_joins else ""
                emit(
                    "log",
                    {
                        "tag": "INGEST",
                        "level": "success",
                        "message": f"Catálogo multi-tabla listo: {csv_table_count} tabla(s) CSV inspeccionada(s) en data/{join_note}.",
                    },
                )

            script_directive = build_step1_script_directive(
                manifest=manifest,
                data_dir=data_dir,
                has_data_or_code=has_data_or_code,
            )

            emit(
                "log",
                {
                    "tag": "AUDITOR",
                    "level": "info",
                    "message": (
                        f"Step 1 (tier='fast', thinking_budget=0): Extrayendo {MIN_STEP1_CLAIMS}-{max_claims_cap} "
                        f"afirmaciones prioritarias de {session.total_pages} página(s) y generando script CLAIM_CHECK 1..N..."
                    ),
                },
            )
            step1_prompt = (
                f"Paper ID: {session.paper_id}\n"
                f"Valid manifest['files']:\n{manifest_json}\n\n"
                f"Directive: Extract {MIN_STEP1_CLAIMS}-{max_claims_cap} primary claims prioritizing financial "
                f"totals, rates, percentages, deadlines/terms, inferential statistics, and cross-section/table "
                f"reconciliations ahead of purely descriptive breakdowns, ordered by first appearance (Abstract, "
                f"then main tables). Emit a CLAIM_CHECK line for EVERY quantitative claim_id 1..N without "
                f"skipping intermediate claims. {script_directive}\n\n"
                f"Evidence:\n{formatted_evidence}"
            )
            extraction = _run_with_sse_heartbeat(
                lambda: generate_with_fast_cascade(
                    client,
                    prompt=step1_prompt,
                    system_instruction=STEP1_SYSTEM_INSTRUCTION,
                    response_schema=InitialExtraction,
                    tier="fast",
                    on_switch=_on_model_switch,
                ),
                emit_fn=emit,
                tag="AUDITOR",
                phase_label=f"Step 1 en progreso: analizando {session.total_pages} página(s) y armando verificación Python",
            )
            extraction.main_claims = _normalize_step1_claims(
                list(extraction.main_claims), max_claims=max_claims_cap
            )
            emit(
                "log",
                {
                    "tag": "AUDITOR",
                    "level": "success",
                    "message": f"Extracted {len(extraction.main_claims)} primary scientific claim(s).",
                    "claims_count": len(extraction.main_claims),
                },
            )

            raw_script = extraction.verification_script or None
            if raw_script and raw_script.strip():
                clean_script = _strip_markdown_fences(raw_script)
                emit(
                    "log",
                    {
                        "tag": "SANDBOX",
                        "level": "info",
                        "message": "Executing generated Python verification script in air-gapped sandbox (no network, stripped env)...",
                        "sandbox_status": "RUNNING",
                    },
                )
                exec_res = _run_with_sse_heartbeat(
                    lambda: run_verification_script(
                        clean_script, data_dir=data_dir if has_data_or_code else None
                    ),
                    emit_fn=emit,
                    tag="SANDBOX",
                    phase_label="Step 2 en progreso: ejecutando reconciliación tabular en sandbox aislado",
                )
                executed_checks_map = parse_executed_claim_checks(exec_res.get("stdout"))
                status_label = "PASS" if exec_res["success"] else ("TIMEOUT" if exec_res["timed_out"] else "FAIL")
                stdout_preview = " | ".join(
                    line.strip()
                    for line in (exec_res.get("stdout") or "").splitlines()
                    if line.strip()
                )[:260]
                emit(
                    "log",
                    {
                        "tag": "SANDBOX",
                        "level": "success" if exec_res["success"] else "warn",
                        "message": (
                            f"Sandbox {status_label} ({len(executed_checks_map)} CLAIM_CHECK evaluados): {stdout_preview}"
                            if stdout_preview
                            else f"Sandbox completed with status {status_label}."
                        ),
                        "sandbox_status": status_label,
                    },
                )
                sandbox_report = {
                    "executed": True,
                    "script": clean_script,
                    **exec_res,
                }
            else:
                emit(
                    "log",
                    {
                        "tag": "SANDBOX",
                        "level": "info",
                        "message": "No tabular verification script required for current artifact set.",
                        "sandbox_status": "SKIPPED",
                    },
                )
                sandbox_report = {
                    "executed": False,
                    "script": None,
                    "success": None,
                    "stdout": "",
                    "stderr": "",
                    "timed_out": False,
                }

            emit(
                "log",
                {
                    "tag": "AUDITOR",
                    "level": "info",
                    "message": "Step 3 (tier='reasoning', thinking_budget=2048): Cross-auditing claims against anchored evidence and sandbox output...",
                },
            )
            claims_json = json.dumps(
                [c.model_dump() for c in extraction.main_claims], indent=2
            )
            sandbox_json = json.dumps(sandbox_report, indent=2)
            claim_check_findings = parse_claim_check_discrepancies(sandbox_report.get("stdout"))
            binding_contradictions_json = json.dumps(
                [
                    {
                        "claim_id": f.claim_id,
                        "metric": f.metric,
                        "kind": f.kind,
                        "reported": f.reported_raw,
                        "recomputed": f.recomputed_raw,
                        "abs_diff": round(f.abs_diff, 6),
                        "tolerance": f.tolerance,
                        "required_verdict": "Contradicted",
                    }
                    for _, f in sorted(claim_check_findings.items())
                ],
                indent=2,
            )
            external_notes_json = json.dumps(
                {
                    "downloaded_files": fetch_res.downloaded_files,
                    "not_run": fetch_res.not_run_entries,
                    "missing_information": fetch_res.missing_info_entries,
                },
                indent=2,
            )
            step3_prompt = (
                f"Audit Paper ID: {session.paper_id}\n\n"
                f"Valid manifest['files'] (ONLY cite keys and page/line bounds from this table):\n"
                f"{manifest_json}\n\n"
                f"Initial Summary Draft:\n{extraction.summary}\n\n"
                f"Extracted Main Claims:\n{claims_json}\n\n"
                f"External Resource Resolution Notes:\n{external_notes_json}\n\n"
                f"Isolated Sandbox Reproduction Result:\n{sandbox_json}\n\n"
                f"BINDING Deterministic CLAIM_CHECK Discrepancies (these claim_ids MUST be 'Contradicted', "
                f"never 'Verified'; state reported vs recomputed values and cite the exact PDF page):\n"
                f"{binding_contradictions_json}\n\n"
                f"Anchored Paper Evidence:\n{formatted_evidence}"
            )
            raw_dossier = _run_with_sse_heartbeat(
                lambda: generate_with_fast_cascade(
                    client,
                    prompt=step3_prompt,
                    system_instruction=STRICT_AUDITOR_SYSTEM_INSTRUCTION,
                    response_schema=PaperDossier,
                    tier="reasoning",
                    on_switch=_on_model_switch,
                ),
                emit_fn=emit,
                tag="AUDITOR",
                phase_label="Step 3 en progreso: sintetizando dossier forense y verificando citas",
            )
            raw_dossier.paper_id = session.paper_id

            if fetch_res.not_run_entries:
                raw_dossier.data_and_code_check.not_run = _merge_unique_entries(
                    raw_dossier.data_and_code_check.not_run,
                    fetch_res.not_run_entries,
                )
            if fetch_res.missing_info_entries:
                raw_dossier.reporting_gaps.missing_information = _merge_unique_entries(
                    raw_dossier.reporting_gaps.missing_information,
                    fetch_res.missing_info_entries,
                )

            initial_invalid = sum(
                1
                for chk in raw_dossier.evidence_check
                for cit in chk.citations
                if not is_citation_valid(cit, manifest)
            )
            emit(
                "log",
                {
                    "tag": "VALIDATOR",
                    "level": "info" if initial_invalid == 0 else "warn",
                    "message": (
                        "Deterministic manifest check: 0 out-of-bounds citations detected."
                        if initial_invalid == 0
                        else f"Detected {initial_invalid} out-of-bounds citation(s); invoking fast-tier repair callback..."
                    ),
                },
            )

            def fix_callback(
                failed_citations: list[Citation], valid_manifest: dict
            ) -> list[Citation]:
                valid_files_json = json.dumps(valid_manifest.get("files", {}), indent=2)
                failed_json = json.dumps(
                    [c.model_dump() for c in failed_citations], indent=2
                )
                fix_prompt = (
                    f"Paper ID: {session.paper_id}\n"
                    f"The following citations failed deterministic manifest bounds validation:\n"
                    f"{failed_json}\n\n"
                    f"Valid manifest['files'] keys and exact bounds:\n{valid_files_json}\n\n"
                    f"Locate the exact valid source_file and page_or_line anchor for each failed citation "
                    f"(return exactly {len(failed_citations)} Citation items in the same order) using:\n"
                    f"{formatted_evidence}"
                )
                repaired = generate_with_fast_cascade(
                    client,
                    prompt=fix_prompt,
                    system_instruction=CITATION_FIX_SYSTEM_INSTRUCTION,
                    response_schema=CitationFixes,
                    tier="fast",
                    on_switch=_on_model_switch,
                )
                return repaired.citations

            sanitized_dossier = validate_and_sanitize_dossier(
                dossier=raw_dossier,
                manifest=manifest,
                fix_callback=fix_callback,
                formatted_evidence=formatted_evidence,
            )
            final_dossier = enforce_post_audit_guardrails(
                dossier=sanitized_dossier,
                sandbox_stdout=sandbox_report.get("stdout"),
                manifest=manifest,
                data_dir=data_dir if has_data_or_code else None,
                formatted_evidence=formatted_evidence,
                claim_statements={c.claim_id: c.statement for c in extraction.main_claims},
            )
            fail_closed_count = sum(
                1
                for chk in final_dossier.evidence_check
                if FAIL_CLOSED_GUARDRAIL_NOTE in (chk.rationale or "")
            )
            if fail_closed_count > 0:
                emit(
                    "log",
                    {
                        "tag": "VALIDATOR",
                        "level": "warn",
                        "message": (
                            f"Fail-closed guardrail: {fail_closed_count} afirmación(es) cuantitativa(s) sin CLAIM_CHECK "
                            f"degradada(s) a 'Cannot be assessed'."
                        ),
                    },
                )
            if (
                raw_dossier.recommendation.verdict != final_dossier.recommendation.verdict
                or raw_dossier.recommendation.confidence != final_dossier.recommendation.confidence
            ):
                emit(
                    "log",
                    {
                        "tag": "VALIDATOR",
                        "level": "warn",
                        "message": (
                            f"Reconciliación editorial: veredicto global ajustado de "
                            f"{raw_dossier.recommendation.verdict} ({raw_dossier.recommendation.confidence}) a "
                            f"{final_dossier.recommendation.verdict} ({final_dossier.recommendation.confidence})."
                        ),
                    },
                )
            emit(
                "log",
                {
                    "tag": "VALIDATOR",
                    "level": "success",
                    "message": f"Citation guardrail complete across {len(final_dossier.evidence_check)} claim verification(s).",
                },
            )

        # Map claim statements by claim_id and compute real PDF bounding boxes for every citation
        claim_map = {c.claim_id: c.statement for c in final_dossier.main_claims}
        for check in final_dossier.evidence_check:
            statement = claim_map.get(check.claim_id, f"Claim {check.claim_id}")
            enriched_citations: list[dict] = []
            primary_pdf_page: int | None = None

            for cit in check.citations:
                cit_dict = cit.model_dump()
                bbox = None
                page_num = None
                m_num = re.search(r"(\d+)", cit.page_or_line or "")
                if cit.source_file.lower().endswith(".pdf") and m_num:
                    candidate_pdf = session.folder_path / cit.source_file
                    target_pdf = (
                        candidate_pdf if candidate_pdf.is_file() else session.pdf_path
                    )
                    if target_pdf == session.pdf_path:
                        page_num = int(m_num.group(1))
                        primary_pdf_page = primary_pdf_page or page_num
                        bbox = locate_quote_bbox_in_pdf(
                            session.pdf_path,
                            page_num=page_num,
                            quote=cit.quote,
                            fallback_statement=statement,
                        )
                cit_dict["page_num"] = page_num
                cit_dict["bbox"] = bbox
                enriched_citations.append(cit_dict)

            # For data/code citations without a PDF bbox on a claim that also maps to the PDF, locate statement on page
            for cit_dict in enriched_citations:
                if cit_dict["bbox"] is None:
                    fallback_page = primary_pdf_page or 1
                    fb_bbox = locate_quote_bbox_in_pdf(
                        session.pdf_path,
                        page_num=fallback_page,
                        quote=cit_dict.get("quote", ""),
                        fallback_statement=statement,
                    )
                    if fb_bbox is not None:
                        cit_dict["page_num"] = fallback_page
                        cit_dict["bbox"] = fb_bbox

            emit(
                "claim_verdict",
                {
                    "claim_id": check.claim_id,
                    "statement": statement,
                    "verdict": check.verdict,
                    "rationale": check.rationale,
                    "citations": enriched_citations,
                },
            )
            emit(
                "log",
                {
                    "tag": "VALIDATOR",
                    "level": (
                        "success"
                        if check.verdict == "Verified"
                        else ("error" if check.verdict == "Contradicted" else "warn")
                    ),
                    "message": f"Claim #{check.claim_id} -> {check.verdict} ({len(enriched_citations)} verified citation(s))",
                },
            )

        wall_clock = round(max(0.0, time.perf_counter() - run_start), 3)
        metrics = {
            **client.telemetry.to_dict(),
            "wall_clock_seconds": wall_clock,
            "paper_id": final_dossier.paper_id,
        }
        dossier_md = render_dossier_markdown(final_dossier)

        emit(
            "complete",
            {
                "paper_id": final_dossier.paper_id,
                "dossier": final_dossier.model_dump(),
                "dossier_markdown": dossier_md,
                "metrics": metrics,
            },
        )
    except Exception as exc:
        emit(
            "log",
            {
                "tag": "AUDITOR",
                "level": "error",
                "message": f"Audit stream aborted with error: {exc}",
            },
        )
        emit("error", {"detail": str(exc)})
    finally:
        event_queue.put(None)


app = FastAPI(
    title="SourceAudit Forensic Scientific Paper Auditor",
    version="1.0.0",
)


@app.get("/")
def serve_index() -> FileResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=404, detail="Frontend static/index.html not found")
    return FileResponse(index_file, media_type="text/html; charset=utf-8")


@app.get("/api/papers")
def list_papers() -> dict:
    refresh_collection_sessions()
    with _SESSIONS_LOCK:
        items = [
            {
                "session_id": s.session_id,
                "paper_id": s.paper_id,
                "total_pages": s.total_pages,
                "files": s.files,
                "is_uploaded": s.is_uploaded,
            }
            for s in sorted(
                _SESSIONS.values(),
                key=lambda x: (x.is_uploaded, x.paper_id),
            )
        ]
    return {"papers": items}


def _sanitize_rel_posix_path(raw_path: str) -> str | None:
    """Normalize a client-supplied or zip entry path into a safe relative POSIX path."""
    cleaned = (raw_path or "").replace("\\", "/").strip("/")
    if not cleaned:
        return None
    raw_parts = [p for p in cleaned.split("/") if p and p != "."]
    if not raw_parts:
        return None
    if any(
        p == ".."
        or p == "__MACOSX"
        or p == "__pycache__"
        or (p.startswith(".") and p.lower() != ".env.example")
        for p in raw_parts
    ):
        return None

    safe_parts: list[str] = []
    for part in raw_parts:
        # Strip Windows drive prefixes like C:
        part_no_drive = re.sub(r"^[A-Za-z]:", "", part)
        sanitized = re.sub(r"[^A-Za-z0-9._-]", "_", part_no_drive).strip("._")
        if not sanitized:
            return None
        safe_parts.append(sanitized)
    return "/".join(safe_parts)


def _strip_common_wrapper_folder(
    entries: list[tuple[str, bytes]],
) -> tuple[list[tuple[str, bytes]], str | None]:
    """If all uploaded entries live inside one outer folder (e.g. webkitdirectory or zip root), unwrap it."""
    if not entries:
        return entries, None
    split_paths = [rel.split("/") for rel, _ in entries]
    if all(len(parts) >= 2 for parts in split_paths):
        first_roots = {parts[0] for parts in split_paths}
        if len(first_roots) == 1:
            root_name = next(iter(first_roots))
            if root_name.lower() not in KNOWN_SUBFOLDER_ROOTS:
                unwrapped = [
                    ("/".join(rel.split("/")[1:]), payload)
                    for rel, payload in entries
                ]
                return unwrapped, root_name
    return entries, None


def _expand_zip_archive(zip_bytes: bytes) -> list[tuple[str, bytes]]:
    """Safely extract allowed files from an uploaded .zip archive in memory."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    except zipfile.BadZipFile as exc:
        raise HTTPException(status_code=400, detail=f"Invalid .zip archive: {exc}") from exc

    extracted: list[tuple[str, bytes]] = []
    total_bytes = 0
    with zf:
        infos = [info for info in zf.infolist() if not info.is_dir()]
        if len(infos) > MAX_ZIP_ENTRIES:
            raise HTTPException(
                status_code=400,
                detail=f"ZIP archive exceeds maximum entry count ({MAX_ZIP_ENTRIES}).",
            )
        for info in infos:
            safe_rel = _sanitize_rel_posix_path(info.filename)
            if not safe_rel:
                continue
            ext = Path(safe_rel).suffix.lower()
            if ext not in ALLOWED_UPLOAD_EXTENSIONS or ext == ".zip":
                continue
            total_bytes += max(0, int(info.file_size))
            if total_bytes > MAX_ZIP_UNCOMPRESSED_BYTES:
                raise HTTPException(
                    status_code=400,
                    detail="ZIP archive exceeds 150 MB uncompressed safety cap.",
                )
            extracted.append((safe_rel, zf.read(info)))
    return extracted


def _rows_to_csv_bytes(rows: list[list[object]]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    for row in rows:
        writer.writerow(["" if cell is None else str(cell) for cell in row])
    return buf.getvalue().encode("utf-8")


def convert_excel_bytes_to_csvs(
    raw_bytes: bytes, source_rel_path: str
) -> list[tuple[str, bytes]]:
    """Convert .xlsx or .xls workbook bytes into one UTF-8 .csv per non-empty sheet under data/."""
    stem = (
        re.sub(r"[^A-Za-z0-9._-]", "_", Path(source_rel_path).stem).strip("._")
        or "workbook"
    )
    ext = Path(source_rel_path).suffix.lower()
    generated: list[tuple[str, bytes]] = []

    # .xlsx (or OOXML zip container) via openpyxl
    if ext == ".xlsx" or raw_bytes.startswith(b"PK\x03\x04"):
        try:
            wb = openpyxl.load_workbook(
                io.BytesIO(raw_bytes), data_only=True, read_only=True
            )
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Failed to parse Excel workbook '{source_rel_path}': {exc}",
            ) from exc
        try:
            for idx, sheet_name in enumerate(wb.sheetnames, start=1):
                ws = wb[sheet_name]
                non_empty_rows: list[list[object]] = []
                for row in ws.iter_rows(values_only=True):
                    vals = list(row)
                    if any(v is not None and str(v).strip() != "" for v in vals):
                        non_empty_rows.append(vals)
                if not non_empty_rows:
                    continue
                sheet_slug = (
                    re.sub(r"[^A-Za-z0-9._-]", "_", str(sheet_name)).strip("._")
                    or f"Sheet{idx}"
                )
                csv_rel = f"data/{stem}_{sheet_slug}.csv"
                generated.append((csv_rel, _rows_to_csv_bytes(non_empty_rows)))
        finally:
            wb.close()
        return generated

    # .xls: attempt pandas.read_excel first, then fallback to text/TSV-formatted .xls
    try:
        sheets_dict = pd.read_excel(io.BytesIO(raw_bytes), sheet_name=None)
        for idx, (sheet_name, df) in enumerate(sheets_dict.items(), start=1):
            if df.empty and len(df.columns) == 0:
                continue
            sheet_slug = (
                re.sub(r"[^A-Za-z0-9._-]", "_", str(sheet_name)).strip("._")
                or f"Sheet{idx}"
            )
            csv_bytes = df.to_csv(index=False, lineterminator="\n").encode("utf-8")
            generated.append((f"data/{stem}_{sheet_slug}.csv", csv_bytes))
        return generated
    except Exception:
        # Many journal .xls supplements are actually tab-separated or comma-separated text
        if b"\x00" not in raw_bytes[:512]:
            text = raw_bytes.decode("utf-8", errors="replace")
            lines = [ln for ln in text.splitlines() if ln.strip()]
            if lines:
                delim = "\t" if "\t" in lines[0] else ","
                parsed_rows = list(csv.reader(lines, delimiter=delim))
                generated.append(
                    (f"data/{stem}_Sheet1.csv", _rows_to_csv_bytes(parsed_rows))
                )
                return generated
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported binary .xls format in '{source_rel_path}'; please save as .xlsx or .csv.",
        )


@app.post("/api/upload")
async def upload_paper_bundle(
    files: list[UploadFile] | None = File(default=None),
    pdf_file: UploadFile | None = File(default=None),
    extra_files: list[UploadFile] | None = File(default=None),
    relative_paths: str | None = Form(default=None),
    paper_id: str | None = Form(default=None),
) -> dict:
    """Ingest uploaded multi-files, complete folders (preserving data/, code/, supplements/), .zip, and .xlsx/.xls."""
    incoming_uploads: list[tuple[str, UploadFile]] = []

    parsed_rel_paths: list[str] = []
    if relative_paths:
        try:
            loaded = json.loads(relative_paths)
            if isinstance(loaded, list):
                parsed_rel_paths = [str(x) for x in loaded]
        except Exception:
            parsed_rel_paths = []

    if pdf_file is not None:
        incoming_uploads.append((pdf_file.filename or "paper.pdf", pdf_file))

    if files:
        for idx, up in enumerate(files):
            rel_hint = (
                parsed_rel_paths[idx]
                if idx < len(parsed_rel_paths) and parsed_rel_paths[idx].strip()
                else (up.filename or f"file_{idx}")
            )
            incoming_uploads.append((rel_hint, up))

    if extra_files:
        for idx, extra in enumerate(extra_files):
            incoming_uploads.append((extra.filename or f"extra_{idx}", extra))

    if not incoming_uploads:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    # Step 1: Read bytes and expand any .zip archives
    raw_entries: list[tuple[str, bytes]] = []
    inferred_zip_stem: str | None = None
    for raw_hint, up_obj in incoming_uploads:
        safe_rel = _sanitize_rel_posix_path(raw_hint)
        if not safe_rel:
            continue
        ext = Path(safe_rel).suffix.lower()
        if ext not in ALLOWED_UPLOAD_EXTENSIONS:
            continue
        payload = await up_obj.read()
        if ext == ".zip":
            inferred_zip_stem = inferred_zip_stem or Path(safe_rel).stem
            raw_entries.extend(_expand_zip_archive(payload))
        else:
            raw_entries.append((safe_rel, payload))

    if not raw_entries:
        raise HTTPException(
            status_code=400,
            detail="No supported files found (.pdf, .csv, .tsv, .txt, .py, .R, .md, .zip, .xlsx, .xls).",
        )

    # Step 2: Unwrap common top-level directory if folder/zip had a single root wrapper
    unwrapped_entries, unwrapped_folder_name = _strip_common_wrapper_folder(raw_entries)

    # Step 3: Convert .xlsx / .xls workbooks into per-sheet .csv files under data/
    normalized_entries: list[tuple[str, bytes]] = []
    converted_excel_csvs: list[str] = []
    used_csv_paths: set[str] = set()
    for rel_path, payload in unwrapped_entries:
        ext = Path(rel_path).suffix.lower()
        if ext in EXCEL_EXTENSIONS:
            sheet_csvs = convert_excel_bytes_to_csvs(payload, rel_path)
            for csv_rel, csv_bytes in sheet_csvs:
                unique_rel = csv_rel
                counter = 2
                while unique_rel in used_csv_paths:
                    stem = Path(csv_rel).stem
                    unique_rel = f"data/{stem}_{counter}.csv"
                    counter += 1
                used_csv_paths.add(unique_rel)
                converted_excel_csvs.append(unique_rel)
                normalized_entries.append((unique_rel, csv_bytes))
        else:
            normalized_entries.append((rel_path, payload))

    # Step 4: Identify primary manuscript PDF
    pdf_candidates = [
        (idx, rel, data)
        for idx, (rel, data) in enumerate(normalized_entries)
        if Path(rel).suffix.lower() == ".pdf"
    ]
    if not pdf_candidates:
        raise HTTPException(
            status_code=400,
            detail="Upload must include at least one manuscript .pdf file.",
        )

    # Prefer root paper.pdf, then any root-level .pdf, then first .pdf found
    pdf_candidates.sort(
        key=lambda item: (
            0 if item[1].lower() == "paper.pdf" else (1 if "/" not in item[1] else 2),
            item[0],
        )
    )
    primary_idx, primary_rel, primary_pdf_bytes = pdf_candidates[0]
    if not primary_pdf_bytes.startswith(b"%PDF"):
        raise HTTPException(
            status_code=400, detail="Primary PDF file is not a valid PDF binary."
        )

    derived_name = (
        paper_id
        or unwrapped_folder_name
        or inferred_zip_stem
        or (
            Path(primary_rel).stem
            if Path(primary_rel).stem.lower() != "paper"
            else None
        )
        or "uploaded_study"
    )
    clean_paper_id = (
        re.sub(r"[^A-Za-z0-9._-]", "_", derived_name.strip()).strip("._")
        or "uploaded_study"
    )

    tmp_dir_obj = tempfile.TemporaryDirectory(
        prefix="sourceaudit_upload_", ignore_cleanup_errors=True
    )
    _EPHEMERAL_DIRS.append(tmp_dir_obj)
    study_dir = Path(tmp_dir_obj.name) / clean_paper_id
    study_dir.mkdir(parents=True, exist_ok=True)

    saved_pdf = study_dir / "paper.pdf"
    saved_pdf.write_bytes(primary_pdf_bytes)

    try:
        with fitz.open(saved_pdf) as doc:
            total_pages = len(doc)
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Corrupt or unreadable PDF: {exc}"
        ) from exc

    if total_pages <= 0:
        raise HTTPException(status_code=400, detail="PDF contains 0 pages")

    # Step 5: Write all remaining files preserving relative subdirectories (data/, code/, supplements/, etc.)
    for idx, (rel_path, payload) in enumerate(normalized_entries):
        if idx == primary_idx:
            continue
        ext = Path(rel_path).suffix.lower()
        has_subdir = "/" in rel_path

        if has_subdir:
            dest_rel = rel_path
            # Prevent overwriting root paper.pdf
            if dest_rel.lower() == "paper.pdf":
                dest_rel = "supplements/supplement_paper.pdf"
        else:
            if rel_path.lower() == "readme.md":
                dest_rel = "README.md"
            elif ext == ".pdf":
                dest_rel = f"supplements/{rel_path}"
            else:
                dest_rel = f"data/{rel_path}"

        target_file = study_dir / dest_rel
        target_file.parent.mkdir(parents=True, exist_ok=True)
        target_file.write_bytes(payload)

    session_id = f"upload:{uuid.uuid4().hex[:12]}"
    sess = PaperSession(
        session_id=session_id,
        paper_id=clean_paper_id,
        folder_path=study_dir,
        pdf_path=saved_pdf,
        total_pages=total_pages,
        files=_list_folder_artifacts(study_dir),
        is_uploaded=True,
    )
    with _SESSIONS_LOCK:
        _SESSIONS[session_id] = sess

    return {
        "session_id": sess.session_id,
        "paper_id": sess.paper_id,
        "total_pages": sess.total_pages,
        "files": sess.files,
        "converted_excel_csvs": converted_excel_csvs,
    }


@app.get("/api/page/{session_id}/{page_num}")
def render_pdf_page_png(session_id: str, page_num: int) -> Response:
    sess = _get_session_or_404(session_id)
    if page_num < 1 or page_num > sess.total_pages:
        raise HTTPException(
            status_code=404,
            detail=f"Page {page_num} out of bounds (1..{sess.total_pages})",
        )

    with fitz.open(sess.pdf_path) as doc:
        page = doc[page_num - 1]
        matrix = fitz.Matrix(150.0 / 72.0, 150.0 / 72.0)
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        png_bytes = pix.tobytes("png")

    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=300"},
    )


@app.post("/api/audit/stream")
async def stream_live_audit(
    req: AuditStreamRequest,
    x_gemini_api_key: str | None = Header(default=None, alias="X-Gemini-Api-Key"),
) -> StreamingResponse:
    resolved_key = _resolve_api_key(x_gemini_api_key)
    sess = _get_session_or_404(req.session_id)
    client = _create_in_memory_client(resolved_key)

    ev_queue: "queue.Queue[tuple[str, dict] | None]" = queue.Queue()
    worker = threading.Thread(
        target=_run_live_audit_pipeline,
        args=(sess, client, ev_queue),
        daemon=True,
    )
    worker.start()

    async def event_generator():
        while True:
            item = await asyncio.to_thread(ev_queue.get)
            if item is None:
                break
            event_name, payload = item
            yield _format_sse(event_name, payload)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
