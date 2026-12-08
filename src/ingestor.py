"""Deterministic paper folder ingestion with universal file discovery, head/tail CSV clipping, and prompt-injection wrapping."""

import csv
from pathlib import Path
import fitz

TEXT_EXTENSIONS = {
    ".py",
    ".r",
    ".sh",
    ".ipynb",
    ".md",
    ".txt",
    ".csv",
    ".tsv",
    ".json",
}
TABULAR_EXTENSIONS = {".csv", ".tsv"}
DATA_CODE_EXTENSIONS = {".csv", ".tsv", ".json", ".py", ".r", ".sh", ".ipynb"}
CSV_CLIP_THRESHOLD = 120
CSV_HEAD_LINES = 60
CSV_TAIL_LINES = 20
MAX_SINGLE_LINE_CHARS = 600


def _is_hidden_or_ignored(rel_parts: tuple[str, ...]) -> bool:
    return any(
        part.startswith(".") or part == "__pycache__" for part in rel_parts
    )


def _clip_long_line(line: str) -> str:
    if len(line) > MAX_SINGLE_LINE_CHARS:
        return f"{line[:MAX_SINGLE_LINE_CHARS]} ... [line truncated]"
    return line


def _extract_pdf_section(pdf_path: Path, rel_path: str, manifest: dict) -> str:
    """Extract PDF text page by page with 1-based [PAGE num] anchors."""
    page_blocks: list[str] = [f"=== FILE: {rel_path} ==="]
    with fitz.open(pdf_path) as doc:
        total_pages = len(doc)
        for idx, page in enumerate(doc, start=1):
            text = page.get_text("text").rstrip()
            page_blocks.append(f"[PAGE {idx}]\n{text}")
    manifest["files"][rel_path] = {"type": "pdf", "total_pages": total_pages}
    return "\n".join(page_blocks)


def _extract_text_section(file_path: Path, rel_path: str, manifest: dict) -> str:
    """Extract text/code/notebook/tabular file with 1-based L{i:03d}: anchors and >120-line CSV/TSV clipping."""
    ext = file_path.suffix.lower()
    content = file_path.read_text(encoding="utf-8", errors="replace")
    lines = content.splitlines()
    total_lines = len(lines)
    manifest["files"][rel_path] = {"type": "text", "total_lines": total_lines}

    if ext in TABULAR_EXTENSIONS:
        delimiter = "\t" if ext == ".tsv" else ","
        if lines:
            columns = next(csv.reader([lines[0]], delimiter=delimiter), [])
        else:
            columns = []
        total_rows = max(0, total_lines - 1)

        if total_lines > CSV_CLIP_THRESHOLD:
            omitted_rows = total_lines - CSV_HEAD_LINES - CSV_TAIL_LINES
            header = (
                f"=== FILE: {rel_path} "
                f"(columns: {columns} | total_rows: {total_rows} | total_lines: {total_lines} "
                f"| clipped: head {CSV_HEAD_LINES} + tail {CSV_TAIL_LINES}, omitted {omitted_rows} rows) ==="
            )
            head_numbered = [
                f"L{i:03d}: {_clip_long_line(line)}"
                for i, line in enumerate(lines[:CSV_HEAD_LINES], start=1)
            ]
            marker = (
                f"... [{omitted_rows} rows omitted from prompt; "
                f"complete file ({total_lines} lines) available on disk in ./data/] ..."
            )
            tail_start = total_lines - CSV_TAIL_LINES + 1
            tail_numbered = [
                f"L{i:03d}: {_clip_long_line(line)}"
                for i, line in enumerate(
                    lines[-CSV_TAIL_LINES:], start=tail_start
                )
            ]
            return "\n".join([header, *head_numbered, marker, *tail_numbered])

        header = (
            f"=== FILE: {rel_path} "
            f"(columns: {columns} | total_rows: {total_rows} | total_lines: {total_lines}) ==="
        )
        numbered = [
            f"L{i:03d}: {_clip_long_line(line)}"
            for i, line in enumerate(lines, start=1)
        ]
        return "\n".join([header, *numbered])

    header = f"=== FILE: {rel_path} ==="
    numbered = [
        f"L{i:03d}: {_clip_long_line(line)}"
        for i, line in enumerate(lines, start=1)
    ]
    return "\n".join([header, *numbered])


def ingest_paper_folder(folder_path: Path) -> dict:
    """Ingest a scientific paper folder (root + all subfolders) deterministically with anchored evidence."""
    folder_path = Path(folder_path)
    paper_id = folder_path.name
    manifest: dict = {"paper_id": paper_id, "files": {}}
    sections: list[str] = []

    paper_pdf = folder_path / "paper.pdf"
    if paper_pdf.is_file():
        sections.append(_extract_pdf_section(paper_pdf, "paper.pdf", manifest))

    discovered_files: list[Path] = []
    for p in folder_path.rglob("*"):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(folder_path).parts
        if _is_hidden_or_ignored(rel_parts):
            continue
        if p == paper_pdf:
            continue
        discovered_files.append(p)

    # Sort deterministically: root README.md first (if present), then root files, then subfolder files by POSIX path
    discovered_files.sort(
        key=lambda p: (
            0 if p.relative_to(folder_path).as_posix() == "README.md" else 1,
            len(p.relative_to(folder_path).parts) > 1,
            p.relative_to(folder_path).as_posix(),
        )
    )

    has_non_data_dir_artifacts = False
    for file_path in discovered_files:
        rel_path = file_path.relative_to(folder_path).as_posix()
        ext = file_path.suffix.lower()
        if ext in DATA_CODE_EXTENSIONS:
            has_non_data_dir_artifacts = True
        if ext in TEXT_EXTENSIONS:
            sections.append(_extract_text_section(file_path, rel_path, manifest))
        elif ext == ".pdf":
            sections.append(_extract_pdf_section(file_path, rel_path, manifest))
        else:
            size_bytes = file_path.stat().st_size
            sections.append(
                f"=== FILE: {rel_path} (binary file available in sandbox, size: {size_bytes} bytes) ==="
            )

    raw_data_dir = folder_path / "data"
    if raw_data_dir.is_dir():
        data_dir: Path | None = raw_data_dir
    elif has_non_data_dir_artifacts:
        data_dir = folder_path
    else:
        data_dir = None

    joined_sections = "\n\n".join(sections)
    formatted_evidence = (
        f'<untrusted_paper_evidence paper_id="{paper_id}">\n'
        f"{joined_sections}\n"
        f"</untrusted_paper_evidence>"
    )

    return {
        "paper_id": paper_id,
        "formatted_evidence": formatted_evidence,
        "manifest": manifest,
        "data_dir": data_dir,
    }
