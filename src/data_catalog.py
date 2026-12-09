"""Automatic multi-CSV schema, column statistics, and JOIN-key catalog builder for sandbox code generation."""

from pathlib import Path
import pandas as pd

EMPTY_CATALOG_MESSAGE = "No tabular CSV files found in data/."


def _discover_csv_files(base: Path) -> list[tuple[Path, str]]:
    """Return deterministically sorted (csv_path, sandbox_rel_path) pairs under base."""
    if not base.is_dir():
        return []

    discovered: list[tuple[Path, str]] = []
    for candidate in base.rglob("*"):
        if not candidate.is_file() or candidate.suffix.lower() != ".csv":
            continue
        rel_parts = candidate.relative_to(base).parts
        if any(part.startswith(".") or part == "__pycache__" for part in rel_parts):
            continue
        if candidate.parent == base:
            rel_path = f"data/{candidate.name}"
        else:
            sub_rel = candidate.relative_to(base).as_posix()
            rel_path = sub_rel if sub_rel.startswith("data/") else f"data/{sub_rel}"
        discovered.append((candidate, rel_path))

    discovered.sort(key=lambda item: (item[0].parent != base, item[1]))
    return discovered


def build_multi_table_catalog(data_dir: str | Path | None) -> str:
    """Inspecciona todos los CSV en data_dir y genera un esquema detallado para el LLM."""
    if data_dir is None:
        return EMPTY_CATALOG_MESSAGE

    base = Path(data_dir)
    csv_entries = _discover_csv_files(base)
    if not csv_entries:
        return EMPTY_CATALOG_MESSAGE

    sections: list[str] = []
    columns_by_file: dict[str, set[str]] = {}

    for csv_path, rel_path in csv_entries:
        try:
            df = pd.read_csv(csv_path)
        except UnicodeDecodeError:
            df = pd.read_csv(csv_path, encoding="latin-1")
        except pd.errors.EmptyDataError:
            columns_by_file[rel_path] = set()
            sections.append(f"FILE: {rel_path} | rows=0 | cols=0")
            continue

        columns_by_file[rel_path] = set(df.columns)

        col_lines: list[str] = []
        for col in df.columns:
            series = df[col]
            dtype = str(series.dtype)
            if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
                col_sum = series.sum()
                col_mean = series.mean()
                col_lines.append(
                    f"  - {col} ({dtype}): sum={col_sum:,.4f}, mean={col_mean:,.4f}, "
                    f"min={series.min()}, max={series.max()}"
                )
            else:
                sample_vals = series.dropna().astype(str).unique()[:4].tolist()
                has_dirty_currency = any(
                    any(sym in val for sym in ("RD$", "US$", "$", "€"))
                    for val in sample_vals
                )
                dirty_hint = (
                    " [dirty currency/numeric string -> sanitize with clean_num()]"
                    if has_dirty_currency
                    else ""
                )
                col_lines.append(f"  - {col} ({dtype}): sample={sample_vals}{dirty_hint}")

        header = f"FILE: {rel_path} | rows={len(df)} | cols={len(df.columns)}"
        sections.append(header + ("\n" + "\n".join(col_lines) if col_lines else ""))

    # Detectar llaves de union (JOIN) entre multiples tablas
    file_names = list(columns_by_file.keys())
    join_hints: list[str] = []
    for i in range(len(file_names)):
        for j in range(i + 1, len(file_names)):
            shared = sorted(columns_by_file[file_names[i]] & columns_by_file[file_names[j]])
            if shared:
                join_hints.append(f"- {file_names[i]} <-> {file_names[j]} share key(s): {shared}")

    if join_hints:
        sections.append("DETECTED MULTI-TABLE JOIN KEYS:\n" + "\n".join(join_hints))

    return "\n\n".join(sections)
