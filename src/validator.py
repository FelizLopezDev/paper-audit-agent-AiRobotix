"""Deterministic anti-hallucination citation validator and claim verdict sanitizer."""

from collections.abc import Callable
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
import re
from typing import Literal

from src.schemas import Citation, ClaimVerification, PaperDossier

QUOTE_APPROXIMATE_MATCH_THRESHOLD: float = 0.78
APPROXIMATE_QUOTE_DEGRADED_NOTE: str = (
    "[Quote Guardrail] Approximate quote match downgraded to 'Cannot be assessed' (strict exact_match required)."
)

# Deterministic CLAIM_CHECK tolerances (same-unit comparisons only)
INFERENTIAL_ABS_TOLERANCE: float = 0.05  # Z, t, chi2, odds ratio, p-value: reported_stat vs recomputed_stat
DESCRIPTIVE_ABS_TOLERANCE: float = 0.01  # proportions / frequencies vs data/*.csv

FAIL_CLOSED_GUARDRAIL_NOTE: str = (
    "[Fail-Closed Guardrail] Quantitative claim lacks deterministic sandbox execution against attached tabular data."
)

_CHECK_LINE_RE = re.compile(r"\b(CLAIM_CHECK|RECALC)\b[\s|:]*(.*)$", re.IGNORECASE | re.MULTILINE)
_ERROR_LINE_RE = re.compile(r"\bCLAIM_ERROR\b[\s|:]*(.*)$", re.IGNORECASE | re.MULTILINE)
_KV_RE = re.compile(r"([A-Za-z_][\w\-]*)\s*[=:]\s*([^|;\r\n]+)")
_NUM_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")
_BENIGN_REF_RE = re.compile(
    r"\b(?:section|sec\.?|figure|fig\.?|table|tab\.?|chapter|cap[ií]tulo|secci[oó]n|tabla|figura|"
    r"anexo|appendix|art[ií]culo|page|p[aá]g\.?|step|stage|phase|tier|gpt-|llama-?)\s*\d+(?:\.\d+)*\b"
    r"|\((?:[^()]*?\b(?:19|20)\d{2}[a-z]?\b[^()]*)\)",
    re.IGNORECASE,
)
_QUANTITATIVE_SIGNAL_RE = re.compile(
    r"(?:RD\$|US\$|\$|USD|DOP|EUR)\s*\d"
    r"|\d+(?:[.,]\d+)?\s*%"
    r"|\b(?:por\s+ciento|percent(?:age)?|bcr|roi|auc|odds\s+ratio|p-?value)\b"
    r"|(?:[ZzTtPp]|chi2|\bOR\b|\bBCR\b|\br\b|\bn\b)\s*[=<>≤≥]\s*[-+]?\d"
    r"|\b\d+[.,]\d+(?:[.,]\d+)*\b"
    r"|\b\d+\b",
    re.IGNORECASE,
)
_EXPLICIT_CONTRADICTION_PHRASES: tuple[str, ...] = (
    "is contradicted by",
    "this claim is contradicted",
    "claim is contradicted",
    "are contradicted by",
    "conflicts with",
    "directly contradicts",
    "contradicts table",
    "contradicts the reported",
    "contradicts the claimed",
    "esta afirmacion es contradicha",
    "esta afirmación es contradicha",
    "se contradice con",
    "entra en conflicto con",
    "contradice directamente",
)
_NEGATION_PREFIX_RE = re.compile(
    r"(?:\b(?:not|no|never|neither|without|cannot)\s+|\b(?:does|did|do|is|are|was|were)n't\s+|\bsin\s+)$",
    re.IGNORECASE,
)
_NON_EXECUTED_STATUSES = {
    "not_run",
    "not run",
    "insufficient_raw_data",
    "skipped",
    "missing",
    "error",
    "none",
    "n/a",
    "na",
}
_DESCRIPTIVE_HINTS = ("prop", "freq", "rate", "percent", "pct", "share", "fraction", "ratio_of", "descriptive")
_INFERENTIAL_TOKENS = {
    "z", "z_pooled", "z_unpooled", "zscore", "z_score", "t", "t_stat", "welch_t", "chi2", "chisq",
    "chi_square", "chi-square", "x2", "or", "odds_ratio", "oddsratio", "p", "p_value", "pvalue",
    "p-value", "inferential",
}
_FILE_HEADER_RE = re.compile(r"^=== FILE: (.+?) ===\s*$", re.MULTILINE)
_SOURCE_FILE_HEADER_RE = re.compile(
    r"^=== FILE: ([^\n(=]+?)(?:\s*\([^\n]*\))?\s*===\s*$", re.MULTILINE
)
_PAGE_ANCHOR_RE = re.compile(r"^\[PAGE (\d+)\]\s*$", re.MULTILINE)
_LINE_ANCHOR_RE = re.compile(r"^L(\d+):\s*(.*)$", re.MULTILINE)
_QUOTE_TRANSLATION = str.maketrans(
    {
        "“": '"',
        "”": '"',
        "„": '"',
        "«": '"',
        "»": '"',
        "‘": "'",
        "’": "'",
        "‚": "'",
        "–": "-",
        "—": "-",
        "−": "-",
    }
)

_EVIDENCE_REQUIRED_VERDICTS = {
    "Verified",
    "Contradicted",
}


def _normalize_quote_text(text: str | None) -> str:
    """Normalize whitespace, line-break hyphens, and typographic quotes/dashes for deterministic matching."""
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00ad", "")
    cleaned = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", cleaned)
    cleaned = cleaned.translate(_QUOTE_TRANSLATION)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


def _extract_file_section_from_evidence(
    formatted_evidence: str, target_file: str
) -> str | None:
    """Extract the raw anchored section for target_file inside formatted_evidence."""
    headers = list(_SOURCE_FILE_HEADER_RE.finditer(formatted_evidence))
    for idx, hdr in enumerate(headers):
        file_key = hdr.group(1).strip()
        if file_key != target_file:
            continue
        end = headers[idx + 1].start() if (idx + 1) < len(headers) else len(formatted_evidence)
        section = formatted_evidence[hdr.end():end]
        closing_idx = section.rfind("</untrusted_paper_evidence>")
        if closing_idx != -1:
            section = section[:closing_idx]
        return section
    return None


def _best_approximate_similarity(needle: str, haystack: str) -> float:
    """Compute best SequenceMatcher similarity of needle against word/char windows in haystack."""
    if not needle or not haystack:
        return 0.0
    if len(haystack) <= len(needle):
        return SequenceMatcher(None, needle, haystack).ratio()

    best = 0.0
    q_words = needle.split()
    s_words = haystack.split()
    m = len(q_words)
    if m > 0 and s_words:
        if len(s_words) <= m:
            best = max(best, SequenceMatcher(None, needle, " ".join(s_words)).ratio())
        else:
            win_sizes = sorted(
                {
                    max(1, m - 2),
                    max(1, m - 1),
                    m,
                    min(len(s_words), m + 1),
                    min(len(s_words), m + 2),
                }
            )
            for wlen in win_sizes:
                limit = len(s_words) - wlen + 1
                for i in range(max(1, limit)):
                    candidate = " ".join(s_words[i : i + wlen])
                    matcher = SequenceMatcher(None, needle, candidate)
                    if matcher.quick_ratio() >= max(best, QUOTE_APPROXIMATE_MATCH_THRESHOLD):
                        ratio = matcher.ratio()
                        if ratio > best:
                            best = ratio
                            if best >= 0.99:
                                return best

    # Character-window fallback (e.g. comma-delimited CSV rows without spaces)
    n_chars = len(needle)
    if len(haystack) > n_chars:
        matcher_full = SequenceMatcher(None, needle, haystack)
        longest = matcher_full.find_longest_match(0, n_chars, 0, len(haystack))
        if longest.size > 0:
            win_start = max(0, longest.b - longest.a - 6)
            win_end = min(len(haystack), win_start + n_chars + 12)
            char_ratio = SequenceMatcher(None, needle, haystack[win_start:win_end]).ratio()
            if char_ratio > best:
                best = char_ratio

    return best


def _resolve_disk_file_path(
    source_file: str,
    file_info: dict,
    manifest: dict,
    paper_dir: str | Path | None,
) -> Path | None:
    """Resolve the on-disk path of a cited manifest file using file_info['path'], paper_dir, or manifest['paper_dir']."""
    explicit_path = file_info.get("path")
    if explicit_path:
        cand = Path(explicit_path)
        if cand.is_file():
            return cand

    roots: list[Path] = []
    if paper_dir is not None:
        roots.append(Path(paper_dir))
    manifest_dir = (manifest or {}).get("paper_dir")
    if manifest_dir is not None:
        roots.append(Path(manifest_dir))

    for root in roots:
        direct = root / source_file
        if direct.is_file():
            return direct
        if root.name == "data" and source_file.startswith("data/"):
            via_parent = root.parent / source_file
            if via_parent.is_file():
                return via_parent
        by_name = root / Path(source_file).name
        if by_name.is_file() and "/" not in source_file:
            return by_name

    return None


def _verify_quote_against_disk_line(
    disk_path: Path | None,
    line_num: int,
    q_norm: str,
    q_trimmed: str,
) -> tuple[Literal["exact_match", "not_found"], float]:
    """Verify citation quote strictly against 1-based line_num of disk_path when truncated from preview."""
    if disk_path is None or not disk_path.is_file():
        return ("not_found", 0.0)

    try:
        lines = disk_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ("not_found", 0.0)

    if not (1 <= line_num <= len(lines)):
        return ("not_found", 0.0)

    raw_line = lines[line_num - 1]
    line_norm = _normalize_quote_text(raw_line)
    numbered_norm = _normalize_quote_text(f"L{line_num:03d}: {raw_line}")
    if not line_norm:
        return ("not_found", 0.0)

    if (
        q_norm in line_norm
        or q_trimmed in line_norm
        or q_norm in numbered_norm
        or q_trimmed in numbered_norm
    ):
        return ("exact_match", 1.0)

    ellipsis_parts = [
        seg.strip("\"' .,;:")
        for seg in re.split(r"\.\.\.|…", q_trimmed)
        if len(seg.strip("\"' .,;:")) >= 3
    ]
    if len(ellipsis_parts) >= 2:
        pos = 0
        all_in_order = True
        for part in ellipsis_parts:
            found_at = line_norm.find(part, pos)
            if found_at == -1:
                all_in_order = False
                break
            pos = found_at + len(part)
        if all_in_order:
            return ("exact_match", 1.0)

    sim = SequenceMatcher(None, q_trimmed, line_norm).ratio()
    return ("not_found", round(float(sim), 4))


def _extract_source_segment(
    file_type: str,
    total_lines: int,
    num: int,
    nums: list[int],
    file_section: str,
) -> tuple[str | None, bool]:
    """Extract the cited PDF page or text line window from file_section.

    Returns (source_excerpt, needs_disk_line_lookup).
    """
    if file_type == "pdf":
        anchors = list(_PAGE_ANCHOR_RE.finditer(file_section))
        for idx, anc in enumerate(anchors):
            if int(anc.group(1)) == num:
                p_end = anchors[idx + 1].start() if (idx + 1) < len(anchors) else len(file_section)
                return (file_section[anc.end():p_end], False)
        return (None, False)

    line_map = {
        int(m.group(1)): m.group(2)
        for m in _LINE_ANCHOR_RE.finditer(file_section)
    }
    if num not in line_map and 1 <= num <= total_lines:
        return (None, True)

    end_num = nums[1] if (len(nums) > 1 and nums[1] >= num) else num
    win_start = max(1, num - 3)
    win_end = end_num + 3
    window_lines = [
        line_map[ln] for ln in range(win_start, win_end + 1) if ln in line_map
    ]
    if not window_lines:
        return (None, False)

    numbered_lines = [
        f"L{ln:03d}: {line_map[ln]}"
        for ln in range(win_start, win_end + 1)
        if ln in line_map
    ]
    return ("\n".join(window_lines) + "\n" + "\n".join(numbered_lines), False)


def validate_quote_against_source(
    citation: Citation,
    manifest: dict,
    formatted_evidence: str | None = None,
    paper_dir: str | Path | None = None,
) -> tuple[
    Literal["exact_match", "approximate_match", "not_found", "invalid_reference"],
    float,
]:
    """Validate citation file/page/line bounds against manifest and verify quote presence in cited block or disk file."""
    files = (manifest or {}).get("files", {})
    if citation.source_file not in files:
        return ("invalid_reference", 0.0)

    nums = [int(x) for x in re.findall(r"(\d+)", citation.page_or_line or "")]
    if not nums:
        return ("invalid_reference", 0.0)

    num = nums[0]
    file_info = files[citation.source_file]
    file_type = file_info.get("type")
    total_lines = int(file_info.get("total_lines", 0)) if file_type == "text" else 0

    if file_type == "pdf":
        total_pages = int(file_info.get("total_pages", 0))
        if not (1 <= num <= total_pages):
            return ("invalid_reference", 0.0)
    elif file_type == "text":
        if not (1 <= num <= total_lines):
            return ("invalid_reference", 0.0)
    else:
        return ("invalid_reference", 0.0)

    if formatted_evidence is None or not formatted_evidence.strip():
        return ("exact_match", 1.0)

    q_norm = _normalize_quote_text(citation.quote)
    q_trimmed = q_norm.strip("\"' .,;:")
    if not q_trimmed:
        return ("not_found", 0.0)

    file_section = _extract_file_section_from_evidence(
        formatted_evidence, citation.source_file
    )
    if file_section is None:
        if file_type == "text":
            disk_path = _resolve_disk_file_path(
                citation.source_file, file_info, manifest, paper_dir
            )
            return _verify_quote_against_disk_line(disk_path, num, q_norm, q_trimmed)
        return ("not_found", 0.0)

    source_excerpt, needs_disk_lookup = _extract_source_segment(
        file_type=file_type,
        total_lines=total_lines,
        num=num,
        nums=nums,
        file_section=file_section,
    )
    if needs_disk_lookup:
        disk_path = _resolve_disk_file_path(
            citation.source_file, file_info, manifest, paper_dir
        )
        return _verify_quote_against_disk_line(disk_path, num, q_norm, q_trimmed)
    if source_excerpt is None:
        return ("not_found", 0.0)

    src_norm = _normalize_quote_text(source_excerpt)
    if not src_norm:
        return ("not_found", 0.0)

    if q_norm in src_norm or q_trimmed in src_norm:
        return ("exact_match", 1.0)

    # Handle ellipsis-abbreviated quotes ("segment A ... segment B") within the same cited block
    ellipsis_parts = [
        seg.strip("\"' .,;:")
        for seg in re.split(r"\.\.\.|…", q_trimmed)
        if len(seg.strip("\"' .,;:")) >= 4
    ]
    if len(ellipsis_parts) >= 2:
        pos = 0
        all_in_order = True
        for part in ellipsis_parts:
            found_at = src_norm.find(part, pos)
            if found_at == -1:
                all_in_order = False
                break
            pos = found_at + len(part)
        if all_in_order:
            return ("approximate_match", 0.9)

    sim = _best_approximate_similarity(q_trimmed, src_norm)
    if sim >= QUOTE_APPROXIMATE_MATCH_THRESHOLD:
        return ("approximate_match", round(float(sim), 4))
    return ("not_found", round(float(sim), 4))


def is_citation_valid(
    citation: Citation,
    manifest: dict,
    formatted_evidence: str | None = None,
    paper_dir: str | Path | None = None,
) -> bool:
    """Verify source_file/page_or_line bounds against manifest and require strict exact_match when formatted_evidence is supplied."""
    status, _ = validate_quote_against_source(
        citation=citation,
        manifest=manifest,
        formatted_evidence=formatted_evidence,
        paper_dir=paper_dir,
    )
    return status == "exact_match"


def _find_invalid_positions(
    dossier: PaperDossier,
    manifest: dict,
    formatted_evidence: str | None = None,
    paper_dir: str | Path | None = None,
) -> list[tuple[int, int, Citation]]:
    """Return (claim_idx, citation_idx, citation) for every invalid citation in evidence_check."""
    invalid: list[tuple[int, int, Citation]] = []
    for claim_idx, check in enumerate(dossier.evidence_check):
        for cit_idx, citation in enumerate(check.citations):
            if not is_citation_valid(
                citation,
                manifest,
                formatted_evidence=formatted_evidence,
                paper_dir=paper_dir,
            ):
                invalid.append((claim_idx, cit_idx, citation))
    return invalid


def validate_and_sanitize_dossier(
    dossier: PaperDossier,
    manifest: dict,
    fix_callback: Callable | None = None,
    formatted_evidence: str | None = None,
    paper_dir: str | Path | None = None,
) -> PaperDossier:
    """Validate all citations against manifest & source text, retry up to 2 times via fix_callback, and downgrade remaining hallucinations."""
    current = dossier.model_copy(deep=True)

    if fix_callback is not None:
        for _ in range(2):
            invalid_positions = _find_invalid_positions(
                current,
                manifest,
                formatted_evidence=formatted_evidence,
                paper_dir=paper_dir,
            )
            if not invalid_positions:
                break

            failed_citations = [cit for _, _, cit in invalid_positions]
            try:
                fixed = fix_callback(failed_citations, manifest)
            except Exception:
                break

            if isinstance(fixed, PaperDossier):
                current = fixed.model_copy(deep=True)
            elif (
                isinstance(fixed, list)
                and fixed
                and all(isinstance(item, ClaimVerification) for item in fixed)
            ):
                current.evidence_check = [
                    item.model_copy(deep=True) for item in fixed
                ]
            elif (
                isinstance(fixed, list)
                and len(fixed) == len(invalid_positions)
                and all(isinstance(item, Citation) for item in fixed)
            ):
                for (claim_idx, cit_idx, _), new_cit in zip(
                    invalid_positions, fixed
                ):
                    current.evidence_check[claim_idx].citations[cit_idx] = (
                        new_cit.model_copy(deep=True)
                    )

    for check in current.evidence_check:
        cit_statuses = [
            validate_quote_against_source(
                c,
                manifest,
                formatted_evidence=formatted_evidence,
                paper_dir=paper_dir,
            )[0]
            for c in check.citations
        ]
        has_invalid = any(st != "exact_match" for st in cit_statuses)
        has_approximate = any(st == "approximate_match" for st in cit_statuses)
        missing_required_citations = (
            check.verdict in _EVIDENCE_REQUIRED_VERDICTS
            and len(check.citations) == 0
        )
        if has_invalid or missing_required_citations:
            check.verdict = "Cannot be assessed"
            check.citations = []
            if has_approximate and APPROXIMATE_QUOTE_DEGRADED_NOTE not in (
                check.rationale or ""
            ):
                prior = (check.rationale or "").strip()
                check.rationale = (
                    f"{prior} {APPROXIMATE_QUOTE_DEGRADED_NOTE}".strip()
                    if prior
                    else APPROXIMATE_QUOTE_DEGRADED_NOTE
                )

    return current


# ---------------------------------------------------------------------------
# Deterministic CLAIM_CHECK contradiction enforcement (model-independent)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ClaimCheckDiscrepancy:
    """A confirmed same-unit numeric discrepancy parsed from sandbox CLAIM_CHECK output."""

    claim_id: int
    metric: str
    kind: str  # 'inferential' | 'descriptive'
    reported_raw: str
    recomputed_raw: str
    reported: float
    recomputed: float
    abs_diff: float
    tolerance: float
    page: int | None


def _first_number(text: str | None) -> float | None:
    if not text:
        return None
    match = _NUM_RE.search(text.replace(",", ""))
    if match is None:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def _classify_metric(metric: str, kind_hint: str) -> str:
    kind = kind_hint.strip().lower()
    if kind.startswith("desc"):
        return "descriptive"
    if kind.startswith("infer"):
        return "inferential"
    norm = metric.strip().lower().replace(" ", "_")
    if any(h in norm for h in _DESCRIPTIVE_HINTS):
        return "descriptive"
    if norm in _INFERENTIAL_TOKENS or norm.split("_")[0] in _INFERENTIAL_TOKENS:
        return "inferential"
    return "inferential" if norm else ""


def parse_claim_check_discrepancies(sandbox_stdout: str | None) -> dict[int, ClaimCheckDiscrepancy]:
    """Parse CLAIM_CHECK (or legacy RECALC) lines and return only REAL same-unit numeric discrepancies.

    A line counts only when it is flagged (MATCH=False / discrepancy=YES), both reported and recomputed
    values are numeric, the units are homogeneous (never a proportion vs a Z score), and
    |reported - recomputed| exceeds the deterministic tolerance (0.05 inferential, 0.01 descriptive).
    """
    findings: dict[int, ClaimCheckDiscrepancy] = {}
    for line_match in _CHECK_LINE_RE.finditer(sandbox_stdout or ""):
        fields = {k.lower(): v.strip() for k, v in _KV_RE.findall(line_match.group(2))}
        claim_num = _first_number(fields.get("claim_id") or fields.get("claim"))
        if claim_num is None:
            continue
        claim_id = int(claim_num)

        match_flag = fields.get("match", "").lower()
        discrepancy_flag = fields.get("discrepancy", "").lower()
        flagged = match_flag.startswith(("false", "no", "0")) or discrepancy_flag.startswith(("yes", "true", "1"))
        if not flagged:
            continue

        reported_raw = (
            fields.get("reported_stat")
            or fields.get("claimed")
            or fields.get("reported")
            or fields.get("reported_value")
            or fields.get("reported_prop")
            or ""
        )
        recomputed_raw = (
            fields.get("recomputed_stat")
            or fields.get("computed")
            or fields.get("recomputed")
            or fields.get("recomputed_value")
            or fields.get("recomputed_prop")
            or ""
        )
        reported = _first_number(reported_raw)
        recomputed = _first_number(recomputed_raw)
        if reported is None or recomputed is None:
            continue

        metric = fields.get("metric") or fields.get("test") or fields.get("stat") or ""
        kind = _classify_metric(metric, fields.get("kind", ""))
        if not kind:
            kind = "descriptive" if (0.0 <= reported <= 1.0 and 0.0 <= recomputed <= 1.0) else "inferential"
        tolerance = DESCRIPTIVE_ABS_TOLERANCE if kind == "descriptive" else INFERENTIAL_ABS_TOLERANCE

        # Unit-homogeneity guard: a [0, 1] proportion must never be compared against a Z/t score > 1
        metric_norm = metric.strip().lower()
        is_unit_proportion = any(tok in metric_norm for tok in ("prop", "share", "fraction"))
        if is_unit_proportion and (
            (0.0 <= reported <= 1.0 and abs(recomputed) > 1.05)
            or (0.0 <= recomputed <= 1.0 and abs(reported) > 1.05)
        ):
            continue

        abs_diff = abs(reported - recomputed)
        if abs_diff <= tolerance:
            continue

        page_num = _first_number(fields.get("page"))
        if claim_id not in findings:
            findings[claim_id] = ClaimCheckDiscrepancy(
                claim_id=claim_id,
                metric=metric or ("proportion" if kind == "descriptive" else "statistic"),
                kind=kind,
                reported_raw=reported_raw,
                recomputed_raw=recomputed_raw,
                reported=reported,
                recomputed=recomputed,
                abs_diff=abs_diff,
                tolerance=tolerance,
                page=int(page_num) if page_num is not None else None,
            )
    return findings


def _iter_pdf_pages(formatted_evidence: str, manifest: dict) -> list[tuple[str, int, str]]:
    """Split anchored evidence into (pdf_source_file, page_num, page_text) tuples."""
    files = manifest.get("files", {})
    pages: list[tuple[str, int, str]] = []
    headers = list(_FILE_HEADER_RE.finditer(formatted_evidence or ""))
    for idx, header in enumerate(headers):
        source_file = header.group(1).strip()
        if files.get(source_file, {}).get("type") != "pdf":
            continue
        end = headers[idx + 1].start() if idx + 1 < len(headers) else len(formatted_evidence)
        block = formatted_evidence[header.end():end]
        anchors = list(_PAGE_ANCHOR_RE.finditer(block))
        for a_idx, anchor in enumerate(anchors):
            a_end = anchors[a_idx + 1].start() if a_idx + 1 < len(anchors) else len(block)
            pages.append((source_file, int(anchor.group(1)), block[anchor.end():a_end]))
    return pages


def _locate_published_value_citation(
    finding: ClaimCheckDiscrepancy,
    paper_id: str,
    manifest: dict,
    formatted_evidence: str,
    claim_statement: str,
) -> Citation | None:
    """Find the exact manuscript page holding the published value (never invents pages)."""
    pages = _iter_pdf_pages(formatted_evidence, manifest)
    reported_literal = _NUM_RE.search(finding.reported_raw.replace(",", ""))
    needles: list[str] = []
    if reported_literal:
        raw_num = reported_literal.group(0)
        needles.append(raw_num)
        try:
            num_val = float(raw_num)
            if num_val.is_integer() and abs(num_val) >= 1000:
                comma_fmt = f"{int(num_val):,}"
                dot_fmt = comma_fmt.replace(",", ".")
                for candidate_fmt in (comma_fmt, dot_fmt):
                    if candidate_fmt not in needles:
                        needles.append(candidate_fmt)
        except ValueError:
            pass
    needles.extend(n for n in _NUM_RE.findall(claim_statement or "") if "." in n and n not in needles)

    # 1) Page hinted by CLAIM_CHECK line, if valid and containing the published value
    ordered = sorted(pages, key=lambda p: (0 if finding.page is not None and p[1] == finding.page else 1, p[1]))
    for needle in needles:
        pattern = re.compile(rf"(?<![\d.]){re.escape(needle)}(?![\d])")
        for source_file, page_num, text in ordered:
            hit = pattern.search(text)
            if hit:
                start = max(0, hit.start() - 70)
                snippet = " ".join(text[start:hit.end() + 70].split())
                return Citation(
                    paper_id=paper_id,
                    location_type="page",
                    source_file=source_file,
                    page_or_line=str(page_num),
                    quote=snippet[:220],
                )

    # 2) Fall back to the hinted page only if it is within manifest bounds
    if finding.page is not None:
        for source_file, info in manifest.get("files", {}).items():
            if info.get("type") == "pdf" and 1 <= finding.page <= int(info.get("total_pages", 0)):
                return Citation(
                    paper_id=paper_id,
                    location_type="page",
                    source_file=source_file,
                    page_or_line=str(finding.page),
                    quote=finding.reported_raw[:220] or claim_statement[:220],
                )
    return None


def enforce_claim_check_contradictions(
    dossier: PaperDossier,
    sandbox_stdout: str | None,
    manifest: dict,
    formatted_evidence: str = "",
    claim_statements: dict[int, str] | None = None,
) -> PaperDossier:
    """Force 'Contradicted' for every claim with a real CLAIM_CHECK MATCH=False discrepancy.

    Runs in pure Python after Step 3 (independent of which Gemini model answered, including
    lite failover models), so a numerically refuted claim can never remain 'Verified'.
    """
    findings = parse_claim_check_discrepancies(sandbox_stdout)
    if not findings:
        return dossier

    current = dossier.model_copy(deep=True)
    statements = claim_statements or {c.claim_id: c.statement for c in current.main_claims}
    by_id = {check.claim_id: check for check in current.evidence_check}

    for claim_id, finding in sorted(findings.items()):
        check = by_id.get(claim_id)
        if check is None:
            check = ClaimVerification(claim_id=claim_id, verdict="Cannot be assessed", rationale="", citations=[])
            current.evidence_check.append(check)
            by_id[claim_id] = check

        statement = statements.get(claim_id, "")
        located = _locate_published_value_citation(
            finding, current.paper_id, manifest, formatted_evidence, statement
        )
        valid_existing = [c for c in check.citations if is_citation_valid(c, manifest)]
        citations: list[Citation] = []
        if located is not None:
            citations.append(located)
        for cit in valid_existing:
            if not any(cit.source_file == c.source_file and cit.page_or_line == c.page_or_line for c in citations):
                citations.append(cit)

        previous_verdict = check.verdict
        cited_page = next(
            (f"{c.source_file} page {c.page_or_line}" for c in citations if c.location_type == "page"),
            None,
        )
        override_note = (
            f"[Deterministic CLAIM_CHECK] Reported {finding.metric} = {finding.reported_raw} vs recomputed "
            f"{finding.metric} = {finding.recomputed_raw} (|diff| = {finding.abs_diff:.4f} > tolerance "
            f"{finding.tolerance}; {finding.kind} same-unit comparison)"
            + (f"; published value at {cited_page}" if cited_page else "")
            + (f". Model verdict '{previous_verdict}' overridden." if previous_verdict != "Contradicted" else ".")
        )
        prior = check.rationale.strip()
        check.rationale = override_note if not prior or prior.startswith("[Deterministic CLAIM_CHECK]") else f"{override_note} {prior}"

        if citations:
            check.verdict = "Contradicted"
            check.citations = citations
        else:
            # No locatable manuscript anchor: never invent a page, but never allow 'Verified' either
            check.verdict = "Cannot be assessed"
            check.citations = []

    current.evidence_check.sort(key=lambda c: c.claim_id)
    return current


# ---------------------------------------------------------------------------
# v1.2 Fail-Closed Tabular Guardrail (Rule A) & Verdict-Rationale Coherence (Rule B)
# ---------------------------------------------------------------------------
def has_tabular_csv_data(manifest: dict | None, data_dir: str | Path | None = None) -> bool:
    """Return True iff the session contains at least one .csv file in manifest['files'] or data_dir."""
    files = (manifest or {}).get("files", {})
    for rel_path in files:
        if Path(rel_path).suffix.lower() == ".csv":
            return True
    if data_dir is not None:
        base = Path(data_dir)
        if base.is_dir():
            for candidate in base.rglob("*"):
                if candidate.is_file() and candidate.suffix.lower() == ".csv":
                    rel_parts = candidate.relative_to(base).parts
                    if not any(p.startswith(".") or p == "__pycache__" for p in rel_parts):
                        return True
    return False


def is_quantitative_claim(statement: str | None) -> bool:
    """Return True if a claim statement contains numeric metrics, percentages, currencies, counts, or ratios."""
    if not statement or not statement.strip():
        return False
    cleaned = _BENIGN_REF_RE.sub(" ", statement)
    return bool(_QUANTITATIVE_SIGNAL_RE.search(cleaned))


def parse_executed_claim_checks(sandbox_stdout: str | None) -> dict[int, bool]:
    """Return {claim_id: matched_bool} for every claim_id with a genuinely executed numeric CLAIM_CHECK."""
    executed: dict[int, bool] = {}
    for line_match in _CHECK_LINE_RE.finditer(sandbox_stdout or ""):
        fields = {k.lower(): v.strip() for k, v in _KV_RE.findall(line_match.group(2))}
        claim_num = _first_number(fields.get("claim_id") or fields.get("claim"))
        if claim_num is None:
            continue
        claim_id = int(claim_num)

        status_val = fields.get("status", "").strip().lower()
        if status_val in _NON_EXECUTED_STATUSES:
            continue

        computed_raw = (
            fields.get("computed")
            or fields.get("recomputed_stat")
            or fields.get("recomputed")
            or fields.get("recomputed_value")
            or fields.get("recomputed_prop")
            or ""
        )
        if computed_raw.strip().lower() in ("", "none", "null", "nan", "n/a", "na", "not_run", "not run"):
            continue
        if _first_number(computed_raw) is None:
            continue

        match_raw = fields.get("match", "").strip().lower()
        disc_raw = fields.get("discrepancy", "").strip().lower()
        if match_raw.startswith(("true", "yes", "1")):
            executed[claim_id] = True
        elif match_raw.startswith(("false", "no", "0")):
            executed[claim_id] = False
        elif disc_raw.startswith(("no", "false", "0")):
            executed[claim_id] = True
        elif disc_raw.startswith(("yes", "true", "1")):
            executed[claim_id] = False
    return executed


def _has_legacy_single_claim_reproduction(
    sandbox_stdout: str | None, claims_map: dict[int, str]
) -> bool:
    """Compatibility helper for single-claim legacy scripts printing 'reproduced_<name>= <val>'."""
    if len(claims_map) != 1 or not sandbox_stdout:
        return False
    if _CHECK_LINE_RE.search(sandbox_stdout):
        return False
    repro_matches = re.findall(
        r"\breproduced_[A-Za-z0-9_]*\s*=\s*([-+]?\d+(?:\.\d+)?)", sandbox_stdout
    )
    if not repro_matches:
        return False
    only_stmt = next(iter(claims_map.values()), "")
    stmt_floats = {
        float(tok)
        for tok in _NUM_RE.findall(only_stmt.replace(",", ""))
        if tok.strip(".+-")
    }
    return any(abs(float(val) - sf) <= 1e-6 for val in repro_matches for sf in stmt_floats)


def rationale_explicitly_contradicts(rationale: str | None) -> bool:
    """Return True when rationale contains an affirmative (non-negated) explicit contradiction conclusion."""
    if not rationale:
        return False
    norm = " ".join(rationale.lower().split())
    for phrase in _EXPLICIT_CONTRADICTION_PHRASES:
        start = 0
        while True:
            idx = norm.find(phrase, start)
            if idx == -1:
                break
            prefix_window = norm[max(0, idx - 28):idx]
            if not _NEGATION_PREFIX_RE.search(prefix_window):
                return True
            start = idx + len(phrase)
    return False


def parse_claim_errors(sandbox_stdout: str | None) -> dict[int, str]:
    """Return {claim_id: error_message} for any per-claim CLAIM_ERROR lines emitted by the sandbox."""
    errors: dict[int, str] = {}
    for line_match in _ERROR_LINE_RE.finditer(sandbox_stdout or ""):
        fields = {k.lower(): v.strip() for k, v in _KV_RE.findall(line_match.group(1))}
        claim_num = _first_number(fields.get("claim_id") or fields.get("claim"))
        if claim_num is None:
            continue
        err_msg = fields.get("error") or fields.get("msg") or "Unhandled per-claim sandbox exception"
        errors[int(claim_num)] = err_msg
    return errors


def reconcile_editorial_recommendation(dossier: PaperDossier) -> PaperDossier:
    """Deterministically reconcile global Editorial Recommendation with final per-claim verdicts.

    - If >= 1 claim is 'Contradicted', global verdict can NEVER remain 'Accept':
      set to 'Reject' when a strict majority (> 50%) of claims are 'Contradicted',
      otherwise upgrade 'Accept' / 'Minor revision' to 'Major revision'.
    - If 0 claims are 'Contradicted' and >= 50% of claims are 'Cannot be assessed',
      downgrade 'Accept' to 'Minor revision' with Low/Medium confidence and explain that
      multiple quantitative claims lack reproducible tabular verification in the sandbox.
    """
    current = dossier.model_copy(deep=True)
    checks = current.evidence_check
    total = len(checks)
    if total == 0:
        return current

    contradicted_ids = [c.claim_id for c in checks if c.verdict == "Contradicted"]
    unassessed_ids = [c.claim_id for c in checks if c.verdict == "Cannot be assessed"]
    n_contra = len(contradicted_ids)
    n_unassessed = len(unassessed_ids)
    prior_just = current.recommendation.justification.strip()

    if n_contra >= 1:
        majority_contradicted = (n_contra * 2) > total
        if majority_contradicted:
            if current.recommendation.verdict != "Reject":
                old_verdict = current.recommendation.verdict
                current.recommendation.verdict = "Reject"
                note = (
                    f"[Editorial Reconciliation] Global verdict overridden from '{old_verdict}' to 'Reject': "
                    f"majority of evaluated claims ({n_contra}/{total}, claim_id={contradicted_ids}) were "
                    f"Contradicted by anchored evidence or sandbox recalculation."
                )
                current.recommendation.justification = (
                    f"{note} {prior_just}".strip() if prior_just else note
                )
        elif current.recommendation.verdict in ("Accept", "Minor revision"):
            old_verdict = current.recommendation.verdict
            current.recommendation.verdict = "Major revision"
            note = (
                f"[Editorial Reconciliation] Global verdict overridden from '{old_verdict}' to 'Major revision': "
                f"{n_contra}/{total} evaluated claim(s) (claim_id={contradicted_ids}) were Contradicted by "
                f"anchored evidence or sandbox recalculation."
            )
            current.recommendation.justification = (
                f"{note} {prior_just}".strip() if prior_just else note
            )
        return current

    if (n_unassessed * 2) >= total:
        target_confidence = "Low" if (n_unassessed / total) >= 0.75 else "Medium"
        if current.recommendation.verdict == "Accept":
            current.recommendation.verdict = "Minor revision"
            current.recommendation.confidence = target_confidence
            note = (
                f"[Editorial Reconciliation] Global verdict downgraded from 'Accept' to 'Minor revision' "
                f"(confidence={target_confidence}): {n_unassessed}/{total} claim(s) (claim_id={unassessed_ids}) "
                f"are 'Cannot be assessed' because multiple quantitative claims lack reproducible tabular "
                f"verification in the isolated sandbox."
            )
            current.recommendation.justification = note
        elif (
            current.recommendation.verdict == "Minor revision"
            and current.recommendation.confidence == "High"
        ):
            current.recommendation.confidence = target_confidence

    return current


def enforce_post_audit_guardrails(
    dossier: PaperDossier,
    *,
    sandbox_stdout: str | None,
    manifest: dict | None,
    data_dir: str | Path | None = None,
    formatted_evidence: str = "",
    claim_statements: dict[int, str] | None = None,
    quantitative_claim_ids: set[int] | None = None,
) -> PaperDossier:
    """Apply deterministic post-Step-3 guardrails:

    1. CLAIM_CHECK same-unit numerical contradiction enforcement.
    2. Rule B (Verdict vs. Rationale Coherence): override 'Verified' / 'Cannot be assessed' to
       'Contradicted' when rationale explicitly concludes a contradiction/conflict.
    3. Rule A (Fail-Closed Tabular Guardrail): when .csv files exist in the session, downgrade any
       quantitative claim still marked 'Verified' without an executed sandbox CLAIM_CHECK to
       'Cannot be assessed'.
    4. Global Editorial Recommendation reconciliation against final per-claim verdicts.
    """
    statements = claim_statements or {c.claim_id: c.statement for c in dossier.main_claims}
    current = enforce_claim_check_contradictions(
        dossier=dossier,
        sandbox_stdout=sandbox_stdout,
        manifest=manifest or {},
        formatted_evidence=formatted_evidence,
        claim_statements=statements,
    ).model_copy(deep=True)

    csv_present = has_tabular_csv_data(manifest, data_dir=data_dir)
    executed_checks = parse_executed_claim_checks(sandbox_stdout)
    claim_errors = parse_claim_errors(sandbox_stdout)
    legacy_repro = _has_legacy_single_claim_reproduction(sandbox_stdout, statements)
    quant_ids = set(quantitative_claim_ids or set())

    for cid, err_msg in sorted(claim_errors.items()):
        entry = f"Sandbox CLAIM_ERROR on claim_id={cid}: {err_msg}"
        if entry not in current.data_and_code_check.failed:
            current.data_and_code_check.failed.append(entry)

    for check in current.evidence_check:
        # Rule B: Coherencia Etiqueta vs. Razonamiento
        if (
            check.verdict in ("Verified", "Cannot be assessed")
            and rationale_explicitly_contradicts(check.rationale)
        ):
            check.verdict = "Contradicted"

        # Rule A: Prohibicion de 'Verified' puramente textual con datos tabulares (.csv) presentes
        if csv_present and check.verdict == "Verified":
            stmt = statements.get(check.claim_id, "")
            is_quant = (check.claim_id in quant_ids) or is_quantitative_claim(stmt)
            has_executed_check = (check.claim_id in executed_checks) or legacy_repro
            if is_quant and not has_executed_check:
                check.verdict = "Cannot be assessed"
                prior = check.rationale.strip()
                err_detail = (
                    f" (Sandbox CLAIM_ERROR: {claim_errors[check.claim_id]})"
                    if check.claim_id in claim_errors
                    else ""
                )
                suffix = f"{FAIL_CLOSED_GUARDRAIL_NOTE}{err_detail}"
                if FAIL_CLOSED_GUARDRAIL_NOTE not in prior:
                    check.rationale = f"{prior} {suffix}".strip() if prior else suffix

    current.evidence_check.sort(key=lambda c: c.claim_id)
    return reconcile_editorial_recommendation(current)
