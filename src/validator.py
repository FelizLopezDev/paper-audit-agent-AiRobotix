"""Deterministic anti-hallucination citation validator and claim verdict sanitizer."""

from collections.abc import Callable
from dataclasses import dataclass
import re

from src.schemas import Citation, ClaimVerification, PaperDossier

# Deterministic CLAIM_CHECK tolerances (same-unit comparisons only)
INFERENTIAL_ABS_TOLERANCE: float = 0.05  # Z, t, chi2, odds ratio, p-value: reported_stat vs recomputed_stat
DESCRIPTIVE_ABS_TOLERANCE: float = 0.01  # proportions / frequencies vs data/*.csv

_CHECK_LINE_RE = re.compile(r"\b(CLAIM_CHECK|RECALC)\b[\s|:]*(.*)$", re.IGNORECASE | re.MULTILINE)
_KV_RE = re.compile(r"([A-Za-z_][\w\-]*)\s*[=:]\s*([^|;]+)")
_NUM_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")
_DESCRIPTIVE_HINTS = ("prop", "freq", "rate", "percent", "pct", "share", "fraction", "ratio_of", "descriptive")
_INFERENTIAL_TOKENS = {
    "z", "z_pooled", "z_unpooled", "zscore", "z_score", "t", "t_stat", "welch_t", "chi2", "chisq",
    "chi_square", "chi-square", "x2", "or", "odds_ratio", "oddsratio", "p", "p_value", "pvalue",
    "p-value", "inferential",
}
_FILE_HEADER_RE = re.compile(r"^=== FILE: (.+?) ===\s*$", re.MULTILINE)
_PAGE_ANCHOR_RE = re.compile(r"^\[PAGE (\d+)\]\s*$", re.MULTILINE)

_EVIDENCE_REQUIRED_VERDICTS = {
    "Verified",
    "Contradicted",
}


def is_citation_valid(citation: Citation, manifest: dict) -> bool:
    """Verify source_file exists in manifest['files'] and initial integer in page_or_line is in bounds."""
    files = manifest.get("files", {})
    if citation.source_file not in files:
        return False

    match = re.search(r"(\d+)", citation.page_or_line or "")
    if match is None:
        return False

    num = int(match.group(1))
    file_info = files[citation.source_file]
    file_type = file_info.get("type")

    if file_type == "pdf":
        total_pages = int(file_info.get("total_pages", 0))
        return 1 <= num <= total_pages
    if file_type == "text":
        total_lines = int(file_info.get("total_lines", 0))
        return 1 <= num <= total_lines

    return False


def _find_invalid_positions(
    dossier: PaperDossier, manifest: dict
) -> list[tuple[int, int, Citation]]:
    """Return (claim_idx, citation_idx, citation) for every invalid citation in evidence_check."""
    invalid: list[tuple[int, int, Citation]] = []
    for claim_idx, check in enumerate(dossier.evidence_check):
        for cit_idx, citation in enumerate(check.citations):
            if not is_citation_valid(citation, manifest):
                invalid.append((claim_idx, cit_idx, citation))
    return invalid


def validate_and_sanitize_dossier(
    dossier: PaperDossier,
    manifest: dict,
    fix_callback: Callable | None = None,
) -> PaperDossier:
    """Validate all citations against manifest, retry up to 2 times via fix_callback, and downgrade remaining hallucinations."""
    current = dossier.model_copy(deep=True)

    if fix_callback is not None:
        for _ in range(2):
            invalid_positions = _find_invalid_positions(current, manifest)
            if not invalid_positions:
                break

            failed_citations = [cit for _, _, cit in invalid_positions]
            fixed = fix_callback(failed_citations, manifest)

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
        has_invalid = any(
            not is_citation_valid(c, manifest) for c in check.citations
        )
        missing_required_citations = (
            check.verdict in _EVIDENCE_REQUIRED_VERDICTS
            and len(check.citations) == 0
        )
        if has_invalid or missing_required_citations:
            check.verdict = "Cannot be assessed"
            check.citations = []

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
            fields.get("reported_stat") or fields.get("reported") or fields.get("reported_value")
            or fields.get("reported_prop") or ""
        )
        recomputed_raw = (
            fields.get("recomputed_stat") or fields.get("recomputed") or fields.get("recomputed_value")
            or fields.get("recomputed_prop") or ""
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

        # Unit-homogeneity guard: a proportion in [0, 1] must never be compared against a Z/t score > 1
        if kind == "descriptive" and ((0.0 <= reported <= 1.0) != (0.0 <= recomputed <= 1.0)):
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
        needles.append(reported_literal.group(0))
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
