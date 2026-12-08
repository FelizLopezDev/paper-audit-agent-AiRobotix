"""Deterministic anti-hallucination citation validator and claim verdict sanitizer."""

from collections.abc import Callable
import re

from src.schemas import Citation, ClaimVerification, PaperDossier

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
