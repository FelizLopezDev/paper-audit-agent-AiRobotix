"""Resilient CLI orchestrator for the Automated Scientific Paper Audit System."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time

from src.auditor import audit_single_paper
from src.gemini_client import GeminiAuditClient
from src.ingestor import ingest_paper_folder
from src.schemas import (
    ClaimItem,
    ClaimVerification,
    CollectionSummary,
    DataCodeCheck,
    PaperDossier,
    Recommendation,
    ReportingGaps,
)
from src.synthesizer import synthesize_collection

_PAPER_SUBFOLDER_NAMES = {
    "data",
    "supplements",
    "supplement",
    "supplementary",
    "code",
    "scripts",
    "src",
    "figures",
    "tables",
    "results",
    "docs",
    "notebooks",
}


def build_fallback_dossier(paper_id: str, error_msg: str) -> PaperDossier:
    """Build a schema-valid fallback PaperDossier when ingestion or auditing fails for a paper."""
    clean_err = (error_msg or "Unknown error").strip()
    return PaperDossier(
        paper_id=paper_id,
        summary=(
            f"Automated audit fallback dossier for {paper_id}. "
            f"Processing could not be completed due to an unrecoverable artifact or pipeline error."
        ),
        main_claims=[
            ClaimItem(
                claim_id=1,
                statement="Primary claims could not be extracted due to paper processing failure.",
            )
        ],
        evidence_check=[
            ClaimVerification(
                claim_id=1,
                verdict="Cannot be assessed",
                rationale=f"Cannot be assessed because auditing failed: {clean_err}",
                citations=[],
            )
        ],
        data_and_code_check=DataCodeCheck(
            verified=[],
            failed=[f"Audit pipeline failure: {clean_err}"],
            not_run=["Sandbox verification skipped due to failure."],
        ),
        reporting_gaps=ReportingGaps(
            documented_problems=[
                f"Unprocessable or corrupt submission artifact: {clean_err}"
            ],
            missing_information=["Readable PDF and verifiable supporting files."],
        ),
        questions_for_authors=[
            "Please supply an uncorrupted PDF manuscript and complete supplementary data/code files."
        ],
        recommendation=Recommendation(
            verdict="Major revision",
            confidence="Low",
            justification="Submission artifacts could not be audited automatically due to file or processing errors.",
        ),
        audit_status="failed",
    )


def classify_dossier_execution_status(
    dossier: PaperDossier, execution_failed: bool = False
) -> str:
    """Classify a PaperDossier into 'completed', 'partially_completed', or 'failed'."""
    if execution_failed or dossier.audit_status == "failed":
        return "failed"
    checks = dossier.evidence_check
    if not checks:
        return "partially_completed"
    unassessed_count = sum(1 for c in checks if c.verdict == "Cannot be assessed")
    if (unassessed_count * 2) >= len(checks):
        return "partially_completed"
    if dossier.data_and_code_check.failed:
        return "partially_completed"
    return "completed"


def _has_direct_pdf(folder: Path) -> bool:
    return any(
        p.is_file() and p.suffix.lower() == ".pdf" for p in folder.iterdir()
    )


def _is_single_paper_root(input_dir: Path) -> bool:
    """Return True if --input points directly to a single paper folder rather than a multi-paper collection."""
    if _has_direct_pdf(input_dir):
        return True

    child_dirs = [
        p
        for p in input_dir.iterdir()
        if p.is_dir() and not p.name.startswith(".") and p.name != "__pycache__"
    ]
    if not child_dirs:
        return True

    # If all child dirs are artifact subfolders (data/, code/, supplements/, etc.) and none is itself a paper folder with a PDF
    all_artifact_subdirs = all(
        d.name.lower() in _PAPER_SUBFOLDER_NAMES and not (d / "paper.pdf").exists()
        for d in child_dirs
    )
    return all_artifact_subdirs


def _is_paper_folder(folder: Path) -> bool:
    """Determine whether a directory inside a collection represents an individual paper folder."""
    if _has_direct_pdf(folder):
        return True
    child_dirs = [
        p
        for p in folder.iterdir()
        if p.is_dir() and not p.name.startswith(".") and p.name != "__pycache__"
    ]
    if not child_dirs:
        return True
    if any(d.name.lower() in _PAPER_SUBFOLDER_NAMES for d in child_dirs):
        return True
    return False


def discover_paper_folders(input_dir: Path) -> list[Path]:
    """Discover paper folder(s) whether --input points to a single paper folder or a multi-paper collection."""
    if _is_single_paper_root(input_dir):
        return [input_dir]

    current_level = [
        p
        for p in sorted(input_dir.iterdir())
        if p.is_dir() and not p.name.startswith(".") and p.name != "__pycache__"
    ]
    while current_level and not any(_is_paper_folder(d) for d in current_level):
        next_level: list[Path] = []
        for container in current_level:
            next_level.extend(
                p
                for p in sorted(container.iterdir())
                if p.is_dir()
                and not p.name.startswith(".")
                and p.name != "__pycache__"
            )
        current_level = next_level
    return sorted(current_level, key=lambda p: p.name)


def render_dossier_markdown(dossier: PaperDossier) -> str:
    """Format a PaperDossier as a structured Markdown report."""
    lines: list[str] = [
        f"# Scientific Audit Dossier: `{dossier.paper_id}`",
        "",
        "## 1. Executive Summary",
        dossier.summary,
        "",
        "## 2. Main Claims",
    ]
    for claim in dossier.main_claims:
        lines.append(f"- **Claim {claim.claim_id}:** {claim.statement}")

    lines.extend(["", "## 3. Evidence Verification"])
    for check in dossier.evidence_check:
        lines.append(f"### Claim {check.claim_id} — **{check.verdict}**")
        lines.append(f"- **Rationale:** {check.rationale}")
        if check.citations:
            lines.append("- **Citations:**")
            for cit in check.citations:
                lines.append(
                    f"  - `{cit.source_file}` ({cit.location_type}: `{cit.page_or_line}`): \"{cit.quote}\""
                )
        else:
            lines.append("- **Citations:** None")

    lines.extend(
        [
            "",
            "## 4. Data & Code Reproduction Check",
            "- **Verified:**",
            *(
                [f"  - {item}" for item in dossier.data_and_code_check.verified]
                or ["  - None"]
            ),
            "- **Failed:**",
            *(
                [f"  - {item}" for item in dossier.data_and_code_check.failed]
                or ["  - None"]
            ),
            "- **Not Run:**",
            *(
                [f"  - {item}" for item in dossier.data_and_code_check.not_run]
                or ["  - None"]
            ),
            "",
            "## 5. Reporting Gaps",
            "- **Documented Problems:**",
            *(
                [f"  - {item}" for item in dossier.reporting_gaps.documented_problems]
                or ["  - None"]
            ),
            "- **Missing Information:**",
            *(
                [f"  - {item}" for item in dossier.reporting_gaps.missing_information]
                or ["  - None"]
            ),
            "",
            "## 6. Questions for Authors",
            *(
                [f"- {q}" for q in dossier.questions_for_authors]
                or ["- None"]
            ),
            "",
            "## 7. Editorial Recommendation",
            f"- **Verdict:** {dossier.recommendation.verdict}",
            f"- **Confidence:** {dossier.recommendation.confidence}",
            f"- **Audit Status:** {dossier.audit_status}",
            f"- **Justification:** {dossier.recommendation.justification}",
            "",
        ]
    )
    return "\n".join(lines)


def render_collection_markdown(
    summary: CollectionSummary, dossiers: list[PaperDossier]
) -> str:
    """Format CollectionSummary across all audited papers as Markdown."""
    completed_count = sum(1 for d in dossiers if d.audit_status == "completed")
    partial_count = sum(1 for d in dossiers if d.audit_status == "partially_completed")
    failed_count = sum(1 for d in dossiers if d.audit_status == "failed")
    manual_review = [
        d for d in dossiers if d.audit_status in ("partially_completed", "failed")
    ]

    lines: list[str] = [
        "# Cross-Paper Collection Audit Summary",
        "",
        f"**Total Papers Audited:** {len(dossiers)}",
        f"**Execution Status:** Completed: {completed_count} | Partially Completed: {partial_count} | Failed: {failed_count}",
        "",
        "## 1. Overview of Audited Papers",
    ]
    for d in dossiers:
        lines.append(
            f"- **`{d.paper_id}`** (`{d.audit_status}`): {d.recommendation.verdict} "
            f"(Confidence: {d.recommendation.confidence})"
        )

    lines.extend(["", "## 2. Papers Requiring Manual Review"])
    if manual_review:
        for d in manual_review:
            lines.append(
                f"- **`{d.paper_id}`** (`{d.audit_status}`): {d.recommendation.verdict} — "
                f"{d.recommendation.justification}"
            )
    else:
        lines.append("- None. All audited papers completed automated verification.")

    lines.extend(
        [
            "",
            "## 3. Conflicting Findings",
            *(
                [f"- {item}" for item in summary.conflicting_findings]
                or ["- No conflicting findings identified."]
            ),
            "",
            "## 4. Shared Data & Cohort Studies",
            *(
                [f"- {item}" for item in summary.shared_data_studies]
                or ["- No shared datasets or cohorts identified."]
            ),
            "",
            "## 5. Further Evidence Needed",
            *(
                [f"- {item}" for item in summary.further_evidence_needed]
                or ["- No additional cross-collection evidence gaps noted."]
            ),
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Automated Scientific Paper Audit System CLI"
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Input directory (either a multi-paper collection or a single paper folder).",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output directory for JSON/Markdown dossiers, collection summary, and metrics.",
    )
    args = parser.parse_args(argv)

    run_start = time.perf_counter()
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    client = GeminiAuditClient()

    paper_folders = discover_paper_folders(input_dir)
    total_papers = len(paper_folders)

    print(
        f"Discovered {total_papers} paper(s) in '{input_dir}'. "
        f"Starting parallel audit (max_workers=2)...",
        flush=True,
    )

    def _audit_worker(idx: int, paper_dir: Path) -> tuple[int, PaperDossier, bool]:
        paper_id = paper_dir.name
        print(f"[{idx}/{total_papers}] Auditing {paper_id}...", flush=True)
        failed = False
        try:
            has_any_pdf = any(
                p.is_file() and p.suffix.lower() == ".pdf"
                for p in paper_dir.rglob("*")
            )
            if not has_any_pdf:
                raise FileNotFoundError(f"No PDF manuscript found in {paper_id}")
            ingested = ingest_paper_folder(paper_dir)
            ingested["paper_dir"] = paper_dir
            if ingested.get("data_dir") is not None:
                print(
                    f"  [Ingest] Data/code artifacts detected for {paper_id}; sandbox verification enabled.",
                    flush=True,
                )
            dossier = audit_single_paper(ingested, client)
            dossier.audit_status = classify_dossier_execution_status(
                dossier, execution_failed=False
            )
        except Exception as exc:
            failed = True
            print(
                f"  [Fallback] Error auditing {paper_id} ({exc}); generating fallback dossier...",
                flush=True,
            )
            dossier = build_fallback_dossier(paper_id, str(exc))
            dossier.audit_status = classify_dossier_execution_status(
                dossier, execution_failed=True
            )

        json_out = output_dir / f"{paper_id}_dossier.json"
        md_out = output_dir / f"{paper_id}_dossier.md"
        json_out.write_text(
            dossier.model_dump_json(indent=2), encoding="utf-8"
        )
        md_out.write_text(
            render_dossier_markdown(dossier), encoding="utf-8"
        )
        print(
            f"[{idx}/{total_papers}] Saved {json_out.name} and {md_out.name} "
            f"(Recommendation: {dossier.recommendation.verdict})",
            flush=True,
        )
        return idx, dossier, failed

    ordered_results: list[tuple[int, PaperDossier, bool]] = []
    if total_papers > 0:
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(_audit_worker, idx, paper_dir)
                for idx, paper_dir in enumerate(paper_folders, start=1)
            ]
            for fut in as_completed(futures):
                ordered_results.append(fut.result())

    ordered_results.sort(key=lambda item: item[0])
    dossiers: list[PaperDossier] = [item[1] for item in ordered_results]
    completed_papers: list[str] = [
        d.paper_id for d in dossiers if d.audit_status == "completed"
    ]
    partially_completed_papers: list[str] = [
        d.paper_id for d in dossiers if d.audit_status == "partially_completed"
    ]
    failed_papers: list[str] = [
        d.paper_id for d in dossiers if d.audit_status == "failed"
    ]
    manual_review_required: list[str] = [
        d.paper_id
        for d in dossiers
        if d.audit_status in ("partially_completed", "failed")
    ]
    audit_status_counts: dict[str, int] = {
        "completed": len(completed_papers),
        "partially_completed": len(partially_completed_papers),
        "failed": len(failed_papers),
    }

    print(
        f"[Synthesis] Synthesizing cross-paper findings across {len(dossiers)} dossier(s)...",
        flush=True,
    )
    try:
        collection_summary = synthesize_collection(dossiers, client)
    except Exception as exc:
        print(
            f"  [Fallback] Cross-paper synthesis failed ({exc}); writing fallback summary...",
            flush=True,
        )
        collection_summary = CollectionSummary(
            conflicting_findings=[],
            shared_data_studies=[],
            further_evidence_needed=[
                f"Cross-paper synthesis fallback triggered due to error: {exc}"
            ],
        )

    summary_out = output_dir / "collection_summary.md"
    summary_out.write_text(
        render_collection_markdown(collection_summary, dossiers),
        encoding="utf-8",
    )

    wall_clock_seconds = round(max(0.0, time.perf_counter() - run_start), 6)
    telemetry_dict = client.telemetry.to_dict()
    num_papers = len(dossiers)
    avg_seconds_per_paper = (
        round(wall_clock_seconds / num_papers, 6) if num_papers > 0 else 0.0
    )
    avg_cost_per_paper_usd = (
        round(telemetry_dict["estimated_cost_usd"] / num_papers, 8)
        if num_papers > 0
        else 0.0
    )

    metrics_payload = {
        **telemetry_dict,
        "wall_clock_seconds": wall_clock_seconds,
        "papers_processed": num_papers,
        "avg_seconds_per_paper": avg_seconds_per_paper,
        "avg_cost_per_paper_usd": avg_cost_per_paper_usd,
        "audit_status_counts": audit_status_counts,
        "completed_papers": completed_papers,
        "partially_completed_papers": partially_completed_papers,
        "failed_papers": failed_papers,
        "manual_review_required": manual_review_required,
        "paper_ids": [d.paper_id for d in dossiers],
    }
    metrics_out = output_dir / "run_metrics.json"
    metrics_out.write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"[Complete] Saved {summary_out.name} and {metrics_out.name} in '{output_dir}'.",
        flush=True,
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
