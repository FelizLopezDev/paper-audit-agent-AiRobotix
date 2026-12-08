"""Cross-paper scientific synthesis across audited PaperDossier outputs."""

import json

from src.gemini_client import GeminiAuditClient
from src.schemas import CollectionSummary, PaperDossier

SYNTHESIZER_SYSTEM_INSTRUCTION = (
    "You are a senior scientific meta-auditor synthesizing findings across an audited collection of "
    "scientific papers.\n"
    "STRICT RULES:\n"
    "1. Rely EXCLUSIVELY on the provided audited PaperDossier JSON records. Do not use external knowledge, "
    "training memory, or third-party reviews.\n"
    "2. Populate conflicting_findings with specific contradictions, methodological tensions, or incompatible "
    "results across papers in the collection (reference exact paper_id values).\n"
    "3. Populate shared_data_studies with papers sharing cohorts, datasets, biomarkers, or overlapping study "
    "populations (reference exact paper_id values).\n"
    "4. Populate further_evidence_needed with concrete replication, validation, data-availability, or "
    "statistical requirements needed across the collection."
)


def synthesize_collection(
    dossiers: list[PaperDossier], client: GeminiAuditClient
) -> CollectionSummary:
    """Synthesize cross-paper conflicts, shared datasets/cohorts, and evidence gaps using reasoning tier."""
    if not dossiers:
        return CollectionSummary(
            conflicting_findings=[],
            shared_data_studies=[],
            further_evidence_needed=[],
        )

    serialized_dossiers = json.dumps(
        [d.model_dump() for d in dossiers], indent=2, ensure_ascii=False
    )
    prompt = (
        f"Synthesize cross-paper audit findings across the following {len(dossiers)} audited PaperDossier "
        f"records:\n\n{serialized_dossiers}"
    )

    return client.generate_structured(
        prompt=prompt,
        system_instruction=SYNTHESIZER_SYSTEM_INSTRUCTION,
        response_schema=CollectionSummary,
        tier="reasoning",
    )
