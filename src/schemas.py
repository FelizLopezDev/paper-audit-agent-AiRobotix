"""Pydantic v2 data contracts for the Automated Scientific Paper Audit System."""

from typing import Literal
from pydantic import BaseModel, field_validator


class Citation(BaseModel):
    paper_id: str
    location_type: Literal[
        "section", "page", "figure", "table", "code_line", "data_row"
    ]
    source_file: str
    page_or_line: str
    quote: str


class ClaimItem(BaseModel):
    claim_id: int
    statement: str


class ClaimVerification(BaseModel):
    claim_id: int
    verdict: Literal[
        "Verified",
        "Contradicted",
        "Cannot be assessed",
    ]
    rationale: str
    citations: list[Citation]


class DataCodeCheck(BaseModel):
    verified: list[str]
    failed: list[str]
    not_run: list[str]


class ReportingGaps(BaseModel):
    documented_problems: list[str]
    missing_information: list[str]


class Recommendation(BaseModel):
    verdict: Literal["Accept", "Minor revision", "Major revision", "Reject"]
    confidence: Literal["High", "Medium", "Low"]
    justification: str


class PaperDossier(BaseModel):
    paper_id: str
    summary: str
    main_claims: list[ClaimItem]
    evidence_check: list[ClaimVerification]
    data_and_code_check: DataCodeCheck
    reporting_gaps: ReportingGaps
    questions_for_authors: list[str]
    recommendation: Recommendation
    audit_status: Literal["completed", "partially_completed", "failed"] = "completed"

    @field_validator("summary")
    @classmethod
    def validate_summary(cls, v: str) -> str:
        words = v.split()
        if len(words) > 150:
            return " ".join(words[:150])
        return v


class CollectionSummary(BaseModel):
    conflicting_findings: list[str]
    shared_data_studies: list[str]
    further_evidence_needed: list[str]
