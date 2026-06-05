"""Typed state definitions for the AutonoHire LangGraph workflow.

The state is intentionally permissive (`total=False`) so each node can add the
fields it owns without forcing every intermediate value to exist upfront.
This makes the graph easy to prototype and extend as the workflow matures.
"""

from __future__ import annotations

from typing import Any, Dict, List, TypedDict


class ParsedJD(TypedDict, total=False):
    """Structured output produced by the JD parsing node."""

    role_summary: str
    must_haves: List[str]
    nice_to_haves: List[str]
    experience_years: str
    seniority: str
    domain: str
    raw_text: str


class CandidateProfile(TypedDict, total=False):
    """Candidate record passed between retrieval, ranking, and outreach steps."""

    candidate_id: str
    name: str
    headline: str
    location: str
    experience_text: str
    education_text: str
    skills: List[str]
    semantic_similarity: float
    technical_fit: float
    intent_signal: float
    psychometric_signal: float
    match_score: float
    faiss_score: float
    reasoning: str
    score_breakdown: Dict[str, float]
    shap_values: Dict[str, float]
    outreach_email: str


class ExplanationRecord(TypedDict, total=False):
    """Human-readable explanation generated for a ranked candidate."""

    candidate_id: str
    candidate_name: str
    ranked_position: int
    justification: str
    shap_values: Dict[str, float]


class OutreachRecord(TypedDict, total=False):
    """Personalized outreach message generated for a candidate."""

    candidate_id: str
    candidate_name: str
    email_subject: str
    email_body: str


class AutonoHireState(TypedDict, total=False):
    """LangGraph state shared across the AutonoHire workflow."""

    raw_jd: str
    parsed_jd: ParsedJD
    candidate_pool: List[CandidateProfile]
    retrieved_candidates: List[CandidateProfile]
    ranked_candidates: List[CandidateProfile]
    explanations: List[ExplanationRecord]
    outreach_emails: List[OutreachRecord]
    metadata: Dict[str, Any]
    error_messages: List[str]
