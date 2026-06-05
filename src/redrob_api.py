"""Mock Redrob API helpers for local development.

These functions simulate the behavior of the Redrob 2B parsing model and the
Llama-Redrob 70B reasoning model so the LangGraph workflow can be executed
without real credentials.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

from .state import CandidateProfile, ParsedJD


def mock_redrob_2b_parse_jd(raw_jd: str) -> ParsedJD:
    """Simulate a structured JD extraction call.

    The parser is intentionally heuristic-driven so it remains deterministic and
    easy to understand during early-stage prototyping.
    """

    text = raw_jd.lower()

    must_haves: List[str] = []
    nice_to_haves: List[str] = []

    keyword_map = {
        "python": "Python",
        "langgraph": "LangGraph",
        "faiss": "FAISS",
        "pgvector": "pgvector",
        "xgboost": "XGBoost",
        "shap": "SHAP",
        "machine learning": "Machine Learning",
        "nlp": "NLP",
        "vector search": "Vector Search",
        "postgres": "PostgreSQL",
        "sql": "SQL",
        "llm": "LLM integration",
        "api": "API integration",
    }

    for needle, label in keyword_map.items():
        if needle in text:
            must_haves.append(label)

    if "nice" in text or "preferred" in text or "bonus" in text:
        nice_to_haves.extend(["Cloud deployment", "Data visualization", "Experiment tracking"])

    years_match = re.search(r"(\d+)\+?\s*(?:years?|yrs?)", text)
    experience_years = years_match.group(1) if years_match else "2+"

    if any(token in text for token in ["senior", "staff", "lead", "principal"]):
        seniority = "Senior"
    elif any(token in text for token in ["mid", "intermediate"]):
        seniority = "Mid"
    else:
        seniority = "Entry to Mid"

    if any(token in text for token in ["data scientist", "machine learning", "ml", "ai"]):
        domain = "AI/ML"
    elif any(token in text for token in ["backend", "platform", "infra"]):
        domain = "Backend / Platform"
    else:
        domain = "General Engineering"

    role_summary = raw_jd.strip().splitlines()[0][:140] if raw_jd.strip() else "AutonoHire role summary"

    return {
        "role_summary": role_summary,
        "must_haves": sorted(set(must_haves)),
        "nice_to_haves": sorted(set(nice_to_haves)),
        "experience_years": experience_years,
        "seniority": seniority,
        "domain": domain,
        "raw_text": raw_jd,
    }


def mock_llama_redrob_70b_score_signals(candidate: CandidateProfile, parsed_jd: ParsedJD) -> Dict[str, Any]:
    """Simulate Llama-Redrob 70B-generated behavioral and intent signals."""

    candidate_text = " ".join(
        [
            candidate.get("headline", ""),
            candidate.get("experience_text", ""),
            candidate.get("education_text", ""),
            " ".join(candidate.get("skills", [])),
        ]
    ).lower()
    jd_text = " ".join(
        [
            parsed_jd.get("role_summary", ""),
            " ".join(parsed_jd.get("must_haves", [])),
            " ".join(parsed_jd.get("nice_to_haves", [])),
        ]
    ).lower()

    overlap_tokens = set(candidate_text.split()) & set(jd_text.split())
    overlap_ratio = min(1.0, len(overlap_tokens) / max(8, len(set(jd_text.split()))))

    intent_signal = round(0.55 + 0.4 * overlap_ratio, 3)
    psychometric_signal = round(0.50 + 0.35 * min(1.0, len(candidate.get("skills", [])) / 8), 3)

    reasoning = (
        f"{candidate.get('name', 'The candidate')} aligns with the JD through overlapping skills and role context. "
        f"The profile also suggests solid learning agility and hiring intent based on the breadth of evidence available."
    )

    return {
        "intent_signal": intent_signal,
        "psychometric_signal": psychometric_signal,
        "reasoning": reasoning,
    }


def mock_llama_redrob_70b_write_justification(
    candidate: CandidateProfile,
    parsed_jd: ParsedJD,
    shap_values: Dict[str, float],
) -> str:
    """Generate a short, human-readable explanation for the candidate score."""

    positive_features = [feature for feature, value in sorted(shap_values.items(), key=lambda item: item[1], reverse=True) if value > 0][:2]
    negative_features = [feature for feature, value in sorted(shap_values.items(), key=lambda item: item[1]) if value < 0][:1]

    pos_text = ", ".join(positive_features) if positive_features else "the core profile signals"
    neg_text = ", ".join(negative_features) if negative_features else "no major gaps"

    return (
        f"{candidate.get('name', 'This candidate')} ranks well because {pos_text} strongly match the JD themes around {parsed_jd.get('domain', 'the role')}. "
        f"The main watchout is {neg_text}, which is manageable for a targeted outreach conversation."
    )


def mock_llama_redrob_70b_generate_outreach(
    candidate: CandidateProfile,
    parsed_jd: ParsedJD,
    match_score: float,
    gaps: List[str],
) -> Dict[str, str]:
    """Create a personalized outreach email for a candidate."""

    candidate_name = candidate.get("name", "there")
    role_summary = parsed_jd.get("role_summary", "this opportunity")
    gap_text = ", ".join(gaps) if gaps else "a few tailoring points"

    subject = f"Excited to connect about {role_summary[:55]}"
    body = (
        f"Hi {candidate_name},\n\n"
        f"I came across your profile and was impressed by how closely your background matches our role focused on {parsed_jd.get('domain', 'AI/ML')}. "
        f"Your current score in our scouting pipeline is {match_score:.1f}/100, with standout strength in the areas we care about most.\n\n"
        f"We would love to explore a conversation, especially because your profile shows strong alignment and only needs light calibration around {gap_text}. "
        f"If you are open to it, I would be happy to share more details and see whether this is a fit.\n\n"
        f"Best regards,\nAutonoHire Talent Scout"
    )

    return {"subject": subject, "body": body}
