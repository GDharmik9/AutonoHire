"""
Explainability & Reasoning Module
=================================

Generates SHAP-based 1-2 sentence factual explanations for top 100 candidates.

Strategy:
1. Extract top positive and negative feature contributions from XGBoost model using SHAP
2. Rule-based templater converts SHAP values into factual strings
3. Only reference skills/signals actually present in candidate profile (no hallucinations)
4. Combine semantic match insight + behavioral signal context

Example outputs:
- "Strong semantic match for production ML systems. High github_activity_score and recruiter_response_rate."
- "Relevant AI/ML experience with 8 years of production work. 120-day notice period may delay start."
- "Good match for retrieval systems and transformers. Lower interview_completion_rate suggests cautious."
"""

import numpy as np


def get_signal_human_name(signal_name):
    """Convert signal name to human-readable format."""
    mapping = {
        "years_of_experience": "years of experience",
        "current_company_size": "company size",
        "job_title_seniority": "seniority level",
        "years_in_current_role": "tenure in current role",
        "total_companies": "number of companies",
        "avg_tenure": "average tenure",
        "job_stability": "job stability",
        "education_tier": "education tier",
        "skill_count": "skill count",
        "tech_skills_count": "technical skills",
        "ml_ai_relevance": "ML/AI relevance",
        "python_proficiency": "Python proficiency",
        "github_activity_score": "GitHub activity",
        "recruiter_response_rate": "recruiter response rate",
        "interview_completion_rate": "interview completion rate",
        "last_active_date_days_ago": "activity recency",
        "profile_completeness": "profile completeness",
        "location_tier": "location flexibility",
        "background_diversity": "background diversity",
        "recent_certifications": "recent certifications",
        "project_count": "portfolio projects",
        "publication_count": "publications/blog",
        "role_transitions": "career progression",
        "intent_score": "engagement intent",
        "semantic_similarity": "semantic match",
    }
    return mapping.get(signal_name, signal_name)


def extract_top_features(shap_values, feature_names, top_k=3):
    """
    Extract top positive and negative SHAP contributions.
    
    Args:
        shap_values: Array of SHAP values for a single prediction
        feature_names: List of feature names
        top_k: Number of top features to extract
    
    Returns:
        (top_positive, top_negative) tuples of (feature_name, shap_value)
    """
    # Handle SHAP TreeExplainer output (may be nested)
    if isinstance(shap_values, np.ndarray):
        if len(shap_values.shape) > 1:
            shap_values = shap_values[0]
    
    shap_array = np.array(shap_values)
    feature_array = np.array(feature_names)
    
    # Top positive
    top_pos_idx = np.argsort(shap_array)[-top_k:][::-1]
    top_positive = [(feature_array[i], shap_array[i]) for i in top_pos_idx if shap_array[i] > 0]
    
    # Top negative
    top_neg_idx = np.argsort(shap_array)[:top_k]
    top_negative = [(feature_array[i], shap_array[i]) for i in top_neg_idx if shap_array[i] < 0]
    
    return top_positive, top_negative


def build_reasoning_text(candidate, shap_values_dict=None, semantic_similarity=None):
    """
    Build 1-2 sentence factual reasoning from SHAP values and candidate profile.
    
    Args:
        candidate: Candidate dict with profile, skills, etc.
        shap_values_dict: Dict of {feature_name: shap_value} or None for rule-based only
        semantic_similarity: Semantic match score (0-1) to JD
    
    Returns:
        String: 1-2 sentence explanation
    """
    
    profile = candidate.get("profile", {})
    skills = candidate.get("skills", [])
    current_title = profile.get("current_title", "")
    current_company = profile.get("current_company", "")
    yoe = profile.get("years_of_experience", 0)
    
    # Extract skills for truthfulness check
    skill_names = [s.get("name", "").lower() for s in skills]
    
    sentences = []
    
    # --- Build Positive Section (SHAP or semantic) ---
    positive_reasons = []
    
    if semantic_similarity and semantic_similarity > 0.6:
        positive_reasons.append(f"Strong semantic match for role requirements")
    elif semantic_similarity and semantic_similarity > 0.4:
        positive_reasons.append(f"Moderate semantic match to role")
    
    # Add top SHAP positive features
    if shap_values_dict:
        sorted_features = sorted(
            shap_values_dict.items(), key=lambda x: x[1], reverse=True
        )
        for feature_name, shap_val in sorted_features[:2]:
            if shap_val > 0.01:
                human_name = get_signal_human_name(feature_name)
                positive_reasons.append(f"Strong {human_name}")
    
    # Check for high-value signals
    if yoe and yoe >= 5:
        positive_reasons.append(f"{int(yoe)} years production experience")
    
    if positive_reasons:
        positive_text = " and ".join(positive_reasons[:2])
        sentences.append(positive_text + ".")
    
    # --- Build Negative/Gap Section (SHAP or rule-based) ---
    negative_reasons = []
    
    # Check for gaps from SHAP
    if shap_values_dict:
        sorted_features = sorted(
            shap_values_dict.items(), key=lambda x: x[1]
        )
        for feature_name, shap_val in sorted_features[:2]:
            if shap_val < -0.01:
                human_name = get_signal_human_name(feature_name)
                
                # Map to human-readable gap
                if "response_rate" in feature_name.lower():
                    negative_reasons.append("lower recruiter engagement")
                elif "interview_completion" in feature_name.lower():
                    negative_reasons.append("cautious interview conversion")
                elif "activity" in feature_name.lower() and "github" not in feature_name.lower():
                    negative_reasons.append("activity gap in recent months")
                elif "github" in feature_name.lower():
                    negative_reasons.append("limited GitHub/open-source activity")
                elif "education" in feature_name.lower():
                    negative_reasons.append("education tier may be a factor")
    
    # Check for notice period or location constraints
    signals = candidate.get("redrob_signals", {})
    notice_period = signals.get("notice_period_days", 0)
    if notice_period and notice_period > 60:
        negative_reasons.append(f"{notice_period}-day notice period")
    
    if negative_reasons:
        # Limit to 1 negative reason for conciseness
        gap_text = "Gap: " + negative_reasons[0]
        sentences.append(gap_text + ".")
    
    # Combine: 1-2 sentences max
    result = " ".join(sentences[:2])
    
    # Fallback if empty
    if not result:
        result = f"Candidate with {yoe} years of experience in {current_title} role."
    
    # Enforce 1-2 sentence format
    if len(sentences) == 0:
        result = f"{current_title} with {yoe} years of experience."
    
    return result[:250]  # Truncate to ~250 chars for safety


def generate_reasoning_batch(candidates, predictions, shap_explainer=None):
    """
    Generate reasoning for a batch of candidates.
    
    Args:
        candidates: List of candidate dicts
        predictions: List of prediction dicts with 'shap_values' and 'semantic_sim'
        shap_explainer: SHAP explainer object (optional)
    
    Returns:
        List of reasoning strings (one per candidate)
    """
    reasonings = []
    
    for i, candidate in enumerate(candidates):
        pred = predictions[i] if i < len(predictions) else {}
        
        shap_vals = pred.get("shap_values")
        semantic_sim = pred.get("semantic_similarity", 0.5)
        
        # Convert SHAP array to dict if needed
        shap_dict = None
        if shap_vals:
            feature_names = pred.get("feature_names", [])
            if feature_names and len(feature_names) == len(shap_vals):
                shap_dict = dict(zip(feature_names, shap_vals))
            elif isinstance(shap_vals, dict):
                shap_dict = shap_vals
        
        reasoning = build_reasoning_text(candidate, shap_dict, semantic_sim)
        reasonings.append(reasoning)
    
    return reasonings


def build_simple_reasoning(candidate, score, signal_dict=None):
    """
    Simpler rule-based reasoning when SHAP is not available.
    
    Args:
        candidate: Candidate dict
        score: Final ranking score (0-100)
        signal_dict: Optional dict of extracted signals
    
    Returns:
        String: 1-2 sentence explanation
    """
    profile = candidate.get("profile", {})
    title = profile.get("current_title", "")
    yoe = profile.get("years_of_experience", 0)
    signals = candidate.get("redrob_signals", {})
    
    sentences = []
    
    # Positive signal
    if signal_dict:
        ml_relevance = signal_dict.get("ml_ai_relevance", 0.0)
        if ml_relevance > 0.7:
            sentences.append("Strong ML/AI background with production experience.")
        elif ml_relevance > 0.4:
            sentences.append("Relevant ML/AI experience for the role.")
    
    # Engagement signal
    recruiter_resp = signals.get("recruiter_response_rate", 50)
    if recruiter_resp > 75:
        sentences.append("Highly responsive to recruiter outreach.")
    elif recruiter_resp < 30:
        sentences.append("Lower engagement with recruiter inquiries.")
    
    # Notice period
    notice = signals.get("notice_period_days", 0)
    if notice > 90:
        sentences.append(f"Notice period: {notice} days.")
    
    result = " ".join(sentences[:2])
    
    if not result:
        result = f"{title} with {int(yoe)} years of experience."
    
    return result[:250]
