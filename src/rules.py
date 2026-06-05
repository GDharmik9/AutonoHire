"""
Honeypot & Constraint Filter Module
====================================

Detects impossible or low-quality candidate profiles that disqualify from top 100.

Honeypot Detection Strategy:
- Hard filter 1: experience_years > company founded date (impossible career)
- Hard filter 2: Expert skills with 0 years_used (claimed expertise without practice)
- Hard filter 3: Pure research background for Senior AI Engineer (no production)
- Hard filter 4: Consulting-only career without product company experience

Goal: Flag candidates likely to be honeypots; aim to keep <10% in final top 100.
"""

from datetime import datetime


def get_company_age_years(company_founded_year):
    """Calculate company age in years from founding year."""
    if not company_founded_year:
        return None
    current_year = datetime.now().year
    return current_year - company_founded_year


def honeypot_experience_check(candidate):
    """
    Flag if candidate's claimed experience exceeds company age.
    
    Example: "8 years at StartupXYZ" but company founded 3 years ago = honeypot.
    """
    try:
        total_exp = candidate.get("profile", {}).get("years_of_experience", 0)
        if not total_exp or total_exp <= 0:
            return False, None
        
        career = candidate.get("career_history", [])
        for job in career:
            if job.get("is_current"):
                company = job.get("company", "")
                founded_year = job.get("company_founded_year")
                duration_months = job.get("duration_months", 0)
                
                if founded_year and duration_months:
                    company_age = get_company_age_years(founded_year)
                    years_at_company = duration_months / 12.0
                    
                    if years_at_company > company_age:
                        return True, f"Duration at {company} ({years_at_company:.1f}y) exceeds company age ({company_age}y)"
        
        return False, None
    except Exception as e:
        return False, None


def honeypot_expertise_check(candidate):
    """
    Flag if candidate claims expert skills with 0 years of experience in that skill.
    """
    try:
        skills = candidate.get("skills", [])
        for skill in skills:
            level = skill.get("proficiency_level", "").lower()
            years_used = skill.get("years_used", 0)
            
            if level in ["expert", "senior"] and years_used == 0:
                skill_name = skill.get("name", "unknown")
                return True, f"Expert skill '{skill_name}' claimed with 0 years of use"
        
        return False, None
    except Exception as e:
        return False, None


def senior_ai_engineer_constraints(candidate):
    """
    Senior AI Engineer specific constraints: must have production experience, not pure research.
    """
    try:
        background_type = candidate.get("profile", {}).get("background_type", "").lower()
        current_industry = candidate.get("profile", {}).get("current_industry", "").lower()
        summary = candidate.get("profile", {}).get("summary", "").lower()
        
        # Flag pure research with no production experience
        if "research" in background_type and "academic" in background_type:
            has_production_exp = False
            for job in candidate.get("career_history", []):
                industry = job.get("industry", "").lower()
                title = job.get("title", "").lower()
                desc = job.get("description", "").lower()
                
                if not any(x in industry for x in ["university", "research", "academia", "nonprofit"]):
                    if any(x in title + " " + desc for x in ["engineer", "ml", "ai", "data", "product"]):
                        has_production_exp = True
                        break
            
            if not has_production_exp:
                return True, "Pure research background without production AI/ML experience"
        
        # Flag consulting-only with no product company history
        all_consulting = all(
            job.get("industry", "").lower() in ["consulting", "professional services"]
            for job in candidate.get("career_history", [])
        )
        if all_consulting and len(candidate.get("career_history", [])) > 0:
            return True, "Consulting-only career; no product company AI/ML experience"
        
        return False, None
    except Exception as e:
        return False, None


def apply_honeypot_filter(candidate, verbose=False):
    """
    Apply all honeypot checks. Return (is_honeypot: bool, reason: str).
    """
    checks = [
        ("Experience Check", honeypot_experience_check(candidate)),
        ("Expertise Check", honeypot_expertise_check(candidate)),
        ("Senior AI Engineer Constraints", senior_ai_engineer_constraints(candidate)),
    ]
    
    for check_name, (is_honeypot, reason) in checks:
        if is_honeypot:
            if verbose:
                print(f"HONEYPOT FLAGGED: {candidate.get('candidate_id')} - {check_name}: {reason}")
            return True, reason
    
    return False, None


def filter_honeypot_batch(candidates):
    """
    Filter a batch of candidates, returning clean candidates and honeypot count.
    
    Args:
        candidates: List of candidate dicts
    
    Returns:
        (clean_candidates, honeypot_count, honeypot_ids)
    """
    clean = []
    honeypots = []
    
    for cand in candidates:
        is_honeypot, reason = apply_honeypot_filter(cand)
        if is_honeypot:
            honeypots.append({
                "candidate_id": cand.get("candidate_id"),
                "reason": reason
            })
        else:
            clean.append(cand)
    
    return clean, len(honeypots), [h["candidate_id"] for h in honeypots]
