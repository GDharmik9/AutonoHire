"""
Behavioral Signal Extraction Module
===================================

Extracts 23 behavioral signals and Intent Score from candidate profile.

Core Signals:
1. years_of_experience: Total career experience
2. current_company_size: Size of current employer
3. job_title_seniority: Extracted seniority level
4. years_in_current_role: Duration in current position
5. total_companies: Number of companies worked at
6. avg_tenure: Average duration per job
7. job_stability: Variance in job durations
8. education_tier: University tier (1-3)
9. skill_count: Total number of claimed skills
10. tech_skills_count: Technical skills only
11. ml_ai_relevance: Match to ML/AI keywords
12. python_proficiency: Python experience
13. github_activity_score: GitHub engagement (0-100)
14. recruiter_response_rate: Response to recruiter (0-100)
15. interview_completion_rate: Interview conversion (0-100)
16. last_active_date_days_ago: Days since last activity
17. profile_completeness: % of profile fields filled
18. location_tier: Geographic preference (remote vs onsite)
19. background_diversity: # of different industries
20. recent_certifications: Count of recent certs
21. project_count: Hackathon/portfolio projects
22. publication_count: Papers, blogs, publications
23. role_transitions: Career progression indicators

Intent Score (Composite):
- Heavy weight: last_active_date, recruiter_response_rate, interview_completion_rate, github_activity_score
- Penalizes stale candidates even with good skill matches
"""

from datetime import datetime
import re


def extract_seniority_from_title(title):
    """Extract seniority level (0-1 scale) from job title."""
    if not title:
        return 0.5
    
    title_lower = title.lower()
    
    senior_keywords = ["senior", "principal", "lead", "staff", "director", "vp", "head", "architect"]
    junior_keywords = ["junior", "entry", "graduate", "intern", "associate"]
    
    if any(kw in title_lower for kw in senior_keywords):
        return 0.8
    elif any(kw in title_lower for kw in junior_keywords):
        return 0.3
    else:
        return 0.5  # mid-level


def extract_ml_ai_relevance(candidate):
    """Score ML/AI relevance (0-1) based on skills, titles, education."""
    score = 0.0
    count = 0
    
    # Check skills
    skills = candidate.get("skills", [])
    ml_keywords = ["machine learning", "ml", "ai", "artificial intelligence", "deep learning", 
                   "nlp", "cv", "computer vision", "neural network", "tensorflow", "pytorch", 
                   "transformers", "llm", "rag", "embeddings"]
    
    for skill in skills:
        skill_name = skill.get("name", "").lower()
        if any(kw in skill_name for kw in ml_keywords):
            score += 1.0
            count += 1
    
    # Check titles
    for job in candidate.get("career_history", []):
        title = job.get("title", "").lower()
        if any(kw in title for kw in ["ml", "ai", "data scientist", "engineer"]):
            score += 0.5
            count += 1
    
    # Check summary
    summary = candidate.get("profile", {}).get("summary", "").lower()
    ml_mentions = sum(summary.count(kw) for kw in ml_keywords)
    score += min(ml_mentions * 0.3, 2.0)
    
    if count == 0:
        return 0.0
    
    return min(score / max(count, 1.0), 1.0)


def extract_github_activity_score(candidate):
    """
    Extract GitHub activity score (0-100).
    Fallback: If not available, estimate from career data.
    """
    signals = candidate.get("redrob_signals", {})
    github_score = signals.get("github_activity_score", None)
    
    if github_score is not None:
        return float(github_score)
    
    # Fallback: estimate from profile
    score = 50.0  # baseline
    
    summary = candidate.get("profile", {}).get("summary", "").lower()
    if "github" in summary or "open source" in summary:
        score += 20
    if "kaggle" in summary or "competition" in summary:
        score += 15
    if "side project" in summary or "personal project" in summary:
        score += 10
    
    return min(score, 100.0)


def extract_days_since_last_activity(candidate):
    """Days since candidate was last active (lower is better)."""
    signals = candidate.get("redrob_signals", {})
    last_active = signals.get("last_active_date")
    
    if last_active:
        try:
            last_date = datetime.fromisoformat(last_active.replace('Z', '+00:00'))
            now = datetime.now(last_date.tzinfo) if last_date.tzinfo else datetime.now()
            delta = (now - last_date).days
            return max(0, delta)
        except:
            return 180  # default penalty
    
    # Fallback: use last job end date
    for job in candidate.get("career_history", []):
        if not job.get("is_current"):
            try:
                end_date = datetime.fromisoformat(job.get("end_date", ""))
                delta = (datetime.now() - end_date).days
                return min(delta, 1000)
            except:
                pass
    
    return 180


def extract_recruiter_response_rate(candidate):
    """Recruiter response rate (0-100)."""
    signals = candidate.get("redrob_signals", {})
    return float(signals.get("recruiter_response_rate", 50.0))


def extract_interview_completion_rate(candidate):
    """Interview completion / conversion rate (0-100)."""
    signals = candidate.get("redrob_signals", {})
    return float(signals.get("interview_completion_rate", 50.0))


def calculate_intent_score(signals_dict):
    """
    Composite Intent Score (0-100).
    
    Heavy weight to engagement signals:
    - last_active_date (staleness penalty)
    - recruiter_response_rate
    - interview_completion_rate
    - github_activity_score
    
    A perfect skill match with 5% recruiter response = low intent.
    """
    last_active_days = signals_dict.get("last_active_date_days_ago", 180)
    recruiter_response = signals_dict.get("recruiter_response_rate", 50.0)
    interview_completion = signals_dict.get("interview_completion_rate", 50.0)
    github_activity = signals_dict.get("github_activity_score", 50.0)
    
    # Staleness penalty: decay over time (halflife ~90 days)
    staleness_factor = max(0.0, 100.0 - (last_active_days / 2.0))
    
    # Composite: 40% recruiter + 30% interview + 20% github + 10% staleness
    intent = (
        recruiter_response * 0.40 +
        interview_completion * 0.30 +
        github_activity * 0.20 +
        staleness_factor * 0.10
    )
    
    return max(0.0, min(intent, 100.0))


def extract_all_signals(candidate):
    """
    Extract all 23 behavioral signals from a candidate.
    
    Returns dict with all signal names and values.
    """
    profile = candidate.get("profile", {})
    career = candidate.get("career_history", [])
    education = candidate.get("education", [])
    skills = candidate.get("skills", [])
    
    # 1. years_of_experience
    yoe = float(profile.get("years_of_experience", 0.0))
    
    # 2. current_company_size
    company_size_str = profile.get("current_company_size", "unknown").lower()
    size_map = {
        "1-10": 0, "11-50": 1, "51-200": 2, "201-500": 3, 
        "501-1000": 4, "1001-5000": 5, "5001-10000": 6, "10001+": 7
    }
    company_size = float(size_map.get(company_size_str, 2))
    
    # 3. job_title_seniority (0-1)
    seniority = extract_seniority_from_title(profile.get("current_title", ""))
    
    # 4. years_in_current_role
    current_job = next((j for j in career if j.get("is_current")), None)
    years_current = float(current_job.get("duration_months", 0) / 12.0) if current_job else 0.0
    
    # 5. total_companies
    total_companies = len(career)
    
    # 6. avg_tenure (months -> years)
    avg_tenure = float(sum(j.get("duration_months", 0) for j in career) / max(len(career), 1) / 12.0)
    
    # 7. job_stability (lower variance = higher stability)
    if len(career) > 1:
        durations = [j.get("duration_months", 0) for j in career]
        mean_dur = sum(durations) / len(durations)
        variance = sum((d - mean_dur) ** 2 for d in durations) / len(durations)
        stability = 100.0 / (1.0 + (variance / 100.0))  # 0-100
    else:
        stability = 50.0
    
    # 8. education_tier (1-3, with 1=top tier)
    edu_tier_map = {"tier_1": 1, "tier_2": 2, "tier_3": 3}
    edu_tier = 3  # default
    for edu in education:
        tier_str = edu.get("tier", "tier_3").lower()
        edu_tier = min(edu_tier, edu_tier_map.get(tier_str, 3))
    
    # 9. skill_count
    skill_count = len(skills)
    
    # 10. tech_skills_count
    tech_keywords = ["python", "java", "c++", "javascript", "sql", "spark", "tensorflow", 
                     "pytorch", "aws", "gcp", "azure", "docker", "kubernetes", "git", "react", "node"]
    tech_skills = sum(1 for s in skills if any(kw in s.get("name", "").lower() for kw in tech_keywords))
    
    # 11. ml_ai_relevance (0-1)
    ml_relevance = extract_ml_ai_relevance(candidate)
    
    # 12. python_proficiency (0-1)
    python_skills = [s for s in skills if "python" in s.get("name", "").lower()]
    python_prof = max([s.get("years_used", 0) / 10.0 for s in python_skills], default=0.0)
    python_prof = min(python_prof, 1.0)
    
    # 13. github_activity_score (0-100)
    github_activity = extract_github_activity_score(candidate)
    
    # 14. recruiter_response_rate (0-100)
    recruiter_response = extract_recruiter_response_rate(candidate)
    
    # 15. interview_completion_rate (0-100)
    interview_completion = extract_interview_completion_rate(candidate)
    
    # 16. last_active_date_days_ago
    last_active_days = extract_days_since_last_activity(candidate)
    
    # 17. profile_completeness (0-1)
    required_fields = ["profile", "career_history", "education", "skills"]
    complete = sum(1 for f in required_fields if candidate.get(f))
    profile_complete = float(complete) / len(required_fields)
    
    # 18. location_tier (0-1: prefer remote)
    location = profile.get("location", "").lower()
    remote_preference = float("remote" in location or "anywhere" in location)
    
    # 19. background_diversity
    industries = set()
    for job in career:
        if job.get("industry"):
            industries.add(job.get("industry"))
    background_diversity = float(len(industries))
    
    # 20. recent_certifications
    certs = candidate.get("redrob_signals", {}).get("certifications_count", 0)
    
    # 21. project_count
    projects = candidate.get("redrob_signals", {}).get("portfolio_projects_count", 0)
    
    # 22. publication_count
    pubs = candidate.get("redrob_signals", {}).get("publications_count", 0)
    
    # 23. role_transitions (career progression)
    transitions = 0
    prev_seniority = None
    for job in career:
        seniority = extract_seniority_from_title(job.get("title", ""))
        if prev_seniority and seniority > prev_seniority:
            transitions += 1
        prev_seniority = seniority
    
    signals_dict = {
        "years_of_experience": yoe,
        "current_company_size": company_size,
        "job_title_seniority": seniority,
        "years_in_current_role": years_current,
        "total_companies": float(total_companies),
        "avg_tenure": avg_tenure,
        "job_stability": stability,
        "education_tier": float(edu_tier),
        "skill_count": float(skill_count),
        "tech_skills_count": float(tech_skills),
        "ml_ai_relevance": ml_relevance,
        "python_proficiency": python_prof,
        "github_activity_score": github_activity,
        "recruiter_response_rate": recruiter_response,
        "interview_completion_rate": interview_completion,
        "last_active_date_days_ago": float(last_active_days),
        "profile_completeness": profile_complete,
        "location_tier": remote_preference,
        "background_diversity": background_diversity,
        "recent_certifications": float(certs),
        "project_count": float(projects),
        "publication_count": float(pubs),
        "role_transitions": float(transitions),
    }
    
    # Add Intent Score
    signals_dict["intent_score"] = calculate_intent_score(signals_dict)
    
    return signals_dict
