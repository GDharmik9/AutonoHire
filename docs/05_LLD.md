# AutonoHire - Low-Level Logical Design (LLD)

## 1. Function Signatures

### precompute.py

\\\python
def parse_candidates(jsonl_path: str) -> List[Dict[str, Any]]:
    """Load candidates from JSONL file.
    
    Args:
        jsonl_path: Path to candidates.jsonl
        
    Returns:
        List of candidate dicts with keys: id, name, experience, skills, etc.
    """
    # Open file, read line-by-line JSON, return list

def generate_embeddings(
    candidates: List[Dict],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
) -> np.ndarray:
    """Generate 384-dim embeddings for all candidates.
    
    Args:
        candidates: List of candidate dicts
        model_name: Hugging Face model ID
        
    Returns:
        np.ndarray of shape (num_candidates, 384)
        
    Raises:
        RuntimeError: If batch_size=256 fails, retry with batch_size=64
    """
    # Try batch_size=256; except: batch_size=64

def vectorized_similarity_scoring(
    embeddings: np.ndarray,
    jd_embedding: np.ndarray
) -> np.ndarray:
    """Compute cosine similarity between all candidates and JD.
    
    Args:
        embeddings: (num_candidates, 384) matrix
        jd_embedding: (384,) JD vector
        
    Returns:
        (num_candidates,) similarity scores ? [0, 1]
    """
    # Use np.dot(embeddings, jd_embedding) / (||embeddings|| * ||jd||)

def prepare_training_data(
    candidates: List[Dict],
    embeddings: np.ndarray,
    semantic_similarities: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract 23 features and construct labels.
    
    Args:
        candidates: Candidate list
        embeddings: (100K, 384) embeddings
        semantic_similarities: (100K,) JD match scores
        
    Returns:
        features: (num_candidates, 23) float array
        targets: (num_candidates,) behavioral labels [0, 1]
    """
    # Extract 23 features per candidate
    # Construct targets from engagement proxies

def train_xgboost_model(
    features: np.ndarray,
    targets: np.ndarray
) -> xgb.Booster:
    """Train XGBoost ranking model.
    
    Args:
        features: (num_candidates, 23) training matrix
        targets: (num_candidates,) labels
        
    Returns:
        Trained XGBoost Booster object
    """
    # dtrain = xgb.DMatrix(features, targets)
    # booster = xgb.train(..., dtrain, num_boost_round=50)
    # return booster

def save_embeddings_checkpoint(embeddings: np.ndarray, path: str) -> None:
    """Save embeddings checkpoint.
    
    Args:
        embeddings: (100K, 384) array
        path: artifacts/embeddings.npy
    """
    # np.save(path, embeddings)

\\\

### rank.py

\\\python
def load_artifacts() -> Tuple[np.ndarray, xgb.Booster, faiss.Index, Dict]:
    """Load Phase 1 artifacts.
    
    Returns:
        (embeddings, model, faiss_index, metadata)
        
    Raises:
        FileNotFoundError: If any artifact missing
    """
    # Load 6 artifact files from artifacts/

def score_candidates(
    candidates: List[Dict],
    features: np.ndarray,
    model: xgb.Booster
) -> np.ndarray:
    """Score all candidates with XGBoost.
    
    Args:
        candidates: List of 100K candidates
        features: (100K, 23) feature matrix
        model: Trained XGBoost Booster
        
    Returns:
        (100K,) scores ? [0, 1]
    """
    # dtest = xgb.DMatrix(features)
    # scores = model.predict(dtest)
    # return scores

def filter_honeypots(
    candidates: List[Dict],
    scores: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply honeypot filters.
    
    Args:
        candidates: Candidate list
        scores: XGBoost scores
        
    Returns:
        (filtered_indices, filtered_scores) where filtered_indices are
        indices of non-honeypot candidates
    """
    # For each candidate:
    #   if is_honeypot(candidate): skip
    #   else: keep
    # return indices, scores

def apply_tiebreaker(
    candidates: List[Dict],
    scores: np.ndarray,
    indices: np.ndarray
) -> np.ndarray:
    """Apply deterministic tiebreaker.
    
    Args:
        candidates: Candidate list
        scores: Filtered scores
        indices: Filtered indices
        
    Returns:
        indices sorted by (score DESC, recruiter_response DESC, candidate_id ASC)
    """
    # Create structured array with (score, response_rate, candidate_id)
    # np.argsort with multiple keys

def generate_csv_output(
    candidates: List[Dict],
    top_100_indices: np.ndarray,
    top_100_scores: np.ndarray,
    model: xgb.Booster,
    features: np.ndarray
) -> str:
    """Generate CSV string for output.
    
    Args:
        candidates: Full candidate list
        top_100_indices: Indices of top 100 (after filtering & tiebreaking)
        top_100_scores: Corresponding scores
        model: XGBoost model (for SHAP)
        features: (100K, 23) feature matrix
        
    Returns:
        CSV string with header + 100 rows
    """
    # For each of top 100:
    #   1. Get candidate_id
    #   2. Get rank (1-100)
    #   3. Get score
    #   4. Compute SHAP ? extract reasoning
    #   5. Format row
    # return "\n".join(header + rows)

\\\

### rules.py

\\\python
def is_honeypot(candidate: Dict) -> bool:
    """Check if candidate is honeypot.
    
    Args:
        candidate: Candidate dict with experience, skills, background
        
    Returns:
        True if honeypot (violates hard filter), False otherwise
    """
    # Check Rule 1: experience_years > company_age + 2
    # Check Rule 2: expert skills with 0 years_used
    # Check Rule 3: pure research, no production
    # Check Rule 4: consulting-only, no product company
    # return any rule violated

def validate_experience(candidate: Dict) -> bool:
    """Check if experience profile is valid.
    
    Args:
        candidate: Candidate dict
        
    Returns:
        False if any experience entry violates rule
    """
    # For each experience:
    #   if years_at_company > company_founded_years + 2:
    #     return False
    # return True

\\\

### features.py

\\\python
def extract_signals(
    candidates: List[Dict],
    embeddings: np.ndarray,
    semantic_similarities: np.ndarray
) -> np.ndarray:
    """Extract 23 behavioral signals.
    
    Args:
        candidates: Candidate list
        embeddings: (100K, 384) embeddings
        semantic_similarities: (100K,) JD match scores
        
    Returns:
        (100K, 23) feature matrix, normalized to [0, 1] where applicable
    """
    # For each candidate:
    #   Extract 23 features:
    #   [semantic_match, years_relevant, skill_count, ..., activity, intent]
    # return (100K, 23)

def compute_intent_score(candidate: Dict) -> float:
    """Compute composite intent score.
    
    Args:
        candidate: Candidate dict with last_active, recruiter_response_rate, etc.
        
    Returns:
        Intent score ? [0, 1], weighted average of engagement proxies
    """
    # last_active_days = days since last activity
    # intent = 0.4 * last_active_recency
    #        + 0.3 * recruiter_response_rate
    #        + 0.2 * interview_completion_rate
    #        + 0.1 * github_activity
    # return intent

\\\

### explainability.py

\\\python
def compute_shap_values(
    model: xgb.Booster,
    features: np.ndarray,
    top_100_indices: np.ndarray
) -> np.ndarray:
    """Compute SHAP values for top 100 candidates.
    
    Args:
        model: Trained XGBoost Booster
        features: (100K, 23) feature matrix
        top_100_indices: Indices of top 100 candidates
        
    Returns:
        (100, 23) SHAP value matrix
    """
    # explainer = shap.TreeExplainer(model)
    # shap_vals = explainer.shap_values(features[top_100_indices])
    # return shap_vals

def extract_top_features(
    shap_values: np.ndarray,
    features: np.ndarray,
    top_k_positive: int = 3,
    top_k_negative: int = 2
) -> List[Tuple[str, float]]:
    """Extract top positive and negative features.
    
    Args:
        shap_values: (100,) or (100, 23) SHAP values for one candidate
        features: (23,) feature values for candidate
        top_k_positive: Number of top positive features
        top_k_negative: Number of top negative features
        
    Returns:
        List of (feature_name, importance_value) tuples
    """
    # Sort SHAP values by absolute value
    # Get top_k_positive (highest) and top_k_negative (lowest)
    # return list of tuples

def template_reasoning(
    candidate: Dict,
    top_features: List[Tuple[str, float]]
) -> str:
    """Template SHAP features into reasoning sentence.
    
    Args:
        candidate: Candidate dict
        top_features: List of (feature_name, value) from extract_top_features
        
    Returns:
        1-2 sentence reasoning string, factual only
    """
    # "Strong semantic match for [skill] and [metric]. Note: [concern]."
    # Ensure only referencing actual data (no hallucinations)

\\\

---

## 2. Data Structures

### Candidate Dict (Input)
\\\python
{
    "id": "cand_001",
    "name": "Alice",
    "email": "alice@example.com",
    "experience": [
        {
            "company": "Google",
            "company_founded_year": 1998,
            "title": "ML Engineer",
            "years": 3
        }
    ],
    "skills": [
        {
            "name": "PyTorch",
            "level": "expert",
            "years_used": 4
        }
    ],
    "github_profile": "github.com/alice",
    "last_active_date": "2024-12-01",
    "recruiter_response_rate": 0.8,
    "interview_completion_rate": 0.7,
    "github_activity_score": 5
}
\\\

### Feature Vector (23-dim)
\\\python
features[i] = [
    # Experience Alignment (5)
    0.85,    # years_relevant_to_jd
    0.92,    # seniority_match_score
    0.78,    # company_prestige_score
    0.88,    # role_overlap_ratio
    45,      # experience_gap_months
    
    # Skill Matching (8)
    5,       # exact_skill_match_count
    0.81,    # semantic_skill_similarity
    3.2,     # skill_depth_score
    0.15,    # rare_skill_bonus
    0.90,    # primary_skill_confidence
    2,       # skill_currency_recency_months
    1.0,     # ml_systems_specialization (0-1)
    0.8,     # llm_production_experience (0-1)
    
    # Behavioral Intent (5)
    0.95,    # last_active_recency (1/(1+days))
    0.80,    # recruiter_response_rate
    0.70,    # interview_completion_rate
    0.65,    # github_activity_score
    0.85,    # profile_completeness_percent
    
    # Background Quality (3)
    0.88,    # company_prestige_percentile
    0.82,    # industry_alignment_score
    42,      # tenure_stability_months
    
    # Engagement (2)
    15,      # postings_viewed_in_30d
    0.75     # application_rate_percentile
]
\\\

### XGBoost DMatrix
\\\python
dtrain = xgb.DMatrix(
    data=features,      # (100K, 23) float array
    label=targets       # (100K,) float [0,1]
)
\\\

---

## 3. CLI Interface

\\\ash
# Phase 1 (offline)
python src/precompute.py
# Reads: data/candidates.jsonl
# Writes: artifacts/{embeddings.npy, embeddings_index.faiss, ranking_model.pkl, ...}

# Phase 2 (online)
python src/rank.py --candidates ./data/candidates.jsonl --out ./submission.csv
# Reads: artifacts/, data/candidates.jsonl
# Writes: ./submission.csv
# Execution time: ~18.6 seconds
\\\

---
Next: [06_LIBRARIES_AND_TECH_STACK.md](06_LIBRARIES_AND_TECH_STACK.md)
