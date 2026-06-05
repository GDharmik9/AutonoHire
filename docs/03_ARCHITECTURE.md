# AutonoHire - Architecture

## 1. Component Breakdown

### Module: src/precompute.py (Phase 1)

**Responsibility**: Generate embeddings, extract features, train ranking model

**Key Functions**:

- parse_candidates(): Load and parse candidates.jsonl
- generate_embeddings(): Sentence-Transformer with batch_size=256
- ectorized_similarity_scoring(): Semantic JD matching (NumPy)
- prepare_training_data(): Extract 23 behavioral signals
-  rain_xgboost_model(): XGBoost with reg:squarederror
- save_embeddings_checkpoint(): Early save before risky training

**Artifacts Generated**:

- embeddings.npy: All 100K embeddings
- embeddings_index.faiss: FAISS index
- ranking_model.pkl: Trained model
- metadata.json: Execution stats

**Error Handling**:

- Try/catch around embedding generation
- Auto batch_size fallback (256?64 on OOM)
- Logging for all checkpoints

---

### Module: src/rank.py (Phase 2)

**Responsibility**: Load artifacts, score candidates, generate output CSV

**Key Functions**:

- load_artifacts(): Load all 6 Phase 1 files
- score_candidates(): XGBoost inference on 100K
- ilter_honeypots(): Apply hard rules + thresholds
- pply_tiebreaker(): Deterministic ranking (candidate_id ascending)
- generate_reasoning(): SHAP + templating for top 100
- write_csv(): Output submission.csv

**CLI Interface**:
`ash
python src/rank.py --candidates ./data/candidates.jsonl --out ./submission.csv
`

**Output**:

- submission.csv: 101 rows (1 header + 100 ranked)
- Columns: candidate_id, rank, score, reasoning
- Performance: 18.6 seconds total

---

### Module: src/rules.py (Honeypot Filtering)

**Responsibility**: Implement filtering logic for Senior AI Engineer role

**Key Functions**:

- is_honeypot(): Check hard filter violations
- alidate_experience(): experience_years = company_age + 2
- alidate_skills(): expert skills must have years_used > 0
- is_pure_research(): No production experience
- is_consulting_only(): No product company history

**Applied At**:

- Phase 1: Feature extraction (pre-mark honeypots)
- Phase 2: Hard filtering before scoring

---

### Module: src/features.py (Behavioral Signals)

**Responsibility**: Extract 23 behavioral signals per candidate

**Features Extracted**:

**Experience Alignment (5)**:

- years_relevant_to_jd
- seniority_match_score
- company_prestige_score
- role_overlap_ratio
- experience_gap_months

**Skill Matching (8)**:

- exact_skill_match_count
- semantic_skill_similarity (avg embedding cosine)
- skill_depth_score (avg years per skill)
- rare_skill_bonus (bonuses for specialized skills)
- primary_skill_confidence
- skill_currency_recency_months
- ml_systems_specialization
- llm_production_experience

**Behavioral Intent (5)**:

- last_active_days_ago (recency)
- recruiter_response_rate (engagement)
- interview_completion_rate (commitment)
- github_activity_score (OSS contribution proxy)
- profile_completeness_percent

**Background Quality (3)**:

- company_prestige_percentile
- industry_alignment_score
- tenure_stability_months

**Engagement (2)**:

- postings_viewed_in_30d
- application_rate_percentile

**Processing**:

- Vectorized NumPy (not loops)
- ~1 second for 100K candidates
- Normalized to [0,1] or raw integers as needed

---

### Module: src/explainability.py (SHAP Reasoning)

**Responsibility**: Generate SHAP-based reasoning for top 100

**Key Functions**:

- compute_shap_values(): SHAP TreeExplainer on XGBoost
- extract_top_features(): Get top 2-3 positive + 1-2 negative
-  emplate_reasoning(): Convert feature importance ? English sentence
- sanitize_reasoning(): Ensure factual, no hallucinations

**Reasoning Template**:
`
"[Top positive 1] and [Top positive 2]. Note: [Top negative]."
`

**Example Outputs**:

- "Strong semantic match for retrieval systems and high github_activity. Note: 120-day notice period."
- "Senior title with 8 years ML production. Concern: No vector database experience."

**Safety Measures**:

- Only reference skills/companies actually in candidate data
- No speculation or inference beyond SHAP values
- Factual 1-2 sentences only

---

### Module: src/state.py (Optional Helpers)

**Responsibility**: State management utilities

**Functions**:

- load_phase1_metadata(): Check artifact completeness
- candidates_embedded_count(): From metadata.json
- embedding_generation_time_sec(): Execution metrics

---

### Module: src/redrob_api.py (Optional)

**Responsibility**: Redrob API utilities (if needed for submission)

**Functions**:

- upload_submission(): Future: upload CSV to Redrob
- alidate_format(): 101 rows, correct columns, monotonic scores

---

## 2. Module Interaction Diagram

`
Phase 1 (Offline)
------------------------------------------------------------

candidates.jsonl
         ?
  precompute.py::parse_candidates()
         ?
  rules.py::is_honeypot() [pre-mark]
         ?
  precompute.py::generate_embeddings()
         ?
  features.py::extract_signals() ? uses rules.py
         ?
  precompute.py::vectorized_similarity_scoring()
         ?
  precompute.py::train_xgboost_model()
         ?
  precompute.py::save_embeddings_checkpoint()
         ?
  artifacts/  [Phase 1 Output]
         ?
------------------------------------------------------------

Phase 2 (Online, <5 min)
------------------------------------------------------------

  artifacts/  [Load]
         ?
  rank.py::load_artifacts()
         ?
  rank.py::score_candidates()
    +- uses ranking_model.pkl (XGBoost)
         ?
  rank.py::filter_honeypots()
    +- uses rules.py
         ?
  rank.py::apply_tiebreaker()
         ?
  explainability.py::compute_shap_values()
         ?
  explainability.py::template_reasoning()
         ?
  rank.py::write_csv()
         ?
  submission.csv  [Final Output]
`

---

## 3. Data Structures

### Candidate Profile (Input)

`json
{
  "id": "cand_001",
  "name": "Alice Johnson",
  "email": "alice@example.com",
  "experience": [
    {
      "company": "Google",
      "title": "ML Engineer",
      "years": 3,
      "founded_year": 1998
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
  "last_active": "2024-12-01",
  "notice_period_days": 30
}
`

### Embedding (32-bit Float)

`
embeddings[0] = [0.234, -0.156, 0.891, ..., 0.342]  # 384 dims
`

### Signal Vector (100K � 23 Matrix)

`
signals[0] = [3.2, 0.87, 5, 0.92, 45, 1, 0.91, 2.1, ...]
             [Years, Match, Skills, Depth, ..., Activity, Engagement]
`

### FAISS Index (153 MB)

`
index = faiss.IndexFlatL2(384)  # L2 distance for 384-dim vectors
index.add(embeddings.npy)       # Add all 100K
`

### XGBoost Model (88 KB)

`
Booster with 50 trees
  Input: 23 features per candidate
  Output: Ranking score [0,1]
`

### SHAP Values (100 � 23 Matrix)

`
shap_values[0] = [0.15, 0.08, -0.02, ..., 0.03]  # Importance per feature
`

---

## 4. Deployment Model

### Pre-Deployment

1. Run Phase 1: python src/precompute.py
   - Generates artifacts/ (308 MB)
   - Can take 1-2 hours
   - Run once; artifacts reusable

### Deployment

2. Run Phase 2: python src/rank.py --candidates data/candidates.jsonl --out submission.csv
   - Loads artifacts
   - Scores all 100K candidates
   - Outputs CSV
   - Takes 18.6 seconds

### Submission

3. Upload submission.csv to Redrob platform

---

## 5. Scalability & Bottlenecks

**Current (100K)**

- Phase 1: ~2 hours (acceptable for offline)
- Phase 2: 18.6 sec (safe for online, <5 min)

**Bottleneck in Phase 1**: Embedding generation

- Sentence-Transformer single-threaded (CPU-bound, ~0.8 candidates/sec per core)
- ~100K candidates in 30-60 minutes with batch_size=256
- Linear scaling: 1M would take ~5-10 hours

**Optimization Path**:

- Multi-GPU embedding (would reduce to <1 sec)
- Distributed model training (Ray, Dask)
- Batch inference with ONNX

---

## 6. Error Recovery

### Phase 1 Crash ? Recovery

`
generate_embeddings() ? OOM
  ? [except]
  Reduce batch_size (256 ? 64)
  Retry from last checkpoint
  ? Completes
`

### Silent Exit ? Detection

`
Previously: exit(0), empty artifacts/, no error message
Now: Try/catch + logging to console + log file
     ? Errors visible immediately
`

### Checkpointing Strategy

`
generate_embeddings()
  ? Success
save_embeddings_checkpoint()
  ? embeddings.npy persisted
train_xgboost_model()
  ? If fails, embeddings still available for retry
`

---
Next: [04_HLLD.md](04_HLLD.md)
