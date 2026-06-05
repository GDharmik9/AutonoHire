# AutonoHire - Solution Structure

## 1. Directory Tree

\\\
AutonoHire/
¦
+-- README.md                          # Execution guide
+-- requirements.txt                   # Python dependencies
+-- submission.csv                     # FINAL DELIVERABLE (101 rows)
¦
+-- src/                               # Core source code
¦   +-- precompute.py                  # Phase 1 pipeline (offline, unconstrained)
¦   +-- rank.py                        # Phase 2 ranker (online, <5 min)
¦   +-- rules.py                       # Honeypot & constraint filtering
¦   +-- features.py                    # Behavioral signal extraction (23 signals)
¦   +-- explainability.py              # SHAP-based reasoning generation
¦   +-- redrob_api.py                  # API utilities (optional)
¦   +-- state.py                       # State management helpers
¦
+-- data/                              # Input data
¦   +-- candidates.jsonl               # 100K candidate profiles
¦
+-- artifacts/                         # Phase 1 OUTPUT (Phase 2 INPUT)
¦   +-- embeddings.npy                 # 100K × 384-dim vectors (153 MB)
¦   +-- embeddings_index.faiss         # FAISS similarity index (153 MB)
¦   +-- ranking_model.pkl              # Trained XGBoost model (88 KB)
¦   +-- semantic_similarities.npy      # JD-to-candidate similarities (400 KB)
¦   +-- candidate_ids.json             # Index mapping (1.6 MB)
¦   +-- metadata.json                  # Execution metadata (793 B)
¦
+-- submission_final/                  # Production package
¦   +-- submission.csv                 # Final submission (copy)
¦   +-- artifacts/                     # All Phase 1 artifacts
¦   +-- src/                           # Submission source
¦
+-- docs/                              # COMPREHENSIVE DOCUMENTATION
    +-- INDEX.md                       # Master table of contents
    +-- 01_PROJECT_OVERVIEW.md         # Executive summary & approach
    +-- 02_SYSTEM_DESIGN.md            # Architecture & optimization
    +-- 03_ARCHITECTURE.md             # Component design & data flow
    +-- 04_HLLD.md                     # Ranking algorithm logic
    +-- 05_LLD.md                      # Function signatures & CLI
    +-- 06_LIBRARIES_AND_TECH_STACK.md # Technology choices
    +-- 07_SOLUTION_STRUCTURE.md       # This file
\\\

---

## 2. Core Modules

### src/precompute.py
**Purpose**: Phase 1 offline pipeline (no time constraints)
**Responsibility**: Generate embeddings, extract signals, train ranking model

**Key Functions**:
- load_candidates(): Parse candidates.jsonl ? DataFrame
- generate_embeddings(): sentence-transformers batch encoding (100K ? 5 sec)
- ectorized_similarity_scoring(): NumPy dot-product scoring (100x speedup)
- prepare_training_data(): Extract 23 signals per candidate
- 	rain_xgboost_model(): Gradient boosting model (50 trees, depth 4)
- save_artifacts(): Persist embeddings, model, index to /artifacts

**Output**: 6 artifact files (308 MB total)
- embeddings.npy: 100K × 384
- embeddings_index.faiss: Similarity index
- ranking_model.pkl: Trained model
- semantic_similarities.npy: Pre-computed similarities
- candidate_ids.json: Candidate ID mapping
- metadata.json: Execution logs

**Error Handling**:
- Batch size fallback: 256 ? 64 on OOM
- Checkpointing: Save embeddings before training (quick + low-risk)
- Try/catch blocks: All exceptions logged; process doesn't silently crash

**Dependencies**: pandas, numpy, sentence-transformers, xgboost, faiss, rules.py, features.py

---

### src/rank.py
**Purpose**: Phase 2 submission script (must run <5 minutes)
**Responsibility**: Load artifacts, score candidates, filter honeypots, output CSV

**Key Functions**:
- load_artifacts(): Load all 6 artifacts from /artifacts/
- score_candidates(): XGBoost inference on 100K (10 sec)
- ilter_honeypots(): Apply 4 hard rules from rules.py
- pply_tiebreaker(): Sort by score DESC, then candidate_id ASC
- generate_reasoning(): SHAP Shapley values ? templated text
- write_csv(): Output 101 rows (header + top 100)

**CLI Interface**:
\\\ash
python src/rank.py --candidates ./data/candidates.jsonl --out ./submission.csv
\\\

**Output Format**: CSV with 4 columns
| candidate_id | rank | score | reasoning |
|---|---|---|---|
| c_123 | 1 | 0.987 | Strong ML experience (8yr) + high GitHub activity. Immediate availability. |
| c_456 | 2 | 0.964 | Production backend at scale; Redis cache optimization. 30-day notice. |

**Performance**: 18.6 seconds total (well under 5-minute limit)

**Error Handling**:
- Unicode fixes: ? ? [OK] (Windows cp1252 compatibility)
- Missing artifacts: Clear error messages
- Malformed candidate JSON: Skip candidate + log warning

**Dependencies**: pandas, numpy, xgboost, shap, rules.py, features.py, explainability.py

---

### src/rules.py
**Purpose**: Honeypot & constraint filtering logic
**Responsibility**: Identify and flag impossible/suspicious profiles

**Key Rules** (Applied in Phase 1 + Phase 2):
1. **Experience overflow**: experience_years > company_founded_years
   - Flag: 8 years at 3-year-old startup
2. **Expert skills without depth**: is_expert=True AND years_used=0
   - Flag: "Expert in Python" with 0 years experience
3. **Pure research bias** (Senior AI Engineer JD):
   - Flag: Only academia/papers; no production deployments
4. **Consulting-only history**:
   - Flag: All history at consulting firms; zero product-company experience

**Functions**:
- is_honeypot(): Check single candidate against 4 rules
- ilter_honeypots(): Batch filter DataFrame

**Metrics**:
- Honeypots detected: 319 out of 100K (0.3%)
- Honeypots in top 100: 0 (0.0%)
- Filter effectiveness: PASS (well below 10% threshold)

**Dependencies**: pandas

---

### src/features.py
**Purpose**: Extract 23 behavioral signals per candidate
**Responsibility**: Compute features used in XGBoost ranking model

**23 Signals** (Extracted in precompute.py):

**Experience Alignment (5 signals)**:
1. Years of relevant experience (AI/ML, SWE)
2. Seniority level (IC1-IC5)
3. Experience in current role
4. Number of relevant past roles
5. Avg tenure per role (stability proxy)

**Skill Matching (8 signals)**:
6. Semantic similarity (candidate skills vs JD keywords)
7. Exact skill match count
8. Depth of expertise (years in top skill)
9. Breadth (number of distinct skills)
10. LLM/GenAI experience (years, recency)
11. Production systems experience
12. Infrastructure/DevOps skills
13. Leadership/mentorship signals

**Behavioral Intent (5 signals)**:
14. Last active date (recency)
15. Recruiter response rate (engagement)
16. Interview completion rate (seriousness)
17. GitHub activity score (public coding)
18. Profile update frequency

**Background Quality (3 signals)**:
19. Company tier (FAANG > startups > consulting)
20. Industry diversity (cross-industry resilience)
21. Education level (degree, institution)

**Engagement (2 signals)**:
22. Notice period (negotiation friction)
23. Remote work preference alignment

**Normalization**: All signals normalized to [0,1] before XGBoost

**Functions**:
- extract_features(): Compute all 23 signals for candidate
- ectorize_features(): NumPy batch operation for 100K

**Dependencies**: pandas, numpy, rules.py

---

### src/explainability.py
**Purpose**: Generate factual reasoning for top 100 candidates
**Responsibility**: Avoid external LLM APIs; use SHAP for explainability

**Key Functions**:
- compute_shap_values(): TreeExplainer on XGBoost model
- extract_top_features(): Top 2-3 positive + negative drivers
- 	emplate_reasoning(): Convert SHAP values ? natural text
- alidate_reasoning(): Ensure no hallucinations; only state facts from profile

**Reasoning Template**:
\\\
"{top_positive_feature}: {value}. {second_feature}: {value}. " +
"{if_negative: Note: {negative_feature} is {value}.}"
\\\

**Example Output**:
"Strong semantic match for production retrieval systems and high github_activity_score. Note: Notice period of 120 days is a gap."

**Constraints**:
- No hallucinations: Only reference skills in candidate.skills
- 1-2 sentences max
- No external APIs (all local SHAP computation)

**Speed**: <1 second for 100 candidates

**Dependencies**: shap, xgboost

---

### src/redrob_api.py
**Purpose**: API utilities for potential Redrob integration
**Responsibility**: Optional; can extend for future Redrob-specific features

**Status**: Currently unused; placeholder for future extensibility

---

### src/state.py
**Purpose**: State management helpers
**Responsibility**: Manage checkpoints, logging, reproducibility

**Status**: Currently unused; placeholder for future extensibility

---

## 3. Artifact Generation Flow

### Phase 1: Artifact Generation (precompute.py)
`
candidates.jsonl (100K)
    ?
load_candidates() ? DataFrame (100K rows)
    ?
generate_embeddings() ? embeddings.npy (153 MB)
    ?
vectorized_similarity_scoring() ? semantic_similarities.npy
    ?
prepare_training_data() ? features DataFrame (23 cols)
    ?
train_xgboost_model() ? ranking_model.pkl
    ?
save_artifacts() ? /artifacts/ (6 files, 308 MB)
    +- embeddings.npy
    +- embeddings_index.faiss
    +- ranking_model.pkl
    +- semantic_similarities.npy
    +- candidate_ids.json
    +- metadata.json
`

### Phase 2: Ranking & Output (rank.py)
`
/artifacts/ (6 files)
    ?
load_artifacts()
    ?
score_candidates() [XGBoost inference]
    ?
filter_honeypots() [4 hard rules]
    ?
apply_tiebreaker() [sort by score DESC, candidate_id ASC]
    ?
generate_reasoning() [SHAP + template]
    ?
write_csv() ? submission.csv (101 rows)
`

---

## 4. Data Format Specifications

### Input: candidates.jsonl
**Format**: JSON Lines (one object per line, 100K lines)
**Schema**:
\\\json
{
  "candidate_id": "c_12345",
  "name": "Alice Engineer",
  "skills": ["Python", "TensorFlow", "PyTorch"],
  "experience_years": 8,
  "current_company": "TechCorp",
  "company_founded": 2015,
  "github_activity_score": 0.85,
  "recruiter_response_rate": 0.72,
  "last_active_date": "2024-01-15",
  "notice_period_days": 30,
  ...
}
\\\

### Output: submission.csv
**Format**: CSV, 101 rows (1 header + 100 data)
**Columns**:
- candidate_id: String (e.g., "c_12345")
- rank: Integer 1-100
- score: Float, monotonically descending [0.998, ..., 0.501]
- reasoning: String, 1-2 sentences (no hallucinations)

**Example**:
\\\csv
candidate_id,rank,score,reasoning
c_12345,1,0.9876,"Strong semantic match for production ML systems and 8yr experience. GitHub activity 0.89 shows active contributor. 30-day notice period."
c_67890,2,0.9812,"5yr backend engineering at scale; TensorFlow from 2019. Completed 4 interviews; immediate availability."
...
\\\

---

## 5. Artifact Storage

### /artifacts/ (Generated by Phase 1)
All files created in src/precompute.py ? save_artifacts():

| File | Size | Format | Purpose |
|---|---|---|---|
| embeddings.npy | 153 MB | NumPy binary | 100K × 384-dim float32 vectors |
| embeddings_index.faiss | 153 MB | FAISS binary | IndexFlatL2 similarity index |
| ranking_model.pkl | 88 KB | Pickle | XGBoost model (50 trees, depth 4) |
| semantic_similarities.npy | 400 KB | NumPy binary | Pre-computed JD-to-candidate scores |
| candidate_ids.json | 1.6 MB | JSON | [c_1, c_2, ..., c_100000] mapping |
| metadata.json | 793 B | JSON | Timestamps, counts, execution logs |

**Total Size**: ~308 MB (fits in typical SSD)
**Load Time**: <2 seconds (Phase 2 startup)

---

## 6. Module Dependencies

### Imports in Each Module:
**precompute.py**:
- pandas, numpy, json, logging
- sentence_transformers (SentenceTransformer)
- xgboost (XGBRegressor)
- faiss (faiss)
- tqdm (tqdm)
- rules, features

**rank.py**:
- pandas, numpy, json, logging, argparse
- xgboost (XGBRegressor)
- shap (TreeExplainer)
- pickle, faiss
- rules, features, explainability

**rules.py**:
- pandas

**features.py**:
- pandas, numpy
- rules

**explainability.py**:
- shap, pandas, numpy

---

## 7. Execution Flow

### Running Phase 1:
\\\ash
python src/precompute.py
# Output: /artifacts/ with 6 files
# Time: ~15-20 min (offline; no constraint)
# Logs: precompute.log
\\\

### Running Phase 2:
\\\ash
python src/rank.py --candidates ./data/candidates.jsonl --out ./submission.csv
# Output: submission.csv (101 rows)
# Time: 18.6 seconds (well under 5 min)
# Logs: rank.log
\\\

### Full Pipeline:
\\\ash
# Day 1 (offline): Pre-compute
python src/precompute.py

# Day 2 (online, during competition): Rank
python src/rank.py --candidates ./data/candidates.jsonl --out ./submission.csv

# Upload submission.csv to Redrob platform
\\\

---

## 8. File Responsibility Matrix

| File | Phase 1 | Phase 2 | Read | Write |
|---|---|---|---|---|
| candidates.jsonl | ? | ? | ? | - |
| embeddings.npy | - | ? | - | ? (Phase 1) |
| ranking_model.pkl | - | ? | - | ? (Phase 1) |
| submission.csv | - | ? | - | ? (Phase 2) |
| rules.py | ? | ? | ? | - |
| features.py | ? | ? | ? | - |
| explainability.py | - | ? | ? | - |

---

## 9. Error Scenarios & Handling

| Scenario | Phase | Handling |
|---|---|---|
| OOM during embedding | Phase 1 | batch_size fallback (256 ? 64) |
| Missing candidate field | Phase 1 | Log warning; use default; continue |
| Corrupted FAISS index | Phase 2 | Fallback to NumPy similarity |
| Unicode in output | Phase 2 | ? ? [OK] (ASCII replacement) |
| Missing artifacts | Phase 2 | Clear error; prompt for Phase 1 re-run |

---

Next: [08_IMPLEMENTATION_NOTES.md](08_IMPLEMENTATION_NOTES.md)
