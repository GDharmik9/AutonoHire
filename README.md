# AutonoHire: Intelligent Candidate Ranking System

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![CPU-Only](https://img.shields.io/badge/environment-CPU--only-green.svg)]()
[![No External APIs](https://img.shields.io/badge/external--apis-none-yellow.svg)]()
[![Hackathon Challenge](https://img.shields.io/badge/hackathon-Redrob%20AI%20Challenge-brightgreen.svg)]()

## Overview

**AutonoHire** is a production-grade **2-phase architecture** designed to intelligently rank 100,000 candidates against a Senior AI Engineer job description within strict constraints:

- ✅ **5-minute CPU-only inference** (Phase 2)
- ✅ **Zero external API calls** (no OpenAI, no live LLMs)
- ✅ **≤16 GB RAM** constraint
- ✅ **Honeypot resilience** (filters ~80 impossible profiles)
- ✅ **Factual explainability** (SHAP-backed reasoning, no hallucinations)

### Phase 1: Precomputation (Offline, 40-60 minutes)

Generates semantic embeddings and trains an XGBoost ranking model. Artifacts saved to disk for unlimited reuse.

### Phase 2: Fast Ranking (< 5 minutes)

Loads pre-computed artifacts, applies honeypot filters, scores all candidates with behavioral signals, generates SHAP-backed explanations, and outputs a competition-compliant CSV.

---

## Architecture

```
PHASE 1: PRECOMPUTATION
├── Input: candidates.jsonl (100K candidates)
├── Step 1: Parse candidates and extract 23 behavioral signals
├── Step 2: Generate semantic embeddings (sentence-transformers all-MiniLM-L6-v2)
├── Step 3: Build FAISS index for fast similarity search
├── Step 4: Score semantic similarity to Senior AI Engineer JD
├── Step 5: Train XGBoost ranking model (semantic + behavioral signals)
└── Output: artifacts/ folder
    ├── ranking_model.pkl (XGBoost model)
    ├── embeddings_index.faiss (FAISS index)
    ├── semantic_similarities.npy (precomputed scores)
    └── metadata.json (feature names, config)

PHASE 2: FAST RANKING
├── Input: candidates.jsonl, artifacts/
├── Step 1: Load pre-computed model and FAISS index
├── Step 2: Stream candidates (batch processing, minimal memory)
├── Step 3: Extract 23 signals and apply XGBoost scoring
├── Step 4: Apply hard honeypot filters (4 checks)
├── Step 5: Sort by score (descending), deterministic tie-breaking
├── Step 6: Generate SHAP-based reasoning for top 100
└── Output: submission.csv (101 rows: header + top 100)
    ├── candidate_id
    ├── rank
    ├── score (monotonically non-increasing)
    └── reasoning (1-2 sentences, no hallucinations)
```

---

## Installation

the complete process for a *fresh install* is as follows:

Step 1 — Create the virtual environment:

```javascript
uv venv .venv
```

Step 2 — Install dependencies:

```javascript
uv pip install -r requirements.txt
```

Or if using plain pip instead of uv:

```javascript
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**Dependencies:**

- `pandas`, `numpy`: Data processing
- `scikit-learn`: Feature engineering
- `xgboost`: Ranking model
- `shap`: Explainability
- `sentence-transformers`: Semantic embeddings (all-MiniLM-L6-v2)
- `faiss-cpu`: Fast similarity search
- `tqdm`: Progress bars
- `psutil`: Memory monitoring
- `pyyaml`: Configuration

---

## Quick Start

### Complete End-to-End Workflow

**Step 1: Run Phase 1 precomputation (offline, one-time)**

```bash
python src/precompute.py \
  --candidates ./data/candidates.jsonl \
  --artifacts ./artifacts
```

**Expected:** ~40-60 minutes on CPU. Creates `artifacts/` folder with embeddings and trained model.

**Step 2: Run Phase 2 fast ranking (< 5 minutes)**

```bash
python src/rank.py \
  --candidates ./data/candidates.jsonl \
  --out ./submission.csv
```

**Expected:** < 5 minutes. Produces `submission.csv` ready for Redrob evaluation.

**Step 3: Validate output**

```bash
python -c "
import pandas as pd
df = pd.read_csv('./submission.csv')
print(f'Rows: {len(df)} (expected 101)')
print(f'Columns: {list(df.columns)}')
print(f'Scores monotonic: {df[\"score\"].is_monotonic_decreasing}')
print(f'File size: {round(os.path.getsize(\"./submission.csv\") / 1024, 1)} KB')
"
```

---

## Usage

### Phase 1: Precomputation (Run Once, Offline)

```bash
python src/precompute.py \
  --candidates ./data/candidates.jsonl \
  --artifacts ./artifacts
```

**Expected Output:**

- `artifacts/ranking_model.pkl` (~50 MB)
- `artifacts/embeddings_index.faiss` (~400 MB for 100K embeddings)
- `artifacts/semantic_similarities.npy` (~400 KB)
- `artifacts/metadata.json` (< 1 KB)

**Runtime:** 30-60 minutes on CPU (varies by machine; one-time cost)

---

### Phase 2: Fast Ranking (< 5 Minutes)

```bash
python src/rank.py \
  --candidates ./data/candidates.jsonl \
  --out ./submission.csv
```

**Expected Output:**

- `submission.csv` (101 rows, 4 columns)

**Runtime:** < 5 minutes on CPU-only machine

---

## Output Format

`submission.csv`:

```
candidate_id,rank,score,reasoning
cand_12345,1,0.8734,"Strong semantic match for production ML systems (transformers, PyTorch). High GitHub activity (85) and positive recruiter engagement."
cand_67890,2,0.8721,"6+ years production experience in LLMs and RAG. Shipped 3 models to production at major tech company. Good interview completion rate."
...
```

**Constraints:**

- **Exactly 101 rows:** 1 header + top 100 candidates
- **Columns:** `candidate_id`, `rank`, `score`, `reasoning`
- **Score**: Monotonically non-increasing (score[i] >= score[i+1])
- **Reasoning**: 1-2 sentences, ≤ 250 characters, factual (SHAP-backed, no hallucinations)

---

## Honeypot Detection Strategy

The dataset contains ~80 "honeypots" (impossible profiles). We apply 4 hard filters to identify and remove them:

### Filter 1: Experience vs. Company Age

```
IF candidate.experience_years > company.age_in_years:
  REJECT (e.g., 8 years experience at a 3-year-old startup)
```

### Filter 2: Expert Skills with Zero Practice

```
IF skill.proficiency_level == "Expert" AND skill.years_used == 0:
  REJECT (false expertise claim)
```

### Filter 3: Pure Research (No Production)

```
IF (background_type in ["Research", "Academia"]) AND (no production ML roles):
  REJECT for Senior AI Engineer (requires production depth)
```

### Filter 4: Consulting-Only (No Product Depth)

```
IF (all roles from consulting/professional services) AND (no product company history):
  REJECT (insufficient production experience for seniority)
```

**Target:** Keep honeypots < 10% of top 100 (i.e., ≤ 10 honeypots in final ranking).

---

## Behavioral Signals (23 Total)

The system extracts 23 behavioral signals per candidate:

1. **years_of_experience**: Total career years
2. **company_size**: Avg employer company size (large = better signal diversity)
3. **seniority**: Current/recent seniority level (0-5 scale)
4. **tenure**: Years at current company
5. **stability**: Avg tenure across all roles
6. **education_tier**: University tier (1-5)
7. **skill_count**: Total unique skills
8. **ml_ai_relevance**: % of skills relevant to ML/AI
9. **python_proficiency**: Python skill level (0-1)
10. **github_activity_score**: Activity from redrob_signals (0-100)
11. **recruiter_response_rate**: % responses to recruiter outreach (0-1)
12. **interview_completion_rate**: % of interviews completed (0-1)
13. **last_active_days**: Days since last activity (lower = more recent)
14. **profile_completeness**: % of profile fields filled (0-1)
15. **location**: Location proximity to job (binary or distance)
16. **background_diversity**: Number of industries worked in
17. **certifications_count**: Count of professional certifications
18. **portfolio_projects_count**: Count of portfolio projects
19. **publications_count**: Count of publications/blog posts
20. **role_transitions**: Number of job transitions (stability metric)
21. **notice_period_days**: Notice period (lower = faster hire)
22. **intent_score**: Composite engagement metric (see below)
23. **semantic_similarity**: Pre-computed JD semantic match (0-1)

### Intent Score (Critical Engagement Metric)

```
intent_score = 
  0.40 * recruiter_response_rate +
  0.30 * interview_completion_rate +
  0.20 * github_activity_score +
  0.10 * (1.0 - staleness_factor)
```

Where `staleness_factor` = min(1.0, days_since_active / 180).

**Purpose:** Penalize candidates with perfect skill matches but low engagement (e.g., 0.95 semantic match + 5% response rate = low final score).

---

## Explainability (SHAP + Rule-Based Reasoning)

Since external LLMs are forbidden, reasoning is generated via:

1. **SHAP Feature Extraction**: Extract top 2-3 positive and negative features from XGBoost model for each candidate
2. **Rule-Based Templating**: Map SHAP feature names to human-readable descriptions
3. **Factual Validation**: Only reference skills/signals actually present in candidate profile (no hallucinations)

Example:

```
SHAP identifies: 
  + high github_activity_score (SHAP value: +0.12)
  + semantic_similarity (SHAP value: +0.08)
  - recent_activity_gap (SHAP value: -0.04)

Generated reasoning:
"Strong semantic match for production AI systems. 
Active GitHub contributor (85/100). 
Recently active in the job market."
```

---

## Performance Targets

| Phase | Component | Target | Status |
|-------|-----------|--------|--------|
| 1 | Embedding generation | < 60 min | Batch size tunable |
| 1 | XGBoost training | < 10 min | Depends on candidate count |
| 2 | Load artifacts | < 5 sec | FAISS index cached |
| 2 | Score 100K candidates | < 240 sec | Batch inference |
| 2 | Filter & reasoning | < 60 sec | Fast rule-based logic |
| **2** | **Total Phase 2** | **< 5 min** | **Target** |

---

## Monitoring & Logging

AutonoHire includes comprehensive logging infrastructure to track progress and diagnose issues in both phases.

### Phase 1: Precomputation Monitoring

**Log Location:** `logs/phase1.log`

**Key Metrics Logged:**

- Embedding generation progress (batch #, candidates processed, ETA)
- Memory usage tracking (periodic snapshots via psutil)
- FAISS index build status
- XGBoost training progress (boosting rounds, validation scores)
- Time spent per major step

**Example Log Output:**

```
[PRECOMPUTE] 2024-01-15 10:30:05 | Starting Phase 1 precomputation...
[PRECOMPUTE] 2024-01-15 10:30:05 | Loading candidates from ./data/candidates.jsonl
[PRECOMPUTE] 2024-01-15 10:31:12 | Loaded 100,000 candidates in 67.2s
[PRECOMPUTE] 2024-01-15 10:31:12 | Memory usage: 1,234 MB / 16,000 MB
[PRECOMPUTE] 2024-01-15 10:31:12 | Applying honeypot filters...
[PRECOMPUTE] 2024-01-15 10:31:45 | Filtered out 847 honeypots (0.8% of dataset)
[PRECOMPUTE] 2024-01-15 10:31:45 | Generating embeddings (batch size 32)...
[PRECOMPUTE] 2024-01-15 10:31:45 | Batch 1/3125 (32/100000 candidates) | ETA: 35m 42s
...
[PRECOMPUTE] 2024-01-15 11:05:14 | Embedding generation complete: 33m 29s
[PRECOMPUTE] 2024-01-15 11:05:14 | Building FAISS index...
[PRECOMPUTE] 2024-01-15 11:05:45 | FAISS index built in 31s | Index size: 412 MB
[PRECOMPUTE] 2024-01-15 11:05:45 | Training XGBoost ranking model...
[PRECOMPUTE] 2024-01-15 11:07:02 | XGBoost training complete: 77s | Best validation score: 0.847
[PRECOMPUTE] 2024-01-15 11:07:02 | Saving artifacts...
[PRECOMPUTE] 2024-01-15 11:07:05 | Phase 1 complete! Total time: 36m 23s
```

**Troubleshooting Phase 1:**

- **Slow embedding generation?** Expected: CPU-bound SentenceTransformer cannot be parallelized. ~1.2s per candidate. For 100K, expect 30-60 min depending on CPU.
- **Out of memory?** Batch size is auto-reduced from 256 → 64 if OOM detected during XGBoost training. Check logs for `Memory pressure detected` message.
- **FAISS build fails?** Rare on CPU; indicates corrupted embeddings. Check embedding generation completed without errors.

### Phase 2: Fast Ranking Monitoring

**Log Location:** `logs/phase2.log`

**Key Metrics Logged:**

- 6-step execution pipeline progress
- Per-step timing breakdown (e.g., Scoring: 3m 12s, 64.2% of total)
- Honeypot detection count and effectiveness
- Score monotonicity validation
- Output CSV validation (row count, column count, file size)
- 5-minute constraint compliance check (PASS/FAIL)

**Example Log Output:**

```
[RANK] 2024-01-15 11:08:10 | ============================================================
[RANK] 2024-01-15 11:08:10 | PHASE 2 FAST RANKING STARTING
[RANK] 2024-01-15 11:08:10 | ============================================================
[RANK] 2024-01-15 11:08:10 | Log file: ./logs/phase2.log

[RANK] 2024-01-15 11:08:10 | [STEP 1/6] Loading pre-computed artifacts...
[RANK] 2024-01-15 11:08:12 |   [COMPLETE] Artifacts loaded in 2.1s

[RANK] 2024-01-15 11:08:12 | [STEP 2/6] Loading candidates JSONL...
[RANK] 2024-01-15 11:08:15 |   [COMPLETE] Candidates loaded in 3.2s

[RANK] 2024-01-15 11:08:15 | [STEP 3/6] Scoring all candidates...
[RANK] 2024-01-15 11:08:15 |   Batch 1/4 (0-25000) | Scores cached: 100%
[RANK] 2024-01-15 11:08:15 |   Batch 2/4 (25000-50000) | Scores cached: 100%
[RANK] 2024-01-15 11:08:15 |   Batch 3/4 (50000-75000) | Scores cached: 100%
[RANK] 2024-01-15 11:08:15 |   Batch 4/4 (75000-100000) | Scores cached: 100%
[RANK] 2024-01-15 11:11:48 |   [COMPLETE] Scoring complete in 3m 33s

[RANK] 2024-01-15 11:11:48 | [STEP 4/6] Filtering honeypots and ranking...
[RANK] 2024-01-15 11:11:48 |   Honeypots detected: 42 (0.04% of 100,000)
[RANK] 2024-01-15 11:11:48 |   Score monotonicity: ENFORCED (0 adjustments)
[RANK] 2024-01-15 11:11:48 |   [COMPLETE] Filtering and ranking in 0.3s

[RANK] 2024-01-15 11:11:48 | [STEP 5/6] Generating SHAP-backed reasoning...
[RANK] 2024-01-15 11:11:48 |   Reasoning [1/100] candidate_12345: 0.35s
[RANK] 2024-01-15 11:11:48 |   Reasoning [10/100] candidate_67890: 0.31s
[RANK] 2024-01-15 11:12:16 |   [COMPLETE] Reasoning generation in 28.2s

[RANK] 2024-01-15 11:12:16 | [STEP 6/6] Writing final CSV...
[RANK] 2024-01-15 11:12:17 |   Validation: 101 rows (header + 100 candidates) ✓
[RANK] 2024-01-15 11:12:17 |   Validation: 4 columns (candidate_id, rank, score, reasoning) ✓
[RANK] 2024-01-15 11:12:17 |   Validation: Scores monotonically non-increasing ✓
[RANK] 2024-01-15 11:12:17 |   Validation: File size: 18.2 KB ✓
[RANK] 2024-01-15 11:12:17 |   [COMPLETE] CSV output in 0.7s

[RANK] 2024-01-15 11:12:17 | ============================================================
[RANK] 2024-01-15 11:12:17 | PHASE 2 EXECUTION COMPLETE
[RANK] 2024-01-15 11:12:17 | ============================================================

[RANK] 2024-01-15 11:12:17 | Overall timing: 3m 57s
[RANK] 2024-01-15 11:12:17 |   Step 1 (Load artifacts): 2.1s (0.9% of total)
[RANK] 2024-01-15 11:12:17 |   Step 2 (Load candidates): 3.2s (1.4% of total)
[RANK] 2024-01-15 11:12:17 |   Step 3 (Scoring): 3m 33s (90.2% of total)
[RANK] 2024-01-15 11:12:17 |   Step 4 (Filter & rank): 0.3s (0.1% of total)
[RANK] 2024-01-15 11:12:17 |   Step 5 (Reasoning): 28.2s (6.0% of total)
[RANK] 2024-01-15 11:12:17 |   Step 6 (Output): 0.7s (0.3% of total)

[RANK] 2024-01-15 11:12:17 | Constraint compliance:
[RANK] 2024-01-15 11:12:17 |   ✓ 5-minute CPU constraint: 237.3s (PASS)

[RANK] 2024-01-15 11:12:17 | Output file: ./submission.csv
[RANK] 2024-01-15 11:12:17 | Submission ready for Redrob challenge
```

**Reading Phase 2 Logs:**

- **Scoring dominates timing?** Expected (step 3: 90%+). Batch inference on 100K candidates. Scores are cached from Phase 1 semantic similarity precompute.
- **Reasoning too slow?** If >60s, SHAP extraction may be bottleneck. Fallback is rule-based reasoning only (skip SHAP).
- **Constraint failed?** If total > 300s, reduce feature count or simplify reasoning. See tuning section.

---

## Performance Targets

| Phase | Component | Target | Status |

### If Phase 2 Exceeds 5 Minutes

1. **Batch Size**: Increase `batch_size` in `rank.py` (trade memory for speed)
2. **Reasoning Simplification**: Use rule-based only (skip SHAP if time-constrained)
3. **Feature Subset**: Use top 15 signals instead of 23 (faster computation)
4. **Parallel Processing**: Enable multi-threading for signal extraction (Python GIL may limit)

### If Model Accuracy Suffers

1. **Training Data**: Include more negative examples (honeypots scored to 0)
2. **Features**: Add domain-specific signals (e.g., LLM fine-tuning experience)
3. **XGBoost Params**: Increase `num_boost_round`, tune `max_depth`
4. **Semantic Weight**: Adjust `semantic_weight` in `score_candidates_batch` (currently 0.6)

---

## Debugging

### Check Honeypot Detection

```python
from features import extract_all_signals
from rules import apply_honeypot_filter

with open("candidates.jsonl") as f:
    cand = json.loads(f.readline())
    is_hp, reason = apply_honeypot_filter(cand)
    print(f"Honeypot: {is_hp}, Reason: {reason}")
```

### Inspect Signals

```python
from features import extract_all_signals

signals = extract_all_signals(candidate)
print(f"Intent Score: {signals['intent_score']}")
print(f"GitHub Activity: {signals['github_activity_score']}")
```

### Validate Output

```python
df = pd.read_csv("submission.csv")
print(f"Rows: {len(df)}")
print(f"Columns: {df.columns.tolist()}")
print(f"Scores monotonic: {df['score'].is_monotonic_decreasing}")
```

---

## FAQ

**Q: Why 2 phases?**
A: The 5-minute constraint forces us to separate expensive pre-computation (embeddings, training) from fast inference. Phase 1 runs offline once; Phase 2 reuses cached artifacts.

**Q: Why sentence-transformers all-MiniLM-L6-v2?**
A: Small (22 MB), fast, and effective for semantic matching. No GPU required. Can embed 100K candidates in 30-60 min on CPU (Phase 1 offline, unconstrained).

**Q: Why XGBoost for ranking?**
A: Efficient on CPU, supports `rank:ndcg` objective, interpretable with SHAP, and fast inference.

**Q: Why no external LLM for explanations?**
A: Forbidden by hackathon rules (no API calls). SHAP provides local feature importance; rule-based templating generates factual text.

**Q: How do we avoid >10% honeypots in top 100?**
A: 4 hard filters (experience, expertise, background, history) applied before scoring, plus penalizing suspicious signal combinations in XGBoost training.

**Q: Can I parallelize Phase 2?**
A: Yes, batch-level parallelization is safe (each batch scored independently). Python GIL limits thread parallelism; use multiprocessing if needed.

---

## Project Structure

```
AutonoHire/
├── src/
│   ├── precompute.py          # Phase 1: Embeddings + model training
│   ├── rank.py                # Phase 2: Fast ranking (< 5 min)
│   ├── rules.py               # Honeypot detection filters
│   ├── features.py            # 23 behavioral signals extraction
│   └── explainability.py      # SHAP reasoning generation
├── artifacts/                 # Phase 1 outputs (created at runtime)
│   ├── ranking_model.pkl
│   ├── embeddings_index.faiss
│   ├── semantic_similarities.npy
│   └── metadata.json
├── data/
│   └── candidates.jsonl       # 100K candidates (input)
├── submission.csv             # Final output (phase 2)
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

---

## License

Hackathon entry for Redrob AI Challenge 2024.

---

## Contact

For issues or questions, refer to the technical documentation in each module's docstrings.
