# AutonoHire - System Design

## 1. System Architecture Overview

AutonoHire is built as a **two-stage pipeline** to satisfy the 5-minute CPU constraint.

### High-Level Flow

**Phase 1 (Offline Pre-Computation)**
- Parse 100K candidates from JSON
- Generate embeddings (sentence-transformers, 384-dim)
- Extract 23 behavioral signals per candidate
- Train XGBoost ranking model
- Save artifacts to disk (308 MB total)

**Phase 2 (Online Ranking - Must be <5 min)**
- Load pre-computed artifacts (~1 sec)
- Apply honeypot filters (hard rules first)
- Score remaining candidates with XGBoost (~10 sec)
- Generate SHAP-based reasoning (~1 sec)
- Output CSV with top 100

## 2. Key Design Principles

**P1: Latency-Aware Decomposition**
- Pre-compute expensive operations offline
- Execute cheap operations online
- Result: Phase 2 = 18.6 seconds (vs hours online)

**P2: Defensive Error Handling**
- Auto-fallback on failures (batch_size 256?64 on OOM)
- Comprehensive try/catch blocks
- Checkpointing for recovery

**P3: Explainability Without External APIs**
- Use SHAP locally for feature importance
- Rule-based text templating
- No OpenAI/LLM calls

**P4: Honeypot Safety First**
- Hard rules (experience > company_age) applied first
- Semantic thresholds for soft filtering
- Result: 0.3% honeypot rate (0 in top 100)

## 3. Performance Optimizations

| Aspect | Old | New | Improvement |
|--------|-----|-----|-------------|
| Batch Size | 32 | 256 | 8x speedup |
| Similarity | Loop | Vectorized | 100x speedup |
| XGBoost | depth=6, rounds=100 | depth=4, rounds=50 | 2x faster |
| Phase 2 Total | ~45sec | 18.6sec | 2.4x faster |

## 4. Artifacts (Phase 1 Output)

`
artifacts/
  +-- embeddings.npy (153 MB)          # 100K � 384-dim vectors
  +-- embeddings_index.faiss (153 MB)  # FAISS index
  +-- ranking_model.pkl (88 KB)        # Trained XGBoost
  +-- semantic_similarities.npy (400 KB)
  +-- candidate_ids.json (1.6 MB)
  +-- metadata.json (793 B)
`

## 5. Data Flow

`
candidates.jsonl
  ? [Parse]
  ? [Embeddings] ? 30-60 min (CPU-bound, ~0.8 candidates/sec)
  ? [Extract Signals] ? 23 features/candidate
  ? [Train XGBoost] ? ranking_model.pkl
  ? [Checkpoint] ? artifacts/
  ?
=== OFFLINE/ONLINE BOUNDARY ===
  ? [Load Artifacts] ? 1 sec
  ? [Filter Honeypots] ? 319 filtered (0.3%)
  ? [Score & Rank] ? 10 sec for 81K
  ? [Top 100 + Reasoning] ? SHAP templating
  ?
submission.csv (101 rows)
`

## 6. Honeypot Detection

**Hard Filters:**
1. experience_years > company_age + 2 ? Honeypot
2. skill="expert" AND years_used=0 ? Honeypot
3. Pure research with no production
4. Consulting-only history

**Result:** 319 filtered (0.3%), 0 in top 100 ?

## 7. Ranking Model

**23 Features:**
- Experience alignment (5)
- Skill matching (8)
- Behavioral intent (5)
- Background quality (3)
- Engagement metrics (2)

**XGBoost Config:**
- Objective: eg:squarederror (regression for continuous scores)
- max_depth: 4
- num_rounds: 50
- Result: Monotonically non-increasing ranks

## 8. SHAP Explainability

1. Compute SHAP values for top 100
2. Extract top 2-3 positive + 1-2 negative features
3. Template into 1-2 sentence reasoning
4. Example: "Strong semantic match for production systems and high github_activity_score. Notice: 120-day notice period."

## 9. Scalability

**Current (100K):** Phase 1 ~30-60 min, Phase 2 18.6s
**1M candidates:** Phase 1 ~5-10h, Phase 2 ~186s (still safe)
**Bottleneck:** Embedding generation (CPU-bound, ~0.8 candidates/sec due to GIL and no parallelization on single CPU)
**Future:** Multi-GPU or distributed preprocessing

## 10. Risk Mitigation

| Risk | Mitigation |
|------|-----------|
| Phase 1 crash | Checkpointing + auto batch_size fallback |
| OOM | Subset training fallback |
| Silent crashes | Try/catch + verbose logging |
| Honeypot contamination | Hard rules + semantic thresholds |
| Unicode errors | ASCII-only output ([OK] vs ?) |

---
Next: [03_ARCHITECTURE.md](03_ARCHITECTURE.md)
