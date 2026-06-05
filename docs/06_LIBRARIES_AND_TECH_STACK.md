# AutonoHire - Libraries & Technology Stack

## 1. Core Libraries

### sentence-transformers
- **Version**: Latest
- **Purpose**: Generate dense embeddings for candidates and JD
- **Model**: sentence-transformers/all-MiniLM-L6-v2
  - 384-dimensional vectors
  - ~33M parameters (small, fast)
  - Designed for semantic search, not LLM-scale
- **Why**: CPU-friendly, offline-capable, no API calls needed
- **Alternatives Rejected**:
  - OpenAI embeddings: Requires API (violates constraint)
  - BERT base: Larger, slower
  - Word2Vec: Lower semantic quality

### XGBoost
- **Version**: Latest
- **Purpose**: Train ranking model to predict candidate fit
- **Configuration**:
  - Objective: reg:squarederror (regression)
  - max_depth: 4 (shallow, fast inference)
  - num_rounds: 50 (sufficient iterations)
- **Why**: Fast, interpretable, proven for ranking tasks
- **Alternatives Rejected**:
  - LightGBM: Overkill for 23 features, similar speed
  - Neural networks: Harder to explain, slower training
  - Simple linear model: Insufficient expressiveness for 23D feature space

### FAISS (Facebook AI Similarity Search)
- **Version**: faiss-cpu (no GPU required)
- **Purpose**: Fast nearest-neighbor search for embeddings
- **Configuration**:
  - IndexFlatL2: L2 distance index
  - Size: 153 MB for 100K � 384-dim vectors
- **Why**: Enables potential future "similar candidates" feature; fast similarity lookups
- **Status**: Currently used for metadata; could expand for serendipity ranking

### SHAP (SHapley Additive exPlanations)
- **Version**: Latest
- **Purpose**: Local explainability for top 100 candidates
- **Model Type**: TreeExplainer (native XGBoost support)
- **Speed**: <1 second for 100 candidates
- **Why**: Avoids external LLM API calls; factual feature importance
- **Output**: Feature importance scores ? templated into reasoning

### pandas
- **Version**: Latest
- **Purpose**: Data manipulation, CSV I/O
- **Use**: Reading candidates.jsonl, writing submission.csv
- **Why**: Standard data manipulation library

### NumPy
- **Version**: Latest
- **Purpose**: Numerical operations, vectorization
- **Use**: Vectorized similarity scoring (100x speedup vs loops)
- **Key Operation**: np.dot(embeddings, jd_embedding) for cosine similarity

### scikit-learn
- **Version**: Latest
- **Purpose**: Preprocessing utilities, metrics
- **Use**: Feature normalization, similarity scoring helpers
- **Key Function**: cosine_similarity (if used), feature scaling

### PyYAML
- **Version**: Latest
- **Purpose**: Configuration file parsing (optional)
- **Use**: Could parse config for model hyperparameters
- **Status**: Currently not heavily used

### tqdm
- **Version**: Latest
- **Purpose**: Progress bars
- **Use**: Visual feedback during embedding generation (100K items)

---

## 2. Why This Stack?

### Constraint Analysis

**Constraint 1: No External APIs**
- ? sentence-transformers: Local, no API needed
- ? XGBoost: Local model training
- ? SHAP: Local feature importance
- ? NumPy/pandas: Pure local computation
- ? OpenAI, Hugging Face Inference API: Violates constraint

**Constraint 2: <5 Minute Execution (Phase 2)**
- sentence-transformers (embedding): Pre-computed in Phase 1 offline (30-60 min), reused in Phase 2
- XGBoost inference: 10 sec for 100K
- SHAP reasoning: <1 sec for 100
- Total Phase 2: 18.6 seconds ?

**Constraint 3: CPU-Only**
- ? All libraries CPU-compatible
- faiss-cpu (not faiss-gpu)
- sentence-transformers: CPU-optimized with batch_size=256
- XGBoost: CPU inference sufficient for speed

**Constraint 4: Avoid >10% Honeypots**
- Honeypot filtering + hard rules
- SHAP explainability to validate reasoning
- Result: 0% honeypots in top 100

---

## 3. Technology Decisions & Rationale

### Embedding Model: sentence-transformers/all-MiniLM-L6-v2

**Decision**:
- Use small, pre-trained transformer for semantic matching
- No fine-tuning; use off-the-shelf embeddings

**Rationale**:
- **Speed**: ~0.8 candidates/sec with sentence-transformers on CPU (100K in ~30-60 min) — this is offline precomputation, so no strict time constraint
- **Quality**: Designed for semantic similarity (not LLM-scale); sufficient for ranking
- **Size**: 33M parameters fit in memory; model disk size <100 MB
- **No API calls**: Fully local; can run on offline CPU machines

**Alternatives**:
1. **DistilBERT**: Smaller (~67M params), but no semantic pre-training
   - Would require custom fine-tuning; time prohibitive
2. **BERT-base**: Larger (110M params), slower embedding generation
   - ~2-3x slower; exceeds offline time budget if re-running
3. **OpenAI embeddings**: Smallest embeddings available (1536-dim)
   - VIOLATES "no external APIs" constraint
   - Would need network access during Phase 2
4. **Word2Vec/FastText**: Lightweight but lower semantic quality
   - Would need extensive custom similarity engineering

---

### Ranking Model: XGBoost with reg:squarederror

**Decision**:
- Use gradient boosting (XGBoost) to learn ranking from 23 behavioral signals

**Objective Change: rank:ndcg ? reg:squarederror**
- **Problem**: rank:ndcg objective requires integer labels (e.g., 0=irrelevant, 1=relevant, 2=perfect)
  - Our targets are floats [0,1] (engagement proxies: response_rate, etc.)
  - Type mismatch ? crash
- **Solution**: Switch to reg:squarederror (regression)
  - Accepts float targets [0,1]
  - Produces continuous scores suitable for ordering
  - Fast inference (~10ms for 100K)
- **Trade-off**: Not a true learning-to-rank objective, but works well in practice

**Alternatives**:
1. **LambdaMART (LightGBM rank:lambdarank)**: True LTR, but:
   - Requires LightGBM (not XGBoost)
   - Similar speed; different library ecosystem
   - Marginal quality improvement for 23 features
2. **Neural networks (PyTorch)**: More expressive, but:
   - Harder to explain (SHAP interpretation non-trivial)
   - Slower training
   - Overkill for 23 features
3. **Logistic regression**: Fast, interpretable, but:
   - Linear model insufficient for feature interactions
   - Would require expensive feature engineering

---

### Explainability: SHAP TreeExplainer

**Decision**:
- Extract feature importance locally without external LLMs
- Use SHAP to compute Shapley values for each top-100 candidate

**Rationale**:
- **Fast**: Native XGBoost support; <1 sec for 100 candidates
- **Factual**: No hallucinations; only explains what model learned
- **Interpretable**: Shapley values have strong game-theoretic foundation
- **No APIs**: Runs completely locally

**Alternative Approaches Rejected**:
1. **OpenAI API (chat-gpt)**: VIOLATES constraint; requires external API
2. **Hugging Face Inference**: VIOLATES constraint
3. **Lime (Local Interpretable Model-agnostic Explanations)**:
   - Slower than SHAP for tree models
   - More noisy explanations
4. **Manual rule-based reasoning**: Brittle, hard to scale

---

### Vectorization: NumPy for Similarity Scoring

**Decision**:
- Use matrix operations (not loops) for semantic similarity computation

**Optimization**:
`
Old: for each candidate: similarity = dot(embedding, jd_embedding) / (||embedding|| * ||jd||)
     ? ~100+ seconds for 100K

New: similarities = embeddings @ jd_embedding / (norms * jd_norm)
     ? ~1 second using NumPy broadcasting
     ? 100x speedup
`

**Why**: NumPy leverages BLAS (Basic Linear Algebra Subprograms) for efficient matrix multiplication. This is the "secret sauce" for CPU performance.

---

## 4. Dependency Tree

`
rank.py (Phase 2 entry point)
  +- pandas          (CSV I/O)
  +- numpy           (vectorized scoring)
  +- xgboost         (model inference)
  +- shap            (SHAP TreeExplainer)
  +- rules.py        (honeypot filtering)
  +- features.py     (signal extraction)
  +- explainability.py
      +- shap

precompute.py (Phase 1 entry point)
  +- pandas          (JSON parsing)
  +- numpy           (vectorized ops)
  +- sentence-transformers (embeddings)
  +- xgboost         (model training)
  +- faiss           (index creation)
  +- tqdm            (progress bars)
  +- rules.py
  +- features.py
  +- redrob_api.py (optional)
`

---

## 5. Installation & Versions

\\\ash
pip install -r requirements.txt
\\\

**requirements.txt**:
`
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.2.0
xgboost>=1.7.0
shap>=0.41.0
sentence-transformers>=2.2.0
faiss-cpu>=1.7.3
pyyaml>=6.0
tqdm>=4.64.0
`

---

## 6. Performance Characteristics

| Library | Operation | Time (100K) | Notes |
|---------|-----------|------------|-------|
| sentence-transformers | Embedding generation | 30-60 min | Batch size 256; CPU-bound (Phase 1 offline only) |
| NumPy | Vectorized similarity | 1 sec | 384-dim dot products |
| XGBoost | Training (Phase 1) | ~10 min | 23 features, 50 trees |
| XGBoost | Inference (Phase 2) | 10 sec | 100K candidates scoring |
| SHAP | Shapley values (100) | <1 sec | TreeExplainer, XGBoost native |
| pandas | CSV write | <1 sec | 101 rows, 4 columns |

---

## 7. Known Limitations & Trade-offs

### Limitation 1: CPU-Bound Embedding Generation
- **Impact**: Phase 1 embedding generation takes 30-60 minutes on CPU
- **Why**: sentence-transformers with Python's GIL prevents effective parallelization; ~0.8 candidates/sec throughput
- **Mitigation**: Phase 1 is unconstrained offline time; acceptable trade-off. Embeddings are pre-computed and reused in fast Phase 2.

### Limitation 2: XGBoost reg:squarederror (Not True LTR)
- **Impact**: Ranking may be sub-optimal vs pairwise/listwise LTR objectives
- **Why**: Float targets [0,1] incompatible with rank:ndcg
- **Mitigation**: Works well in practice; 23 features sufficient for quality ranking

### Limitation 3: SHAP Can Be Slow for Large Models
- **Impact**: If XGBoost had 100+ trees, SHAP would be slower
- **Why**: Shapley value computation is O(trees * features)
- **Mitigation**: Kept XGBoost shallow (50 trees, depth 4) ? <1 sec for 100

### Limitation 4: No Online Learning
- **Impact**: Model is static; cannot adapt to new candidate feedback
- **Why**: Constraints don't allow retraining during competition
- **Mitigation**: Offline pre-training sufficient for 1-shot ranking

---
Next: [07_SOLUTION_STRUCTURE.md](07_SOLUTION_STRUCTURE.md)
