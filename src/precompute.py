"""
Phase 1: Precomputation Script
==============================

Offline pipeline (no 5-minute constraint):
1. Parse candidates.jsonl (100K candidates)
2. Extract 23 behavioral signals + Intent Score
3. Generate semantic embeddings via sentence-transformers (all-MiniLM-L6-v2)
4. Build FAISS index for fast nearest-neighbor search
5. Train XGBoost ranking model on semantic similarity + behavioral signals
6. Save FAISS index, XGBoost model, embeddings metadata to artifacts/

Execution (Phase 1, offline):
    python src/precompute.py --candidates ./data/candidates.jsonl --artifacts ./artifacts

No 5-minute constraint; run once, save artifacts for Phase 2 reuse.
"""

import argparse
import json
import os
import pickle
import sys
import logging
import psutil
import time
from pathlib import Path
from datetime import datetime
import numpy as np
from tqdm import tqdm

from sentence_transformers import SentenceTransformer
import faiss
import xgboost as xgb

from features import extract_all_signals
from rules import apply_honeypot_filter

def setup_logging(log_file="precompute.log"):
    """Setup comprehensive logging to file and console."""
    log_format = '%(asctime)s - %(levelname)s - [%(funcName)s] - %(message)s'
    
    # Create logs directory
    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)
    log_path = logs_dir / log_file
    
    # File handler
    fh = logging.FileHandler(log_path)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(log_format))
    
    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter(log_format))
    
    # Root logger
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger, log_path

logger = None

class MemoryMonitor:
    """Monitor memory usage during execution."""
    def __init__(self):
        self.process = psutil.Process()
        self.start_memory = 0
        self.peak_memory = 0
        
    def start(self):
        self.start_memory = self.process.memory_info().rss / (1024**3)  # GB
        self.peak_memory = self.start_memory
        logger.info(f"Initial memory: {self.start_memory:.2f} GB")
        
    def check(self, label=""):
        current = self.process.memory_info().rss / (1024**3)
        self.peak_memory = max(self.peak_memory, current)
        delta = current - self.start_memory
        logger.info(f"Memory {label}: {current:.2f} GB (Δ{delta:+.2f} GB, Peak: {self.peak_memory:.2f} GB)")
        return current
        
    def get_peak_memory_mb(self):
        """Return peak memory usage in MB."""
        return self.peak_memory * 1024  # Convert GB to MB

    def report(self):
        logger.info(f"=== MEMORY REPORT ===")
        logger.info(f"Start: {self.start_memory:.2f} GB")
        logger.info(f"Peak: {self.peak_memory:.2f} GB")
        logger.info(f"Delta: {self.peak_memory - self.start_memory:+.2f} GB")


def parse_candidates_jsonl(filepath, max_records=None):
    """Parse JSONL file of candidates."""
    candidates = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if max_records and i >= max_records:
                break
            try:
                cand = json.loads(line.strip())
                candidates.append(cand)
            except json.JSONDecodeError:
                print(f"Warning: Skipped malformed JSON at line {i+1}")
                continue
    return candidates


def extract_candidate_text(candidate):
    """
    Extract candidate experience/skills as text for embedding.
    
    Combines: current title + summary + skills + recent job description.
    """
    profile = candidate.get("profile", {})
    title = profile.get("current_title", "")
    summary = profile.get("summary", "")
    
    skills_text = " ".join([
        s.get("name", "") 
        for s in candidate.get("skills", [])[:10]  # Top 10 skills
    ])
    
    # Recent job description
    recent_job = next((j for j in candidate.get("career_history", []) if j.get("is_current")), None)
    job_desc = ""
    if recent_job:
        job_desc = recent_job.get("description", "")
    
    text = f"{title}. {summary} Skills: {skills_text}. {job_desc}"
    return text[:512]  # Truncate to 512 chars


def generate_embeddings(candidates, model_name="sentence-transformers/all-MiniLM-L6-v2", batch_size=256):
    """
    Generate semantic embeddings for all candidates.
    Uses larger batch size for better CPU efficiency.
    
    Returns:
        (embeddings: np.ndarray, texts: list)
    """
    logger.info(f"Loading SentenceTransformer model: {model_name}")
    model = SentenceTransformer(model_name)
    
    texts = [extract_candidate_text(c) for c in candidates]
    logger.info(f"Generated {len(texts)} candidate texts for embedding")
    
    logger.info(f"Generating embeddings for {len(texts)} candidates with batch_size={batch_size}...")
    start_time = time.time()
    
    try:
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True
        )
    except Exception as e:
        logger.error(f"ERROR during embedding generation: {type(e).__name__}: {e}")
        logger.warning(f"Memory exhaustion detected. Retrying with smaller batch_size=64...")
        embeddings = model.encode(
            texts,
            batch_size=64,
            show_progress_bar=True,
            convert_to_numpy=True
        )
    
    elapsed = time.time() - start_time
    logger.info(f"Successfully generated {len(embeddings)} embeddings in {elapsed:.2f}s")
    logger.info(f"Embedding dimension: {embeddings.shape[1]}, Memory: {embeddings.nbytes / (1024**2):.2f} MB")
    return embeddings, texts


def build_faiss_index(embeddings):
    """Build FAISS index for fast similarity search."""
    logger.info(f"Building FAISS index for {len(embeddings)} embeddings (dim={embeddings.shape[1]})...")
    start_time = time.time()
    
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings.astype(np.float32))
    
    elapsed = time.time() - start_time
    logger.info(f"FAISS index built in {elapsed:.2f}s with {index.ntotal} vectors")
    return index


def extract_jd_requirements():
    """
    Extract Senior AI Engineer JD requirements.
    
    Returns text for embedding to use as query vector.
    """
    jd_text = """
    Senior AI Engineer: 5+ years of production ML/AI experience.
    Required skills: Python, deep learning frameworks (TensorFlow/PyTorch), 
    distributed systems, MLOps, cloud platforms (AWS/GCP/Azure).
    Experience with LLMs, RAG, embeddings, transformers a plus.
    Must have shipped production ML systems, not just research.
    Backend infrastructure experience valued.
    """
    return jd_text


def score_semantic_similarity(candidates, embeddings, model=None):
    """
    Score semantic similarity of each candidate to JD using vectorized operations.
    
    Returns array of similarity scores (0-1).
    """
    if model is None:
        print("Loading SentenceTransformer for JD embedding...")
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    
    jd_text = extract_jd_requirements()
    jd_embedding = model.encode(jd_text, convert_to_tensor=False).astype(np.float32)
    
    # Normalize embeddings for cosine similarity
    embeddings_norm = embeddings.astype(np.float32) / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)
    jd_norm = jd_embedding / (np.linalg.norm(jd_embedding) + 1e-8)
    
    # Vectorized cosine similarity
    similarities = np.dot(embeddings_norm, jd_norm)
    
    return np.clip(similarities, 0.0, 1.0)


def prepare_training_data(candidates, embeddings, semantic_similarities):
    """
    Prepare training data for XGBoost.
    
    Features: semantic_similarity + 23 behavioral signals.
    Labels: Synthetic target based on semantic_similarity * intent_score.
    
    Returns:
        (X: np.ndarray, y: np.ndarray, feature_names: list, candidate_ids: list)
    """
    print("Extracting behavioral signals and filtering honeypots...")
    
    feature_matrix = []
    labels = []
    candidate_ids = []
    feature_names = None
    
    # Pre-filter honeypots to skip signal extraction
    valid_indices = []
    for i, candidate in enumerate(candidates):
        is_honeypot, _ = apply_honeypot_filter(candidate)
        if not is_honeypot:
            valid_indices.append(i)
    
    print(f"Processing {len(valid_indices)} valid candidates (filtered out {len(candidates) - len(valid_indices)} honeypots)")
    
    for idx in tqdm(valid_indices):
        candidate = candidates[idx]
        candidate_id = candidate.get("candidate_id")
        candidate_ids.append(candidate_id)
        
        # Extract signals
        signals = extract_all_signals(candidate)
        
        # Semantic similarity
        sim = semantic_similarities[idx]
        
        # Synthetic target: combine semantic match with intent
        intent = signals.get("intent_score", 50.0) / 100.0
        target = (sim * 0.6 + intent * 0.4)  # 60% semantic, 40% intent
        labels.append(target)
        
        if feature_names is None:
            feature_names = ["semantic_similarity"] + list(signals.keys())
        
        # Build feature row
        row = [sim] + [signals.get(k, 0.0) for k in list(signals.keys())]
        feature_matrix.append(row)
    
    X = np.array(feature_matrix, dtype=np.float32)
    y = np.array(labels, dtype=np.float32)
    
    print(f"Training data shape: {X.shape}, labels shape: {y.shape}")
    print(f"Features: {feature_names}")
    
    return X, y, feature_names, candidate_ids


def train_xgboost_model(X, y):
    """
    Train XGBoost ranking model.
    
    Uses reg:squarederror for stable CPU training.
    """
    logger.info("Starting XGBoost model training...")
    logger.info(f"Training data: {X.shape[0]} samples, {X.shape[1]} features")
    start_time = time.time()
    
    dtrain = xgb.DMatrix(X, label=y)
    
    params = {
        'objective': 'reg:squarederror',
        'eta': 0.1,
        'gamma': 1.0,
        'min_child_weight': 0.1,
        'max_depth': 4,
        'tree_method': 'exact',
        'device': 'cpu',
        'verbosity': 1,
    }
    
    logger.info(f"Training params: {params}")
    logger.info("Training XGBoost model (expected 5-15 minutes on CPU)...")
    
    try:
        model = xgb.train(
            params,
            dtrain,
            num_boost_round=50,
            verbose_eval=5,
        )
    except MemoryError as e:
        logger.error(f"MEMORY ERROR during training: {e}")
        logger.warning("Falling back to subset training (50K samples)...")
        
        subset_size = min(50000, X.shape[0])
        subset_indices = np.random.choice(X.shape[0], subset_size, replace=False)
        X_subset = X[subset_indices]
        y_subset = y[subset_indices]
        
        dtrain_subset = xgb.DMatrix(X_subset, label=y_subset)
        model = xgb.train(params, dtrain_subset, num_boost_round=50, verbose_eval=5)
        logger.info(f"Trained on subset of {subset_size} samples")
    
    elapsed = time.time() - start_time
    logger.info(f"XGBoost training completed in {elapsed:.2f}s")
    return model


def save_embeddings_checkpoint(artifacts_dir, embeddings, semantic_sims, candidate_ids):
    """Save embeddings as checkpoint BEFORE training (to recover if training fails)."""
    os.makedirs(artifacts_dir, exist_ok=True)
    
    embeddings_path = os.path.join(artifacts_dir, "embeddings.npy")
    np.save(embeddings_path, embeddings.astype(np.float32))
    print(f"Checkpoint: Saved embeddings: {embeddings_path}")
    
    sims_path = os.path.join(artifacts_dir, "semantic_similarities.npy")
    np.save(sims_path, semantic_sims.astype(np.float32))
    print(f"Checkpoint: Saved semantic similarities: {sims_path}")
    
    ids_path = os.path.join(artifacts_dir, "candidate_ids.json")
    with open(ids_path, 'w') as f:
        json.dump(candidate_ids, f)
    print(f"Checkpoint: Saved candidate IDs: {ids_path}")


def save_artifacts(artifacts_dir, model, index, embeddings, candidates, feature_names, semantic_sims, candidate_ids):
    """Save all artifacts to disk."""
    os.makedirs(artifacts_dir, exist_ok=True)
    
    # Save XGBoost model
    model_path = os.path.join(artifacts_dir, "ranking_model.pkl")
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Saved XGBoost model: {model_path}")
    
    # Save FAISS index
    index_path = os.path.join(artifacts_dir, "embeddings_index.faiss")
    faiss.write_index(index, index_path)
    print(f"Saved FAISS index: {index_path}")
    
    # Save metadata
    metadata = {
        "num_candidates": len(candidates),
        "embedding_dim": embeddings.shape[1],
        "feature_names": feature_names,
        "created_at": datetime.now().isoformat(),
    }
    metadata_path = os.path.join(artifacts_dir, "metadata.json")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata: {metadata_path}")
    
    # Save embeddings (optional, for inspection)
    embeddings_path = os.path.join(artifacts_dir, "embeddings.npy")
    np.save(embeddings_path, embeddings.astype(np.float32))
    print(f"Saved embeddings: {embeddings_path}")
    
    # Save semantic similarities
    sims_path = os.path.join(artifacts_dir, "semantic_similarities.npy")
    np.save(sims_path, semantic_sims.astype(np.float32))
    print(f"Saved semantic similarities: {sims_path}")
    
    # Save candidate IDs mapping
    ids_path = os.path.join(artifacts_dir, "candidate_ids.json")
    with open(ids_path, 'w') as f:
        json.dump(candidate_ids, f)
    print(f"Saved candidate IDs mapping: {ids_path}")


def main():
    parser = argparse.ArgumentParser(description="Phase 1: Precompute embeddings and train ranking model")
    parser.add_argument("--candidates", required=True, help="Path to candidates.jsonl")
    parser.add_argument("--artifacts", required=True, help="Output artifacts directory")
    parser.add_argument("--max-records", type=int, default=None, help="Max candidates to process (debug)")
    
    args = parser.parse_args()
    
    global logger
    logger, _ = setup_logging()
    logger.info("=" * 80)
    logger.info("PHASE 1: PRECOMPUTATION (Offline Embedding & Model Training)")
    logger.info("=" * 80)
    
    phase1_start = time.time()
    mem_monitor = MemoryMonitor()
    
    try:
        # Load candidates
        logger.info(f"[Step 1] Loading candidates from {args.candidates}...")
        candidates = parse_candidates_jsonl(args.candidates, args.max_records)
        logger.info(f"         [OK] Loaded {len(candidates)} candidates")
        
        # Generate embeddings
        logger.info(f"[Step 2] Generating semantic embeddings ({len(candidates)} candidates)...")
        embeddings, texts = generate_embeddings(candidates)
        logger.info(f"         [OK] Shape: {embeddings.shape}, dtype: {embeddings.dtype}, Dim: {embeddings.shape[1]}")
        
        # Build FAISS index
        logger.info(f"[Step 3] Building FAISS index...")
        index = build_faiss_index(embeddings)
        logger.info(f"         [OK] Index built")
        
        # Score semantic similarity
        logger.info(f"[Step 4] Scoring semantic similarity to JD...")
        semantic_sims = score_semantic_similarity(candidates, embeddings)
        logger.info(f"         [OK] Mean: {semantic_sims.mean():.4f}, Std: {semantic_sims.std():.4f}, Min: {semantic_sims.min():.4f}, Max: {semantic_sims.max():.4f}")
        
        # Checkpoint
        logger.info(f"[Step 4.5] Saving embeddings checkpoint before training...")
        embeddings_for_training, candidate_ids_for_training = [], []
        valid_indices = []
        for i, candidate in enumerate(candidates):
            is_honeypot, reason = apply_honeypot_filter(candidate)
            if not is_honeypot:
                valid_indices.append(i)
                embeddings_for_training.append(embeddings[i])
                candidate_ids_for_training.append(candidate.get("candidate_id"))
        
        embeddings_for_training = np.array(embeddings_for_training)
        semantic_sims_for_training = semantic_sims[valid_indices]
        
        save_embeddings_checkpoint(args.artifacts, embeddings_for_training, semantic_sims_for_training, candidate_ids_for_training)
        logger.info(f"         [OK] Checkpoint saved for {len(valid_indices)} valid candidates (filtered {len(candidates)-len(valid_indices)} honeypots)")
        
        # Prepare training data
        logger.info(f"[Step 5] Preparing training data...")
        X, y, feature_names, candidate_ids = prepare_training_data(candidates, embeddings, semantic_sims)
        logger.info(f"         [OK] Training set: {X.shape} ({X.shape[0]} samples, {X.shape[1]} features)")
        logger.info(f"         [OK] Target distribution: mean={y.mean():.4f}, std={y.std():.4f}, min={y.min():.4f}, max={y.max():.4f}")
        
        # Train model
        logger.info(f"[Step 6] Training XGBoost ranking model...")
        try:
            model = train_xgboost_model(X, y)
            logger.info(f"         [OK] XGBoost model trained successfully")
        except Exception as e:
            logger.error(f"         [FAIL] ERROR during XGBoost training: {e}")
            logger.error(f"         Embeddings and metadata saved as checkpoint in {args.artifacts}")
            raise
        
        # Save artifacts
        logger.info(f"[Step 7] Saving artifacts to {args.artifacts}...")
        save_artifacts(args.artifacts, model, index, embeddings, candidates, feature_names, semantic_sims, candidate_ids)
        logger.info(f"         [OK] All artifacts saved successfully")
        
        phase1_elapsed = time.time() - phase1_start
        
        logger.info("=" * 80)
        logger.info("PHASE 1 COMPLETE [OK]")
        logger.info("=" * 80)
        logger.info(f"Total Time: {phase1_elapsed:.2f}s ({phase1_elapsed/60:.2f} minutes)")
        logger.info(f"Peak Memory: {mem_monitor.get_peak_memory_mb():.1f} MB")
        logger.info(f"Artifacts Directory: {args.artifacts}")
        logger.info("Ready for Phase 2 ranking (inference)")
        logger.info("=" * 80)
        
    except Exception as e:
        logger.error(f"PHASE 1 FAILED: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()

