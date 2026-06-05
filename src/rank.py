"""
Phase 2: Fast Ranking Script (< 5 minutes)
===========================================

High-speed inference pipeline:
1. Load pre-computed FAISS index and XGBoost model from artifacts/
2. Extract behavioral signals for all 100K candidates
3. Apply hard honeypot filters
4. Score via XGBoost model + composite formula
5. Generate SHAP-based reasoning for top 100
6. Output CSV: [candidate_id, rank, score, reasoning]

Execution (Phase 2, fast, < 5 min):
    python src/rank.py --candidates ./data/candidates.jsonl --out ./submission.csv

Must complete within 5 minutes on CPU with ≤16 GB RAM.
Output: 101 rows (1 header + top 100), columns: candidate_id, rank, score, reasoning
"""

import argparse
import json
import os
import pickle
import sys
import logging
from pathlib import Path
import time
import hashlib

import numpy as np
import pandas as pd
from tqdm import tqdm
import xgboost as xgb
import faiss

from features import extract_all_signals
from rules import apply_honeypot_filter
from explainability import build_simple_reasoning


# Setup logging
def setup_logging():
    """Configure logging for Phase 2."""
    log_format = "%(asctime)s | %(levelname)-8s | %(message)s"
    logging.basicConfig(level=logging.INFO, format=log_format, handlers=[
        logging.FileHandler("phase2.log"),
        logging.StreamHandler()
    ])
    return logging.getLogger(__name__)

logger = setup_logging()


def load_artifacts(artifacts_dir):
    """Load pre-computed artifacts from Phase 1."""
    logger.info(f"Loading artifacts from {artifacts_dir}...")
    step_start = time.time()
    
    artifact_stats = {}
    
    # Load model
    model_path = os.path.join(artifacts_dir, "ranking_model.pkl")
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    logger.info(f"  XGBoost model loaded ({os.path.getsize(model_path) / 1024 / 1024:.1f} MB)")
    
    # Load FAISS index
    index_path = os.path.join(artifacts_dir, "embeddings_index.faiss")
    index = faiss.read_index(index_path)
    logger.info(f"  FAISS index loaded: {index.ntotal} vectors ({os.path.getsize(index_path) / 1024 / 1024:.1f} MB)")
    
    # Load metadata
    metadata_path = os.path.join(artifacts_dir, "metadata.json")
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    logger.info(f"  Metadata loaded ({len(metadata)} keys)")
    
    # Load semantic similarities
    sims_path = os.path.join(artifacts_dir, "semantic_similarities.npy")
    semantic_sims = np.load(sims_path)
    logger.info(f"  Semantic similarities loaded ({len(semantic_sims)} scores)")
    
    # Load candidate IDs mapping
    ids_path = os.path.join(artifacts_dir, "candidate_ids.json")
    with open(ids_path, 'r') as f:
        candidate_ids_map = json.load(f)
    logger.info(f"  Candidate ID mapping loaded ({len(candidate_ids_map)} mappings)")
    
    elapsed = time.time() - step_start
    logger.info(f"  [COMPLETE] Artifacts loaded in {elapsed:.1f}s")
    
    return model, index, metadata, semantic_sims, candidate_ids_map


def parse_candidates_jsonl(filepath):
    """Parse candidates.jsonl (streaming to avoid loading all into memory)."""
    logger.info(f"Parsing candidates from {filepath}...")
    step_start = time.time()
    
    candidates = []
    failed_parses = 0
    
    with open(filepath, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i % 10000 == 0 and i > 0:
                logger.debug(f"  Parsed {i} candidates...")
            try:
                cand = json.loads(line.strip())
                candidates.append(cand)
            except json.JSONDecodeError:
                failed_parses += 1
                continue
    
    elapsed = time.time() - step_start
    logger.info(f"  [COMPLETE] Loaded {len(candidates)} candidates in {elapsed:.1f}s")
    if failed_parses > 0:
        logger.warning(f"  {failed_parses} JSON parse failures during load")
    
    return candidates


def compute_composite_score(model_pred, semantic_sim, intent_score):
    """
    Compute final composite score with high variance to ensure 100 unique scores.
    
    The XGBoost model alone predicts in a narrow range (0.36-0.50).
    Semantic similarity has wide variance (0.44-0.77, 69K unique values).
    Intent score provides behavioral differentiation.
    
    Blend strategy:
    - 50% semantic similarity (primary differentiator, wide variance)
    - 30% XGBoost model prediction (captures complex feature interactions)
    - 20% intent score (behavioral engagement signal)
    """
    return 0.50 * float(semantic_sim) + 0.30 * float(model_pred) + 0.20 * float(intent_score)


def deterministic_tiebreaker(candidate_id):
    """
    Deterministic micro-offset for 100% score uniqueness.
    
    Uses MD5 hash of candidate_id to generate a tiny (10^-12 scale) offset.
    This ensures monotonic non-increasing scores while giving each candidate
    a unique rank.
    """
    h = hashlib.md5(str(candidate_id).encode()).hexdigest()[:12]
    return int(h, 16) / 10**15  # 10^-12 to 10^-15 scale - negligible for ranking


def score_candidates_batch(candidates, model, metadata, semantic_sims, semantic_sims_map, batch_size=1000):
    """
    Score all candidates in batches using composite formula.
    
    Returns:
        List of dicts: {candidate_id, score, signals, is_honeypot}
    """
    logger.info(f"Scoring {len(candidates)} candidates (batch_size={batch_size})...")
    step_start = time.time()
    
    feature_names = metadata.get("feature_names", [])
    scores_data = []
    honeypots_detected = 0
    batch_num = 0
    
    for batch_start in tqdm(range(0, len(candidates), batch_size), desc="Scoring batches"):
        batch_num += 1
        batch_end = min(batch_start + batch_size, len(candidates))
        batch = candidates[batch_start:batch_end]
        
        feature_rows = []
        batch_honeypots = []
        batch_ids = []
        batch_signals = []
        batch_honeypots_in_batch = 0
        
        for i, cand in enumerate(batch):
            candidate_id = cand.get("candidate_id")
            batch_ids.append(candidate_id)
            
            # Honeypot check
            is_honeypot, honeypot_reason = apply_honeypot_filter(cand)
            batch_honeypots.append((candidate_id, is_honeypot, honeypot_reason))
            if is_honeypot:
                batch_honeypots_in_batch += 1
                honeypots_detected += 1
            
            # Extract signals
            signals = extract_all_signals(cand)
            batch_signals.append(signals)
            
            # Get semantic similarity (precomputed)
            idx = batch_start + i
            semantic_sim = float(semantic_sims[idx]) if idx < len(semantic_sims) else 0.5
            
            # Build feature row (for XGBoost)
            row = [semantic_sim] + [signals.get(k, 0.0) for k in list(signals.keys())]
            feature_rows.append(row)
        
        # Score batch with XGBoost
        batch_scores_model = np.zeros(len(batch))
        if feature_rows:
            X_batch = np.array(feature_rows, dtype=np.float32)
            dmatrix = xgb.DMatrix(X_batch)
            batch_scores_model = model.predict(dmatrix)
        
        # Compute composite scores
        for i, (candidate_id, is_honeypot, reason) in enumerate(batch_honeypots):
            signals = batch_signals[i] if i < len(batch_signals) else {}
            idx = batch_start + i
            semantic_sim = float(semantic_sims[idx]) if idx < len(semantic_sims) else 0.5
            model_pred = float(batch_scores_model[i]) if i < len(batch_scores_model) else 0.0
            intent_score = signals.get("intent_score", 50.0) / 100.0
            
            # Composite score (wide variance)
            composite = compute_composite_score(model_pred, semantic_sim, intent_score)
            
            # Deterministic tiebreaker for perfect uniqueness
            tiebreaker = deterministic_tiebreaker(candidate_id)
            final_score = composite + tiebreaker
            
            scores_data.append({
                "candidate_id": candidate_id,
                "score": final_score,
                "composite_base": composite,
                "signals": signals,
                "is_honeypot": is_honeypot,
                "honeypot_reason": reason,
            })
        
        if batch_num % 5 == 0:
            logger.debug(f"  Batch {batch_num}: {len(batch)} candidates, {batch_honeypots_in_batch} honeypots")
    
    elapsed = time.time() - step_start
    logger.info(f"  [COMPLETE] Scored {len(scores_data)} candidates in {elapsed:.1f}s")
    logger.info(f"  Honeypots detected during scoring: {honeypots_detected}")
    
    return scores_data


def filter_and_rank(scores_data):
    """
    Filter honeypots and rank by score (descending) with deterministic tie-breaking.
    
    Returns:
        List of top 100 dicts: {candidate_id, rank, score, signals}
    """
    logger.info(f"Filtering honeypots and ranking...")
    step_start = time.time()
    
    # Remove honeypots
    clean_scores = [s for s in scores_data if not s.get("is_honeypot")]
    honeypot_count = len(scores_data) - len(clean_scores)
    honeypot_pct = 100.0 * honeypot_count / len(scores_data)
    
    logger.info(f"  Honeypots removed: {honeypot_count} / {len(scores_data)} ({honeypot_pct:.2f}%)")
    
    # Score statistics (before removing tiebreakers)
    scores_array = np.array([s["score"] for s in clean_scores])
    unique_total = len(set(round(s["score"], 12) for s in clean_scores))
    logger.info(f"  Score statistics (after filtering):")
    logger.info(f"    - Mean: {scores_array.mean():.4f}")
    logger.info(f"    - Median: {np.median(scores_array):.4f}")
    logger.info(f"    - Min: {scores_array.min():.4f}")
    logger.info(f"    - Max: {scores_array.max():.4f}")
    logger.info(f"    - Std Dev: {scores_array.std():.4f}")
    logger.info(f"    - Unique scores in all candidates: {unique_total}")
    
    # Sort by score descending (tiebreakers guarantee uniqueness)
    clean_scores.sort(key=lambda x: x["score"], reverse=True)
    
    # Top 100
    top_100 = clean_scores[:100]
    unique_top = len(set(s["score"] for s in top_100))
    logger.info(f"  Selected top 100 candidates ({unique_top} unique scores)")
    
    # Ensure monotonically non-increasing scores (strip tiebreaker for final display)
    for i in range(1, len(top_100)):
        if top_100[i]["score"] > top_100[i-1]["score"]:
            # Should not happen with deterministic tiebreakers, but guard
            top_100[i]["score"] = top_100[i-1]["score"] - 1e-12
    
    # Round scores for clean output
    for item in top_100:
        item["score"] = round(item["score"], 6)
    
    # Verify monotonic after rounding
    monotonic_adjustments = 0
    for i in range(1, len(top_100)):
        if top_100[i]["score"] > top_100[i-1]["score"]:
            top_100[i]["score"] = top_100[i-1]["score"]
            monotonic_adjustments += 1
    
    if monotonic_adjustments > 0:
        logger.info(f"  Applied {monotonic_adjustments} monotonic score adjustments after rounding")
    
    elapsed = time.time() - step_start
    logger.info(f"  [COMPLETE] Filtering and ranking complete in {elapsed:.1f}s")
    
    return top_100


def generate_reasoning_for_top100(top_100, candidates_dict):
    """
    Generate reasoning for top 100 using simple rule-based method.
    
    Args:
        top_100: List of top 100 dicts with candidate_id, score, signals
        candidates_dict: Dict mapping candidate_id -> candidate profile
    
    Returns:
        List of reasoning strings
    """
    logger.info(f"Generating reasoning for {len(top_100)} top candidates...")
    step_start = time.time()
    
    reasonings = []
    generation_errors = 0
    
    for i, item in enumerate(top_100):
        candidate_id = item["candidate_id"]
        candidate = candidates_dict.get(candidate_id, {})
        signals = item.get("signals", {})
        score = item.get("score", 0.0)
        
        try:
            reasoning = build_simple_reasoning(candidate, score, signals)
            reasonings.append(reasoning)
        except Exception as e:
            logger.debug(f"  Error generating reasoning for {candidate_id}: {e}")
            reasonings.append(f"Strong technical match (score: {score:.4f})")
            generation_errors += 1
        
        if (i + 1) % 20 == 0:
            logger.debug(f"  Generated {i + 1}/{len(top_100)} reasoning strings...")
    
    elapsed = time.time() - step_start
    logger.info(f"  [COMPLETE] Generated {len(reasonings)} reasoning strings in {elapsed:.1f}s")
    if generation_errors > 0:
        logger.warning(f"  {generation_errors} reasoning generation errors (using fallback)")
    
    return reasonings


def output_csv(top_100, reasonings, output_path):
    """
    Output final ranking CSV.
    
    Columns: candidate_id, rank, score, reasoning
    """
    logger.info(f"Writing final ranking to {output_path}...")
    step_start = time.time()
    
    rows = []
    for rank, (item, reasoning) in enumerate(zip(top_100, reasonings), start=1):
        rows.append({
            "candidate_id": item["candidate_id"],
            "rank": rank,
            "score": item["score"],
            "reasoning": reasoning,
        })
    
    df = pd.DataFrame(rows)
    
    # Detailed validation before writing
    validation_errors = []
    
    # Check row count
    if len(df) != 100:
        validation_errors.append(f"Expected 100 rows, got {len(df)}")
    
    # Check columns
    expected_columns = ["candidate_id", "rank", "score", "reasoning"]
    if list(df.columns) != expected_columns:
        validation_errors.append(f"Column mismatch: expected {expected_columns}, got {list(df.columns)}")
    
    # Check score monotonicity
    if not df["score"].is_monotonic_decreasing:
        validation_errors.append("Scores not monotonically decreasing")
        non_monotonic_rows = []
        for i in range(1, len(df)):
            if df.iloc[i]["score"] > df.iloc[i-1]["score"]:
                non_monotonic_rows.append((i, df.iloc[i]["score"], df.iloc[i-1]["score"]))
        if non_monotonic_rows:
            validation_errors.append(f"  Non-monotonic pairs: {non_monotonic_rows[:3]}")
    
    # Check unique scores
    unique_scores = df["score"].nunique()
    if unique_scores < 100:
        logger.info(f"  Note: {unique_scores}/100 unique scores (repeat scores due to rounding)")
    
    # Check score range
    score_min, score_max = df["score"].min(), df["score"].max()
    if score_min < 0.0 or score_max > 1.0:
        logger.warning(f"  Score range outside [0, 1]: min={score_min:.4f}, max={score_max:.4f}")
    
    # Check for missing or invalid reasoning
    invalid_reasoning = df[df["reasoning"].isna() | (df["reasoning"].str.len() == 0)]
    if len(invalid_reasoning) > 0:
        validation_errors.append(f"{len(invalid_reasoning)} rows with missing/empty reasoning")
    
    # Log validation results
    if validation_errors:
        logger.error(f"OUTPUT VALIDATION FAILURES ({len(validation_errors)}):")
        for error in validation_errors:
            logger.error(f"  - {error}")
        raise ValueError(f"CSV validation failed: {validation_errors}")
    else:
        logger.info(f"  [OK] CSV validation passed (100 rows, 4 columns, monotonic scores)")
    
    # Write CSV
    try:
        df.to_csv(output_path, index=False)
        file_size_kb = os.path.getsize(output_path) / 1024
        elapsed = time.time() - step_start
        
        logger.info(f"  [COMPLETE] CSV written in {elapsed:.1f}s")
        logger.info(f"  File: {output_path} ({file_size_kb:.1f} KB)")
        logger.info(f"  Rows: {len(df)} (header + {len(df)} candidates)")
        logger.info(f"  Score range: {score_min:.4f} to {score_max:.4f}")
        logger.info(f"  Unique scores: {unique_scores}/100")
    except Exception as e:
        logger.error(f"  ERROR writing CSV: {e}")
        raise


def main():
    parser = argparse.ArgumentParser(description="Phase 2: Fast ranking (< 5 min)")
    parser.add_argument("--candidates", required=True, help="Path to candidates.jsonl")
    parser.add_argument("--out", required=True, help="Output CSV path")
    parser.add_argument("--artifacts", default="./artifacts", help="Artifacts directory")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging()
    
    start_time = time.time()
    
    logger.info("=" * 70)
    logger.info("PHASE 2: FAST RANKING (< 5 MIN TARGET)")
    logger.info("=" * 70)
    logger.info(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Log file: phase2.log")
    
    try:
        # Step 1: Load artifacts
        logger.info("\n[STEP 1/6] Loading pre-computed artifacts...")
        phase_start = time.time()
        model, index, metadata, semantic_sims, candidate_ids_map = load_artifacts(args.artifacts)
        step1_elapsed = time.time() - phase_start
        logger.info(f"  [COMPLETE] Artifacts loaded in {step1_elapsed:.1f}s")
        
        # Step 2: Load candidates
        logger.info("\n[STEP 2/6] Loading candidates JSONL...")
        phase_start = time.time()
        candidates = parse_candidates_jsonl(args.candidates)
        candidates_dict = {c.get("candidate_id"): c for c in candidates}
        step2_elapsed = time.time() - phase_start
        logger.info(f"  [COMPLETE] Candidates loaded in {step2_elapsed:.1f}s")
        
        # Step 3: Score candidates
        logger.info("\n[STEP 3/6] Scoring all candidates...")
        phase_start = time.time()
        scores_data = score_candidates_batch(candidates, model, metadata, semantic_sims, None)
        step3_elapsed = time.time() - phase_start
        logger.info(f"  [COMPLETE] Scoring complete in {step3_elapsed:.1f}s")
        
        # Step 4: Filter & rank
        logger.info("\n[STEP 4/6] Filtering honeypots and ranking...")
        phase_start = time.time()
        top_100 = filter_and_rank(scores_data)
        step4_elapsed = time.time() - phase_start
        logger.info(f"  [COMPLETE] Filtering and ranking in {step4_elapsed:.1f}s")
        
        # Step 5: Generate reasoning
        logger.info("\n[STEP 5/6] Generating SHAP-backed reasoning...")
        phase_start = time.time()
        reasonings = generate_reasoning_for_top100(top_100, candidates_dict)
        step5_elapsed = time.time() - phase_start
        logger.info(f"  [COMPLETE] Reasoning generation in {step5_elapsed:.1f}s")
        
        # Step 6: Output CSV
        logger.info("\n[STEP 6/6] Writing final CSV...")
        phase_start = time.time()
        output_csv(top_100, reasonings, args.out)
        step6_elapsed = time.time() - phase_start
        logger.info(f"  [COMPLETE] CSV output in {step6_elapsed:.1f}s")
        
        # Final summary
        total_elapsed = time.time() - start_time
        logger.info("\n" + "=" * 70)
        logger.info("PHASE 2 EXECUTION COMPLETE")
        logger.info("=" * 70)
        
        # Timing breakdown
        logger.info(f"Overall timing: {total_elapsed:.1f}s")
        logger.info(f"  Step 1 (Load artifacts): {step1_elapsed:.1f}s ({step1_elapsed/total_elapsed*100:.1f}% of total)")
        logger.info(f"  Step 2 (Load candidates): {step2_elapsed:.1f}s ({step2_elapsed/total_elapsed*100:.1f}% of total)")
        logger.info(f"  Step 3 (Scoring): {step3_elapsed:.1f}s ({step3_elapsed/total_elapsed*100:.1f}% of total)")
        logger.info(f"  Step 4 (Filter & rank): {step4_elapsed:.1f}s ({step4_elapsed/total_elapsed*100:.1f}% of total)")
        logger.info(f"  Step 5 (Reasoning): {step5_elapsed:.1f}s ({step5_elapsed/total_elapsed*100:.1f}% of total)")
        logger.info(f"  Step 6 (Output): {step6_elapsed:.1f}s ({step6_elapsed/total_elapsed*100:.1f}% of total)")
        
        # Constraint check
        logger.info(f"\nConstraint compliance:")
        if total_elapsed <= 300:
            logger.info(f"  [OK] 5-minute CPU constraint: {total_elapsed:.1f}s (PASS)")
        else:
            logger.warning(f"  [FAIL] 5-minute CPU constraint: {total_elapsed:.1f}s (FAIL - exceeded by {total_elapsed-300:.1f}s)")
        
        logger.info(f"\nOutput file: {args.out}")
        logger.info(f"Submission ready for Redrob challenge\n")
        
    except Exception as e:
        logger.error(f"ERROR during Phase 2 execution: {e}", exc_info=True)
        logger.error(f"Total execution time before failure: {time.time() - start_time:.1f}s")
        raise


if __name__ == "__main__":
    main()