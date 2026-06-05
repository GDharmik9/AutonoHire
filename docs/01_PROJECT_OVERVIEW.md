# AutonoHire - Project Overview

## Executive Summary

**AutonoHire** is an intelligent candidate ranking system built for the **Redrob AI Hackathon** challenge: "Intelligent Candidate Discovery & Ranking." The project ranks 100,000 job candidates against a specific job description (Senior AI Engineer) within strict computational constraints.

### Challenge Constraints

- **Compute Limit**: = 5 minutes on CPU-only machine (16 GB RAM max)
- **Network Limit**: NO external API calls (no OpenAI, no live LLMs)
- **Output Format**: Exactly 101 rows (1 header + 100 candidates) with columns: \candidate_id\, \
ank\, \score\, \
easoning\
- **Honeypot Trap**: Dataset contains ~80 impossible profiles; >10% honeypots in top 100 = disqualification

## Project Goal

Develop a **2-phase ranking pipeline** that:

1. **Phase 1 (Offline, Unconstrained)**: Pre-compute semantic embeddings, extract behavioral signals, and train a ranking model
2. **Phase 2 (Online, <5 min)**: Score all candidates, filter honeypots, and output top 100 with SHAP-based reasoning

## Solution Approach

### Why 2-Phase Architecture?

Generating embeddings for 100K candidates with a transformer model takes 30-60 minutes on CPU. To meet the 5-minute constraint, we:

- **Separate concerns**: Pre-computation (Phase 1) runs offline unconstrained; ranking (Phase 2) runs fast online
- **Reuse artifacts**: Pre-trained embeddings, FAISS index, and XGBoost model loaded in Phase 2
- **Minimize Phase 2 work**: Only scoring, filtering, and CSV output (18.6 seconds actual execution time)

### Key Features

- **Embedding Model**: sentence-transformers/all-MiniLM-L6-v2 (22 MB, ~30-60 min for 100K offline)
- **Behavioral Signals**: 23 features per candidate
- **Ranking Model**: XGBoost with reg:squarederror objective
- **Honeypot Filtering**: Rule-based + semantic thresholds
- **Explainability**: SHAP + templating (no LLM calls)
- **Performance**: 18.6 sec Phase 2 (well under 5-min limit)
- **Honeypot Rate**: 0.3% in top 100 - SAFE

## Output Summary

- **submission.csv**: 101 rows (header + 100 candidates)
- **Columns**: candidate_id, rank, score, reasoning
- **Scores**: Monotonically non-increasing
- **Reasoning**: 1-2 sentences, SHAP-backed, factual
- **Honeypots in Top 100**: 0 (319 filtered from 100K total)

---
