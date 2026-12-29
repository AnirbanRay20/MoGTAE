# ANEMONE Adapter (`baselines/anemone/`)

**Important Variant & Distinction Notice:**
- This adapter integrates the **`ANEMONE-Enhanced`** (`EnhancedANEMONENet`, Track 1) and **`ANEMONE-Approx`** (`ExactANEMONE`, Track 2) PyTorch variants contributed in `contributions/anemone_done_prem/`.
- These are **not** the unmodified upstream DGL `GRAND-Lab/ANEMONE` architecture (`f5558a42`).
- **ANEMONE** is completely distinct from **ANIMATE** (`baselines/animate/`, `GraphMAE` masked Graph Transformer).

## Canonical Standardisation

- Reads official `datasets/processed/track{1,2}_adapted/*.npz` via `src/benchmark/datasets/loader.py`.
- Reuses canonical `seed=42` Track 1 features and anomalies — **zero** custom random features or separate anomaly injection.
- Evaluates strictly post-hoc using `scripts/evaluation/evaluate_metrics.py`.
- Preserves original model classes, losses, and scoring equations verbatim.
