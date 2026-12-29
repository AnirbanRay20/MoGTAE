# `src/mogtae/` — Proposed MoGTAE-v2 Package (Pending Integration)

This directory is strictly reserved for the research team's **actual proposed `MoGTAE-v2` model** (*Motif-Guided Graph Transformer Autoencoder*; historical identifier `GTAE-Pattern-V2`).

> **Integrity Notice:** No fake or simplified placeholder implementation has been created here.

## Expected Architecture Components (To Be Verified Upon Integration)

- Structural motif mining & Motif Feature Encodings (MFE)
- Random Walk Structural Encodings (RWSE)
- Laplacian Positional Encodings (LapPE)
- Graph Transformer Autoencoder (GTAE)
- Masked reconstruction objective
- Self-paced learning curriculum
- Multi-channel anomaly scoring

## Required Integration Contract

1. Implement a `BaseGADAdapter` subclass (see `src/benchmark/adapters/registry.py`): `load_dataset()`, `prepare_model_inputs()`, `build_model()`, `fit()`, `score_nodes()`, `save_checkpoint()`, `evaluate()`.
2. Reuse canonical `datasets/processed/track{1,2}_adapted/*.npz` with **zero** label leakage.
3. Output finite `float64` anomaly scores covering **100%** of canonical nodes (`2,394,385` for Wiki-Talk).
4. Evaluate via `scripts/evaluation/evaluate_metrics.py` and register results into `results/master/` via `python main.py report --format all`.
5. Prepare trained weights as `model.safetensors` for future Hugging Face deployment (`deployment/huggingface/INTEGRATION_CHECKLIST.md`) **only after explicit team approval**.
