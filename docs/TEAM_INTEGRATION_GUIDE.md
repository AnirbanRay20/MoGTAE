# Team Integration Guide — Adding Proposed `MoGTAE-v2`

This guide defines the exact interface contract for integrating the actual **MoGTAE-v2** (*Motif-Guided Graph Transformer Autoencoder*; historical ID `GTAE-Pattern-V2`) into this repository without disturbing the completed 7-baseline benchmark.

## Step-by-Step Integration Procedure

1. **Add Package Source under `src/mogtae/`:**
   - Implement `__init__.py`, `config.py`, `data.py`, `model.py`, `train.py`, `inference.py`, and optional `motifs.py` / `encodings.py` / `export_hf.py`.
2. **Register Configuration Files:**
   - Add `configs/models/mogtae_v2.yaml` and per-dataset configs under `configs/track1/` and `configs/track2/`.
3. **Reuse Canonical Datasets (Read-Only):**
   - Load `datasets/processed/track1_adapted/*_injected.npz` (keys: `num_nodes`, `edge_u`, `edge_v`, `features`, `features_clean`, `y`, `str_y`, `attr_y`) and `datasets/processed/track2_adapted/*.npz`.
   - **Never** pass `y`, `str_y`, or `attr_y` into training, motif mining, positional encoding, self-paced weighting, early stopping, or threshold selection.
4. **Export Compatible Per-Node Anomaly Scores:**
   - Save finite float64 scores covering 100% of nodes (`node_id,anomaly_score`), higher = more anomalous.
   - Store bulky `.pt`/`.safetensors` checkpoints and large score arrays outside Git (e.g. `local_archive/large_model_artifacts/mogtae-v2/`).
5. **Evaluate Post-Hoc with the Shared Evaluator:**
   ```powershell
   python scripts/evaluation/evaluate_saved_scores.py --model mogtae-v2 --dataset email-enron --seed 1 --scores-file <path>
   ```
6. **Add Verified Per-Seed Records to Master Results:**
   - Update `scripts/reporting/consolidate_results.py` to ingest `results/per_model/mogtae-v2/` per-seed JSON/CSV records (same schema as existing models).
   - Run `python scripts/reporting/consolidate_results.py`.
7. **Regenerate Tables & Figures:**
   - Run `python scripts/reporting/generate_figures.py`.
8. **Update README, Reports, and Springer Manuscript:**
   - Replace `Pending integration` cells in `README.md` with exact `MASTER_RESULTS.csv` values.
   - Complete the pending sections in `paper/mogtae_manuscript/`.
9. **Verify Repository & Tests:**
   ```powershell
   pytest tests/
   python scripts/verification/verify_repository.py
   ```
10. **Prepare Hugging Face Release (Optional, Requires Approval):**
    - Follow [`../deployment/huggingface/INTEGRATION_CHECKLIST.md`](../deployment/huggingface/INTEGRATION_CHECKLIST.md).
