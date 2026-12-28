# Proposed Model Integration Placeholder: MoGTAE-v2

**Historical identifier:** `GTAE-Pattern-V2`  
**Status:** Pending team integration (no model weights or source implementation are present in this workspace).

## Intended Architecture Scope (To Be Verified Upon Integration)

According to the project specification, the proposed **MoGTAE-v2** (*Motif-Guided Graph Transformer Autoencoder*) intends to combine:
- Structural motif mining
- Positional encoding
- Masked reconstruction
- Self-paced learning
- Multi-channel anomaly scoring

None of these proposed components are implemented in this repository snapshot. Do **not** cite them as verified or deployed until the team integrates the implementation and completes the benchmark evaluation protocol documented in [`../../docs/TEAM_INTEGRATION_GUIDE.md`](../../docs/TEAM_INTEGRATION_GUIDE.md).

## Integration Checklist

1. Place Python package modules inside `src/mogtae/`.
2. Add model YAML config(s) under `configs/models/` and `configs/track1/` / `configs/track2/`.
3. Reuse canonical datasets (`datasets/processed/track1_adapted/` and `track2_adapted/`).
4. Export full-coverage per-node anomaly scores (`node_id,anomaly_score`) and evaluate via `scripts/evaluation/evaluate_metrics.py`.
5. Register results into `results/master/` via `scripts/reporting/consolidate_results.py`.
6. Regenerate figures (`scripts/reporting/generate_figures.py`), README tables, and manuscript drafts.
