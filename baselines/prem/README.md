# PREM Adapter (`baselines/prem/`)

Integrates **`PREM-Enhanced`** (`EnhancedPREMNet`, Track 1) and **`PREM`** (`ExactPREMNet`, Track 2) from `contributions/anemone_done_prem/` into the canonical benchmark protocol.

## Variant & Standardisation Notes

- **Track 1 (`PREM-Enhanced`):** Adds LayerNorm, PReLU, auxiliary reconstruction decoders, and structural prior on top of dual node/ego contrastive encoders.
- **Track 2 (`PREM` / `ExactPREMNet`):** Dual node/ego encoders trained with contrastive margin loss (`gamma=0.5`, no auxiliary decoders).
- Reads official canonical `.npz` graphs and features with zero custom anomaly injection and strict post-hoc evaluation.
