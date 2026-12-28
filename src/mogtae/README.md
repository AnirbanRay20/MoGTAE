# `src/mogtae/` — Proposed MoGTAE Python Package (Pending Integration)

This directory is reserved for the **MoGTAE-v2** (*Motif-Guided Graph Transformer Autoencoder*; historical identifier `GTAE-Pattern-V2`) Python package (`mogtae`).

> **Status:** No model implementation exists in this workspace yet. Fake or stub functional modules have **intentionally not been created** to avoid misrepresenting implementation status.

When the research team integrates MoGTAE-v2, please follow the interface contract in [`../../docs/TEAM_INTEGRATION_GUIDE.md`](../../docs/TEAM_INTEGRATION_GUIDE.md):

```text
src/mogtae/
├── __init__.py
├── config.py          # Hyperparameter & reproducibility config dataclasses
├── data.py            # Canonical .npz graph & feature loader
├── motifs.py          # Structural motif mining (if part of final implementation)
├── encodings.py       # Positional / structural encodings
├── model.py           # MoGTAE-v2 PyTorch module
├── train.py           # Unsupervised training loop (labels strictly withheld)
├── inference.py       # Streaming full-node anomaly scoring
└── export_hf.py       # SafeTensors + config export for Hugging Face
```
