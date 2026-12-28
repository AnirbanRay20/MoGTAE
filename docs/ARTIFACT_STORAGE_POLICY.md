# Artefact Storage Policy

| Storage Tier | Included Artefacts | Size Policy | Remote Status |
|---|---|---|---|
| **GitHub (`MoGTAE`)** | Original scripts, configs, environment specs, dataset retrieval/verification scripts, checksums, master result tables, compact per-seed CSVs/JSONs, publication figures, tests, docs, LaTeX/Word manuscripts | Keep lean (< ~50 MB total) | Ready for team review (not pushed in this task) |
| **External Research Storage (currently local `local_archive/` & `datasets/`)** | Raw dataset archives (~33 MB), processed `.npz` datasets (~100 MB), `gadam_bins/` (802 MB), full training checkpoints, large per-node anomaly score arrays (> 2 MB), quarantined duplicate `my working/`, 6 Python venvs (~12 GB), upstream clones | Unrestricted externally; **gitignored** locally | Local only — not yet published to Zenodo/OSF/cloud |
| **Future Hugging Face (`MoGTAE-v2`)** | Final trained `MoGTAE-v2` weights (`model.safetensors`), `config.json`, `preprocessing_config.json`, `inference.py`, model card, toy example | Model-release scoped | **Planned — not created or uploaded** |

See [`../results/artifact_manifest.json`](../results/artifact_manifest.json) for full SHA-256 checksums and local recovery paths.
