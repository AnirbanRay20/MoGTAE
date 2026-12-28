# Contributing to MoGTAE

Thank you for contributing to **MoGTAE** (*Motif-Guided Graph Transformer Autoencoder*).

## Core Principles

1. **Scientific Integrity:** Never fabricate metrics, extrapolate single-run standard deviations, conceal failed runs, or leak ground-truth anomaly labels into training, checkpoint selection, or threshold calibration.
2. **Canonical Data Preservation:** Never silently overwrite `datasets/raw/` or `datasets/processed/track1_adapted/`. Any new preprocessing protocol must write to a separate versioned directory.
3. **Single Source of Truth:** All reported metrics, README tables, figures, and manuscript tables must derive strictly from `results/master/MASTER_RESULTS.csv` and `results/master/PER_SEED_RESULTS.csv`.
4. **No Large Binaries or Environments in Git:** Keep virtual environments, checkpoints, raw datasets, and large score archives outside the tracked Git tree (see `.gitignore` and `docs/ARTIFACT_STORAGE_POLICY.md`).

## Branch & PR Workflow

1. Create a feature branch from `main` (e.g. `feat/mogtae-v2-integration` or `fix/readme-typo`).
2. Follow British/Indian English spelling in original documentation.
3. Run verification checks before opening a pull request:
   ```powershell
   pytest tests/
   python scripts/verification/verify_repository.py
   ```
4. For integrating **MoGTAE-v2**, follow [`docs/TEAM_INTEGRATION_GUIDE.md`](docs/TEAM_INTEGRATION_GUIDE.md).
