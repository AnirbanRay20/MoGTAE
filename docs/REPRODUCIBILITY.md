# Reproducibility Guide

## Two Levels of Reproducibility

1. **Metric & Table Reproduction (Fast, CPU-only, Seconds):** Recompute aggregates, tables, and all 27 figures directly from verified per-seed records in `results/master/PER_SEED_RESULTS.csv` (or recompute metrics from archived score files in `local_archive/large_model_artifacts/`).
2. **Full Training Reproduction (Compute-Intensive):** Retrieve pinned upstream repos, recreate isolated Python 3.10.11 virtual environments, obtain raw/canonical datasets, and re-execute the baseline runners.

## Step-by-Step Verification

```powershell
# 1. Verify repository structure, master results, and README links
python scripts/verification/verify_repository.py

# 2. Verify dataset SHA-256 checksums (requires datasets present locally)
python scripts/data/verify_datasets.py --all

# 3. Regenerate master results from verified per-seed files
python scripts/reporting/consolidate_results.py

# 4. Regenerate all 27 publication figures
python scripts/reporting/generate_figures.py

# 5. Recompute metrics for a saved score vector (example)
python scripts/evaluation/evaluate_saved_scores.py --model cola --dataset email-enron --seed 1

# 6. Run automated test suite
pytest tests/
```

## Restoring Historical Execution Environments & Upstream Repos

```powershell
# Fetch exact pinned upstream commits into local_archive/upstream_repos/
python scripts/setup/fetch_baselines.py --all

# Download Track 1 raw archives (or follow manual fallback links on failure)
python scripts/data/download_datasets.py --all

# Recreate a model environment (example: CoLA GPU)
py -3.10 -m venv .venv_cola
.\.venv_cola\Scripts\Activate.ps1
pip install -r environments/cola/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

> **Important Note on External Artefacts:** Large raw datasets, canonical `.npz` files, checkpoints, and per-node anomaly score arrays are currently stored **locally** (in `datasets/` and `local_archive/` — gitignored) and have **not yet been published** to external cloud/Zenodo/Hugging Face storage. External clean-clone testing therefore requires manually restoring those external artefacts.
