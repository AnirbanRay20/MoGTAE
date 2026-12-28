# Reproducibility Validation Report

**Executed:** 2026-12-28  

## 1. Dataset Checksum Verification (`scripts/data/verify_datasets.py --all`)

- **Result:** **`9 verified, 0 missing, 0 mismatched`**
  - All 4 immutable Track 1 raw archives (`BlogCatalog-dataset.zip`, `email-Enron.txt.gz`, `soc-sign-epinions.txt.gz`, `wiki-Talk.txt.gz`)
  - All 4 canonical `seed=42` Track 1 processed `.npz` files
  - `local_archive/upstream_repos/GADAM/data/data.rar`

## 2. Isolated Clean-Copy Reproducibility Test

A temporary clean directory containing **567 public GitHub-ready files only** (excluding `local_archive/`, `.git/`, raw/processed datasets, and all 6 virtual environments) was tested independently:

| Command | Exit Code | Outcome |
|---|---:|---|
| `python scripts/verification/verify_repository.py` | 0 | 0 missing files, 44/44 cells, 290/290 runs, 7/7 registry entries, 0 broken README links |
| `python scripts/setup/fetch_baselines.py --list` | 0 | Listed all 7 pinned upstream baseline commits & licences |
| `python scripts/data/download_datasets.py --list` | 0 | Listed all 8 dataset retrieval specs |
| `python scripts/reporting/consolidate_results.py` | 0 | Recomputed 290 runs, 44 cells, 0 discrepancies |
| `python scripts/reporting/generate_figures.py` | 0 | Regenerated all 27 publication figures |
| `python -m pytest tests/ -q` | 0 | **16 passed, 1 skipped** (Track 1 `.npz` test skipped cleanly without external datasets) |

## 3. Scope Limitation

Full training reproduction and clean-clone live downloads were **not** executed because external artefact hosting (datasets/checkpoints/scores) and upstream network access are out of scope for this offline sandbox consolidation pass.
