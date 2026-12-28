# Final Automated Test Report

**Executed:** 2026-12-28  
**Environment:** Python `3.14.3` (`pytest 9.1.1`) on Windows 10

## 1. Full Local Workspace Test Suite (`python -m pytest tests/ -v`)

- **Result:** **`17 passed, 0 failed`** (`2.43s`)
- Breakdown:
  - `tests/unit/test_metrics.py` — 4/4 PASS (perfect ranking, inverse ranking, top-5% deterministic tie-break, non-finite flagging)
  - `tests/regression/test_master_results_integrity.py` — 6/6 PASS (290 unique runs, 44 executed cells, 8 pending MoGTAE-v2, 12 N/E Track 2, empty single-run SD, zero fabricated MoGTAE-v2 metrics, 100% node coverage, 0 non-finite scores, CSV==JSON, CoLA 16/16 Track 1 & GADAM 11/12 Track 2)
  - `tests/integration/test_datasets_and_registry.py` — 3/3 PASS (7 baseline registry entries, 4 rescued ANIMATE scripts, Track 1 SHA-256 + finite feature/label checks)
  - `tests/reproducibility/test_repo_consistency.py` — 4/4 PASS (all YAML configs parse, zero broken README links/images, >=20 PNG figures present, no venvs/duplicates/upstream clones in public root)

## 2. Live Saved-Score Re-Evaluation Checks

- `evaluate_saved_scores.py --model cola --dataset email-enron --seed 1`:
  - `AUROC = 0.9803424305607151` (exact match to `per_seed_metrics.csv`), `non_finite_scores = 0`, `n_nodes = 36,692`.
- `evaluate_saved_scores.py --model vgod --dataset wiki-talk --seed 1`:
  - `AUROC = 0.7305382399023992` (exact match to `VGOD_WikiTalk_Results.json`), `non_finite_scores = 0`, `n_nodes = 2,394,385`.

## 3. Historical Test Scope Disclosure

- The Dec 26 regression suite (`tests/regression/test_all_models_and_metrics.py`, **14/14 PASS** in `gadam_env`) is preserved at `local_archive/superseded_dec26/tests/regression/test_all_models_and_metrics.py`.
- The **105 regression tests** associated with `GTAE-Pattern-V2` are **not present** in this workspace and are not fabricated or reported as passed.
