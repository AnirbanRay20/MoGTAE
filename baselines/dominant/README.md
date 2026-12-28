# DOMINANT Baseline

Original `DOMINANT` (`GCN_AnomalyDetection_pytorch`, Ding et al., SDM 2019) on CPU.

- **Upstream Repository:** https://github.com/kaize0409/GCN_AnomalyDetection_pytorch.git
- **Pinned Commit:** `83fa93931164aee5386fdc74c12a5d5c46a5d62f` (2021-09-12)
- **Licence:** `UNKNOWN`
- **Environment Spec:** [`../../environments/dominant/`](../../environments/dominant/)
- **Verified Results:** [`../../results/per_model/dominant/`](../../results/per_model/dominant/)

## Engineering & Fidelity Notes

- Exact `O(N*D^2)` inner-product structural loss identity avoids dense `N x N` adjacency materialization.
- Manual backward (`run_dominant_exact.py`) and out-of-core memmap (`run_dominant_wikitalk_exact.py`) verified against untouched dense upstream model (`max grad diff 4.47e-08` and `2.98e-08`).
- Preserves upstream `Attribute_Decoder` final `F.relu`, causing a reconstruction floor on negative z-scored features (57.6%–81.7% negative entries) — documented transparently rather than silently modified.

## Files in This Directory

- `configuration.yaml`
- `generate_reports.py`
- `run_dominant_exact.py`
- `run_dominant_wikitalk_exact.py`
- `selftest_exact_original_log.txt`
- `selftest_ooc_wikitalk_log.txt`
