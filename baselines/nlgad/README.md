# NLGAD Baseline

Original `NLGAD` normal-likelihood contrastive learning on CPU using pure-CSR RWR sampling.

- **Upstream Repository:** https://github.com/FelixDJC/NLGAD.git
- **Pinned Commit:** `1f6152461bbb161f2de4c64d86bc0d1d6bcdfce3` (2023-12-01)
- **Licence:** `UNKNOWN`
- **Environment Spec:** [`../../environments/nlgad/`](../../environments/nlgad/)
- **Verified Results:** [`../../results/per_model/nlgad/`](../../results/per_model/nlgad/)

## Engineering & Fidelity Notes

- Replaces legacy Python 3.7 `dgl==0.4.1` RWR sampling and dense `adj.todense()` (22.93 TB on Wiki-Talk) with pure-CSR operations.
- Wiki-Talk ran with CPU-feasible reduced budget (`4` epochs, `select_epoch=2`, `1` inference round, `peak_rss=758.6 MB`).

## Files in This Directory

- `configuration.yaml`
- `run_nlgad.py`
- `run_nlgad_wikitalk.py`
