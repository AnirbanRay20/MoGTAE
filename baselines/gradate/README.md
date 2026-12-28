# GRADATE Baseline

Original `GRADATE` multi-scale contrastive learning on CPU using pure-CSR RWR sampling.

- **Upstream Repository:** https://github.com/FelixDJC/GRADATE.git
- **Pinned Commit:** `08e5d91869ab662cdc7e638dd1c56c9d3a8a091f` (2023-12-01)
- **Licence:** `UNKNOWN`
- **Environment Spec:** [`../../environments/gradate/`](../../environments/gradate/)
- **Verified Results:** [`../../results/per_model/gradate/`](../../results/per_model/gradate/)

## Engineering & Fidelity Notes

- Replaces legacy Python 3.7 `dgl==0.4.1` RWR sampling and dense `adj.todense()` (45.86 TB on Wiki-Talk) with pure-CSR NumPy/SciPy operations.
- Wiki-Talk ran with CPU-feasible reduced budget (`3` epochs, `1` inference round, `batch_size=2048`, `peak_rss=710.08 MB`).

## Files in This Directory

- `configuration.yaml`
- `run_gradate.py`
- `run_gradate_wikitalk.py`
