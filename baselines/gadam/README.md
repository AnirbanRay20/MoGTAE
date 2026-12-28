# GADAM Baseline

Original `GADAM` local-to-global anomaly detection on CPU (`dgl==2.2.1`, `torchdata==0.7.1`, `pygod==1.1.0`).

- **Upstream Repository:** https://github.com/PasaLab/GADAM.git
- **Pinned Commit:** `5e77705f66a9bcb9aecc7cd60b066b069e722130` (2024-01-17)
- **Licence:** `MIT`
- **Environment Spec:** [`../../environments/gadam/`](../../environments/gadam/)
- **Verified Results:** [`../../results/per_model/gadam/`](../../results/per_model/gadam/)

## Engineering & Fidelity Notes

- Non-invasive monkey-patch handles `GADAM/utils.py:47` omitting `size=(1,)` in `torch.randint(...)` under PyTorch 2.1.2.
- Upstream `GADAM/run_mini.py` imports `model_mini.py`, which is absent from the upstream repository.
- Executed full Wiki-Talk (2.39M nodes) across 3 seeds (`local_epochs=100`, `global_epochs=50`).

## Files in This Directory

- `configuration.yaml`
- `run_gadam.py`
- `run_gadam_wikitalk.py`
