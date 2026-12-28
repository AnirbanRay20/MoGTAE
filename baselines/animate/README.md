# ANIMATE Baseline

Original `ANIMATE` (`hujingtao/ANIMATE`, Hu et al., Sensors 2024) on NVIDIA RTX 4050 GPU (`TF32`).

- **Upstream Repository:** https://github.com/hujingtao/ANIMATE.git
- **Pinned Commit:** `7fec407d2773bb4e2eac4dc980ef059a06160dc4` (2024-07-22)
- **Licence:** `UNKNOWN`
- **Environment Spec:** [`../../environments/animate/`](../../environments/animate/)
- **Verified Results:** [`../../results/per_model/animate/`](../../results/per_model/animate/)

## Engineering & Fidelity Notes

- Preserves exact upstream `GraphMAE` architecture and `collator.py` padding (`+1` shift, `padding_idx=0`, `-inf` attention bias).
- Rescued 4 custom runner scripts intact from the mixed `animate_gpu/` virtual environment directory.
- Bug fixes over upstream `train.py`: added missing `optimizer.zero_grad(set_to_none=True)` and clamped Self-Paced (SP) zero-denominator (`>= 1e-12`).
- Vectorized `[3, 3]` CSR ego-subgraph sampler + exact APSP (verified `0` diff vs `scipy` Floyd-Warshall).
- **Reduced-budget notice:** Wiki-Talk ran `20` epochs / `16` inference rounds (vs `50` / `64` on Email-Enron, BlogCatalog, Epinions).

## Files in This Directory

- `animate_sampler.py`
- `configuration.yaml`
- `generate_reports.py`
- `hardware_check.py`
- `run_animate_gpu.py`
