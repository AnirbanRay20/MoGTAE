# CoLA Baseline

Original `CoLA` (`TrustAGI-Lab/CoLA`, Liu et al., TNNLS 2021) on NVIDIA RTX 4050 GPU (`FP32`).

- **Upstream Repository:** https://github.com/TrustAGI-Lab/CoLA.git
- **Pinned Commit:** `c2b5273fe6368509dfc558a485764003f5f18ca3` (2021-05-12)
- **Licence:** `MIT`
- **Environment Spec:** [`../../environments/cola/`](../../environments/cola/)
- **Verified Results:** [`../../results/per_model/cola/`](../../results/per_model/cola/)

## Engineering & Fidelity Notes

- Exact vectorized CSR RWR sampler (`cola_sampler.py`) replaces legacy DGL 0.4.0 dependency.
- Handles singleton final batch on Wiki-Talk (`2,394,385 % 128 == 1`) and uses `O(N)` streaming `float64` score accumulation.
- Executed at **full budget** (`400` epochs, `256` inference rounds, `26` runs) across all 4 Track 1 datasets (`104–960 MiB` peak VRAM).
- Achieved the **highest observed Track 1 mean** across all 16 dataset×metric comparisons.

## Files in This Directory

- `cola_sampler.py`
- `configuration.yaml`
- `generate_reports.py`
- `hardware_and_env_check.py`
- `run_cola_gpu.py`
