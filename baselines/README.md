# Baseline Models Registry & Provenance

This registry records the exact unmodified upstream repositories evaluated in the MoGTAE baseline benchmark. Upstream repositories are kept outside the public Git tree (`local_archive/upstream_repos/`) to avoid nested `.git` links and redistributing code whose licence is absent or unclear. Use `scripts/setup/fetch_baselines.py` to retrieve exact pinned commits.

## Summary

| Model | Year / Venue | Upstream Repository | Pinned Commit | Licence | Track 1 | Track 2 | Backend / Hardware |
|---|---|---|---|---|---|---|---|
| **GADAM** | 2024 (arXiv / PasaLab) | [PasaLab/GADAM](https://github.com/PasaLab/GADAM) | `5e77705f66a9bcb9aecc7cd60b066b069e722130` | MIT | 4/4 (28 runs) | 4/4 (60 runs) | CPU (DGL 2.2.1 + PyTorch 2.1.2) |
| **GRADATE** | 2023 (AAAI 2023) | [FelixDJC/GRADATE](https://github.com/FelixDJC/GRADATE) | `08e5d91869ab662cdc7e638dd1c56c9d3a8a091f` | None stated | 4/4 (4 runs) | 4/4 (23 runs) | CPU (Pure-CSR RWR) |
| **NLGAD** | 2023 (FelixDJC) | [FelixDJC/NLGAD](https://github.com/FelixDJC/NLGAD) | `1f6152461bbb161f2de4c64d86bc0d1d6bcdfce3` | None stated | 4/4 (4 runs) | 4/4 (23 runs) | CPU (Pure-CSR RWR) |
| **VGOD** | 2023 (IEEE TKDE / goldenNormal) | [goldenNormal/vgod-github](https://github.com/goldenNormal/vgod-github) | `d09884509759d068e0ee954ebc3f3499f83a64cf` | Apache-2.0 | 4/4 (10 runs) | 4/4 (60 runs) | CPU (Exact variance + memmap) |
| **DOMINANT** | 2019 (SIAM SDM 2019) | [kaize0409/GCN_AnomalyDetection_pytorch](https://github.com/kaize0409/GCN_AnomalyDetection_pytorch) | `83fa93931164aee5386fdc74c12a5d5c46a5d62f` | None stated | 4/4 (26 runs) | N/E | CPU (Exact CSR + OOC memmap) |
| **CoLA** | 2021 (IEEE TNNLS 2021) | [TrustAGI-Lab/CoLA](https://github.com/TrustAGI-Lab/CoLA) | `c2b5273fe6368509dfc558a485764003f5f18ca3` | MIT | 4/4 (26 runs) | N/E | GPU RTX 4050 (CSR RWR, FP32) |
| **ANIMATE** | 2024 (Sensors / MDPI) | [hujingtao/ANIMATE](https://github.com/hujingtao/ANIMATE) | `7fec407d2773bb4e2eac4dc980ef059a06160dc4` | None stated | 4/4 (26 runs) | N/E | GPU RTX 4050 (CSR APSP, TF32) |

## Custom Runner Layout

Each `baselines/<model>/` directory contains the **actual custom execution scripts** responsible for the reported metrics, cleanly separated from upstream source code:

- `gadam/` — `run_gadam.py`, `run_gadam_wikitalk.py`
- `gradate/` — `run_gradate.py`, `run_gradate_wikitalk.py`
- `nlgad/` — `run_nlgad.py`, `run_nlgad_wikitalk.py`
- `vgod/` — `run_vgod.py`, `run_vgod_wikitalk.py`, `run_vgod_wikitalk_exact.py`, `verify_equivalence.py`
- `dominant/` — `run_dominant_exact.py`, `run_dominant_wikitalk_exact.py`, `generate_reports.py`, equivalence self-test logs
- `cola/` — `cola_sampler.py`, `run_cola_gpu.py`, `hardware_and_env_check.py`, `generate_reports.py`
- `animate/` — `animate_sampler.py`, `run_animate_gpu.py`, `hardware_check.py`, `generate_reports.py` *(rescued intact from the mixed `animate_gpu/` virtual environment directory)*

> **Note:** The historical runner scripts were preserved unmodified with their original relative imports; see each baseline's execution note or `scripts/training/run_benchmark.py` for invoking them against `local_archive/upstream_repos/`.
