# System Configuration Report

Three Windows hosts/environments have participated across the complete benchmark timeline:

| Period | Models Executed | OS | CPU | RAM | GPU / CUDA | Python / PyTorch |
|---|---|---|---|---|---|---|
| **Dec 26–27 (Morning)** | `GADAM`, `GRADATE`, `NLGAD`, `VGOD`, `DOMINANT` (T1) | Windows 10 (`10.0.26300`) | 16 logical CPUs | 16.80 GB | None (CPU-only) | `3.10.11` / `2.1.2+cpu` |
| **Dec 27 (Afternoon–Night)** | `CoLA` (T1), `ANIMATE` (T1) | Windows 10 (`10.0.26300`) | 6C / 12T | 15.27 GB | RTX 4050 Laptop GPU (6,140.5 MiB VRAM, CUDA 12.1) | `3.10.11` / `2.1.2+cu121` |
| **Dec 29 (Unified Integration)** | `DOMINANT` (T2), `CoLA` (T2), `ANIMATE` (T2), `ANEMONE*`, `DONE`, `PREM*` | Windows 11 (`10.0.26300`) | Intel 16 logical threads | 15.65 GB | None detected (`cuda=False`) | `3.14.3` / `2.14.0+cpu` |

> **Comparability Warning:** Wall-clock runtimes span heterogeneous hardware (CPU vs. RTX 4050 GPU) and training budgets. Do **not** interpret raw runtime ratios as controlled algorithmic speed benchmarks. Run `python main.py system-info` to inspect your current host.
