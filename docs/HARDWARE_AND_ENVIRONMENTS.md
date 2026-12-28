# Hardware & Execution Environments

## Verified Hardware Configurations

Two Windows 10 (build `10.0.26300-SP0`) hosts were used across the completed benchmark:

| Period | Models Executed | CPU | RAM | GPU / CUDA | PyTorch |
|---|---|---|---|---|---|
| **Dec 26–27 (Morning)** | GADAM, GRADATE, NLGAD, VGOD, DOMINANT | 16 logical CPUs | 16.80 GB | None (CPU-only) | `2.1.2+cpu` |
| **Dec 27 (Afternoon–Night)** | CoLA, ANIMATE | 6 physical / 12 logical CPUs | 15.27 GB | NVIDIA GeForce RTX 4050 Laptop GPU (5.997 GB / 6,140.5 MiB VRAM, CUDA 12.1, cuDNN 8801) | `2.1.2+cu121` |

> **Comparability Warning:** CPU and GPU runtimes were measured on **different hardware and training budgets**. Do not directly treat raw wall-clock runtime ratios between CPU and GPU models as algorithmic efficiency comparisons.

## Training Budget Matrix (Track 1)

| Model | Device / Precision | BlogCatalog (88K) | Email-Enron | Epinions | Wiki-Talk (2.39M) |
|---|---|---|---|---|---|
| **GADAM** | CPU / FP32 | n=5 (dec26 CPU) | n=15 (dec26 CPU) | n=5 (dec26 CPU) | n=3 (`100+50` ep) |
| **GRADATE** | CPU / FP32 | n=1 (`10` ep, `4` rnd) | n=1 (`25` ep, `8` rnd) | n=1 (`12` ep, `4` rnd) | n=1 (`3` ep, `1` rnd) |
| **NLGAD** | CPU / FP32 | n=1 (`15` ep, `4` rnd) | n=1 (`25` ep, `8` rnd) | n=1 (`12` ep, `4` rnd) | n=1 (`4` ep, `1` rnd) |
| **VGOD** | CPU / FP32 | n=1 (dec26 CPU) | n=5 (dec26 CPU) | n=3 (dec26 CPU) | n=1 (`100` ep, `10` str) |
| **DOMINANT** | CPU / FP32 | n=5 (`100` ep, lowmem) | n=15 (`100` ep, lowmem) | n=5 (`100` ep, lowmem) | n=1 (`100` ep, OOC) |
| **CoLA** | RTX 4050 / FP32 | n=5 (`400` ep, `256` rnd) | n=15 (`400` ep, `256` rnd) | n=5 (`400` ep, `256` rnd) | n=1 (`400` ep, `256` rnd) |
| **ANIMATE** | RTX 4050 / TF32 | n=5 (`50` ep, `64` rnd) | n=15 (`50` ep, `64` rnd) | n=5 (`50` ep, `64` rnd) | n=1 (**reduced: `20` ep, `16` rnd**) |

See [`../environments/README.md`](../environments/README.md) for exact pinned requirements files.
