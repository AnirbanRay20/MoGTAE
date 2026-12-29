# MoGTAE
### Motif-Guided Graph Transformer Autoencoder

> *Learning structural patterns to detect anomalous behaviour in attributed graphs.*

---

## Project Status

| Component | Status |
|---|---|
| **Unified Baseline Benchmark** | **Completed** — **10** baseline model families, 2 canonical tracks, 8 datasets, **80 / 80 executed model–dataset cells**, **606 verified per-seed runs** |
| **Authoritative Master Results** | **Consolidated** — [`results/master/`](results/master/) (**0 duplicate rows**, **0 non-finite scores**, **100%** node coverage incl. `2,394,385` nodes on `Wiki-Talk`) |
| **Historical Collaborator Contribution** | **Archived Separately** — [`contributions/anemone_done_prem/`](contributions/anemone_done_prem/README.md) (`21` single-seed independent rows; never merged into official aggregates) |
| **Proposed Model (`MoGTAE-v2`)** | **Pending team integration** (historical ID: `GTAE-Pattern-V2`) — reserved under [`src/mogtae/`](src/mogtae/README.md) |
| **Hugging Face Model Release** | **Planned** — templates ready under [`deployment/huggingface/`](deployment/huggingface/README.md) (no remote repository or weights yet) |
| **GraphSentinel Platform** | **Planned future application** (network-flow processing, threat classification, risk scoring, dashboard, alerting not implemented) |

---

## 1. Project Overview

**MoGTAE** (*Motif-Guided Graph Transformer Autoencoder*) is an academic research project (*Intelligent Network Anomaly Detection and Threat Identification Framework*) conducted at the Department of Computer Science and Engineering, JIS College of Engineering, Kalyani (Academic Session 2026–2027).

> **Scope note:** The proposed `MoGTAE-v2` model is intended to combine structural motif mining, Random Walk Structural Encodings, Laplacian Positional Encodings, Motif Feature Encodings, masked Graph Transformer reconstruction, self-paced learning, and multi-channel anomaly scoring. **Those proposed `MoGTAE-v2` components are pending integration** and are not implemented in this baseline-benchmark release.

This repository delivers the audited, reproducible **10-family unsupervised Graph Anomaly Detection (GAD) benchmark** across two canonical evaluation tracks up to the 2.39-million-node **Wiki-Talk** network, with a unified CLI (`main.py`), immutable configurations, strict label isolation, and single-source-of-truth results.

---

## 2. Research Motivation & Objectives

1. Establish a reproducible, leak-free multi-model GAD benchmark covering both large-scale real-world topologies with canonical synthetic anomalies (**Track 1**) and attributed graph benchmarks (**Track 2**).
2. Standardise collaborator-contributed `ANEMONE`, `DONE`, and `PREM` implementations alongside the 7 original official baselines (`GADAM`, `GRADATE`, `NLGAD`, `VGOD`, `DOMINANT`, `CoLA`, `ANIMATE`) without rewriting their mathematical cores or mixing incompatible protocols.
3. Preserve **exact**, mathematically equivalent scalability adaptations so baselines execute up to 2.39M nodes on consumer hardware.
4. Provide SHA-256 dataset and result provenance, pinned upstream commit retrieval, automated regression testing, Springer-ready LaTeX sources, and a clean integration contract for **MoGTAE-v2**.

---

## 3. Research Methodology & Architecture

![Unified Benchmark Pipeline Architecture](results/figures/pipeline_architecture.png)

All models interact with canonical datasets strictly through `src/benchmark/`:
- `benchmark.datasets.loader.load_canonical_dataset()` separates `GraphInputs` (adjacency + node features, no labels) from `EvaluationLabels` (`y`, `str_y`, `attr_y`).
- `benchmark.adapters.registry.MODEL_REGISTRY` exposes a uniform adapter interface (`prepare_model_inputs`, `build_model`, `fit`, `score_nodes`) across all 10 families.
- `benchmark.evaluation.metrics.evaluate_post_hoc()` delegates directly to the canonical evaluator (`scripts/evaluation/evaluate_metrics.py`) only after node-wise anomaly scores are frozen.
- `benchmark.execution.runner.run_cell()` enforces sequential execution, `100%` node coverage, finite-score validation, automatic resume, and strict skip-existing semantics.

---

## 4. Canonical Benchmark Tracks & Datasets

### Track 1 — Real-World Topologies with Canonical Synthetic Anomalies

Canonical preprocessing preserves the 14 clean-graph topological features (+ 5 signed-polarity features for Epinions = 19D), z-score standardisation, anomaly-injection seed `42`, structural clique size `m = 15`, contextual candidate size `k = 50`, and ~5% total injected anomalies.

| Dataset | Nodes | Raw Edge Lines | Features | Anomalies | Source |
|---|---:|---:|---:|---:|---|
| **BlogCatalog (88K)** | 88,784 | 4,186,390 | 14 | 4,440 (synth.) | ASU Social Computing |
| **Email-Enron** | 36,692 | 367,662 | 14 | 1,830 (synth.) | Stanford SNAP |
| **Epinions** | 131,828 | 841,372 | 19 | 6,600 (synth.) | Stanford SNAP (signed) |
| **Wiki-Talk** | 2,394,385 | 5,021,410 | 14 | 119,730 (synth.) | Stanford SNAP |

### Track 2 — Attributed Graph Anomaly Detection Benchmarks

| Dataset | Nodes | Edges | Features | Anomalies | Source |
|---|---:|---:|---:|---:|---|
| **BlogCatalog_5K** | 5,196 | 345,556 | 8,189 | 300 (synth.) | GADAM `data.rar` / PyGOD |
| **Books** | 1,418 | 3,695 | 21 | 28 (organic) | GADAM `data.rar` |
| **Disney** | 124 | 335 | 28 | 6 (organic) | GADAM `data.rar` |
| **Reddit** | 10,984 | 168,016 | 64 | 366 (organic) | GADAM `data.rar` |

> **Important:** `BlogCatalog (88K)` (Track 1) and `BlogCatalog_5K` (Track 2) are completely distinct datasets.

---

## 5. Supported Baseline Models & Exact Variants

| Model Family | Exact Variant(s) | Upstream / Source Provenance | Licence | Track 1 | Track 2 |
|---|---|---|---|---|---|
| **GADAM** | `GADAM` | [PasaLab/GADAM](https://github.com/PasaLab/GADAM) (`5e77705f`) | MIT | 4/4 (n=28) | 4/4 (n=60) |
| **GRADATE** | `GRADATE` (CSR) | [FelixDJC/GRADATE](https://github.com/FelixDJC/GRADATE) (`08e5d918`) | None stated | 4/4 (n=4) | 4/4 (n=23) |
| **NLGAD** | `NLGAD` (CSR) | [FelixDJC/NLGAD](https://github.com/FelixDJC/NLGAD) (`1f615246`) | None stated | 4/4 (n=4) | 4/4 (n=23) |
| **VGOD** | `VGOD` (exact variance + memmap) | [goldenNormal/vgod-github](https://github.com/goldenNormal/vgod-github) (`d0988450`) | Apache-2.0 | 4/4 (n=10) | 4/4 (n=60) |
| **DOMINANT** | `DOMINANT` (CSR OOC, upstream `F.relu`) | [kaize0409/GCN_AnomalyDetection_pytorch](https://github.com/kaize0409/GCN_AnomalyDetection_pytorch) (`83fa9393`) | None stated | 4/4 (n=26) | 4/4 (n=48) |
| **CoLA** | `CoLA` (CSR RWR) | [TrustAGI-Lab/CoLA](https://github.com/TrustAGI-Lab/CoLA) (`c2b5273f`) | MIT | 4/4 (n=26) | 4/4 (n=36) |
| **ANIMATE** | `ANIMATE` (GraphMAE Transformer) | [hujingtao/ANIMATE](https://github.com/hujingtao/ANIMATE) (`7fec407d`) | None stated | 4/4 (n=26) | 4/4 (n=10) |
| **ANEMONE** | `ANEMONE-Enhanced` (T1) / `ANEMONE-Approx` (`ExactANEMONE`, T2) | `contributions/anemone_done_prem/` (`GRAND-Lab/ANEMONE` `f5558a42` ref.) | See README | 4/4 (n=26) | 4/4 (n=48) |
| **DONE** | `ExactDONENet` | `contributions/anemone_done_prem/` (canonical simple CSR fix) | See README | 4/4 (n=26) | 4/4 (n=48) |
| **PREM** | `PREM-Enhanced` (T1) / `ExactPREMNet` (T2) | `contributions/anemone_done_prem/` | See README | 4/4 (n=26) | 4/4 (n=48) |
| **MoGTAE-v2** | Proposed (`GTAE-Pattern-V2`) | Reserved under `src/mogtae/` | Pending | Pending | Pending |

> **`ANEMONE` vs. `ANIMATE`:** These are **completely distinct models**. `ANIMATE` is a GraphMAE-style Graph Transformer baseline; `ANEMONE` (`ANEMONE-Enhanced` / `ANEMONE-Approx`) is a contrastive patch-level GNN baseline integrated from the collaborator contribution.

---

## 6. Installation & System Requirements

- **Current verification host:** Windows 11 (`10.0.26300-SP0`), 16 logical CPU threads, `15.65 GB` RAM, CPU-only (`torch 2.14.0+cpu`, Python `3.14.3`).
- **Historical GPU baseline host (original Track 1 `CoLA`/`ANIMATE`):** NVIDIA GeForce RTX 4050 Laptop GPU (`6 GB` VRAM, CUDA `12.1`, `torch 2.1.2+cu121`, Python `3.10.11`).
- **Model-specific legacy environments:** Documented under [`environments/README.md`](environments/README.md) when separate PyTorch/DGL/PyG pins are needed.

```bash
git clone https://github.com/AnirbanRay20/MoGTAE.git
cd MoGTAE

python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate

pip install -e .
python main.py system-info
```

---

## 7. Command-Line Usage (`main.py`)

`main.py` is the unified orchestration entry point (defaulting to non-destructive skip-existing execution):

```bash
python main.py --help
python main.py list-models
python main.py list-datasets
python main.py system-info
python main.py download --dataset all
python main.py prepare --track all
python main.py verify --track all
python main.py plan --track all
python main.py run --model all --track all --missing-only --device auto
python main.py run --model anemone --track all --missing-only --device auto
python main.py reproduce --config configs/experiments/canonical.yaml
python main.py resume
python main.py results --track all
python main.py report --format all
```

---

## 8. Experimental Results (Authoritative Master Tables)

Source of truth: [`results/master/MASTER_RESULTS.csv`](results/master/MASTER_RESULTS.csv) | [`MASTER_RESULTS.xlsx`](results/master/MASTER_RESULTS.xlsx) | [`MASTER_COMPARISON_TABLE.md`](results/master/MASTER_COMPARISON_TABLE.md) | [`PER_SEED_RESULTS.csv`](results/master/PER_SEED_RESULTS.csv)

<!-- MASTER_RESULTS_START -->
**Auto-generated from [`results/master/MASTER_RESULTS.csv`](results/master/MASTER_RESULTS.csv)** (**80 / 80** standardised baseline cells, **606** verified per-seed runs).

### Track 1 — Real-World Topologies with Canonical Synthetic Anomalies (`seed=42`)

| Dataset | Metric | GADAM | GRADATE | NLGAD | VGOD | DOMINANT | CoLA | ANIMATE | ANEMONE* | DONE | PREM* | MoGTAE-v2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BlogCatalog (88K) | AUROC | 0.5243 ± 0.0377 (n=5) | 0.8508 (n=1) | 0.8983 (n=1) | 0.5846 (n=1) | 0.8406 ± 0.0043 (n=5) | **0.9492 ± 0.0077 (n=5)** | 0.6404 ± 0.0962 (n=5) | 0.9416 ± 0.0023 (n=5) | 0.9158 ± 0.0050 (n=5) | 0.9286 ± 0.0029 (n=5) | Pending Integration |
| BlogCatalog (88K) | AUPRC | 0.0783 ± 0.0300 (n=5) | 0.4090 (n=1) | 0.5480 (n=1) | 0.2132 (n=1) | 0.3150 ± 0.0205 (n=5) | **0.7363 ± 0.0226 (n=5)** | 0.1523 ± 0.0410 (n=5) | 0.5183 ± 0.0059 (n=5) | 0.4464 ± 0.0147 (n=5) | 0.3684 ± 0.0088 (n=5) | Pending Integration |
| BlogCatalog (88K) | AP | 0.0784 ± 0.0300 (n=5) | 0.4092 (n=1) | 0.5481 (n=1) | 0.2134 (n=1) | 0.3152 ± 0.0205 (n=5) | **0.7363 ± 0.0226 (n=5)** | 0.1525 ± 0.0410 (n=5) | 0.5185 ± 0.0059 (n=5) | 0.4466 ± 0.0147 (n=5) | 0.3687 ± 0.0088 (n=5) | Pending Integration |
| BlogCatalog (88K) | Best F1 | 0.1090 ± 0.0131 (n=5) | 0.4885 (n=1) | 0.5605 (n=1) | 0.3400 (n=1) | 0.4326 ± 0.0159 (n=5) | **0.6986 ± 0.0185 (n=5)** | 0.2089 ± 0.0577 (n=5) | 0.5297 ± 0.0057 (n=5) | 0.5522 ± 0.0054 (n=5) | 0.4196 ± 0.0083 (n=5) | Pending Integration |
| Email-Enron | AUROC | 0.8044 ± 0.0287 (n=15) | 0.9495 (n=1) | 0.9438 (n=1) | 0.7217 ± 0.0052 (n=5) | 0.8715 ± 0.0136 (n=15) | **0.9831 ± 0.0023 (n=15)** | 0.7013 ± 0.0617 (n=15) | 0.9597 ± 0.0022 (n=15) | 0.8521 ± 0.0067 (n=15) | 0.9462 ± 0.0033 (n=15) | Pending Integration |
| Email-Enron | AUPRC | 0.1842 ± 0.0566 (n=15) | 0.6335 (n=1) | 0.5726 (n=1) | 0.3009 ± 0.0171 (n=5) | 0.3751 ± 0.0356 (n=15) | **0.8318 ± 0.0173 (n=15)** | 0.1717 ± 0.0610 (n=15) | 0.6069 ± 0.0099 (n=15) | 0.3050 ± 0.0230 (n=15) | 0.5165 ± 0.0106 (n=15) | Pending Integration |
| Email-Enron | AP | 0.1844 ± 0.0566 (n=15) | 0.6337 (n=1) | 0.5729 (n=1) | 0.3010 ± 0.0171 (n=5) | 0.3757 ± 0.0356 (n=15) | **0.8318 ± 0.0173 (n=15)** | 0.1721 ± 0.0610 (n=15) | 0.6074 ± 0.0099 (n=15) | 0.3056 ± 0.0230 (n=15) | 0.5171 ± 0.0106 (n=15) | Pending Integration |
| Email-Enron | Best F1 | 0.2522 ± 0.0294 (n=15) | 0.6341 (n=1) | 0.5947 (n=1) | 0.3606 ± 0.0137 (n=5) | 0.4823 ± 0.0453 (n=15) | **0.7684 ± 0.0175 (n=15)** | 0.2430 ± 0.0801 (n=15) | 0.5993 ± 0.0122 (n=15) | 0.4329 ± 0.0454 (n=15) | 0.5197 ± 0.0120 (n=15) | Pending Integration |
| Epinions | AUROC | 0.6765 ± 0.0277 (n=5) | 0.9150 (n=1) | 0.9247 (n=1) | 0.7398 ± 0.0140 (n=3) | 0.8557 ± 0.0046 (n=5) | **0.9654 ± 0.0042 (n=5)** | 0.8030 ± 0.1157 (n=5) | 0.8737 ± 0.0062 (n=5) | 0.8560 ± 0.0035 (n=5) | 0.8981 ± 0.0023 (n=5) | Pending Integration |
| Epinions | AUPRC | 0.0891 ± 0.0135 (n=5) | 0.4698 (n=1) | 0.4690 (n=1) | 0.5094 ± 0.0350 (n=3) | 0.3459 ± 0.0166 (n=5) | **0.7071 ± 0.0119 (n=5)** | 0.3089 ± 0.1524 (n=5) | 0.4380 ± 0.0058 (n=5) | 0.2820 ± 0.0044 (n=5) | 0.3357 ± 0.0042 (n=5) | Pending Integration |
| Epinions | AP | 0.0892 ± 0.0135 (n=5) | 0.4699 (n=1) | 0.4691 (n=1) | 0.5095 ± 0.0350 (n=3) | 0.3461 ± 0.0166 (n=5) | **0.7071 ± 0.0119 (n=5)** | 0.3090 ± 0.1524 (n=5) | 0.4381 ± 0.0059 (n=5) | 0.2821 ± 0.0044 (n=5) | 0.3359 ± 0.0042 (n=5) | Pending Integration |
| Epinions | Best F1 | 0.1556 ± 0.0138 (n=5) | 0.5215 (n=1) | 0.5169 (n=1) | 0.5741 ± 0.0083 (n=3) | 0.4425 ± 0.0180 (n=5) | **0.7020 ± 0.0161 (n=5)** | 0.3789 ± 0.1629 (n=5) | 0.4619 ± 0.0056 (n=5) | 0.4026 ± 0.0034 (n=5) | 0.3873 ± 0.0042 (n=5) | Pending Integration |
| Wiki-Talk | AUROC | 0.6153 ± 0.0883 (n=3) | 0.8811 (n=1) | 0.8731 (n=1) | 0.7305 (n=1) | 0.9396 (n=1) | **0.9955 (n=1)** | 0.5380† (n=1) | 0.9593 (n=1) | 0.9398 (n=1) | 0.9296 (n=1) | Pending Integration |
| Wiki-Talk | AUPRC | 0.2554 ± 0.0442 (n=3) | 0.4673 (n=1) | 0.4241 (n=1) | 0.1583 (n=1) | 0.4054 (n=1) | **0.9187 (n=1)** | 0.1748† (n=1) | 0.5522 (n=1) | 0.4064 (n=1) | 0.2840 (n=1) | Pending Integration |
| Wiki-Talk | AP | 0.2554 ± 0.0442 (n=3) | 0.4673 (n=1) | 0.4241 (n=1) | 0.1583 (n=1) | 0.4055 (n=1) | **0.9187 (n=1)** | 0.1748† (n=1) | 0.5522 (n=1) | 0.4064 (n=1) | 0.2840 (n=1) | Pending Integration |
| Wiki-Talk | Best F1 | 0.3026 ± 0.0432 (n=3) | 0.5424 (n=1) | 0.4983 (n=1) | 0.3104 (n=1) | 0.4650 (n=1) | **0.8526 (n=1)** | 0.3141† (n=1) | 0.5311 (n=1) | 0.4926 (n=1) | 0.4726 (n=1) | Pending Integration |

### Track 2 — Attributed Graph Anomaly Detection Benchmarks

| Dataset | Metric | GADAM | GRADATE | NLGAD | VGOD | DOMINANT | CoLA | ANIMATE | ANEMONE* | DONE | PREM* | MoGTAE-v2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BlogCatalog_5K | AUROC | **0.7552 ± 0.0025 (n=15)** | 0.6198 ± 0.0062 (n=2) | 0.6518 ± 0.0070 (n=2) | 0.6274 ± 0.0033 (n=15) | 0.7467 ± 0.0001 (n=3) | 0.7071 ± 0.0128 (n=3) | 0.7148 (n=1) | 0.5190 ± 0.0205 (n=3) | 0.6443 ± 0.0003 (n=3) | 0.7077 ± 0.0022 (n=3) | Pending Integration |
| BlogCatalog_5K | AUPRC | 0.2512 ± 0.0085 (n=15) | 0.1214 ± 0.0062 (n=2) | 0.1382 ± 0.0088 (n=2) | 0.1276 ± 0.0018 (n=15) | 0.3175 ± 0.0001 (n=3) | 0.1244 ± 0.0091 (n=3) | 0.2425 (n=1) | 0.0634 ± 0.0037 (n=3) | 0.1580 ± 0.0002 (n=3) | **0.3439 ± 0.0288 (n=3)** | Pending Integration |
| BlogCatalog_5K | AP | 0.2529 ± 0.0082 (n=15) | 0.1230 ± 0.0062 (n=2) | 0.1396 ± 0.0083 (n=2) | 0.1301 ± 0.0018 (n=15) | 0.3204 ± 0.0001 (n=3) | 0.1256 ± 0.0092 (n=3) | 0.2452 (n=1) | 0.0645 ± 0.0037 (n=3) | 0.1605 ± 0.0002 (n=3) | **0.3446 ± 0.0287 (n=3)** | Pending Integration |
| BlogCatalog_5K | Best F1 | 0.3351 ± 0.0107 (n=15) | 0.1715 ± 0.0013 (n=2) | 0.1755 ± 0.0009 (n=2) | 0.1614 ± 0.0035 (n=15) | **0.4404 ± 0.0000 (n=3)** | 0.2711 ± 0.0016 (n=3) | 0.3629 (n=1) | 0.1167 ± 0.0055 (n=3) | 0.2328 ± 0.0009 (n=3) | 0.3849 ± 0.0247 (n=3) | Pending Integration |
| Books | AUROC | 0.5984 ± 0.0515 (n=15) | 0.5107 ± 0.0497 (n=5) | 0.4711 ± 0.0587 (n=5) | 0.3561 ± 0.0137 (n=15) | 0.4446 ± 0.0017 (n=15) | 0.5000 ± 0.0000 (n=15) | **0.6814 ± 0.0020 (n=3)** | 0.4970 ± 0.0294 (n=15) | 0.5404 ± 0.0045 (n=15) | 0.6006 ± 0.0296 (n=15) | Pending Integration |
| Books | AUPRC | 0.0275 ± 0.0068 (n=15) | 0.0197 ± 0.0025 (n=5) | 0.0179 ± 0.0023 (n=5) | 0.0137 ± 0.0003 (n=15) | 0.0160 ± 0.0000 (n=15) | **0.5099‡ ± 0.0000 (n=15)** | 0.0362 ± 0.0011 (n=3) | 0.0236 ± 0.0091 (n=15) | 0.0226 ± 0.0003 (n=15) | 0.0264 ± 0.0025 (n=15) | Pending Integration |
| Books | AP | 0.0294 ± 0.0074 (n=15) | 0.0217 ± 0.0039 (n=5) | 0.0194 ± 0.0027 (n=5) | 0.0154 ± 0.0003 (n=15) | 0.0169 ± 0.0001 (n=15) | 0.0197 ± 0.0000 (n=15) | **0.0389 ± 0.0012 (n=3)** | 0.0259 ± 0.0094 (n=15) | 0.0244 ± 0.0004 (n=15) | 0.0286 ± 0.0029 (n=15) | Pending Integration |
| Books | Best F1 | 0.0777 ± 0.0253 (n=15) | 0.0503 ± 0.0082 (n=5) | 0.0458 ± 0.0070 (n=5) | 0.0399 ± 0.0008 (n=15) | 0.0423 ± 0.0009 (n=15) | 0.0387 ± 0.0000 (n=15) | **0.0930 ± 0.0036 (n=3)** | 0.0605 ± 0.0175 (n=15) | 0.0640 ± 0.0021 (n=15) | 0.0744 ± 0.0107 (n=15) | Pending Integration |
| Disney | AUROC | **0.7660 ± 0.0156 (n=15)** | 0.4984 ± 0.1079 (n=15) | 0.4408 ± 0.0818 (n=15) | 0.3060 ± 0.0161 (n=15) | 0.5031 ± 0.0141 (n=15) | 0.4253 ± 0.0520 (n=15) | 0.4223 ± 0.0385 (n=5) | 0.4161 ± 0.0552 (n=15) | 0.5954 ± 0.0064 (n=15) | 0.6119 ± 0.0895 (n=15) | Pending Integration |
| Disney | AUPRC | **0.1085 ± 0.0095 (n=15)** | 0.0568 ± 0.0214 (n=15) | 0.0421 ± 0.0075 (n=15) | 0.0320 ± 0.0007 (n=15) | 0.0474 ± 0.0013 (n=15) | 0.0329 ± 0.0070 (n=15) | 0.0393 ± 0.0028 (n=5) | 0.0405 ± 0.0061 (n=15) | 0.0587 ± 0.0012 (n=15) | 0.0805 ± 0.0285 (n=15) | Pending Integration |
| Disney | AP | **0.1495 ± 0.0161 (n=15)** | 0.0772 ± 0.0348 (n=15) | 0.0521 ± 0.0100 (n=15) | 0.0395 ± 0.0009 (n=15) | 0.0590 ± 0.0014 (n=15) | 0.0475 ± 0.0049 (n=15) | 0.0482 ± 0.0036 (n=5) | 0.0508 ± 0.0105 (n=15) | 0.0738 ± 0.0016 (n=15) | 0.1105 ± 0.0458 (n=15) | Pending Integration |
| Disney | Best F1 | **0.2236 ± 0.0167 (n=15)** | 0.1588 ± 0.0525 (n=15) | 0.1223 ± 0.0267 (n=15) | 0.0955 ± 0.0033 (n=15) | 0.1354 ± 0.0088 (n=15) | 0.0996 ± 0.0075 (n=15) | 0.1069 ± 0.0085 (n=5) | 0.1162 ± 0.0222 (n=15) | 0.1518 ± 0.0054 (n=15) | 0.2018 ± 0.0618 (n=15) | Pending Integration |
| Reddit | AUROC | **0.5801 ± 0.0066 (n=15)** | 0.5584 (n=1) | 0.5368 (n=1) | 0.5513 ± 0.0318 (n=15) | 0.5611 ± 0.0022 (n=15) | 0.5251 ± 0.0274 (n=3) | 0.5145 (n=1) | 0.4883 ± 0.0099 (n=15) | 0.5506 ± 0.0043 (n=15) | 0.5655 ± 0.0078 (n=15) | Pending Integration |
| Reddit | AUPRC | **0.0476 ± 0.0018 (n=15)** | 0.0425 (n=1) | 0.0354 (n=1) | 0.0397 ± 0.0049 (n=15) | 0.0372 ± 0.0001 (n=15) | 0.0355 ± 0.0026 (n=3) | 0.0354 (n=1) | 0.0323 ± 0.0012 (n=15) | 0.0370 ± 0.0006 (n=15) | 0.0390 ± 0.0012 (n=15) | Pending Integration |
| Reddit | AP | **0.0485 ± 0.0019 (n=15)** | 0.0429 (n=1) | 0.0357 (n=1) | 0.0402 ± 0.0050 (n=15) | 0.0374 ± 0.0001 (n=15) | 0.0358 ± 0.0026 (n=3) | 0.0359 (n=1) | 0.0327 ± 0.0012 (n=15) | 0.0373 ± 0.0006 (n=15) | 0.0394 ± 0.0012 (n=15) | Pending Integration |
| Reddit | Best F1 | 0.0914 ± 0.0052 (n=15) | **0.0964 (n=1)** | 0.0739 (n=1) | 0.0784 ± 0.0079 (n=15) | 0.0744 ± 0.0003 (n=15) | 0.0701 ± 0.0044 (n=3) | 0.0692 (n=1) | 0.0658 ± 0.0012 (n=15) | 0.0747 ± 0.0023 (n=15) | 0.0759 ± 0.0024 (n=15) | Pending Integration |

*\*Variant notes: `ANEMONE` = `ANEMONE-Enhanced` (Track 1) / `ANEMONE-Approx` (`ExactANEMONE`, Track 2); `PREM` = `PREM-Enhanced` (Track 1) / `ExactPREMNet` (Track 2); `DONE` = `ExactDONENet`. `ANEMONE` and `ANIMATE` are distinct models. †`ANIMATE` Wiki-Talk used a reduced budget (`20 ep / 16 infer`). ‡**`CoLA / Books` tied-score artefact:** canonical `Books` contains one unstandardised feature column reaching `193,978.0`, saturating `CoLA`'s float32 `sigmoid(logits)` to `1.0` and yielding a constant score `0.0` (`AUROC=0.5000`, `AP=0.0197` base rate, `Best F1=0.0387`); trapezoidal `AUPRC=0.5099` reflects the single `(0, 1) → (1, 0.0197)` tie segment rather than ranking quality. Bold marks highest observed mean (descriptive, NOT statistical significance). `Best F1` is an oracle post-hoc upper bound.*
<!-- MASTER_RESULTS_END -->

---

## 9. Experimental Comparison Figures

![Master Comparison Table](results/figures/master_comparison_table.png)
![Track 1 AUROC Comparison](results/figures/track1_auroc_comparison.png)
![Track 2 AUROC Comparison](results/figures/track2_auroc_comparison.png)
![Experiment Coverage Matrix](results/figures/experiment_coverage_heatmap.png)
![Runtime and Memory Comparison](results/figures/runtime_comparison.png)

All 27 PNG (300 DPI) and 6 vector PDF figures are regenerated from `results/master/` via `python scripts/reporting/generate_figures.py`.

---

## 10. Experimental Protocols, Diagnostic Findings & Limitations

- **Label isolation:** Ground-truth labels (`y`, `str_y`, `attr_y`) are never passed into training, checkpoint selection, score fusion, or threshold calibration.
- **`CoLA / Books` sigmoid-saturation finding (`‡`):** Canonical `Books` contains one unstandardised feature column reaching `193,978.0` (the other 20 columns lie in `[0, 1]`). Running unmodified `CoLA` on raw canonical `Books` features produces bilinear logits in `1.09e6–1.78e6`, saturating float32 `sigmoid(logits)` to `1.0` and outputting a constant score of `0.0` for all `1,418` nodes (`AUROC=0.5000`, `AP=0.0197` base rate, `Best F1=0.0387`). Its trapezoidal `AUPRC=0.5099` is strictly a tied-score linear-interpolation artefact `(1 + 28/1418) / 2`, not ranking quality. Canonical `Books` was intentionally left untouched.
- **Heterogeneous hardware, budgets & seed counts:** Original Track 1 CPU baselines ran on a 16-thread host; original Track 1 `CoLA`/`ANIMATE` ran on an RTX 4050 GPU; new Stage 1/2 Track 2 and `ANEMONE`/`DONE`/`PREM` runs executed on the current 16-thread CPU host. `ANIMATE` Wiki-Talk ran `20 ep / 16 infer` (reduced budget), and `ANIMATE` Track 2 ran reduced CPU budgets (`disney` n=5 `25ep/16rnd`; `books` n=3 `20ep/8rnd`; `blogcatalog-5k` & `reddit` n=1 `10ep/4rnd`). `blogcatalog-5k` newly executed cells used `n=3`. Raw runtime ratios are **not** controlled speed benchmarks, and bolded values indicate highest observed means only (no formal statistical significance claims).
- **Metric notes:** `AUPRO` is not implemented. `Best F1` is an oracle post-hoc upper bound, not a deployable threshold.
- **Pending components:** `MoGTAE-v2` source code, Hugging Face model release, and `GraphSentinel` cybersecurity modules are not yet implemented.

---

## 11. Repository Structure

```text
MoGTAE/
├── main.py                         # Unified CLI orchestration entry point
├── pyproject.toml, requirements.txt, CITATION.cff, LICENSE, THIRD_PARTY_NOTICES.md
├── README.md, CONTRIBUTING.md, CONTRIBUTORS.md, CHANGELOG.md
├── configs/                        # Canonical YAML configs (datasets/, models/, experiments/, system/)
├── src/
│   ├── mogtae/                     # Reserved for proposed MoGTAE-v2 (pending integration)
│   └── benchmark/                  # datasets/, adapters/, evaluation/, execution/, reporting/
├── baselines/                      # Adapters, samplers & provenance for all 10 baseline families
├── contributions/anemone_done_prem/# Untouched historical collaborator suite (21 n=1 rows)
├── experiments/scripts/            # Stage 1 & Stage 2 canonical execution drivers
├── datasets/                       # Registry, manifest, checksums (raw/processed gitignored)
├── environments/                   # Pinned legacy environment specs
├── scripts/                        # setup/, data/, training/, evaluation/, reporting/, verification/
├── results/
│   ├── master/                     # Single authoritative 80/80 results source (CSV, XLSX, JSON, MD)
│   ├── per_model/                  # Verified per-seed outputs across all 10 families
│   └── figures/                    # 27 PNG (300 DPI) + 6 PDF figures
├── reports/                        # Final Technical Report (MD/DOCX/PDF), audits & springer/ LaTeX
├── docs/                           # Historical reviews, methodology, reproducibility & audits
├── paper/                          # Original 7-model Springer LaTeX baseline package
├── deployment/huggingface/         # Future model-card template & checklist
└── tests/                          # Unit, regression & integration test suite
```

---

## 12. Technical Reports & Documentation

- **Final Unified Technical Report:** [`reports/FINAL_TECHNICAL_REPORT.md`](reports/FINAL_TECHNICAL_REPORT.md) | [DOCX](reports/FINAL_TECHNICAL_REPORT.docx) | [PDF](reports/FINAL_TECHNICAL_REPORT.pdf)
- **Consolidated Experimental Report:** [`reports/EXPERIMENTAL_RESULTS_REPORT.docx`](reports/EXPERIMENTAL_RESULTS_REPORT.docx)
- **Springer-Ready LaTeX Source:** [`reports/springer/main.tex`](reports/springer/main.tex) (Overleaf-ready; no local LaTeX compiler installed)
- **Integration & Governance Reports:** [`REPOSITORY_AUDIT.md`](reports/REPOSITORY_AUDIT.md) | [`CONTRIBUTION_INTEGRATION_REPORT.md`](reports/CONTRIBUTION_INTEGRATION_REPORT.md) | [`ARCHITECTURAL_MODIFICATIONS.md`](reports/ARCHITECTURAL_MODIFICATIONS.md) | [`REPRODUCIBILITY_GUIDE.md`](reports/REPRODUCIBILITY_GUIDE.md) | [`SYSTEM_CONFIGURATION_REPORT.md`](reports/SYSTEM_CONFIGURATION_REPORT.md) | [`CLEANUP_MANIFEST.md`](reports/CLEANUP_MANIFEST.md)
- **Protected Baseline Hashes:** [`reports/PROTECTED_RESULTS_MANIFEST.json`](reports/PROTECTED_RESULTS_MANIFEST.json)

---

## 13. Testing & Verification

```bash
python -m pytest tests/ -v
python main.py verify --track all
python main.py plan --track all
```

Automated tests cover model registration, label isolation, configuration validation, CLI commands, duplicate prevention, finite scores, `100%` node coverage, single-run SD conventions, JSON/CSV consistency, and zero fabricated `MoGTAE-v2` records.

---

## 14. Contributing & Research Team

See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CONTRIBUTORS.md`](CONTRIBUTORS.md) for detailed individual and collective contributions, the CRediT author contribution statement, branch/PR workflow, and the `MoGTAE-v2` integration contract.

**Department of Computer Science and Engineering, JIS College of Engineering, Kalyani, West Bengal, India**  
**Academic Session:** 2026–2027 | **Project Team:** `T4-2026-025`

| Team Member | Primary Role | Research Contributions | GitHub | ORCID |
|---|---|---|---|---|
| **Anirban Ray** | Team Lead & Benchmarking Lead | Project coordination, benchmark consolidation, Track 1/2 experimental standardisation, scalability adapters, dataset integration, reproducibility pipeline, comparative performance analysis and technical reporting. | [@AnirbanRay20](https://github.com/AnirbanRay20) | [Anirban Ray's ORCID]( Ray's]https://orcid.org/0009-0000-50)20-2653 |
| **Anusmita Ray Chaudhuri** | Baseline Research & Evaluation | Investigation and compilation of literature-reported baseline model results from `ANIMATE` for Books, Disney and Reddit (excluding `ANEMONE`, `DONE` and `PREM`, handled by Abir), literature-based comparative analysis and baseline performance evaluation. | To be added | To be added |
| **Ankan Ghosh** | Lead Model Developer | Primary design, development and implementation of the proposed `MoGTAE-v2` architecture (pending integration), with collaborative assistance from team members; model experimentation, refinement and methodological development. | To be added | To be added |
| **Abir Pramanick** | Baseline Model Implementation & Evaluation | Independent implementation, execution and comparative evaluation of `ANEMONE`, `DONE` and `PREM` across Books, Disney, Reddit and extended large-scale graphs (BlogCatalog, Email-Enron, Epinions and Wiki-Talk; preserved in [`contributions/anemone_done_prem/`](contributions/anemone_done_prem/README.md), commits `5f6d721` / `b306663`). | [@Abir-2005](https://github.com/Abir-2005) | To be added |

> *Literature-reported baseline results (compiled from the `ANIMATE` study for comparative context) are kept strictly distinct from independently executed experimental results under [`contributions/anemone_done_prem/`](contributions/anemone_done_prem/README.md) and standardised Track 1/2 runs under [`results/master/`](results/master/).*

**Research Supervisor / Corresponding Author:** Dr. Amrita Namtirtha, Associate Professor ([amrita.namtirth@jiscollege.ac.in](mailto:amrita.namtirth@jiscollege.ac.in))

---

## 15. Citation, Licence & Third-Party Attribution

- Cite this unpublished research software via [`CITATION.cff`](CITATION.cff) (no DOI or publication acceptance claimed).
- See [`LICENSE`](LICENSE), [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), [`baselines/THIRD_PARTY_LICENSES.md`](baselines/THIRD_PARTY_LICENSES.md), and [`datasets/DATASET_LICENSES.md`](datasets/DATASET_LICENSES.md).

---

## Historical Independent Contribution (Unmerged Archive)

The original collaborator experiments under [`contributions/anemone_done_prem/`](contributions/anemone_done_prem/README.md) (`21` single-seed `n=1` rows using custom `log1p(degree) + 15D N(0,1)` features and random 5% injection on 4 graphs, plus `.pt` files on 3 organic graphs) are preserved verbatim for historical transparency and are **strictly excluded** from the authoritative `MASTER_RESULTS` tables above. The newly standardised Track 1 and Track 2 runs for `ANEMONE`, `DONE`, and `PREM` appear in Section 8 above.

---

## Local Development Environment and Git Safety

- Local Python virtual environments (`.venv/`, `.venv_*/`, `*_env/`), caches (`__pycache__/`, `.pytest_cache/`, `.mypy_cache/`), logs, secrets (`.env`, `*.pem`, `*.key`), raw/processed datasets (`datasets/raw/`, `datasets/processed/`), `local_archive/`, `recovery/`, and bulky binary arrays remain gitignored.
- Do not commit or push changes, modify canonical datasets, or overwrite verified baseline results without explicit team authorisation.
