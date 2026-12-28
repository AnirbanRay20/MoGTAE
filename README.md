# MoGTAE

**Motif-Guided Graph Transformer Autoencoder**

> *Learning structural patterns to detect anomalous behaviour in attributed graphs.*

---

## Project Status

| Component | Status |
|---|---|
| **Baseline Benchmark Suite** | **Completed** — 7 baseline models, 2 tracks, 8 datasets, **44 executed model–dataset cells**, **290 verified seed runs** |
| **Authoritative Master Results** | **Consolidated** — `results/master/` (**0 discrepancies** vs. per-seed records) |
| **Proposed Model (`MoGTAE-v2`)** | **Pending team integration** (historical identifier: `GTAE-Pattern-V2`) — reserved under `src/mogtae/` |
| **Hugging Face Model Release** | **Planned** — templates ready under `deployment/huggingface/` (no remote repository or weights yet) |
| **GraphSentinel Platform** | **Planned future application** (flow processing, threat classification, risk scoring, dashboard, alerting not implemented) |

---

## Overview

**MoGTAE** (*Motif-Guided Graph Transformer Autoencoder*) is an academic research project (*Official Title: Intelligent Network Anomaly Detection Using Motif-Guided Graph Transformer Autoencoder*) studying unsupervised node-level anomaly detection in large-scale attributed networks.

> **Scope note on project description:** The intended proposed model combines structural motif mining, positional encoding, masked reconstruction, self-paced learning, and multi-channel anomaly scoring. **Those proposed `MoGTAE-v2` components are pending integration** and are not implemented in this baseline-benchmark release.

This repository preserves the complete, audited, reproducible **7-baseline benchmark** up to the 2.39-million-node **Wiki-Talk** network, enabling rigorous head-to-head evaluation once the proposed `MoGTAE-v2` model is integrated.

---

## Research Objectives

1. Establish a reproducible, leak-free multi-model Graph Anomaly Detection (GAD) benchmark spanning both large-scale real-world topologies (Track 1) and attributed benchmark graphs (Track 2).
2. Engineer **exact**, mathematically equivalent scalability adaptations so unmodified upstream baselines execute on consumer CPU/GPU hardware up to 2.39M nodes.
3. Provide complete SHA-256 dataset provenance, pinned upstream commit retrieval, model-specific environment specifications, and single-source-of-truth master result tables.
4. Prepare a clean integration contract, Springer-format manuscript packages, and future Hugging Face deployment templates for **MoGTAE-v2**.

---

## Project Architecture

![MoGTAE Benchmark Architecture](results/figures/pipeline_architecture.png)

---

## Key Features

### Implemented & Verified (Current Release `0.1.0-baseline`)
- 7 reproducible baseline adapter suites (`GADAM`, `GRADATE`, `NLGAD`, `VGOD`, `DOMINANT`, `CoLA`, `ANIMATE`) with pinned upstream commit retrieval.
- Exact scalability backends for 2.39M-node Wiki-Talk (CSR RWR, exact variance identity + memmap, exact `O(ND²)` structural loss + OOC memmap, exact APSP + streaming scoring).
- Canonical SHA-256 verified Track 1 (`seed=42`) & Track 2 dataset registry and verification CLIs.
- Single authoritative master results source (`MASTER_RESULTS.{csv,xlsx,json}`, `PER_SEED_RESULTS.csv`) with 0 discrepancies.
- 27 programmatically generated 300-DPI figures and vector PDFs.
- Springer-format LaTeX manuscript bundles and complete technical/audit reports.

### Planned (`MoGTAE-v2` — Pending Integration)
- Motif-guided Graph Transformer Autoencoder source package (`src/mogtae/`).
- Equal-budget comparative evaluation of `MoGTAE-v2` across Track 1 & Track 2.
- SafeTensors Hugging Face model release (`deployment/huggingface/`).
- Broader **GraphSentinel** cybersecurity platform.

---

## Repository Structure

```text
MoGTAE/
├── README.md, CHANGELOG.md, CONTRIBUTING.md, CITATION.cff, LICENSE, THIRD_PARTY_NOTICES.md
├── pyproject.toml, .gitignore, .gitattributes
├── baselines/                  # Custom runners, configs, provenance & licences for 7 baselines
├── src/mogtae/                 # Reserved for proposed MoGTAE-v2 implementation (pending)
├── datasets/                   # Registry, checksums, citations, licences (raw/processed gitignored)
├── configs/                    # YAML configs for datasets, models, track1, track2, seeds
├── environments/               # Exact pinned requirements/lock/conda specs for all 7 models
├── scripts/                    # setup/, data/, training/, evaluation/, reporting/, verification/
├── results/
│   ├── master/                 # Single authoritative results source (CSV, XLSX, JSON, MD)
│   ├── per_model/              # Compact per-seed CSVs/JSONs/logs for all 7 models
│   ├── figures/                # 27 programmatically generated 300-DPI figures & vector PDFs
│   └── artifact_manifest.json  # External/local large artefact SHA-256 manifest
├── docs/                       # Methodology, reproducibility, audits, reports (MD, DOCX, PDF)
├── paper/                      # Springer LaTeX packages (baseline benchmark + pending MoGTAE draft)
├── deployment/huggingface/     # Future model card template & release checklist
├── tests/                      # Automated unit, regression, integration & reproducibility tests
└── .github/                    # CI workflow, issue templates, PR template
```

Full live-generated tree: [`docs/FILE_STRUCTURE.md`](docs/FILE_STRUCTURE.md).

---

## Supported Models

| Model | Upstream Repository | Pinned Commit | Licence | Device | Track 1 | Track 2 |
|---|---|---|---|---|---|---|
| **GADAM** | [PasaLab/GADAM](https://github.com/PasaLab/GADAM) | `5e77705f` | MIT | CPU | 4/4 (n=28) | 4/4 (n=60) |
| **GRADATE** | [FelixDJC/GRADATE](https://github.com/FelixDJC/GRADATE) | `08e5d918` | None stated | CPU | 4/4 (n=4) | 4/4 (n=23) |
| **NLGAD** | [FelixDJC/NLGAD](https://github.com/FelixDJC/NLGAD) | `1f615246` | None stated | CPU | 4/4 (n=4) | 4/4 (n=23) |
| **VGOD** | [goldenNormal/vgod-github](https://github.com/goldenNormal/vgod-github) | `d0988450` | Apache-2.0 | CPU | 4/4 (n=10) | 4/4 (n=60) |
| **DOMINANT** | [kaize0409/GCN_AnomalyDetection_pytorch](https://github.com/kaize0409/GCN_AnomalyDetection_pytorch) | `83fa9393` | None stated | CPU | 4/4 (n=26) | N/E |
| **CoLA** | [TrustAGI-Lab/CoLA](https://github.com/TrustAGI-Lab/CoLA) | `c2b5273f` | MIT | GPU (RTX 4050) | 4/4 (n=26) | N/E |
| **ANIMATE** | [hujingtao/ANIMATE](https://github.com/hujingtao/ANIMATE) | `7fec407d` | None stated | GPU (RTX 4050) | 4/4 (n=26) | N/E |
| **MoGTAE-v2** | Pending integration (`src/mogtae/`) | — | Pending | — | Pending | Pending |

See [`baselines/README.md`](baselines/README.md) and [`baselines/THIRD_PARTY_LICENSES.md`](baselines/THIRD_PARTY_LICENSES.md).

---

## Benchmark Datasets

| Track | Dataset | Nodes | Edges | Features | Anomalies | Source | Download |
|---|---|---:|---:|---:|---:|---|---|
| Track 1 | **BlogCatalog (88K)** | 88,784 | 4,186,390 | 14 | 4,440 (synth.) | ASU Social Computing | `download_datasets.py` |
| Track 1 | **Email-Enron** | 36,692 | 367,662 | 14 | 1,830 (synth.) | Stanford SNAP | `download_datasets.py` |
| Track 1 | **Epinions** | 131,828 | 841,372 | 19 | 6,600 (synth.) | Stanford SNAP (signed) | `download_datasets.py` |
| Track 1 | **Wiki-Talk** | 2,394,385 | 5,021,410 | 14 | 119,730 (synth.) | Stanford SNAP | `download_datasets.py` |
| Track 2 | **BlogCatalog_5K** | 5,196 | 345,556 | 8,189 | 300 (synth.) | GADAM `data.rar` / PyGOD | `fetch_baselines.py --model gadam` |
| Track 2 | **Books** | 1,418 | 3,695 | 21 | 28 (organic) | GADAM `data.rar` | `fetch_baselines.py --model gadam` |
| Track 2 | **Disney** | 124 | 335 | 28 | 6 (organic) | GADAM `data.rar` | `fetch_baselines.py --model gadam` |
| Track 2 | **Reddit** | 10,984 | 168,016 | 64 | 366 (organic) | GADAM `data.rar` | `fetch_baselines.py --model gadam` |

> **Important:** `BlogCatalog (88K)` (Track 1 ASU graph) and `BlogCatalog_5K` (Track 2 attributed graph) are completely distinct datasets.

---

## System Requirements

- **Tested OS:** Windows 10 (build `10.0.26300-SP0`), Python `3.10.11`. *(Linux commands are untested equivalents.)*
- **CPU Baseline Host:** 16 logical CPUs, 16.80 GB RAM (CPU-only, `torch==2.1.2+cpu`).
- **GPU Baseline Host:** 6 physical / 12 logical CPUs, 15.27 GB RAM, NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM, CUDA `12.1`, `torch==2.1.2+cu121`).
- **Disk Space:** ~2 GB for datasets + extracted artefacts; ~12 GB if creating all 6 isolated venvs simultaneously.

---

## Installation

```powershell
git clone https://github.com/AnirbanRay20/MoGTAE.git
cd MoGTAE

# Retrieve pinned unmodified upstream baseline repos (stored in local_archive/upstream_repos/)
python scripts/setup/fetch_baselines.py --all

# Example: recreate CoLA GPU environment (CUDA 12.1)
py -3.10 -m venv .venv_cola
.\.venv_cola\Scripts\Activate.ps1
pip install -r environments/cola/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121

# Run lightweight verification suite
python scripts/verification/verify_repository.py
```

See [`environments/README.md`](environments/README.md) for all 7 model environment specs.

---

## Dataset Retrieval & Preparation

```powershell
# Download all Track 1 raw archives (validates SHA-256; prints manual fallback URLs if offline)
python scripts/data/download_datasets.py --all

# Verify SHA-256 checksums of raw and canonical processed datasets
python scripts/data/verify_datasets.py --all

# Verify canonical Track 1 (seed=42, m=15, k=50) and Track 2 datasets non-destructively
python scripts/data/prepare_track1.py --all
python scripts/data/prepare_track2.py --all
```

---

## Running Baseline Models

Use the unified non-destructive dispatcher (`--dry-run` inspects the exact resolved model runner and config without overwriting historical results):

```powershell
python scripts/training/run_benchmark.py --model cola --dataset email-enron --device cuda --config configs/track1/cola_email_enron.yaml --dry-run
python scripts/training/run_benchmark.py --model dominant --dataset wiki-talk --device cpu --dry-run
python scripts/training/run_benchmark.py --model animate --dataset blogcatalog-88k --device cuda --dry-run
```

---

## Reproducing Existing Results

```powershell
# 1. Re-evaluate stored anomaly scores post-hoc (when external score files are present locally)
python scripts/evaluation/evaluate_saved_scores.py --model cola --dataset email-enron --seed 1

# 2. Regenerate master tables (CSV, XLSX, JSON, MD) from verified per-seed records
python scripts/reporting/consolidate_results.py

# 3. Regenerate all 27 publication-quality figures
python scripts/reporting/generate_figures.py

# 4. Run repository verification & automated tests
python scripts/verification/verify_repository.py
pytest tests/
```

> **Note:** Full metric reproduction from per-node scores requires the locally stored files indexed in [`results/artifact_manifest.json`](results/artifact_manifest.json) (not yet hosted on external cloud storage).

---

## Experimental Results

Authoritative source files: [`results/master/MASTER_RESULTS.csv`](results/master/MASTER_RESULTS.csv) | [`MASTER_RESULTS.xlsx`](results/master/MASTER_RESULTS.xlsx) | [`MASTER_COMPARISON_TABLE.md`](results/master/MASTER_COMPARISON_TABLE.md)

| Track | Dataset | Metric | GADAM | GRADATE | NLGAD | VGOD | DOMINANT | CoLA | ANIMATE | MoGTAE-v2 |
|---|---|---|---|---|---|---|---|---|---|---|
| Track 1 | BlogCatalog (88K) | AUROC | 0.5243 ± 0.0377 (n=5) | 0.8508 (n=1) | 0.8983 (n=1) | 0.5846 (n=1) | 0.8406 ± 0.0043 (n=5) | **0.9492 ± 0.0077 (n=5)** | 0.6404 ± 0.0962 (n=5) | Pending integration |
| Track 1 | BlogCatalog (88K) | AUPRC | 0.0783 ± 0.0300 (n=5) | 0.4090 (n=1) | 0.5480 (n=1) | 0.2132 (n=1) | 0.3150 ± 0.0205 (n=5) | **0.7363 ± 0.0226 (n=5)** | 0.1523 ± 0.0410 (n=5) | Pending integration |
| Track 1 | BlogCatalog (88K) | Average Precision | 0.0784 ± 0.0300 (n=5) | 0.4092 (n=1) | 0.5481 (n=1) | 0.2134 (n=1) | 0.3152 ± 0.0205 (n=5) | **0.7363 ± 0.0226 (n=5)** | 0.1525 ± 0.0410 (n=5) | Pending integration |
| Track 1 | BlogCatalog (88K) | Best F1 | 0.1090 ± 0.0131 (n=5) | 0.4885 (n=1) | 0.5605 (n=1) | 0.3400 (n=1) | 0.4326 ± 0.0159 (n=5) | **0.6986 ± 0.0185 (n=5)** | 0.2089 ± 0.0577 (n=5) | Pending integration |
| Track 1 | Email-Enron | AUROC | 0.8044 ± 0.0287 (n=15) | 0.9495 (n=1) | 0.9438 (n=1) | 0.7217 ± 0.0052 (n=5) | 0.8715 ± 0.0136 (n=15) | **0.9831 ± 0.0023 (n=15)** | 0.7013 ± 0.0617 (n=15) | Pending integration |
| Track 1 | Email-Enron | AUPRC | 0.1842 ± 0.0566 (n=15) | 0.6335 (n=1) | 0.5726 (n=1) | 0.3009 ± 0.0171 (n=5) | 0.3751 ± 0.0356 (n=15) | **0.8318 ± 0.0173 (n=15)** | 0.1717 ± 0.0610 (n=15) | Pending integration |
| Track 1 | Email-Enron | Average Precision | 0.1844 ± 0.0566 (n=15) | 0.6337 (n=1) | 0.5729 (n=1) | 0.3010 ± 0.0171 (n=5) | 0.3757 ± 0.0356 (n=15) | **0.8318 ± 0.0173 (n=15)** | 0.1721 ± 0.0610 (n=15) | Pending integration |
| Track 1 | Email-Enron | Best F1 | 0.2522 ± 0.0294 (n=15) | 0.6341 (n=1) | 0.5947 (n=1) | 0.3606 ± 0.0137 (n=5) | 0.4823 ± 0.0453 (n=15) | **0.7684 ± 0.0175 (n=15)** | 0.2430 ± 0.0801 (n=15) | Pending integration |
| Track 1 | Epinions | AUROC | 0.6765 ± 0.0277 (n=5) | 0.9150 (n=1) | 0.9247 (n=1) | 0.7398 ± 0.0140 (n=3) | 0.8557 ± 0.0046 (n=5) | **0.9654 ± 0.0042 (n=5)** | 0.8030 ± 0.1157 (n=5) | Pending integration |
| Track 1 | Epinions | AUPRC | 0.0891 ± 0.0135 (n=5) | 0.4698 (n=1) | 0.4690 (n=1) | 0.5094 ± 0.0350 (n=3) | 0.3459 ± 0.0166 (n=5) | **0.7071 ± 0.0119 (n=5)** | 0.3089 ± 0.1524 (n=5) | Pending integration |
| Track 1 | Epinions | Average Precision | 0.0892 ± 0.0135 (n=5) | 0.4699 (n=1) | 0.4691 (n=1) | 0.5095 ± 0.0350 (n=3) | 0.3461 ± 0.0166 (n=5) | **0.7071 ± 0.0119 (n=5)** | 0.3090 ± 0.1524 (n=5) | Pending integration |
| Track 1 | Epinions | Best F1 | 0.1556 ± 0.0138 (n=5) | 0.5215 (n=1) | 0.5169 (n=1) | 0.5741 ± 0.0083 (n=3) | 0.4425 ± 0.0180 (n=5) | **0.7020 ± 0.0161 (n=5)** | 0.3789 ± 0.1629 (n=5) | Pending integration |
| Track 1 | Wiki-Talk | AUROC | 0.6153 ± 0.0883 (n=3) | 0.8811 (n=1) | 0.8731 (n=1) | 0.7305 (n=1) | 0.9396 (n=1) | **0.9955 (n=1)** | 0.5380 (n=1)† | Pending integration |
| Track 1 | Wiki-Talk | AUPRC | 0.2554 ± 0.0442 (n=3) | 0.4673 (n=1) | 0.4241 (n=1) | 0.1583 (n=1) | 0.4054 (n=1) | **0.9187 (n=1)** | 0.1748 (n=1)† | Pending integration |
| Track 1 | Wiki-Talk | Average Precision | 0.2554 ± 0.0442 (n=3) | 0.4673 (n=1) | 0.4241 (n=1) | 0.1583 (n=1) | 0.4055 (n=1) | **0.9187 (n=1)** | 0.1748 (n=1)† | Pending integration |
| Track 1 | Wiki-Talk | Best F1 | 0.3026 ± 0.0432 (n=3) | 0.5424 (n=1) | 0.4983 (n=1) | 0.3104 (n=1) | 0.4650 (n=1) | **0.8526 (n=1)** | 0.3141 (n=1)† | Pending integration |
| Track 2 | BlogCatalog_5K | AUROC | **0.7552 ± 0.0025 (n=15)** | 0.6198 ± 0.0062 (n=2) | 0.6518 ± 0.0070 (n=2) | 0.6274 ± 0.0033 (n=15) | N/E — Not executed | N/E — Not executed | N/E — Not executed | Pending integration |
| Track 2 | BlogCatalog_5K | AUPRC | **0.2512 ± 0.0085 (n=15)** | 0.1214 ± 0.0062 (n=2) | 0.1382 ± 0.0088 (n=2) | 0.1276 ± 0.0018 (n=15) | N/E — Not executed | N/E — Not executed | N/E — Not executed | Pending integration |
| Track 2 | BlogCatalog_5K | Average Precision | **0.2529 ± 0.0082 (n=15)** | 0.1230 ± 0.0062 (n=2) | 0.1396 ± 0.0083 (n=2) | 0.1301 ± 0.0018 (n=15) | N/E — Not executed | N/E — Not executed | N/E — Not executed | Pending integration |
| Track 2 | BlogCatalog_5K | Best F1 | **0.3351 ± 0.0107 (n=15)** | 0.1715 ± 0.0013 (n=2) | 0.1755 ± 0.0009 (n=2) | 0.1614 ± 0.0035 (n=15) | N/E — Not executed | N/E — Not executed | N/E — Not executed | Pending integration |
| Track 2 | Books | AUROC | **0.5984 ± 0.0515 (n=15)** | 0.5107 ± 0.0497 (n=5) | 0.4711 ± 0.0587 (n=5) | 0.3561 ± 0.0137 (n=15) | N/E — Not executed | N/E — Not executed | N/E — Not executed | Pending integration |
| Track 2 | Books | AUPRC | **0.0275 ± 0.0068 (n=15)** | 0.0197 ± 0.0025 (n=5) | 0.0179 ± 0.0023 (n=5) | 0.0137 ± 0.0003 (n=15) | N/E — Not executed | N/E — Not executed | N/E — Not executed | Pending integration |
| Track 2 | Books | Average Precision | **0.0294 ± 0.0074 (n=15)** | 0.0217 ± 0.0039 (n=5) | 0.0194 ± 0.0027 (n=5) | 0.0154 ± 0.0003 (n=15) | N/E — Not executed | N/E — Not executed | N/E — Not executed | Pending integration |
| Track 2 | Books | Best F1 | **0.0777 ± 0.0253 (n=15)** | 0.0503 ± 0.0082 (n=5) | 0.0458 ± 0.0070 (n=5) | 0.0399 ± 0.0008 (n=15) | N/E — Not executed | N/E — Not executed | N/E — Not executed | Pending integration |
| Track 2 | Disney | AUROC | **0.7660 ± 0.0156 (n=15)** | 0.4984 ± 0.1079 (n=15) | 0.4408 ± 0.0818 (n=15) | 0.3060 ± 0.0161 (n=15) | N/E — Not executed | N/E — Not executed | N/E — Not executed | Pending integration |
| Track 2 | Disney | AUPRC | **0.1085 ± 0.0095 (n=15)** | 0.0568 ± 0.0214 (n=15) | 0.0421 ± 0.0075 (n=15) | 0.0320 ± 0.0007 (n=15) | N/E — Not executed | N/E — Not executed | N/E — Not executed | Pending integration |
| Track 2 | Disney | Average Precision | **0.1495 ± 0.0161 (n=15)** | 0.0772 ± 0.0348 (n=15) | 0.0521 ± 0.0100 (n=15) | 0.0395 ± 0.0009 (n=15) | N/E — Not executed | N/E — Not executed | N/E — Not executed | Pending integration |
| Track 2 | Disney | Best F1 | **0.2236 ± 0.0167 (n=15)** | 0.1588 ± 0.0525 (n=15) | 0.1223 ± 0.0267 (n=15) | 0.0955 ± 0.0033 (n=15) | N/E — Not executed | N/E — Not executed | N/E — Not executed | Pending integration |
| Track 2 | Reddit | AUROC | **0.5801 ± 0.0066 (n=15)** | 0.5584 (n=1) | 0.5368 (n=1) | 0.5513 ± 0.0318 (n=15) | N/E — Not executed | N/E — Not executed | N/E — Not executed | Pending integration |
| Track 2 | Reddit | AUPRC | **0.0476 ± 0.0018 (n=15)** | 0.0425 (n=1) | 0.0354 (n=1) | 0.0397 ± 0.0049 (n=15) | N/E — Not executed | N/E — Not executed | N/E — Not executed | Pending integration |
| Track 2 | Reddit | Average Precision | **0.0485 ± 0.0019 (n=15)** | 0.0429 (n=1) | 0.0357 (n=1) | 0.0402 ± 0.0050 (n=15) | N/E — Not executed | N/E — Not executed | N/E — Not executed | Pending integration |
| Track 2 | Reddit | Best F1 | 0.0914 ± 0.0052 (n=15) | **0.0964 (n=1)** | 0.0739 (n=1) | 0.0784 ± 0.0079 (n=15) | N/E — Not executed | N/E — Not executed | N/E — Not executed | Pending integration |

*† ANIMATE Wiki-Talk ran a reduced budget (`20` epochs, `16` inference rounds vs `50` / `64` on other Track 1 datasets). `Best F1` is an oracle post-hoc upper bound. Bold highlights highest observed mean (descriptive only).*

---

## Results Visualisation

![Track 1 AUROC Comparison](results/figures/track1_auroc_comparison.png)
![Track 2 AUROC Comparison](results/figures/track2_auroc_comparison.png)
![Track 1 Performance Heatmap](results/figures/track1_performance_heatmap.png)
![Experiment Coverage Matrix](results/figures/experiment_coverage_heatmap.png)
![Runtime Comparison](results/figures/runtime_comparison.png)

---

## Major Experimental Findings

- **Track 1 (real-world topologies + synthetic anomalies):** `CoLA` (full-budget GPU) achieved the highest observed mean across all **16/16** dataset×metric comparisons (`AUROC 0.9492–0.9955`, `AUPRC 0.7071–0.9187`, `Best F1 0.6986–0.8526`).
- **Track 2 (attributed benchmarks):** `GADAM` led **11/12** comparisons (AUROC, AUPRC, Best F1), with `GRADATE` leading Reddit Best F1 (`0.0964` vs `0.0914`, `n=1`).
- **Behavioural fidelity:** `DOMINANT` achieved strong contextual AUROC (`0.9802–0.9850`) despite preserving upstream final `F.relu` on negative z-scored features (57.6%–81.7% negative entries).

---

## Scalability Contributions

- **VGOD:** Exact algebraic variance identity `var_i = 1 - ||mu_i||²` + column-sliced sparse mm + float32 disk memmaps (`1.677e-07` forward loss equivalence on Wiki-Talk).
- **DOMINANT:** Exact `O(ND²)` inner-product structural loss + manual backward / out-of-core memmap (`4.47e-08` and `2.98e-08` max grad diff vs. dense upstream).
- **GRADATE / NLGAD / CoLA / ANIMATE:** Pure-CSR RWR and `[3,3]` ego-subgraph sampling with exact APSP and `O(N)` streaming `float64` score accumulation.

---

## Research Integrity & Hardware Budgets

- Ground-truth labels (`y`, `str_y`, `attr_y`) are withheld from training, checkpoint selection, and threshold calibration.
- Full-node coverage (`100%`) and `0` non-finite scores verified across all executed cells.
- **Not an equal-budget benchmark:** CPU baselines ran on a 16-core host (`16.80 GB RAM`), GPU baselines on an RTX 4050 (`6 GB VRAM`), and Wiki-Talk ran `n=1` for 6/7 models. See [`docs/HARDWARE_AND_ENVIRONMENTS.md`](docs/HARDWARE_AND_ENVIRONMENTS.md) and [`docs/KNOWN_LIMITATIONS.md`](docs/KNOWN_LIMITATIONS.md).

---

## Restoring Historical Experimental Implementations

- **Upstream baseline versions:** `python scripts/setup/fetch_baselines.py --all` (exact SHAs in `baselines/UPSTREAM_PROVENANCE.csv`).
- **Custom adapters & configs:** Preserved in `baselines/<model>/` and `configs/`.
- **Environment definitions:** Pinned files in `environments/<model>/`.
- **Historical logs, failed runs & recovery:** [`docs/experiments/FAILED_AND_EXCLUDED_EXPERIMENTS.md`](docs/experiments/FAILED_AND_EXCLUDED_EXPERIMENTS.md) and [`docs/audit/PATH_MIGRATION_MAP.csv`](docs/audit/PATH_MIGRATION_MAP.csv).

---

## MoGTAE Model Integration & Hugging Face Deployment

- Follow [`docs/TEAM_INTEGRATION_GUIDE.md`](docs/TEAM_INTEGRATION_GUIDE.md) to integrate `MoGTAE-v2` into `src/mogtae/`.
- Hugging Face release is **planned only** (no repository URL exists yet). See [`deployment/huggingface/README.md`](deployment/huggingface/README.md).

---

## Documentation

- [Complete Experimental Review (MD)](docs/reports/MoGTAE_COMPLETE_EXPERIMENTAL_REVIEW.md) | [DOCX](docs/reports/MoGTAE_COMPLETE_EXPERIMENTAL_REVIEW.docx) | [PDF](docs/reports/MoGTAE_COMPLETE_EXPERIMENTAL_REVIEW.pdf)
- [File Structure Report (MD)](docs/FILE_STRUCTURE.md) | [DOCX](docs/reports/MoGTAE_FILE_STRUCTURE_REPORT.docx) | [PDF](docs/reports/MoGTAE_FILE_STRUCTURE_REPORT.pdf)
- [Methodology](docs/METHODOLOGY.md) | [Reproducibility](docs/REPRODUCIBILITY.md) | [Known Limitations](docs/KNOWN_LIMITATIONS.md)
- [Springer Manuscripts (`paper/`)](paper/README.md) | [Dataset Docs](datasets/README.md) | [GitHub Readiness Audit](docs/audit/GITHUB_READINESS_REPORT.md)

---

## Citation

Use [`CITATION.cff`](CITATION.cff) for unpublished academic research software attribution. No DOI or publication acceptance status is claimed.

---

## Licence & Acknowledgements

See [`LICENSE`](LICENSE) (initial commit MIT License — pending final team sign-off), [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), [`baselines/THIRD_PARTY_LICENSES.md`](baselines/THIRD_PARTY_LICENSES.md), and [`datasets/DATASET_LICENSES.md`](datasets/DATASET_LICENSES.md).

---

## Research Team

**Department of Computer Science and Engineering**

**JIS College of Engineering, Kalyani, West Bengal, India**

**Academic Session: 2026–2027**

| Member | Name | Role and Contribution | GitHub | LinkedIn |
|---|---|---|---|---|
| Member 1 | Anirban Ray | [Contribution] | https://github.com/AnirbanRay20 | https://www.linkedin.com/in/anirban-ray-0336bb242/ |
| Member 2 | Anusmita Ray Chaudhuri | [Contribution] | [GitHub URL] | [LinkedIn URL] |
| Member 3 | Ankan Ghosh | [Contribution] | [GitHub URL] | [LinkedIn URL] |
| Member 4 | Abir Pramanick | [Contribution] | https://github.com/Abir-2005 | https://www.linkedin.com/in/abir-pramanick-bb663a31b/ |

### Project Supervisor

**Name:** Dr. Amrita Namtirtha

**Designation:** Associate Professor

**Department:** Computer Science and Engineering

**Institution:** JIS College of Engineering

### Contact

**Corresponding Author:** Dr. Amrita Namtirtha

**Email:** amrita.namtirth@jiscollege.ac.in

---

## Additional Model Contribution — Independent Experimental Results

> **Independent Contribution Notice:** These results are contributed independently from `Model Run/` and preserved under [`contributions/anemone_done_prem/`](contributions/anemone_done_prem/README.md). Because their feature construction, anomaly injection, dataset files, and single-seed (`seed=42`, `n=1`) execution differ from the official Track 1 / Track 2 benchmark protocol, they are **not** part of the authoritative `MASTER_RESULTS` baseline comparison above and do not modify existing baseline, `ANIMATE`, or pending `MoGTAE-v2` records. Any future inclusion in the consolidated benchmark is subject to review by the benchmark-consolidation collaborator.

**Models Evaluated:** `ANEMONE-Enhanced` / `ANEMONE`, `DONE`, and `PREM-Enhanced` / `PREM` (PyTorch implementations; full details, scripts, and upstream `GRAND-Lab/ANEMONE` provenance at commit `f5558a424ead7a5d7d283433123845821eb93ff5` are documented in [`contributions/anemone_done_prem/README.md`](contributions/anemone_done_prem/README.md)).

**Methodology Summary:**
- **4 Large Real-World Graphs (`BlogCatalog`, `Epinions`, `WikiTalk`, `Email`):** Raw edge lists with 16 in-memory features (`log1p(degree)` + 15D Gaussian), ~5% random synthetic anomalies (`seed=42`, half `N(0, 4.0)` feature noise + half `k=15` random cross-edges among anomaly nodes), `n=1`; `WikiTalk` routed to CPU mini-batching with reduced epochs (`18` / `15`).
- **3 Organic Real-World Attributed Graphs (`Disney`, `Books`, `Reddit`):** Loaded from `.pt` files (`Disney.pt`, `Books.pt`, `Reddit.pt`), single seed (`seed=42`, `n=1`).
- **Metrics:** `AUROC`, `AUPRC`, `AP`, oracle post-hoc `Best F1`, and wall-clock `Time` (copied verbatim from the source CSVs).

| Suite | Dataset | Model | AUROC | AUPRC | AP | Best F1 | Time | Source CSV |
|---|---|---|---:|---:|---:|---:|---:|---|
| 4 Real-World (custom inj., n=1) | BlogCatalog | ANEMONE-Enhanced | 81.73% | 50.03% | 50.05% | 59.01% | 15.02s | [`anemone_4_datasets_results.csv`](contributions/anemone_done_prem/results/anemone_4_datasets_results.csv) |
| 4 Real-World (custom inj., n=1) | Epinions | ANEMONE-Enhanced | 83.67% | 48.42% | 48.42% | 54.34% | 19.77s | [`anemone_4_datasets_results.csv`](contributions/anemone_done_prem/results/anemone_4_datasets_results.csv) |
| 4 Real-World (custom inj., n=1) | WikiTalk | ANEMONE-Enhanced | 88.22% | 49.62% | 49.62% | 55.79% | 1354.78s | [`anemone_4_datasets_results.csv`](contributions/anemone_done_prem/results/anemone_4_datasets_results.csv) |
| 4 Real-World (custom inj., n=1) | Email | ANEMONE-Enhanced | 86.29% | 50.08% | 50.12% | 59.18% | 6.48s | [`anemone_4_datasets_results.csv`](contributions/anemone_done_prem/results/anemone_4_datasets_results.csv) |
| 4 Real-World (custom inj., n=1) | BlogCatalog | DONE | 82.24% | 54.16% | 54.17% | 62.96% | 5.38s | [`done_4_datasets_results.csv`](contributions/anemone_done_prem/results/done_4_datasets_results.csv) |
| 4 Real-World (custom inj., n=1) | Epinions | DONE | 82.11% | 44.85% | 44.86% | 58.48% | 3.18s | [`done_4_datasets_results.csv`](contributions/anemone_done_prem/results/done_4_datasets_results.csv) |
| 4 Real-World (custom inj., n=1) | WikiTalk | DONE | 97.78% | 65.87% | 65.87% | 62.63% | 70.72s | [`done_4_datasets_results.csv`](contributions/anemone_done_prem/results/done_4_datasets_results.csv) |
| 4 Real-World (custom inj., n=1) | Email | DONE | 74.53% | 44.63% | 44.67% | 57.36% | 1.43s | [`done_4_datasets_results.csv`](contributions/anemone_done_prem/results/done_4_datasets_results.csv) |
| 4 Real-World (custom inj., n=1) | BlogCatalog | PREM-Enhanced | 82.64% | 45.50% | 45.52% | 58.30% | 15.66s | [`prem_4_datasets_results.csv`](contributions/anemone_done_prem/results/prem_4_datasets_results.csv) |
| 4 Real-World (custom inj., n=1) | Epinions | PREM-Enhanced | 87.83% | 43.99% | 44.00% | 49.71% | 12.77s | [`prem_4_datasets_results.csv`](contributions/anemone_done_prem/results/prem_4_datasets_results.csv) |
| 4 Real-World (custom inj., n=1) | WikiTalk | PREM-Enhanced | 91.19% | 43.01% | 43.01% | 48.88% | 795.40s | [`prem_4_datasets_results.csv`](contributions/anemone_done_prem/results/prem_4_datasets_results.csv) |
| 4 Real-World (custom inj., n=1) | Email | PREM-Enhanced | 80.42% | 45.72% | 45.77% | 58.74% | 4.38s | [`prem_4_datasets_results.csv`](contributions/anemone_done_prem/results/prem_4_datasets_results.csv) |
| 3 Organic (`.pt`, n=1) | Disney | ANEMONE | 43.93% | 4.12% | 5.25% | 10.64% | 5.59s | [`exact_anemone_results.csv`](contributions/anemone_done_prem/results/exact_anemone_results.csv) |
| 3 Organic (`.pt`, n=1) | Books | ANEMONE | 53.67% | 2.63% | 3.23% | 6.25% | 1.69s | [`exact_anemone_results.csv`](contributions/anemone_done_prem/results/exact_anemone_results.csv) |
| 3 Organic (`.pt`, n=1) | Reddit | ANEMONE | 49.63% | 3.30% | 3.33% | 6.74% | 8.28s | [`exact_anemone_results.csv`](contributions/anemone_done_prem/results/exact_anemone_results.csv) |
| 3 Organic (`.pt`, n=1) | Disney | DONE | 58.33% | 5.62% | 7.07% | 14.29% | 5.26s | [`done_3_datasets_results.csv`](contributions/anemone_done_prem/results/done_3_datasets_results.csv) |
| 3 Organic (`.pt`, n=1) | Books | DONE | 53.72% | 2.23% | 2.40% | 6.28% | 1.51s | [`done_3_datasets_results.csv`](contributions/anemone_done_prem/results/done_3_datasets_results.csv) |
| 3 Organic (`.pt`, n=1) | Reddit | DONE | 54.59% | 3.66% | 3.70% | 7.27% | 1.42s | [`done_3_datasets_results.csv`](contributions/anemone_done_prem/results/done_3_datasets_results.csv) |
| 3 Organic (`.pt`, n=1) | Disney | PREM | 56.92% | 5.26% | 6.70% | 12.90% | 5.13s | [`prem_3_datasets_results.csv`](contributions/anemone_done_prem/results/prem_3_datasets_results.csv) |
| 3 Organic (`.pt`, n=1) | Books | PREM | 56.57% | 2.57% | 2.79% | 9.02% | 0.32s | [`prem_3_datasets_results.csv`](contributions/anemone_done_prem/results/prem_3_datasets_results.csv) |
| 3 Organic (`.pt`, n=1) | Reddit | PREM | 57.50% | 3.97% | 4.00% | 7.64% | 1.28s | [`prem_3_datasets_results.csv`](contributions/anemone_done_prem/results/prem_3_datasets_results.csv) |

---

## Local Development Environment and Git Safety

- **Virtual environments:** Local Python virtual environments (such as `.venv/`, `.venv_cola/`, other `.venv_*/` folders, `venv/`, `env/`, `ENV/`, `*_env/`, and `conda-meta/`) are strictly local and must not be committed or pushed to the repository.
- **Python caches & temporary files:** Bytecode caches (`__pycache__/`, `*.py[cod]` covering `.pyc`/`.pyo`/`.pyd`), tooling/test caches (`.pytest_cache/`, `.mypy_cache/`, `.ruff_cache/`, `.tox/`, `.coverage`, `htmlcov/`), and temporary/log files (`*.log`, `*.tmp`, `*.bak`, `*.swp`, `*.memmap`, `*.mmap`, `*.part`, `.DS_Store`, `Thumbs.db`) are excluded from Git via `.gitignore`.
- **Secrets & personal editor config:** Personal `.env` files (`.env`, `.env.*`, excluding `!.env.example`), key/certificate files (`*.pem`, `*.key`), and local IDE settings (`.idea/`, `.vscode/`) must not be committed.
- **Datasets & local generated artifacts:** Follow the repository's existing data-management rules—raw archives under `datasets/raw/`, processed tensors under `datasets/processed/`, cloned upstream baselines and extracted archives under `local_archive/`, `recovery/`, `checkpoints/`, bulky binary arrays, and `results/runs/` are ignored by default (only `.gitkeep` placeholders remain tracked).
- **Preserve original project files:** Existing source code, configurations, documentation, historical logs, and tracked research results under `results/`, `configs/`, `src/`, `baselines/`, `docs/`, and `tests/` must be preserved intact.
- **Already-tracked files:** `.gitignore` only prevents *untracked* files from being staged; it does not untrack or delete files that are already tracked by Git.
- **No unauthorized commits or pushes:** Local setup edits (including environment files, downloaded datasets, and personal repository tweaks) must not be committed or pushed to the upstream repository without authorization.
