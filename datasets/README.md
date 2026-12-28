# Benchmark Datasets

This repository evaluates graph anomaly detection models across **two distinct benchmark tracks (eight datasets)**. Raw archives and processed `.npz` tensors are **gitignored** (`datasets/raw/` and `datasets/processed/`).

## Track 1 — Real-World Topologies with Canonical Synthetic Anomalies (`seed=42`)

| Dataset | Nodes | Raw Edge Lines | Clean Undir Edges | Features ($F$) | Anomalies | Anomaly Rate | Directed / Signed | Archive |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **BlogCatalog (88K)** | 88,784 | 4,186,390 | 2,093,195 | 14 | 4,440 | 5.00% | Undirected, unsigned | `BlogCatalog-dataset.zip` |
| **Email-Enron** | 36,692 | 367,662 | 183,831 | 14 | 1,830 | 4.99% | Undirected, unsigned | `email-Enron.txt.gz` |
| **Epinions** | 131,828 | 841,372 | 711,210 | 19 | 6,600 | 5.01% | Directed, **signed (+1/−1)** | `soc-sign-epinions.txt.gz` |
| **Wiki-Talk** | 2,394,385 | 5,021,410 | 4,659,565 | 14 | 119,730 | 5.00% | Directed, unsigned | `wiki-Talk.txt.gz` |

> **Critical distinction:** Track 1 `BlogCatalog` (**88,784 nodes**, ASU friendship graph, no native attributes) is completely distinct from Track 2 `BlogCatalog_5K` (**5,196 nodes**, 8,189 attributed features, PyGOD synthetic anomalies). Never substitute one for the other.

## Track 2 — Existing Attributed Graph Anomaly Detection Benchmarks (`GADAM/data/data.rar`)

| Dataset | Nodes | Directed Edges | Features ($F$) | Anomalies | Anomaly Rate | Label Provenance |
|---|---:|---:|---:|---:|---:|---|
| **BlogCatalog_5K** | 5,196 | 345,556 | 8,189 | 300 | 5.77% | **Synthetic injected** (PyGOD benchmark) |
| **Books** | 1,418 | 3,695 | 21 | 28 | 1.97% | **Organic real-world** |
| **Disney** | 124 | 335 | 28 | 6 | 4.84% | **Organic real-world** |
| **Reddit** | 10,984 | 168,016 | 64 | 366 | 3.33% | **Organic real-world** |

> `GADAM/data/data.rar` also contains `ACM`, `Citeseer`, `Cora`, and `Pubmed` (all synthetic injected benchmarks), which were converted in `datasets/processed/track2_adapted/` for completeness but were **not** executed in the 44-cell benchmark.

## Quick Verification & Retrieval Commands

```powershell
# Retrieve Track 1 raw archives (or follow manual fallback URLs)
python scripts/data/download_datasets.py --all

# Verify SHA-256 checksums of raw and canonical processed datasets
python scripts/data/verify_datasets.py --all

# Inspect dataset graph properties
python scripts/data/inspect_datasets.py
```

See [`registry.yaml`](registry.yaml), [`checksums.sha256`](checksums.sha256), [`DATASET_CITATIONS.md`](DATASET_CITATIONS.md), and [`DATASET_LICENSES.md`](DATASET_LICENSES.md).
