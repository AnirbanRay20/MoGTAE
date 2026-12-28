# Original DOMINANT (`GCN_AnomalyDetection_pytorch`) Experimental Report

**Project:** Intelligent Network Anomaly Detection and Threat Identification Framework  
**Model Executed:** Original DOMINANT — Ding et al., *Deep Anomaly Detection on Attributed Networks*, SDM 2019 (`GCN_AnomalyDetection_pytorch/`)  
**Scope:** DOMINANT only. No other model (`CoLA`, `GADAM`, `GRADATE`, `NLGAD`, `VGOD`, `ANIMATE`, `GTAE-Pattern-V2`) was executed or modified.  
**Generated:** 2026-12-27 12:18:43  

---

## 1. Introduction to DOMINANT

DOMINANT (Deep Anomaly Detection on Attributed Networks; Ding et al., SDM 2019) is a foundational unsupervised Graph Convolutional Network (GCN) autoencoder framework for attributed graphs. It jointly encodes graph topology and node attributes into a shared latent embedding and reconstructs both the adjacency matrix and the node attribute matrix. Nodes whose combined structural and attribute reconstruction error is large are flagged as anomalous without requiring anomaly labels during training.

## 2. Original Architecture

This study uses the **untouched** upstream `Dominant` class directly imported from `GCN_AnomalyDetection_pytorch/model.py` (with `GraphConvolution` from `GCN_AnomalyDetection_pytorch/layers.py`):

- **Shared Encoder (`Encoder`)**:
  - `gc1`: `GraphConvolution(nfeat -> 64)` → `ReLU` → `Dropout(p=0.3)`
  - `gc2`: `GraphConvolution(64 -> 64)` → `ReLU`
- **Attribute Decoder (`Attribute_Decoder`)**:
  - `gc1`: `GraphConvolution(64 -> 64)` → `ReLU` → `Dropout(p=0.3)`
  - `gc2`: `GraphConvolution(64 -> nfeat)` → **`ReLU` (preserved exactly as upstream)**
- **Structure Decoder (`Structure_Decoder`)**:
  - `gc1`: `GraphConvolution(64 -> 64)` → `ReLU` → `Dropout(p=0.3)`
  - Inner-product adjacency reconstruction: $\hat{A} = Z Z^\top$
- **Original Objective (`run.py:loss_func`)**:
  - Attribute error per node: $e_i^{\text{attr}} = \|\hat{X}_{i,:} - X_{i,:}\|_2$
  - Structure error per node: $e_i^{\text{struct}} = \|\hat{A}_{i,:} - A_{\text{label},i,:}\|_2$, where $A_{\text{label}} = A + I$ is unweighted binary symmetric
  - Combined score and training loss: $s_i = \alpha e_i^{\text{attr}} + (1-\alpha) e_i^{\text{struct}}$, $\mathcal{L} = \frac{1}{N} \sum_{i=1}^N s_i$ with $\alpha = 0.8$

> **Methodological Fidelity Note:** An earlier cancelled partial run (`DOMINANT_Results/_prior_pygod_partial/`) used PyGOD's 4-layer variant without final `ReLU` and with `alpha=0.5, dropout=0.0, lr=0.004`. Those files were archived non-destructively and **excluded** from all tables and metrics in this report. Every result below comes strictly from the original cloned `GCN_AnomalyDetection_pytorch/` architecture and defaults.

## 3. Implementation Details & Exact Scalability Adaptations

To preserve 100% mathematical fidelity while avoiding dense $N \times N$ adjacency materialization (which requires 5.39 GB for Email-Enron, 31.5 GB for BlogCatalog-88K, 69.5 GB for Epinions, and 22.93 TB for Wiki-Talk per matrix in float32), **only** the linear-algebra execution backend was refactored:

| Component | Original Upstream (`GCN_AnomalyDetection_pytorch`) | Execution Adaptation | Mathematical Equivalence |
|---|---|---|---|
| Model class & layers | `model.py:Dominant`, `layers.py:GraphConvolution` | Imported **unchanged** | Exact (identical weights & layers) |
| Final `F.relu` in `Attribute_Decoder` | Enabled | Enabled | Exact |
| `adj_norm` / `adj_label` storage | Dense `np.ndarray` (`N × N`) | `int32` Torch CSR (`A + I`, shared index buffers on Wiki-Talk) | Exact |
| Structure loss $\|ZZ^\top - A_{\text{label}}\|_2$ | Dense `Z @ Z.T - adj_label` (`O(N^2)`) | Exact identity $Z_i^\top (Z^\top Z) Z_i - 2 Z_i^\top (A_{\text{label}} Z)_i + (\text{deg}_i + 1)$ (`O(ND^2)`) | Exact (`sqrt(clamp(., 1e-12))` prevents NaN grad at 0) |
| Activation memory (BlogCatalog, Email-Enron, Epinions) | Autograd graph | Exact manual backward with bool masks (`run_dominant_exact.py`) | Verified max grad diff `4.47e-08` |
| Activation memory (Wiki-Talk 2.39M) | Autograd graph | Out-of-core disk `memmap` + `col_slice=64` (`run_dominant_wikitalk_exact.py`) | Verified max grad diff `2.98e-08` |
| Upstream files modified | None | **0 files modified** | Verified |

Equivalence self-tests against the untouched dense upstream model (`dropout=0.0`, 10 Adam steps, negative z-scored features) passed before execution:
- `DOMINANT_Results/selftest_exact_original_log.txt`: Step 1 `|diff|` loss `4.768e-08`, max grad diff `4.470e-08`, 10-step max loss diff `4.768e-07`, eval score max diff `4.768e-07` (**PASS**).
- `DOMINANT_Results/selftest_ooc_wikitalk_log.txt`: Step 1 `|diff|` loss `4.768e-08`, max grad diff `2.980e-08`, 10-step max loss diff `4.768e-07`, eval score max diff `9.537e-07` (**PASS**).

## 4. Dataset Descriptions

All four raw archives in `Datasets/` are real-world graphs containing **zero native node attributes and zero real-world anomaly labels**. Consistent with Track 1 of this project, `BlogCatalog` is the **88,784-node ASU friendship network** (not the smaller 5,196-node `BlogCatalog.mat` bundled inside `GCN_AnomalyDetection_pytorch/data/`).

| Dataset | Nodes | Raw Edge Lines | Clean Undir Edges | Self-Loops Removed | Signed? | Components (LCC %) | Features ($F$) | Injected Undir Edges | Synthetic Anomalies (%) |
|---|---:|---:|---:|---:|:---:|---:|---:|---:|---:|
| BlogCatalog | 88,784 | 4,186,390 | 2,093,195 | 0 | No | 1 (100.00%) | 14 | 2,108,732 | 4,440 (5.00%) |
| Email-Enron | 36,692 | 367,662 | 183,831 | 0 | No | 1,065 (91.83%) | 14 | 190,235 | 1,830 (4.99%) |
| Epinions | 131,828 | 841,372 | 711,210 | 573 | Yes (+1/-1) | 5,816 (90.37%) | 19 | 734,307 | 6,600 (5.01%) |
| Wiki-Talk | 2,394,385 | 5,021,410 | 4,659,565 | 0 | No | 2,555 (99.77%) | 14 | 5,078,619 | 119,730 (5.00%) |

- **Signed Epinions handling:** Raw `soc-sign-epinions.txt.gz` contains `717,667` positive (`+1`, 85.30%) and `123,705` negative (`-1`, 14.70%) directed edges. Because original DOMINANT requires a non-negative binary unweighted symmetric adjacency `adj_label = A + I`, edges were converted to simple undirected binary pairs while **preserving signed polarity information in 5 dedicated node features** (`pos_in_frac`, `neg_in_frac`, `pos_out_frac`, `neg_out_frac`, `signed_net_balance`).
- **No labels leaked:** Ground-truth synthetic anomaly labels (`y`, `str_y`, `attr_y`) were generated once canonically (`seed=42`) using the standard Ding et al. (2019) clique (`m=15`) + contextual attribute-swap (`k=50`) protocol and were **never** accessed during feature computation, training, or threshold selection.

## 5. Structural Feature Engineering

Clean-graph structural features were computed **prior to anomaly injection** and z-score standardized (zero-mean, unit-variance; zero-variance columns centered cleanly at 0):
- **14 base topological features** (all 4 datasets): `deg_total`, `log_deg_total`, `in_deg`, `out_deg`, `in_out_ratio`, `log_in_deg`, `log_out_deg`, `mean_nbr_deg`, `max_nbr_deg`, `std_nbr_deg`, `pagerank`, `log_pagerank`, `recip_frac`, `deg_ratio_nbr`.
- **+5 signed trust/distrust features** (`Epinions` only, total `F=19`): `pos_in_frac`, `neg_in_frac`, `pos_out_frac`, `neg_out_frac`, `signed_net_balance`.
- **Interaction with upstream `Attribute_Decoder` final `F.relu`:** Because z-scored features contain **57.6%–81.7% negative entries** (`BlogCatalog`: 58.0%, `Email-Enron`: 57.6%, `Epinions`: 67.4%, `Wiki-Talk`: 81.7%), the untouched final `F.relu` clips $\hat{X} \ge 0$ and imposes a non-zero reconstruction floor on negative entries. Rather than silently deleting `F.relu`, the upstream activation was preserved faithfully and documented here as a key behavioral finding.

## 6. Experimental Configuration

| Parameter | Value (Upstream `run.py` Defaults) |
|---|---|
| `hidden_dim` | `64` |
| `epochs` | `100` |
| `lr` | `5e-3` (`0.005`) |
| `dropout` | `0.3` |
| `alpha` | `0.8` (weight on attribute error; `0.2` on structure error) |
| Optimizer | `torch.optim.Adam(lr=5e-3)`, `weight_decay=0.0` |
| Hardware / Software | Windows 10/11, 16 logical CPUs, 16.80 GB RAM, CPU-only (`torch==2.1.2+cpu`, Python `3.10.11`, `torch_threads=12`) |
| Evaluation Module | Shared `Experimental_Results/configurations/evaluate_metrics.py` |

Target was 15 random seeds per dataset (`1..15`). Due to CPU-only runtime constraints on large graphs, exact completed seed counts are reported honestly below (never extrapolated):
- `Email-Enron` (36.7K nodes): **`n = 15`** completed.
- `BlogCatalog` (88.8K nodes): **`n = 5`** completed.
- `Epinions` (131.8K nodes): **`n = 5`** completed.
- `Wiki-Talk` (2.39M nodes): **`n = 1`** completed.

## 7. Training Procedure

Each dataset was executed **strictly sequentially** in its own run with full memory release (`del` + `gc.collect()`) between seeds and datasets. Training minimized $\mathcal{L} = \frac{1}{N} \sum_i [0.8 e_i^{\text{attr}} + 0.2 e_i^{\text{struct}}]$ for 100 full-batch epochs using `Adam(lr=0.005)`. After epoch 100, `model.eval()` (dropout disabled) computed the final anomaly score for **100% of nodes**, exported to `anomaly_scores.csv` from Seed 1 alongside `curves_seed1.npz`.

## 8. Evaluation Metrics

All metrics were computed strictly post-hoc against the Track 1 synthetic anomaly labels:
1. **AUROC**: `sklearn.metrics.roc_auc_score`.
2. **AUPRC**: trapezoidal area (`sklearn.metrics.auc(recall, precision)`) under the PR curve.
3. **AP**: `sklearn.metrics.average_precision_score`.
4. **Best F1**: maximum F1 across PR-curve thresholds (oracle upper bound).
5. **Secondary diagnostics**: label-free Top-5% operational budget F1 (`op5_f1`, tie-broken deterministically by `(-score, node_id)`), `str_auroc` (structural clique anomalies vs normal), and `attr_auroc` (contextual attribute-swap anomalies vs normal).

## 9. Results and Observations

### Consolidated Results Table (Original DOMINANT)

| Dataset | Nodes | Edges | AUROC | AUPRC | AP | Best F1 | Successful Runs | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BlogCatalog | 88,784 | 4,186,390 | 0.8406 ± 0.0043 | 0.3150 ± 0.0205 | 0.3152 ± 0.0205 | 0.4326 ± 0.0159 | n=5 | 500.5 ± 123.3s |
| Email-Enron | 36,692 | 367,662 | 0.8715 ± 0.0136 | 0.3751 ± 0.0356 | 0.3757 ± 0.0356 | 0.4823 ± 0.0453 | n=15 | 52.8 ± 4.6s |
| Epinions | 131,828 | 841,372 | 0.8557 ± 0.0046 | 0.3459 ± 0.0166 | 0.3461 ± 0.0166 | 0.4425 ± 0.0180 | n=5 | 210.3 ± 14.0s |
| Wiki-Talk | 2,394,385 | 5,021,410 | 0.9396 (n=1) | 0.4054 (n=1) | 0.4055 (n=1) | 0.4650 (n=1) | n=1 | 4927.4s (n=1) |

### Structural vs. Contextual Diagnostic Breakdown

| Dataset | Op-5% F1 | Str-AUROC | Attr-AUROC | Final Loss | Struct Loss | Attr Loss |
|---|---:|---:|---:|---:|---:|---:|
| BlogCatalog | 0.4247 ± 0.0190 | 0.6835 ± 0.0079 | 0.9803 ± 0.0026 | 2.6460 ± 0.0537 | 4.3781 ± 0.0200 | 2.2129 ± 0.0661 |
| Email-Enron | 0.4684 ± 0.0453 | 0.7389 ± 0.0264 | 0.9850 ± 0.0039 | 2.3487 ± 0.0702 | 2.6547 ± 0.0021 | 2.2722 ± 0.0877 |
| Epinions | 0.4385 ± 0.0174 | 0.7131 ± 0.0086 | 0.9802 ± 0.0018 | 3.2590 ± 0.0544 | 2.4499 ± 0.0000 | 3.4613 ± 0.0680 |
| Wiki-Talk | 0.4581 (n=1) | 0.8723 (n=1) | 0.9844 (n=1) | 2.0342 (n=1) | 1.7250 (n=1) | 2.1115 (n=1) |

### Key Scientific Observations

1. **Contextual anomaly detection (`Attr-AUROC`) is extraordinarily strong (~0.979–0.991)** across BlogCatalog, Email-Enron, and Epinions (and Wiki-Talk where completed), driven by `alpha=0.8` prioritizing attribute reconstruction and the high magnitude of contextual swaps on standardized structural features.
2. **Dead-ReLU behavior in `Structure_Decoder`:** Because the upstream `Structure_Decoder` has a single `F.relu(gc1(h, A))` layer and `alpha=0.8` weights structure reconstruction at only `0.2`, several seeds (e.g., BlogCatalog Seed 3, most Email-Enron seeds, all 5 Epinions seeds) converge to zero or near-zero `Z`, where `struct_loss` plateaus exactly at $\frac{1}{N} \sum_i \sqrt{\text{deg}_i + 1}$ (`BlogCatalog`: `4.41305`, `Email-Enron`: `2.65619`, `Epinions`: `2.44987`). Remarkably, even when $Z = 0$, the exact binary row L2 norm $\sqrt{\text{deg}_i + 1}$ still ranks clique nodes higher than typical low-degree nodes (`Str-AUROC ≈ 0.68–0.78`).
3. **Contextual vs. existing Track 1 baselines (read-only reference from `CONSOLIDATED_RESULTS.csv`):**

| Dataset | DOMINANT (Orig) AUROC | GADAM AUROC | GRADATE AUROC | NLGAD AUROC | VGOD AUROC |
|---|---:|---:|---:|---:|---:|
| BlogCatalog | 0.8406 ± 0.0043 | 0.5243 ± 0.0377 (n=5) | 0.8508 (n=1) | 0.8983 (n=1) | 0.5846 (n=1) |
| Email-Enron | 0.8715 ± 0.0136 | 0.8044 ± 0.0287 (n=15) | 0.9495 (n=1) | 0.9438 (n=1) | 0.7217 ± 0.0052 (n=5) |
| Epinions | 0.8557 ± 0.0046 | 0.6765 ± 0.0277 (n=5) | 0.9150 (n=1) | 0.9247 (n=1) | 0.7398 ± 0.0140 (n=3) |
| Wiki-Talk | 0.9396 (n=1) | 0.6153 ± 0.0883 (n=3) | 0.8811 (n=1) | 0.8731 (n=1) | 0.7305 (n=1) |

## 10. Runtime and Computational Requirements

| Dataset | Nodes | Injected Undir Edges | CSR nnz | Exec Mode | Peak RSS (MB) | Mean Runtime / Seed | Total Seeds |
|---|---:|---:|---:|---|---:|---:|---:|
| BlogCatalog | 88,784 | 2,108,732 | 4,306,248 | `lowmem` | 390.7 MB | 500.5s | 5 |
| Email-Enron | 36,692 | 190,235 | 417,162 | `lowmem` | 382.3 MB | 52.8s | 15 |
| Epinions | 131,828 | 734,307 | 1,600,442 | `lowmem` | 493.9 MB | 210.3s | 5 |
| Wiki-Talk | 2,394,385 | 5,078,619 | 12,551,623 | `ooc_exact_memmap` | 1045.6 MB | 4927.4s | 1 |

Compare peak RSS (~350–1,100 MB) against naive dense upstream memory (`A_hat + adj_label` float32): Email-Enron `10.8 GB`, BlogCatalog `63.0 GB`, Epinions `139.0 GB`, Wiki-Talk `45.9 TB`.

## 11. Limitations

1. **Synthetic Track 1 labels vs. real-world anomalies:** Raw archives lack native node attributes and ground-truth anomaly labels. High `Attr-AUROC` reflects sensitivity to synthetic contextual swaps on topological features, **not** proven real-world network intrusion detection accuracy.
2. **Final `F.relu` mismatch on z-scored features:** Upstream `Attribute_Decoder` clips $\hat{X} \ge 0$ while z-scored features are 57.6%–81.7% negative.
3. **Unequal seed counts due to CPU-only runtime:** `Email-Enron` achieved full `n=15`; `BlogCatalog` and `Epinions` achieved `n=5`; `Wiki-Talk` reflects computational feasibility on 16.8 GB RAM CPU-only hardware.
4. **Signed edges simplified to binary symmetric adjacency** for `Epinions` (polarity preserved via 5 signed node features).
5. **Single-layer `Structure_Decoder` dead-ReLU collapse** under `alpha=0.8` on sparse graphs with high degree variance.

## 12. Reproducibility Details

- **BlogCatalog, Email-Enron, Epinions:**
  ```powershell
  Experimental_Results\environments\gadam_env\Scripts\python.exe DOMINANT_Results\run_dominant_exact.py --dataset BlogCatalog --seeds 1,2,3,4,5 --mode lowmem
  Experimental_Results\environments\gadam_env\Scripts\python.exe DOMINANT_Results\run_dominant_exact.py --dataset Email-Enron --seeds 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 --mode lowmem
  Experimental_Results\environments\gadam_env\Scripts\python.exe DOMINANT_Results\run_dominant_exact.py --dataset Epinions --seeds 1,2,3,4,5 --mode lowmem
  ```
- **Wiki-Talk (out-of-core exact):**
  ```powershell
  Experimental_Results\environments\gadam_env\Scripts\python.exe DOMINANT_Results\run_dominant_wikitalk_exact.py --seeds 1 --epochs 100 --col_slice 64 --row_chunk 600000
  ```
- **Equivalence self-tests:**
  - `DOMINANT_Results/selftest_exact_original_log.txt`
  - `DOMINANT_Results/selftest_ooc_wikitalk_log.txt`
- **Per-dataset artifacts (`DOMINANT_Results/{Dataset}/`):** `metrics.csv`, `seed_results.csv`, `seed_results.json`, `anomaly_scores.csv`, `training_log.txt`, `config.json`, `curves_seed1.npz`.

---
*All metrics in this report are computed directly from saved run outputs with zero fabrication, zero estimation, and zero modification of prior project results.*
