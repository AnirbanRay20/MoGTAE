# CoLA Execution & Research Integrity Validation Report

**Generated:** 2026-12-27 18:19:28  

## 1. Upstream Repository Integrity (`CoLA/`)
- **Repository:** `https://github.com/TrustAGI-Lab/CoLA`
- **Commit:** `c2b5273fe6368509dfc558a485764003f5f18ca3`
- **Upstream Files Unmodified:** **YES (PASS)**

| File | Expected SHA-256 | Actual SHA-256 | Status |
|---|---|---|---|
| `inject_anomaly.py` | `56292653C22D3F11...` | `56292653C22D3F11...` | PASS |
| `model.py` | `E051D8DF48AD1FEA...` | `E051D8DF48AD1FEA...` | PASS |
| `run.py` | `74758FF4538AB9F3...` | `74758FF4538AB9F3...` | PASS |
| `utils.py` | `E3A4B20258163E9D...` | `E3A4B20258163E9D...` | PASS |

## 2. Dataset & Node Coverage Verification

| Dataset | Expected Nodes | Completed Runs | Score Rows Valid | Non-Finite Scores | Node Coverage | Dataset SHA-256 |
|---|---:|---:|:---:|---:|---:|---|
| Email-Enron | 36,692 | 15/15 | PASS | 0 | 100.00% | `67903A385513FA7A...` |
| BlogCatalog | 88,784 | 5/5 | PASS | 0 | 100.00% | `AA0E3C11495B9E40...` |
| Epinions | 131,828 | 5/5 | PASS | 0 | 100.00% | `A17822EF0699C6D1...` |
| Wiki-Talk | 2,394,385 | 1/1 | PASS | 0 | 100.00% | `E924549064F0A505...` |

## 3. Documented Adaptations for GPU Compatibility & Scalability
1. **Untouched `CoLA/model.py`:** `Model`, `GCN`, `AvgReadout`, and `Discriminator` (including upstream negative shift `c_mi[-2:-1, :]`) are imported unchanged.
2. **DGL 0.4.0 RWR Replacement:** Original `CoLA/README.md` pins `DGL==0.4.0` (2019, Python 3.7, CUDA 9/10), which lacks Windows Python 3.10 / Ada Lovelace `sm_89` wheels, and `dgl.contrib.sampling.random_walk_with_restart` was removed in DGL 0.5+. Replaced with exact vectorized CSR RWR sampling in `CoLA_GPU/cola_sampler.py` preserving Phase 1 (`restart_prob=1.0`, `max_nodes_per_seed=S*3`), Phase 2 retry (`restart_prob=0.9`, `max_nodes_per_seed=S*5`, up to 11 retries), and cyclic padding.
3. **Sparse CSR Adjacency Slicing:** Eliminated dense `N × N` matrix allocation (which would require up to 22.9 TB for Wiki-Talk) via exact sorted CSR binary-search gathering of `D^{-1/2} A D^{-1/2} + I`, verified to `< 1e-6` against `scipy.sparse`.
4. **Feature Preprocessing:** Track 1 features are z-score standardized with 57.6%–81.7% negative values. Consistent with `run_gradate.py` and `run_nlgad.py` in this benchmark, z-score scaling is preserved (row-sum normalization is applied only to non-negative matrices) to prevent canceling `+/-` sums.
5. **Singleton Final-Batch Guard:** Original `Discriminator` shift crashes if a final mini-batch has size 1 (e.g., `Wiki-Talk` `2,394,385 % 128 == 1`). `make_batch_slices` merges any trailing singleton into the preceding batch without dropping any node.
6. **Streaming Score Accumulation:** Averages multi-round anomaly scores in a `float64` length-`N` vector (~19 MB on Wiki-Talk) instead of allocating `(rounds, N)` (~4.9 GB).
7. **Zero Label Leakage:** Anomaly labels (`y`, `str_y`, `attr_y`) are excluded from training, best-loss checkpointing, and score computation; used exclusively post-hoc in `evaluate_metrics.py`.
