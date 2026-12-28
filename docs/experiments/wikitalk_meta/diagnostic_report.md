# Wiki-Talk Failure & Feasibility Diagnostic Report

Generated directly from empirical inspection of the workspace, existing logs, system resources, and `Wiki-Talk_injected.npz` validation (`wikitalk_system_validation.json`).

## 1. Previous Execution Outcome (Actual Evidence)

In the prior benchmark run (`Experimental_Results/metrics/experiment_status.csv` and `Experimental_Results/configurations/manual_status_notes.json`), **no model was previously executed on Wiki-Talk**; all four models were marked `Resource-Limited (Not Executed)` (`N/A`) based on estimated CPU runtime and RAM constraints during concurrent multi-model execution when free system RAM was approximately 3.0 GB.

- **No crash log existed previously** for Wiki-Talk (it was deferred before launch to avoid OOM thrashing while 5–7 parallel experiments ran).
- **Dataset preprocessing DID succeed previously**: `Wiki-Talk_injected.npz` (74.17 MB) was created cleanly in 23.02s.

## 2. Dataset & File Integrity Verification

Direct validation via `diagnose_wikitalk.py` confirmed that `Wiki-Talk_injected.npz` is **complete, uncorrupted, and overflow-free**:

| Check | Verified Value | Status |
|---|---|---|
| Raw archive (`Datasets/wiki-Talk.txt.gz`) | SHA-256 recorded in `baseline_checksums_before.txt` | Intact |
| Processed file (`Wiki-Talk_injected.npz`) | 74.17 MB, keys: `num_nodes, edge_u, edge_v, features, features_clean, y, str_y, attr_y` | Valid |
| Nodes ($N$) | 2,394,385 (IDs `0..2,394,384`, `int32`) | Valid (no overflow; max `int32` = 2,147,483,647) |
| Unique undirected edges (injected) | 5,078,619 (original 4,659,565 + 419,054 clique edges) | Valid |
| Bidirectional directed edges | 10,157,238 (no self-loops, no reverse duplicates) | Valid (no overflow) |
| Node features | `(2,394,385, 14)`, `float32`, **0 NaN, 0 Inf** | Valid |
| Synthetic anomaly labels (seed 42) | 119,730 (5.0004%): 59,865 structural + 59,865 contextual, 0 overlap | Valid |
| Ground-truth real-world labels | **None** in raw SNAP `wiki-Talk.txt.gz` | Synthetic injection only |

Note on comparability: Because `wiki-Talk.txt.gz` has no real-world anomaly labels, Wiki-Talk uses the **exact same Track 1 protocol** as `BlogCatalog (88K)`, `Email-Enron`, and `Epinions` (14 clean-graph topological features + seed-42 synthetic clique/attribute-swap injection at ~5%).

## 3. Current System Resource Snapshot

| Resource | Measured Value |
|---|---|
| Total System RAM | 16.80 GB |
| Available Free RAM (before Wiki-Talk runs) | **4.84 GB** (71.2% used) |
| Free Disk (`D:\`) | 252.9 GB |
| Logical CPUs | 16 |
| GPU / CUDA | **None** (`nvidia-smi` unavailable; CPU-only) |

## 4. Model-by-Model Root-Cause & Memory Analysis

| Model | Repository Scalable Mode? | Primary Bottleneck on Full Wiki-Talk (2.39M nodes, 10.16M bidir edges) | Estimated Peak RAM | Feasibility Plan |
|---|---|---|---|---|
| **GADAM** (`GADAM/model.py`) | `run_mini.py` exists in repo, **BUT imports missing `model_mini.py`** (verified missing from `GADAM/`). Full-graph `run.py` uses sparse DGL `fn.mean`. | Feats = 134.1 MB; `h` (64-dim) = 613.0 MB; `mean_h` = 613.0 MB; DGL graph ≈ 160 MB. | **~2.2–3.0 GB** | **FEASIBLE on full graph!** Run unmodified `LocalModel`/`GlobalModel` sequentially with zero parallel contention; monitor RSS and timing per epoch. |
| **GRADATE** (`GRADATE/model.py`) | No mini-batch graph loader; original `run.py` calls `adj.todense()`. | Original dense `adj.todense()` requires **22.93 TB per float32 view** (impossible). Python `adj_dicts` take >1.4 GB/view. | Dense: **45.9 TB**; Pure-CSR sparse: **~1.5–2.2 GB** | Replace Python dicts with **pure NumPy CSR arrays** (`indptr/indices/data`, ~122 MB) + sorted `int64` `searchsorted` augmentation (~81 MB). **Test full-graph execution!** |
| **NLGAD** (`NLGAD/model.py`) | No mini-batch graph loader; original `run.py` calls `adj.todense()` and `.cuda()`. | Original dense `adj.todense()` requires **22.93 TB**. Default `select_epoch=200` allocates `200 × 2.39M × 4` = **1.92 GB** just for `train_ano_score`. | Dense: **22.9 TB**; Pure-CSR sparse (reduced `select_epoch`): **~1.5–2.0 GB** | Use **pure NumPy CSR arrays** (~122 MB) + CPU-feasible `select_epoch` & epoch budget. **Test full-graph execution!** |
| **VGOD** (`vgod-github/my_model.py`) | No mini-batch mode in `train_sep.py` (full-graph PyG `MessagePassing` only). | `CovConv.message` materializes `(E + N, emb_dim)` = `(12.55M, 128)` `float32` = **6.43 GB for one forward message tensor** (plus autograd + `GIN` Recon messages → **>12–16 GB RAM**). | **>12–16 GB** (exceeds 4.84 GB free RAM!) | Run an isolated subprocess probe with real-time RSS/OOM logging; record exact measured error/RAM exhaustion honestly without shrinking `emb_dim`. |
| **GTAE-Pattern-V2** | Not present in workspace | Recursive search across the entire workspace confirmed **no GTAE-Pattern-V2 or ANIMATE source code, checkpoints, or logs exist** in this directory. | N/A | Document missing codebase honestly as `N/A`. |

## 5. Corrective Actions for Phase 2 & 3

1. Isolate **all** Wiki-Talk artifacts inside `results/wikitalk_only/` (zero writes to `Experimental_Results/`, `Datasets/`, or source repos).
2. Run models **sequentially** (1 job at a time) so the full **~4.84 GB free RAM** and all 16 CPU cores are dedicated without contention.
3. Verify exact SHA-256 checksums of all original Track 1 result files and datasets before and after completion.
4. Preserve original architectures (`LocalModel`/`GlobalModel`, `Model`, `NeiVar`/`Recon`) and hyperparameters (except explicitly logged CPU-budget epoch/round/seed reductions where full 400–700 epochs would require days on CPU).
5. Use exact memory-efficient NumPy CSR indexing (zero Python dict overhead) for `GRADATE` and `NLGAD` so full 2.39M-node Wiki-Talk can be tested directly without sampling away nodes or altering the graph.
