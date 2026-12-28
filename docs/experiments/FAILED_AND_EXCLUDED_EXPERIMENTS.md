# Failed, Cancelled, and Excluded Experiments

Scientific transparency requires preserving records of cancelled, failed, and excluded experimental attempts separately from official benchmark metrics.

## 1. Cancelled PyGOD DOMINANT Variant (`_prior_pygod_partial`)

- **Archive location:** `local_archive/superseded_dec26/dominant_prior_pygod_partial/`
- **Dataset involved:** `BlogCatalog` (88K) only (8 files).
- **Why cancelled / excluded:** Used PyGOD's 4-layer variant without the final `Attribute_Decoder` `F.relu`, with `alpha=0.5`, `dropout=0.0`, and `lr=0.004`, deviating from the original Ding et al. (SDM 2019) implementation (`GCN_AnomalyDetection_pytorch/`).
- **Resolution:** Replaced with exact upstream `GCN_AnomalyDetection_pytorch/` (`hidden_dim=64`, `dropout=0.3`, `alpha=0.8`, `lr=0.005`, final `F.relu` preserved) across all 4 Track 1 datasets (26 verified runs).

## 2. Initial VGOD Wiki-Talk Out-of-Memory Probe

- **Log preserved:** `docs/experiments/logs_historical/failed/VGOD_wikitalk_probe.log`
- **Issue:** Naive PyTorch Geometric message passing on Wiki-Talk (2.39M nodes, 5.08M injected edges) allocated a `6,128.7 MB` message tensor (`>13.5 GB` full forward+backward), causing OOM on 16.8 GB RAM host.
- **Resolution:** Solved **exactly** via the algebraic variance identity `var_i = 1 - ||mu_i||^2`, column-sliced sparse mm, float32 disk memmaps, and `torch.index_add_` negative-edge streaming (`6,210.5s`, `7,851.7 MB` peak RSS). Forward loss agrees to `1.677e-07` (`NeiVar`) and `2.384e-07` (`Recon GIN`).

## 3. Legacy Python 3.7 DGL / NumPy Compatibility Check

- **Log preserved:** `docs/experiments/logs_historical/failed/legacy_dgl_compat_check.log`
- **Issue:** Upstream `GRADATE` and `NLGAD` pin `torch==1.10.2`, `dgl==0.4.1`, and `numpy==1.19.2`, which have no Python 3.10 Windows wheels and fail Cython source build (`_generator.pyx:3470:36`).
- **Resolution:** Isolated Python 3.10.11 environments with `torch==2.1.2+cpu`, `numpy==1.26.4`, and pure-CSR RWR subgraph sampling.

## 4. Historical Dec 26 `manual_status_notes.json` Wiki-Talk Deferrals

- Early Dec 26 runs temporarily deferred Wiki-Talk for `GADAM`, `GRADATE`, `NLGAD`, and `VGOD` as resource-limited. All four were subsequently resolved and executed on full 2,394,385-node Wiki-Talk later on Dec 26.
