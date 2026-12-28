# Methodology & Metric Definitions

## 1. Benchmark Tracks

### Track 1 — Real-World Topologies with Canonical Synthetic Anomalies (`seed=42`)
Four real-world graphs lacking native node attributes and anomaly labels (`BlogCatalog` 88K, `Email-Enron` 36.7K, `Epinions` 131.8K signed, `Wiki-Talk` 2.39M) were converted to simple undirected graphs (self-loops removed, symmetric pairs deduplicated).

**Clean-graph topological features (computed before anomaly injection, z-score standardised):**
- 14 base features (all 4 datasets): `deg_total`, `log_deg_total`, `in_deg`, `out_deg`, `in_out_ratio`, `log_in_deg`, `log_out_deg`, `mean_nbr_deg`, `max_nbr_deg`, `std_nbr_deg`, `pagerank`, `log_pagerank`, `recip_frac`, `deg_ratio_nbr`.
- +5 signed trust/distrust features (`Epinions` only, `F=19`): `pos_in_frac`, `neg_in_frac`, `pos_out_frac`, `neg_out_frac`, `signed_net_balance`.

**Canonical Ding et al. (SDM 2019) injection (`seed=42`, ~5% total anomalies):**
- **Structural anomalies:** Select $n$ groups of $m=15$ nodes each and connect every pair within each group to form dense cliques.
- **Contextual anomalies:** For each selected target node, sample $k=50$ candidate nodes and replace the target's feature vector with the candidate having the largest Euclidean distance in standardised feature space.

### Track 2 — Existing Attributed Benchmarks
Four datasets extracted from `GADAM/data/data.rar` retaining native attributes and labels:
- `BlogCatalog_5K` (5,196 nodes, 8,189 features, 300 anomalies — **PyGOD synthetic injected**)
- `Books` (1,418 nodes, 21 features, 28 anomalies — **organic real-world**)
- `Disney` (124 nodes, 28 features, 6 anomalies — **organic real-world**)
- `Reddit` (10,984 nodes, 64 features, 366 anomalies — **organic real-world**)

## 2. Evaluation Metrics (Strictly Post-Hoc)

Implemented canonically in [`../scripts/evaluation/evaluate_metrics.py`](../scripts/evaluation/evaluate_metrics.py). Ground-truth labels (`y`, `str_y`, `attr_y`) are withheld from training, checkpoint selection, early stopping, and score calibration in every baseline runner.

- **AUROC:** `sklearn.metrics.roc_auc_score(y_true, scores)`.
- **AUPRC:** Trapezoidal area under the precision–recall curve (`sklearn.metrics.auc(recall, precision)`).
- **Average Precision (AP):** Step-wise weighted precision sum (`sklearn.metrics.average_precision_score(y_true, scores)`). Not assumed interchangeable with AUPRC.
- **Best F1:** Maximum F1 across evaluated PR-curve thresholds using ground-truth labels (**oracle post-hoc upper bound** — not achievable without labelled validation data).
- **Operational F1 (Top-5% Budget):** Label-free alert budget flagging the top `k = max(1, round(0.05 * N))` nodes sorted by `(-score, node_id)` with deterministic ascending `node_id` tie-breaking.
- **Structural / Contextual AUROC:** Separate AUROC computed against `str_y` and `attr_y` on Track 1 datasets.

## 3. Exact Scalability Engineering Summary

- **GRADATE & NLGAD:** Replaced dense `adj.todense()` (22.93–45.86 TB on Wiki-Talk) and removed DGL 0.4.1 RWR with pure-CSR sampling.
- **VGOD:** Exact algebraic variance identity `var_i = 1 - ||mu_i||^2` + column-sliced sparse mm + float32 disk memmaps + `torch.index_add_` negative-edge streaming (resolved Wiki-Talk OOM; forward loss equivalence `1.677e-07` NeiVar, `2.384e-07` Recon GIN).
- **DOMINANT:** Exact `O(N D^2)` inner-product structural loss identity + manual backward / out-of-core memmap (max grad diff `4.47e-08` lowmem, `2.98e-08` OOC). Upstream final `F.relu` preserved faithfully.
- **CoLA:** Vectorized CSR RWR sampler (replacing DGL 0.4.0), singleton final-batch guard (`2,394,385 % 128 == 1`), streaming `float64` score accumulation on RTX 4050 GPU.
- **ANIMATE:** Exact `GraphMAE` + `collator.py` padding, vectorized `[3,3]` CSR sampler + exact APSP (`0` diff vs `scipy` Floyd-Warshall), missing `optimizer.zero_grad()` fix, SP zero-denominator clamp (`>= 1e-12`).
