# Independent Model Contribution: ANEMONE, DONE, and PREM

> **Scope & Responsibility Notice:** These experiments originate from an independent collaborator contribution (`Model Run/`) and are preserved separately from the official 7-baseline benchmark suite (`baselines/`, `results/master/`). They have **not** been recalculated, merged into `MASTER_RESULTS.{csv,xlsx,json}`, or compared directly against the official Track 1 / Track 2 baseline rankings. `MoGTAE-v2` remains pending integration under `src/mogtae/`.

---

## Models & Implementations Included

All Python scripts and result CSVs were copied verbatim from `Model Run/` without modifying source code or numerical outputs.

| Suite | Model Label | Class / Architecture | Script | Result CSV | Runs / Seed |
|---|---|---|---|---|---|
| 4 Real-World Graphs | **ANEMONE-Enhanced** | `EnhancedANEMONENet` (multi-scale node / 1-hop patch / 2-hop context contrastive + auxiliary reconstruction decoders + structural prior) | [`scripts/run_anemone_4_datasets.py`](scripts/run_anemone_4_datasets.py) | [`results/anemone_4_datasets_results.csv`](results/anemone_4_datasets_results.csv) | `n=1` (`seed=42`) |
| 4 Real-World Graphs | **DONE** | `ExactDONENet` (dual attribute/structure autoencoders with exponential error weighting and alignment loss) | [`scripts/run_done_4_datasets.py`](scripts/run_done_4_datasets.py) | [`results/done_4_datasets_results.csv`](results/done_4_datasets_results.csv) | `n=1` (`seed=42`) |
| 4 Real-World Graphs | **PREM-Enhanced** | `EnhancedPREMNet` (dual node/ego encoders with LayerNorm + PReLU + auxiliary reconstruction decoders + structural prior) | [`scripts/run_prem_4_datasets.py`](scripts/run_prem_4_datasets.py) | [`results/prem_4_datasets_results.csv`](results/prem_4_datasets_results.csv) | `n=1` (`seed=42`) |
| 3 Organic Graphs | **ANEMONE** | `ExactANEMONE` (masked-view MLP + bilinear discriminator approximation with 50-round mean+std scoring) | [`scripts/anemone_upstream_adapters/exact_anemone_fast.py`](scripts/anemone_upstream_adapters/exact_anemone_fast.py) | [`results/exact_anemone_results.csv`](results/exact_anemone_results.csv) | `n=1` (`seed=42`) |
| 3 Organic Graphs | **DONE** | `ExactDONENet` (dense normalized adjacency for `N <= 3000`; 1-hop/2-hop sparse propagation for `Reddit`) | [`scripts/run_done_3_datasets.py`](scripts/run_done_3_datasets.py) | [`results/done_3_datasets_results.csv`](results/done_3_datasets_results.csv) | `n=1` (`seed=42`) |
| 3 Organic Graphs | **PREM** | `ExactPREMNet` (precomputed 1-hop/2-hop ego aggregation + contrastive margin loss) | [`scripts/run_prem_3_datasets.py`](scripts/run_prem_3_datasets.py) | [`results/prem_3_datasets_results.csv`](results/prem_3_datasets_results.csv) | `n=1` (`seed=42`) |

### Additional Preserved Scripts
- [`scripts/raw_data_utils.py`](scripts/raw_data_utils.py) — standalone graph-loading and metric helper from `Model Run/` (not imported by the 6 runner scripts above).
- [`scripts/anemone_upstream_adapters/run_3_datasets.py`](scripts/anemone_upstream_adapters/run_3_datasets.py) — alternative RWR-without-DGL adapter importing `Model` from upstream [`GRAND-Lab/ANEMONE`](https://github.com/GRAND-Lab/ANEMONE) (pinned local commit `f5558a424ead7a5d7d283433123845821eb93ff5`, MIT Licence). No `anemone_3_datasets_results.csv` was generated in `Model Run/`.

> The nested upstream `GRAND-Lab/ANEMONE` Git repository, `__pycache__/`, and raw dataset files (`data/`) were intentionally **not** copied into this repository.

---

## Experimental Protocol & Differences vs. Official MoGTAE Benchmark

These results are **not directly comparable** to the official Track 1 / Track 2 baseline tables in the main `README.md` or `results/master/MASTER_RESULTS.csv`:

1. **4 Large Real-World Graphs (`BlogCatalog`, `Epinions`, `WikiTalk`, `Email`):**
   - Loads raw edge lists directly from `data/` instead of the canonical `datasets/processed/track1_adapted/*_injected.npz` files.
   - Constructs **16 node features** (`log1p(degree)` + 15-dim Gaussian random noise) rather than MoGTAE's 14/19 deterministic clean-graph topological features (+5 signed polarity features for Epinions).
   - Injects **~5% random anomalies in-memory** (`seed=42`): half receive additive `N(0, 4.0)` feature noise and half receive random cross-edges (`k=15`) among anomaly nodes — rather than MoGTAE's canonical Ding et al. (2019) disjoint clique (`m=15`) + farthest Euclidean swap (`k=50`) protocol.
   - Single seed (`seed=42`, `n=1`) per model–dataset cell.
   - `WikiTalk` (`N > 250,000`) routes to CPU mini-batching with reduced epochs (`18` for ANEMONE-Enhanced / PREM-Enhanced; `15` for DONE).
   - Implementation note: `run_done_4_datasets.py` does not call `setdiag(0)` / `eliminate_zeros()` after adding `extra_adj`, unlike `run_anemone_4_datasets.py` and `run_prem_4_datasets.py`.
2. **3 Organic Real-World Attributed Graphs (`Disney`, `Books`, `Reddit`):**
   - Loads PyTorch Geometric `.pt` files (`Disney.pt`, `Books.pt`, `Reddit.pt`) from `data/` rather than `GADAM/data/data.rar` `.bin` files.
   - Single seed (`seed=42`, `n=1`) per model–dataset cell (does not include `BlogCatalog_5K`).
3. **Evaluation Metrics:**
   - All 6 scripts compute `AUROC`, `AUPRC` (`auc(recall, precision)`), `AP` (`average_precision_score`), and oracle post-hoc `Best F1` (reported as percentages, rounded to 2 decimal places in the CSVs). Note that `Best F1` uses `prec + rec + 1e-12` in the 6 runner scripts.
   - `run_anemone_4_datasets.py` uses `eval_rounds=5` with Gaussian jitter (`0.02`) on rounds `1..4`; `exact_anemone_fast.py` uses `rounds=50` random negative permutations (`mean + std`).

---

## Verified Independent Experimental Results

### Suite A — 4 Large Real-World Graphs (Custom Synthetic Injection, `n=1`, `seed=42`)

| Dataset | Model | AUROC | AUPRC | AP | Best F1 | Time |
|---|---|---:|---:|---:|---:|---:|
| BlogCatalog | ANEMONE-Enhanced | 81.73% | 50.03% | 50.05% | 59.01% | 15.02s |
| Epinions | ANEMONE-Enhanced | 83.67% | 48.42% | 48.42% | 54.34% | 19.77s |
| WikiTalk | ANEMONE-Enhanced | 88.22% | 49.62% | 49.62% | 55.79% | 1354.78s |
| Email | ANEMONE-Enhanced | 86.29% | 50.08% | 50.12% | 59.18% | 6.48s |
| BlogCatalog | DONE | 82.24% | 54.16% | 54.17% | 62.96% | 5.38s |
| Epinions | DONE | 82.11% | 44.85% | 44.86% | 58.48% | 3.18s |
| WikiTalk | DONE | 97.78% | 65.87% | 65.87% | 62.63% | 70.72s |
| Email | DONE | 74.53% | 44.63% | 44.67% | 57.36% | 1.43s |
| BlogCatalog | PREM-Enhanced | 82.64% | 45.50% | 45.52% | 58.30% | 15.66s |
| Epinions | PREM-Enhanced | 87.83% | 43.99% | 44.00% | 49.71% | 12.77s |
| WikiTalk | PREM-Enhanced | 91.19% | 43.01% | 43.01% | 48.88% | 795.40s |
| Email | PREM-Enhanced | 80.42% | 45.72% | 45.77% | 58.74% | 4.38s |

### Suite B — 3 Organic Real-World Attributed Graphs (`Disney.pt`, `Books.pt`, `Reddit.pt`, `n=1`, `seed=42`)

| Dataset | Model | AUROC | AUPRC | AP | Best F1 | Time |
|---|---|---:|---:|---:|---:|---:|
| Disney | ANEMONE | 43.93% | 4.12% | 5.25% | 10.64% | 5.59s |
| Books | ANEMONE | 53.67% | 2.63% | 3.23% | 6.25% | 1.69s |
| Reddit | ANEMONE | 49.63% | 3.30% | 3.33% | 6.74% | 8.28s |
| Disney | DONE | 58.33% | 5.62% | 7.07% | 14.29% | 5.26s |
| Books | DONE | 53.72% | 2.23% | 2.40% | 6.28% | 1.51s |
| Reddit | DONE | 54.59% | 3.66% | 3.70% | 7.27% | 1.42s |
| Disney | PREM | 56.92% | 5.26% | 6.70% | 12.90% | 5.13s |
| Books | PREM | 56.57% | 2.57% | 2.79% | 9.02% | 0.32s |
| Reddit | PREM | 57.50% | 3.97% | 4.00% | 7.64% | 1.28s |

---

## Excluded Unverified CSVs from `Model Run/`

Two additional CSV files were found in `Model Run/` **without any corresponding source scripts**:
- `advanced_gad_results.csv` (`MS-CGAD (Ours)` on Disney, Books, Reddit)
- `sc_gad_final_results.csv` (`SC-GAD (Ours)` on Disney, Books, Reddit)

Because their implementations and provenance could not be verified from `Model Run/`, they were **not** copied into this directory or listed in the verified results above.

---

## Dependencies & Reproduction Notes

Runtime dependencies are listed in [`requirements.txt`](requirements.txt) (`torch`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `networkx`).

The copied scripts resolve datasets relative to their parent `data/` directory (original `Model Run/data/` layout):
- `data/BlogCatalog-dataset/data/edges.csv`
- `data/soc-sign-epinions.txt/soc-sign-epinions.txt`
- `data/wiki-Talk.txt/WikiTalk.txt`
- `data/email-Enron.txt/Email-Enron.txt`
- `data/Disney.pt`, `data/Books.pt`, `data/Reddit.pt`

To run `scripts/anemone_upstream_adapters/run_3_datasets.py`, clone [`GRAND-Lab/ANEMONE`](https://github.com/GRAND-Lab/ANEMONE) at commit `f5558a424ead7a5d7d283433123845821eb93ff5` and run the adapter from that repository root so `from model import Model` resolves.
