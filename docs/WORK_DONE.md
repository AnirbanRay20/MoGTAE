# Chronological Work Done

## 25 December 2026 — Source Acquisition & Raw Datasets
- Downloaded immutable Track 1 raw archives (`BlogCatalog-dataset.zip`, `email-Enron.txt.gz`, `soc-sign-epinions.txt.gz`, `wiki-Talk.txt.gz`).
- Cloned initial 4 unmodified upstream baseline repositories (`GADAM`, `GRADATE`, `NLGAD`, `vgod-github`).

## 26 December 2026 — Track 1 & Track 2 CPU Benchmark Suite (212 Runs)
- Profiled all 4 Track 1 raw archives; explicitly separated ASU `BlogCatalog` (**88,784 nodes**) from attributed `BlogCatalog_5K` (**5,196 nodes**).
- Engineered 14 clean-graph topological features (+5 signed polarity features for `Epinions`, `F=19`), z-score standardised prior to canonical `seed=42` Ding et al. (2019) synthetic injection (`m=15`, `k=50`, ~5% anomalies).
- Extracted Track 2 benchmarks (`BlogCatalog_5K`, `books`, `disney`, `reddit`) from `GADAM/data/data.rar` and documented label provenance (3 organic real-world, 1 PyGOD synthetic).
- Built 4 isolated Python 3.10.11 CPU virtual environments (`gadam_env`, `gradate_env`, `nlgad_env`, `vgod_env`).
- Executed 28/32 cells (206 runs) on Track 1 (excluding Wiki-Talk) and Track 2, then scaled to full 2.39M-node Wiki-Talk for `GADAM` (n=3), `GRADATE` (n=1, pure-CSR), `NLGAD` (n=1, pure-CSR), and `VGOD` (n=1, exact variance identity + float32 memmap).
- Completed 32/32 baseline cells (**212 verified runs**), audited workspace, and passed 14/14 Dec 26 regression tests.

## 27 December 2026 — DOMINANT, CoLA (GPU), and ANIMATE (GPU) (78 Runs)
- **Morning–Noon (`DOMINANT`, CPU, 26 runs):** Cloned unmodified `GCN_AnomalyDetection_pytorch/`; quarantined cancelled PyGOD variant (`_prior_pygod_partial/`); implemented exact CSR + inner-product structural loss + out-of-core memmap Wiki-Talk backend (verified max grad diff `4.47e-08` and `2.98e-08`).
- **Afternoon (`CoLA`, RTX 4050 GPU, 26 runs):** Cloned unmodified `TrustAGI-Lab/CoLA`; built vectorized CSR RWR sampler replacing legacy DGL 0.4.0, singleton final-batch guard, and streaming `float64` score accumulation. Ran full budget (`400 ep / 256 infer`), achieving highest observed Track 1 mean across all **16/16** dataset×metric cells.
- **Evening–Night (`ANIMATE`, RTX 4050 GPU, 26 runs):** Downloaded unmodified `hujingtao/ANIMATE`; preserved exact `GraphMAE` + `collator.py` padding; fixed missing `optimizer.zero_grad()` and SP zero-denominator NaN hazard; built vectorized `[3,3]` CSR sampler + exact APSP. Completed Email-Enron/BlogCatalog/Epinions (`50 ep / 64 infer`) and Wiki-Talk (`20 ep / 16 infer` reduced budget).

## 28 December 2026 — Final Repository Consolidation & Publication Preparation
- Performed full recursive SHA-256 audit of 67,293 files (`14.50 GB`).
- Verified `my working/` (245 files, 122.22 MB) contained zero unique/newer/different files vs root and quarantined it safely in `local_archive/`.
- Rescued all 4 custom `animate_gpu/` Python scripts to `baselines/animate/` prior to relocating all 6 virtual environments (~12.0 GB) to `local_archive/environments/`.
- Consolidated all **44 executed cells** and **290 verified seed runs** into `results/master/` with **0 discrepancies**.
- Generated 27 publication figures, complete technical/file-structure reports (MD, DOCX, PDF), Springer LaTeX manuscript packages, unified CLIs, tests, and GitHub readiness audits.
