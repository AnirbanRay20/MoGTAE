# MoGTAE — Final Technical Report (Unified 10-Model Benchmark)

**Repository:** `https://github.com/AnirbanRay20/MoGTAE`  
**Generated:** 2026-12-29 02:05:50  
**Institution:** Department of Computer Science and Engineering, JIS College of Engineering, Kalyani (2026–2027)  
**Supervisor:** Dr. Amrita Namtirtha, Associate Professor

## 1. Executive Summary

- **Standardised Baseline Coverage:** **`80 / 80`** model–dataset combinations (`10` baseline families × `8` canonical datasets)
- **Verified Per-Seed Runs:** **`606`** (290 preserved original official runs + 316 newly executed canonical runs)
- **Data Integrity:** `0` duplicate seed rows, `0` non-finite anomaly scores, `100%` node coverage on every completed cell (including **2,394,385** nodes on `Wiki-Talk`).
- **Historical Collaborator Contribution:** `contributions/anemone_done_prem/` preserved intact (`21` single-seed rows, **never merged** into official aggregates).
- **Proposed Model (`MoGTAE-v2`):** Reserved under `src/mogtae/` — **Pending Integration** (zero fabricated weights or results).
- **`CoLA / Books` Diagnostic Finding (`‡`):** Canonical `Books` contains one unstandardised feature column peaking at `193,978.0` (the other 20 columns lie in `[0, 1]`), causing `CoLA`'s bilinear discriminator logits to reach `1.09e6–1.78e6`, saturating float32 `sigmoid(logits)` to `1.0` and yielding a constant anomaly score of `0.0` for all 1,418 nodes (`AUROC=0.5000`, `AP=0.0197` base rate, `Best F1=0.0387`). The reported trapezoidal `AUPRC=0.5099` is therefore a tied-score linear-interpolation artefact `(1 + 28/1418) / 2` and **not** discriminative performance. Canonical `Books` was intentionally left unmodified to preserve protocol integrity.

## 2. Dynamic Leading Observed Counts (Descriptive Only — Not Statistical Significance)

- **Track 1 (16 dataset×metric rows: AUROC, AUPRC, AP, Best F1):** {'CoLA': 16}
- **Track 2 (16 dataset×metric rows: AUROC, AUPRC, AP, Best F1):** {'GADAM': 8, 'PREM': 2, 'DOMINANT': 1, 'ANIMATE': 3, 'CoLA': 1, 'GRADATE': 1}

## 3. Master Comparison Table

# Master Experimental Comparison Table (10 Baseline Families + Pending MoGTAE-v2)

**Generated:** 2026-12-29 02:03:39  
**Verified Coverage:** **80 / 80** baseline model–dataset cells | **606** verified per-seed runs  

> **Conventions:** `Mean ± sample SD (n=runs)` for multi-seed; `Value (n=1)` for single-seed. **Bold** marks highest observed mean per row (descriptive only — heterogeneous hardware/budgets/seeds preclude statistical significance claims). `Best F1` is an oracle post-hoc upper bound. Variant notes: `ANEMONE` = `ANEMONE-Enhanced` (T1) / `ANEMONE-Approx` (T2); `PREM` = `PREM-Enhanced` (T1) / `ExactPREMNet` (T2); `DONE` = `ExactDONENet`. `ANEMONE` and `ANIMATE` are distinct models.

| Track | Dataset | Metric | GADAM | GRADATE | NLGAD | VGOD | DOMINANT | CoLA | ANIMATE | ANEMONE | DONE | PREM | MoGTAE-v2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Track 1 | BlogCatalog (88K) | AUROC | 0.5243 ± 0.0377 (n=5) | 0.8508 (n=1) | 0.8983 (n=1) | 0.5846 (n=1) | 0.8406 ± 0.0043 (n=5) | **0.9492 ± 0.0077 (n=5)** | 0.6404 ± 0.0962 (n=5) | 0.9416 ± 0.0023 (n=5) | 0.9158 ± 0.0050 (n=5) | 0.9286 ± 0.0029 (n=5) | Pending integration |
| Track 1 | BlogCatalog (88K) | AUPRC | 0.0783 ± 0.0300 (n=5) | 0.4090 (n=1) | 0.5480 (n=1) | 0.2132 (n=1) | 0.3150 ± 0.0205 (n=5) | **0.7363 ± 0.0226 (n=5)** | 0.1523 ± 0.0410 (n=5) | 0.5183 ± 0.0059 (n=5) | 0.4464 ± 0.0147 (n=5) | 0.3684 ± 0.0088 (n=5) | Pending integration |
| Track 1 | BlogCatalog (88K) | Average Precision | 0.0784 ± 0.0300 (n=5) | 0.4092 (n=1) | 0.5481 (n=1) | 0.2134 (n=1) | 0.3152 ± 0.0205 (n=5) | **0.7363 ± 0.0226 (n=5)** | 0.1525 ± 0.0410 (n=5) | 0.5185 ± 0.0059 (n=5) | 0.4466 ± 0.0147 (n=5) | 0.3687 ± 0.0088 (n=5) | Pending integration |
| Track 1 | BlogCatalog (88K) | Best F1 | 0.1090 ± 0.0131 (n=5) | 0.4885 (n=1) | 0.5605 (n=1) | 0.3400 (n=1) | 0.4326 ± 0.0159 (n=5) | **0.6986 ± 0.0185 (n=5)** | 0.2089 ± 0.0577 (n=5) | 0.5297 ± 0.0057 (n=5) | 0.5522 ± 0.0054 (n=5) | 0.4196 ± 0.0083 (n=5) | Pending integration |
| Track 1 | Email-Enron | AUROC | 0.8044 ± 0.0287 (n=15) | 0.9495 (n=1) | 0.9438 (n=1) | 0.7217 ± 0.0052 (n=5) | 0.8715 ± 0.0136 (n=15) | **0.9831 ± 0.0023 (n=15)** | 0.7013 ± 0.0617 (n=15) | 0.9597 ± 0.0022 (n=15) | 0.8521 ± 0.0067 (n=15) | 0.9462 ± 0.0033 (n=15) | Pending integration |
| Track 1 | Email-Enron | AUPRC | 0.1842 ± 0.0566 (n=15) | 0.6335 (n=1) | 0.5726 (n=1) | 0.3009 ± 0.0171 (n=5) | 0.3751 ± 0.0356 (n=15) | **0.8318 ± 0.0173 (n=15)** | 0.1717 ± 0.0610 (n=15) | 0.6069 ± 0.0099 (n=15) | 0.3050 ± 0.0230 (n=15) | 0.5165 ± 0.0106 (n=15) | Pending integration |
| Track 1 | Email-Enron | Average Precision | 0.1844 ± 0.0566 (n=15) | 0.6337 (n=1) | 0.5729 (n=1) | 0.3010 ± 0.0171 (n=5) | 0.3757 ± 0.0356 (n=15) | **0.8318 ± 0.0173 (n=15)** | 0.1721 ± 0.0610 (n=15) | 0.6074 ± 0.0099 (n=15) | 0.3056 ± 0.0230 (n=15) | 0.5171 ± 0.0106 (n=15) | Pending integration |
| Track 1 | Email-Enron | Best F1 | 0.2522 ± 0.0294 (n=15) | 0.6341 (n=1) | 0.5947 (n=1) | 0.3606 ± 0.0137 (n=5) | 0.4823 ± 0.0453 (n=15) | **0.7684 ± 0.0175 (n=15)** | 0.2430 ± 0.0801 (n=15) | 0.5993 ± 0.0122 (n=15) | 0.4329 ± 0.0454 (n=15) | 0.5197 ± 0.0120 (n=15) | Pending integration |
| Track 1 | Epinions | AUROC | 0.6765 ± 0.0277 (n=5) | 0.9150 (n=1) | 0.9247 (n=1) | 0.7398 ± 0.0140 (n=3) | 0.8557 ± 0.0046 (n=5) | **0.9654 ± 0.0042 (n=5)** | 0.8030 ± 0.1157 (n=5) | 0.8737 ± 0.0062 (n=5) | 0.8560 ± 0.0035 (n=5) | 0.8981 ± 0.0023 (n=5) | Pending integration |
| Track 1 | Epinions | AUPRC | 0.0891 ± 0.0135 (n=5) | 0.4698 (n=1) | 0.4690 (n=1) | 0.5094 ± 0.0350 (n=3) | 0.3459 ± 0.0166 (n=5) | **0.7071 ± 0.0119 (n=5)** | 0.3089 ± 0.1524 (n=5) | 0.4380 ± 0.0058 (n=5) | 0.2820 ± 0.0044 (n=5) | 0.3357 ± 0.0042 (n=5) | Pending integration |
| Track 1 | Epinions | Average Precision | 0.0892 ± 0.0135 (n=5) | 0.4699 (n=1) | 0.4691 (n=1) | 0.5095 ± 0.0350 (n=3) | 0.3461 ± 0.0166 (n=5) | **0.7071 ± 0.0119 (n=5)** | 0.3090 ± 0.1524 (n=5) | 0.4381 ± 0.0059 (n=5) | 0.2821 ± 0.0044 (n=5) | 0.3359 ± 0.0042 (n=5) | Pending integration |
| Track 1 | Epinions | Best F1 | 0.1556 ± 0.0138 (n=5) | 0.5215 (n=1) | 0.5169 (n=1) | 0.5741 ± 0.0083 (n=3) | 0.4425 ± 0.0180 (n=5) | **0.7020 ± 0.0161 (n=5)** | 0.3789 ± 0.1629 (n=5) | 0.4619 ± 0.0056 (n=5) | 0.4026 ± 0.0034 (n=5) | 0.3873 ± 0.0042 (n=5) | Pending integration |
| Track 1 | Wiki-Talk | AUROC | 0.6153 ± 0.0883 (n=3) | 0.8811 (n=1) | 0.8731 (n=1) | 0.7305 (n=1) | 0.9396 (n=1) | **0.9955 (n=1)** | 0.5380 (n=1) | 0.9593 (n=1) | 0.9398 (n=1) | 0.9296 (n=1) | Pending integration |
| Track 1 | Wiki-Talk | AUPRC | 0.2554 ± 0.0442 (n=3) | 0.4673 (n=1) | 0.4241 (n=1) | 0.1583 (n=1) | 0.4054 (n=1) | **0.9187 (n=1)** | 0.1748 (n=1) | 0.5522 (n=1) | 0.4064 (n=1) | 0.2840 (n=1) | Pending integration |
| Track 1 | Wiki-Talk | Average Precision | 0.2554 ± 0.0442 (n=3) | 0.4673 (n=1) | 0.4241 (n=1) | 0.1583 (n=1) | 0.4055 (n=1) | **0.9187 (n=1)** | 0.1748 (n=1) | 0.5522 (n=1) | 0.4064 (n=1) | 0.2840 (n=1) | Pending integration |
| Track 1 | Wiki-Talk | Best F1 | 0.3026 ± 0.0432 (n=3) | 0.5424 (n=1) | 0.4983 (n=1) | 0.3104 (n=1) | 0.4650 (n=1) | **0.8526 (n=1)** | 0.3141 (n=1) | 0.5311 (n=1) | 0.4926 (n=1) | 0.4726 (n=1) | Pending integration |
| Track 2 | BlogCatalog_5K | AUROC | **0.7552 ± 0.0025 (n=15)** | 0.6198 ± 0.0062 (n=2) | 0.6518 ± 0.0070 (n=2) | 0.6274 ± 0.0033 (n=15) | 0.7467 ± 0.0001 (n=3) | 0.7071 ± 0.0128 (n=3) | 0.7148 (n=1) | 0.5190 ± 0.0205 (n=3) | 0.6443 ± 0.0003 (n=3) | 0.7077 ± 0.0022 (n=3) | Pending integration |
| Track 2 | BlogCatalog_5K | AUPRC | 0.2512 ± 0.0085 (n=15) | 0.1214 ± 0.0062 (n=2) | 0.1382 ± 0.0088 (n=2) | 0.1276 ± 0.0018 (n=15) | 0.3175 ± 0.0001 (n=3) | 0.1244 ± 0.0091 (n=3) | 0.2425 (n=1) | 0.0634 ± 0.0037 (n=3) | 0.1580 ± 0.0002 (n=3) | **0.3439 ± 0.0288 (n=3)** | Pending integration |
| Track 2 | BlogCatalog_5K | Average Precision | 0.2529 ± 0.0082 (n=15) | 0.1230 ± 0.0062 (n=2) | 0.1396 ± 0.0083 (n=2) | 0.1301 ± 0.0018 (n=15) | 0.3204 ± 0.0001 (n=3) | 0.1256 ± 0.0092 (n=3) | 0.2452 (n=1) | 0.0645 ± 0.0037 (n=3) | 0.1605 ± 0.0002 (n=3) | **0.3446 ± 0.0287 (n=3)** | Pending integration |
| Track 2 | BlogCatalog_5K | Best F1 | 0.3351 ± 0.0107 (n=15) | 0.1715 ± 0.0013 (n=2) | 0.1755 ± 0.0009 (n=2) | 0.1614 ± 0.0035 (n=15) | **0.4404 ± 0.0000 (n=3)** | 0.2711 ± 0.0016 (n=3) | 0.3629 (n=1) | 0.1167 ± 0.0055 (n=3) | 0.2328 ± 0.0009 (n=3) | 0.3849 ± 0.0247 (n=3) | Pending integration |
| Track 2 | Books | AUROC | 0.5984 ± 0.0515 (n=15) | 0.5107 ± 0.0497 (n=5) | 0.4711 ± 0.0587 (n=5) | 0.3561 ± 0.0137 (n=15) | 0.4446 ± 0.0017 (n=15) | 0.5000 ± 0.0000 (n=15) | **0.6814 ± 0.0020 (n=3)** | 0.4970 ± 0.0294 (n=15) | 0.5404 ± 0.0045 (n=15) | 0.6006 ± 0.0296 (n=15) | Pending integration |
| Track 2 | Books | AUPRC | 0.0275 ± 0.0068 (n=15) | 0.0197 ± 0.0025 (n=5) | 0.0179 ± 0.0023 (n=5) | 0.0137 ± 0.0003 (n=15) | 0.0160 ± 0.0000 (n=15) | **0.5099 ± 0.0000 (n=15)** | 0.0362 ± 0.0011 (n=3) | 0.0236 ± 0.0091 (n=15) | 0.0226 ± 0.0003 (n=15) | 0.0264 ± 0.0025 (n=15) | Pending integration |
| Track 2 | Books | Average Precision | 0.0294 ± 0.0074 (n=15) | 0.0217 ± 0.0039 (n=5) | 0.0194 ± 0.0027 (n=5) | 0.0154 ± 0.0003 (n=15) | 0.0169 ± 0.0001 (n=15) | 0.0197 ± 0.0000 (n=15) | **0.0389 ± 0.0012 (n=3)** | 0.0259 ± 0.0094 (n=15) | 0.0244 ± 0.0004 (n=15) | 0.0286 ± 0.0029 (n=15) | Pending integration |
| Track 2 | Books | Best F1 | 0.0777 ± 0.0253 (n=15) | 0.0503 ± 0.0082 (n=5) | 0.0458 ± 0.0070 (n=5) | 0.0399 ± 0.0008 (n=15) | 0.0423 ± 0.0009 (n=15) | 0.0387 ± 0.0000 (n=15) | **0.0930 ± 0.0036 (n=3)** | 0.0605 ± 0.0175 (n=15) | 0.0640 ± 0.0021 (n=15) | 0.0744 ± 0.0107 (n=15) | Pending integration |
| Track 2 | Disney | AUROC | **0.7660 ± 0.0156 (n=15)** | 0.4984 ± 0.1079 (n=15) | 0.4408 ± 0.0818 (n=15) | 0.3060 ± 0.0161 (n=15) | 0.5031 ± 0.0141 (n=15) | 0.4253 ± 0.0520 (n=15) | 0.4223 ± 0.0385 (n=5) | 0.4161 ± 0.0552 (n=15) | 0.5954 ± 0.0064 (n=15) | 0.6119 ± 0.0895 (n=15) | Pending integration |
| Track 2 | Disney | AUPRC | **0.1085 ± 0.0095 (n=15)** | 0.0568 ± 0.0214 (n=15) | 0.0421 ± 0.0075 (n=15) | 0.0320 ± 0.0007 (n=15) | 0.0474 ± 0.0013 (n=15) | 0.0329 ± 0.0070 (n=15) | 0.0393 ± 0.0028 (n=5) | 0.0405 ± 0.0061 (n=15) | 0.0587 ± 0.0012 (n=15) | 0.0805 ± 0.0285 (n=15) | Pending integration |
| Track 2 | Disney | Average Precision | **0.1495 ± 0.0161 (n=15)** | 0.0772 ± 0.0348 (n=15) | 0.0521 ± 0.0100 (n=15) | 0.0395 ± 0.0009 (n=15) | 0.0590 ± 0.0014 (n=15) | 0.0475 ± 0.0049 (n=15) | 0.0482 ± 0.0036 (n=5) | 0.0508 ± 0.0105 (n=15) | 0.0738 ± 0.0016 (n=15) | 0.1105 ± 0.0458 (n=15) | Pending integration |
| Track 2 | Disney | Best F1 | **0.2236 ± 0.0167 (n=15)** | 0.1588 ± 0.0525 (n=15) | 0.1223 ± 0.0267 (n=15) | 0.0955 ± 0.0033 (n=15) | 0.1354 ± 0.0088 (n=15) | 0.0996 ± 0.0075 (n=15) | 0.1069 ± 0.0085 (n=5) | 0.1162 ± 0.0222 (n=15) | 0.1518 ± 0.0054 (n=15) | 0.2018 ± 0.0618 (n=15) | Pending integration |
| Track 2 | Reddit | AUROC | **0.5801 ± 0.0066 (n=15)** | 0.5584 (n=1) | 0.5368 (n=1) | 0.5513 ± 0.0318 (n=15) | 0.5611 ± 0.0022 (n=15) | 0.5251 ± 0.0274 (n=3) | 0.5145 (n=1) | 0.4883 ± 0.0099 (n=15) | 0.5506 ± 0.0043 (n=15) | 0.5655 ± 0.0078 (n=15) | Pending integration |
| Track 2 | Reddit | AUPRC | **0.0476 ± 0.0018 (n=15)** | 0.0425 (n=1) | 0.0354 (n=1) | 0.0397 ± 0.0049 (n=15) | 0.0372 ± 0.0001 (n=15) | 0.0355 ± 0.0026 (n=3) | 0.0354 (n=1) | 0.0323 ± 0.0012 (n=15) | 0.0370 ± 0.0006 (n=15) | 0.0390 ± 0.0012 (n=15) | Pending integration |
| Track 2 | Reddit | Average Precision | **0.0485 ± 0.0019 (n=15)** | 0.0429 (n=1) | 0.0357 (n=1) | 0.0402 ± 0.0050 (n=15) | 0.0374 ± 0.0001 (n=15) | 0.0358 ± 0.0026 (n=3) | 0.0359 (n=1) | 0.0327 ± 0.0012 (n=15) | 0.0373 ± 0.0006 (n=15) | 0.0394 ± 0.0012 (n=15) | Pending integration |
| Track 2 | Reddit | Best F1 | 0.0914 ± 0.0052 (n=15) | **0.0964 (n=1)** | 0.0739 (n=1) | 0.0784 ± 0.0079 (n=15) | 0.0744 ± 0.0003 (n=15) | 0.0701 ± 0.0044 (n=3) | 0.0692 (n=1) | 0.0658 ± 0.0012 (n=15) | 0.0747 ± 0.0023 (n=15) | 0.0759 ± 0.0024 (n=15) | Pending integration |


## 4. Reproducibility & Limitations

- All CLI workflows are exposed via root `main.py` (`list-models`, `list-datasets`, `system-info`, `download`, `prepare`, `verify`, `plan`, `run`, `reproduce`, `resume`, `results`, `report`).
- Hardware varied across CPU-only hosts and an RTX 4050 GPU host; training budgets and seed counts differ across cells (e.g., `ANIMATE` Wiki-Talk `20 ep / 16 infer`, `ANIMATE` Track 2 reduced CPU budgets). Do not interpret raw runtime ratios as controlled speed benchmarks or claim statistical significance without equal-budget multi-seed replication.
- Proposed `MoGTAE-v2` (`GTAE-Pattern-V2`), Hugging Face deployment, and `GraphSentinel` platform modules remain pending future work.
