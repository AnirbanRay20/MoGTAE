# Master Experimental Comparison Table

**Generated:** 2026-12-28 11:10:29  
**Source:** `results/master/PER_SEED_RESULTS.csv` (**290 verified seed runs**, **44 executed model–dataset cells**)  

> **Conventions:** Values reported as `Mean ± sample SD (n=runs)` for multi-seed runs and `Value (n=1)` for single-seed runs. **Bold** marks the highest observed mean per row (descriptive only; unequal seeds and training budgets preclude formal statistical significance claims). `Best F1` is an oracle post-hoc upper bound. ANIMATE Wiki-Talk used a reduced budget (`20 ep / 16 infer`).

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
| Track 1 | Wiki-Talk | AUROC | 0.6153 ± 0.0883 (n=3) | 0.8811 (n=1) | 0.8731 (n=1) | 0.7305 (n=1) | 0.9396 (n=1) | **0.9955 (n=1)** | 0.5380 (n=1) | Pending integration |
| Track 1 | Wiki-Talk | AUPRC | 0.2554 ± 0.0442 (n=3) | 0.4673 (n=1) | 0.4241 (n=1) | 0.1583 (n=1) | 0.4054 (n=1) | **0.9187 (n=1)** | 0.1748 (n=1) | Pending integration |
| Track 1 | Wiki-Talk | Average Precision | 0.2554 ± 0.0442 (n=3) | 0.4673 (n=1) | 0.4241 (n=1) | 0.1583 (n=1) | 0.4055 (n=1) | **0.9187 (n=1)** | 0.1748 (n=1) | Pending integration |
| Track 1 | Wiki-Talk | Best F1 | 0.3026 ± 0.0432 (n=3) | 0.5424 (n=1) | 0.4983 (n=1) | 0.3104 (n=1) | 0.4650 (n=1) | **0.8526 (n=1)** | 0.3141 (n=1) | Pending integration |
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

## Experiment Coverage Matrix

| Track | Dataset | Nodes | GADAM | GRADATE | NLGAD | VGOD | DOMINANT | CoLA | ANIMATE | MoGTAE-v2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Track 1 | BlogCatalog (88K) | 88,784 | n=5 | n=1 | n=1 | n=1 | n=5 | n=5 | n=5 | Pending |
| Track 1 | Email-Enron | 36,692 | n=15 | n=1 | n=1 | n=5 | n=15 | n=15 | n=15 | Pending |
| Track 1 | Epinions | 131,828 | n=5 | n=1 | n=1 | n=3 | n=5 | n=5 | n=5 | Pending |
| Track 1 | Wiki-Talk | 2,394,385 | n=3 | n=1 | n=1 | n=1 | n=1 | n=1 | n=1† | Pending |
| Track 2 | BlogCatalog_5K | 5,196 | n=15 | n=2 | n=2 | n=15 | N/E | N/E | N/E | Pending |
| Track 2 | Books | 1,418 | n=15 | n=5 | n=5 | n=15 | N/E | N/E | N/E | Pending |
| Track 2 | Disney | 124 | n=15 | n=15 | n=15 | n=15 | N/E | N/E | N/E | Pending |
| Track 2 | Reddit | 10,984 | n=15 | n=1 | n=1 | n=15 | N/E | N/E | N/E | Pending |

† Reduced-budget run (`20` epochs, `16` inference rounds vs `50` / `64` on other Track 1 datasets).
