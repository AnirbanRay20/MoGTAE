# Original ANIMATE (`hujingtao/ANIMATE`) — Track 1 RTX 4050 GPU Results

**Generated:** 2026-12-27 22:18:42  
**Repository:** `https://github.com/hujingtao/ANIMATE` (commit `7fec407d2773bb4e2eac4dc980ef059a06160dc4`, 0 upstream files modified)  
**GPU:** NVIDIA GeForce RTX 4050 Laptop GPU (`cuda:0`, Compute 8.9, 6 GB dedicated VRAM)  
**Protocol:** Track 1 canonical graphs (`seed=42` synthetic injection: clique `m=15`, contextual swap `k=50`, ~5% anomalies). `Best F1` is an oracle evaluation metric computed strictly post-hoc. Labels are never used during training, masking, SP weighting, or inference.

## Main Results

| Dataset | Nodes | Edges | AUROC | AUPRC | AP | Best F1 | Runs | Runtime (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Email-Enron | 36,692 | 367,662 | 0.7013 ± 0.0617 | 0.1717 ± 0.0610 | 0.1721 ± 0.0610 | 0.2430 ± 0.0801 | n=15/15 | 185.5 ± 3.4 |
| BlogCatalog | 88,784 | 4,186,390 | 0.6404 ± 0.0962 | 0.1523 ± 0.0410 | 0.1525 ± 0.0410 | 0.2089 ± 0.0577 | n=5/5 | 439.3 ± 2.2 |
| Epinions | 131,828 | 841,372 | 0.8030 ± 0.1157 | 0.3089 ± 0.1524 | 0.3090 ± 0.1524 | 0.3789 ± 0.1629 | n=5/5 | 651.1 ± 3.2 |
| Wiki-Talk | 2,394,385 | 5,021,410 | 0.5380 (n=1) | 0.1748 (n=1) | 0.1748 (n=1) | 0.3141 (n=1) | n=1/1 | 4146.5 (n=1) |

## Diagnostic Metrics

| Dataset | Op-5% F1 | Structural AUROC | Contextual AUROC | Peak RAM | Peak VRAM | Final Loss | Non-Finite Scores | Score Rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Email-Enron | 0.2258 ± 0.0832 | 0.5695 ± 0.0831 | 0.8229 ± 0.0796 | 1230.5 MB | 1056.0 MiB | 2.2201 ± 0.4295 | 0 | 36,692 |
| BlogCatalog | 0.1909 ± 0.0583 | 0.6025 ± 0.0831 | 0.6711 ± 0.1260 | 1240.8 MB | 1042.0 MiB | 4.0697 ± 0.0788 | 0 | 88,784 |
| Epinions | 0.3670 ± 0.1594 | 0.6567 ± 0.1829 | 0.9337 ± 0.0482 | 1233.1 MB | 1128.0 MiB | 2.2435 ± 0.0467 | 0 | 131,828 |
| Wiki-Talk | 0.3037 (n=1) | 0.1481 (n=1) | 0.9260 (n=1) | 1319.0 MB | 1650.0 MiB | 34.8153 (n=1) | 0 | 2,394,385 |

## Configurations

| Dataset | Epochs | Infer Rounds | LR | Emb Dim | FFN | Heads | Enc/Dec | Mask | l1/l2 | Batch | Val Batch | Precision | Budget |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---|---|
| Email-Enron | 50 | 64 | 0.001 | 256 | 64 | 8 | 4/2 | 0.5 | 3/3 | 1024 | 2048 | tf32 | animate_yelp_ep50_infer64 |
| BlogCatalog | 50 | 64 | 0.001 | 256 | 64 | 8 | 4/2 | 0.5 | 3/3 | 1024 | 2048 | tf32 | animate_yelp_ep50_infer64 |
| Epinions | 50 | 64 | 0.001 | 256 | 64 | 8 | 4/2 | 0.5 | 3/3 | 1024 | 2048 | tf32 | animate_yelp_ep50_infer64 |
| Wiki-Talk | 20 | 16 | 0.001 | 256 | 64 | 8 | 4/2 | 0.5 | 3/3 | 2048 | 2048 | tf32 | reduced_budget_ep20_infer16 |
