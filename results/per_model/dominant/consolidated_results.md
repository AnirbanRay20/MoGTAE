# Original DOMINANT (`GCN_AnomalyDetection_pytorch`) — Consolidated Results

Generated: 2026-12-27 12:18:43  
Evaluation track: Track 1 — Real-world graph topologies with canonical `seed=42` synthetic anomaly injection (clique `m=15` + contextual attribute swap `k=50`, ~5% anomalies).  
Metrics format: `Mean ± SD` for `n > 1`, `Value (n=1)` for single completed run. `Edges` reports raw archive edge lines.

| Dataset | Nodes | Edges | AUROC | AUPRC | AP | Best F1 | Successful Runs | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BlogCatalog | 88,784 | 4,186,390 | 0.8406 ± 0.0043 | 0.3150 ± 0.0205 | 0.3152 ± 0.0205 | 0.4326 ± 0.0159 | n=5 | 500.5 ± 123.3s |
| Email-Enron | 36,692 | 367,662 | 0.8715 ± 0.0136 | 0.3751 ± 0.0356 | 0.3757 ± 0.0356 | 0.4823 ± 0.0453 | n=15 | 52.8 ± 4.6s |
| Epinions | 131,828 | 841,372 | 0.8557 ± 0.0046 | 0.3459 ± 0.0166 | 0.3461 ± 0.0166 | 0.4425 ± 0.0180 | n=5 | 210.3 ± 14.0s |
| Wiki-Talk | 2,394,385 | 5,021,410 | 0.9396 (n=1) | 0.4054 (n=1) | 0.4055 (n=1) | 0.4650 (n=1) | n=1 | 4927.4s (n=1) |

## Additional Diagnostic Metrics (Exact Same Seeds)

| Dataset | Op-5% F1 | Str-AUROC | Attr-AUROC | Peak RSS (MB) | Final Struct Loss | Final Attr Loss | Non-Finite | Score Rows |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BlogCatalog | 0.4247 ± 0.0190 | 0.6835 ± 0.0079 | 0.9803 ± 0.0026 | 390.7 | 4.3781 | 2.2129 | 0 | 88,784 |
| Email-Enron | 0.4684 ± 0.0453 | 0.7389 ± 0.0264 | 0.9850 ± 0.0039 | 382.3 | 2.6547 | 2.2722 | 0 | 36,692 |
| Epinions | 0.4385 ± 0.0174 | 0.7131 ± 0.0086 | 0.9802 ± 0.0018 | 493.9 | 2.4499 | 3.4613 | 0 | 131,828 |
| Wiki-Talk | 0.4581 (n=1) | 0.8723 (n=1) | 0.9844 (n=1) | 1045.6 | 1.7250 | 2.1115 | 0 | 2,394,385 |
