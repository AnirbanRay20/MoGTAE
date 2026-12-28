# Original CoLA (`TrustAGI-Lab/CoLA`) — Consolidated GPU Benchmark Results

**Generated:** 2026-12-27 18:19:28  
**GPU:** NVIDIA GeForce RTX 4050 Laptop GPU (`cuda:0`, FP32)  
**Repository:** `https://github.com/TrustAGI-Lab/CoLA` (commit `c2b5273fe6368509dfc558a485764003f5f18ca3`, 0 upstream files modified)  
**Track 1 Protocol:** Real-world graph topologies with canonical `seed=42` synthetic anomaly injection (clique `m=15` + contextual swap `k=50`, ~5% anomalies).  
**Metric Convention:** `Mean ± Sample SD` for `n > 1`; observed value `(n=1)` for single-run experiments. `Best F1` is an oracle evaluation metric using ground-truth labels strictly post-hoc (labels never used in training, checkpoint selection, or calibration).

## Main Results

| Dataset | Nodes | Edges | AUROC | AUPRC | AP | Best F1 | Runs | Runtime (s) | Budget |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Email-Enron | 36692 | 367662 | 0.9831 ± 0.0023 | 0.8318 ± 0.0173 | 0.8318 ± 0.0173 | 0.7684 ± 0.0175 | n=15/15 | 112.4 ± 2.7 | full_budget |
| BlogCatalog | 88784 | 4186390 | 0.9492 ± 0.0077 | 0.7363 ± 0.0226 | 0.7363 ± 0.0226 | 0.6986 ± 0.0185 | n=5/5 | 225.8 ± 4.2 | full_budget |
| Epinions | 131828 | 841372 | 0.9654 ± 0.0042 | 0.7071 ± 0.0119 | 0.7071 ± 0.0119 | 0.7020 ± 0.0161 | n=5/5 | 342.2 ± 9.4 | full_budget |
| Wiki-Talk | 2394385 | 5021410 | 0.9955 (n=1) | 0.9187 (n=1) | 0.9187 (n=1) | 0.8526 (n=1) | n=1/1 | 1939.2 (n=1) | full_budget |

## Diagnostic Metrics

| Dataset | Op-5% F1 | Op-5% P | Op-5% R | Structural AUROC | Contextual AUROC | Peak RAM (MB) | Peak VRAM (MiB) | Final Loss | Non-Finite Scores | Score Rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Email-Enron | 0.7647 ± 0.0177 | 0.7636 ± 0.0177 | 0.7657 ± 0.0177 | 0.9519 ± 0.0026 | 0.9896 ± 0.0023 | 1075.4 | 104.0 | 0.2715 ± 0.0042 | 0 | 36692 |
| BlogCatalog | 0.6858 ± 0.0241 | 0.6858 ± 0.0241 | 0.6857 ± 0.0241 | 0.8810 ± 0.0160 | 0.9944 ± 0.0016 | 1090.7 | 180.0 | 0.3105 ± 0.0039 | 0 | 88784 |
| Epinions | 0.6996 ± 0.0152 | 0.7000 ± 0.0152 | 0.6991 ± 0.0152 | 0.9219 ± 0.0068 | 0.9851 ± 0.0036 | 1069.4 | 244.0 | 0.2952 ± 0.0054 | 0 | 131828 |
| Wiki-Talk | 0.8500 (n=1) | 0.8501 (n=1) | 0.8500 (n=1) | 0.9675 (n=1) | 0.9981 (n=1) | 1292.0 | 960.0 | 0.2031 (n=1) | 0 | 2394385 |

## Experimental Configurations

| Dataset | Epochs | Inference Rounds | LR | Hidden Dim | Subgraph Size | Neg Ratio | Readout | Batch Size | Graph Device | Budget |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| Email-Enron | 400 | 256 | 0.003 | 64 | 4 | 1 | avg | 2048 | cuda:0 | full_budget |
| BlogCatalog | 400 | 256 | 0.003 | 64 | 4 | 1 | avg | 2048 | cuda:0 | full_budget |
| Epinions | 400 | 256 | 0.003 | 64 | 4 | 1 | avg | 2048 | cuda:0 | full_budget |
| Wiki-Talk | 400 | 256 | 0.003 | 64 | 4 | 1 | avg | 16384 | cuda:0 | full_budget |
