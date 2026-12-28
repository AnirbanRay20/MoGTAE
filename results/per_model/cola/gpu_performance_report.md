# CoLA GPU Performance Report

**GPU:** NVIDIA GeForce RTX 4050 Laptop GPU  
**PyTorch / CUDA:** `2.1.2+cu121` / CUDA `12.1`  
**Total VRAM:** 6140.5 MiB  
**System RAM:** 15.27 GB total  

## GPU Utilization & Runtime Summary

| Dataset | GPU | Batch Size | Peak VRAM (MiB) | GPU Util Mean (%) | GPU Util Max (%) | Max Temp (C) | Training Time (s) | Inference Time (s) | Total Runtime (s) | Node Coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Email-Enron | NVIDIA GeForce RTX 4050 Laptop GPU | 2048 | 104.0 | 34.5% | 52.0% | 54.0 | 79.0 ± 2.1 | 33.4 ± 2.5 | 112.4 ± 2.7 | 100.00% |
| BlogCatalog | NVIDIA GeForce RTX 4050 Laptop GPU | 2048 | 180.0 | 35.4% | 51.0% | 55.9 | 167.6 ± 4.6 | 58.2 ± 1.2 | 225.8 ± 4.2 | 100.00% |
| Epinions | NVIDIA GeForce RTX 4050 Laptop GPU | 2048 | 244.0 | 33.9% | 74.0% | 57.6 | 247.0 ± 9.7 | 95.2 ± 7.8 | 342.2 ± 9.4 | 100.00% |
| Wiki-Talk | NVIDIA GeForce RTX 4050 Laptop GPU | 16384 | 960.0 | 65.7% | 92.0% | 73.5 | 1467.6 (n=1) | 471.6 (n=1) | 1939.2 (n=1) | 100.00% |

## Engineering Notes
- Zero dense `N × N` adjacency matrices are constructed anywhere; all graphs are stored as sorted binary CSR (`indptr`, `indices`, `d_inv_sqrt`).
- On Wiki-Talk (2,394,385 nodes, 5,078,619 injected undirected edges), total sparse CSR + node features + sampler index buffers occupy `230.56 MiB` (`3.75%` of RTX 4050 VRAM).
- FP32 reference precision is used throughout training and inference.
- Multi-round anomaly scoring accumulates into a streaming `float64` vector of length `N` (only ~19 MB on Wiki-Talk instead of ~4.9 GB for a full `(256, N)` array).
- Thermal protection was kept fully active; no overclocking or limit bypasses were used.
