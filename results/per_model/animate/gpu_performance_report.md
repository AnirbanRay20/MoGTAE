# ANIMATE GPU Performance Report

**GPU:** NVIDIA GeForce RTX 4050 Laptop GPU (`cuda:0`, Ada Lovelace `sm_89`)  
**PyTorch / PyG:** `2.1.2+cu121` / `torch_geometric 2.4.0`  
**CUDA Runtime:** `12.1`  

| Dataset | Batch Size | Precision | Peak VRAM | GPU Utilisation | Training Time | Inference Time | Node Coverage |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Email-Enron | 1024 | tf32 | 1056.0 MiB | 82.1% mean / 98.0% max | 122.1 ± 3.2s | 63.4 ± 0.3s | 100.00% |
| BlogCatalog | 1024 | tf32 | 1042.0 MiB | 84.0% mean / 98.0% max | 286.7 ± 2.1s | 152.5 ± 0.1s | 100.00% |
| Epinions | 1024 | tf32 | 1128.0 MiB | 83.6% mean / 98.0% max | 424.5 ± 3.1s | 226.5 ± 0.1s | 100.00% |
| Wiki-Talk | 2048 | tf32 | 1650.0 MiB | 90.9% mean / 98.0% max | 3115.9 (n=1)s | 1030.5 (n=1)s | 100.00% |

## Notes
- All thermal protections remained enabled; no overclocking or limit bypasses were applied.
- Zero dense `N × N` adjacency matrices or global attention matrices were constructed.
