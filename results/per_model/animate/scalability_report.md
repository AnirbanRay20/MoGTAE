# ANIMATE Scalability Report (Including Wiki-Talk 2.39M Nodes)

## Key Architectural Finding
Official `hujingtao/ANIMATE` (`load_data.py` + `model/GraphMAE_Transformer.py`) is **natively subgraph-based**, NOT full-graph global attention:
- `NeighborSampler(sizes=[l1=3, l2=3], batch_size=1)` samples a depth-2 ego-subgraph per anchor node with at most `M = 1 + 3 + 9 = 13` nodes.
- Self-attention in `GraphMAE` operates strictly on `(B, 13, 13)` tensors — **no `N × N` global attention or adjacency matrix exists in the original algorithm**.
- Consequently, ANIMATE scales **EXACTLY (zero approximation!)** to all four canonical Track 1 datasets, including Wiki-Talk (`2,394,385` nodes, `5,078,619` injected undirected edges).

## Exact Engineering Refactoring for Large Graphs
- Replaced upstream `load_data.py`'s per-epoch Python list of `N` sparse tensors + Cython Floyd-Warshall loop with a GPU-vectorized `[3, 3]` CSR sampler (`ANIMATE_GPU/animate_sampler.py`) + exact boolean-reachability APSP up to diameter `4` (verified `0` integer diff vs `scipy.sparse.csgraph.floyd_warshall`).
- Replaced full `(auc_test_rounds, N)` score array (~4.9 GB RAM on Wiki-Talk) with an `O(N)` `float64` GPU streaming accumulator (~19 MB).
