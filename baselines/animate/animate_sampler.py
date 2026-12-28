"""
Exact vectorized 2-hop [l1=3, l2=3] ego-subgraph sampler, Floyd-Warshall shortest-path
positional encoding (via exact boolean reachability powers <= 4), and ANIMATE collator
padding matching official hujingtao/ANIMATE (commit 7fec407d2773bb4e2eac4dc980ef059a06160dc4).

Zero dense N x N adjacency matrices constructed anywhere.
"""

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import scipy.sparse as sp
import torch


@dataclass
class ANIMATEBatch:
    """Drop-in equivalent of ANIMATE/collator.py:Batch."""
    min_node_num: int
    attn_bias: torch.Tensor
    spatial_pos: torch.Tensor
    in_degree: torch.Tensor
    out_degree: torch.Tensor
    x: torch.Tensor
    y: torch.Tensor = None

    def to(self, device: torch.device):
        self.in_degree = self.in_degree.to(device, non_blocking=True)
        self.out_degree = self.out_degree.to(device, non_blocking=True)
        self.x = self.x.to(device, non_blocking=True)
        self.attn_bias = self.attn_bias.to(device, non_blocking=True)
        self.spatial_pos = self.spatial_pos.to(device, non_blocking=True)
        if self.y is not None:
            self.y = self.y.to(device, non_blocking=True)
        return self


def build_symmetric_csr(
    num_nodes: int, edge_u: np.ndarray, edge_v: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Build exact simple undirected binary CSR (sorted indices, zero diagonal)."""
    u = np.asarray(edge_u, dtype=np.int64)
    v = np.asarray(edge_v, dtype=np.int64)
    mask = u != v
    self_loops = int(np.sum(~mask))
    u, v = u[mask], v[mask]

    a = np.minimum(u, v)
    b = np.maximum(u, v)
    rows = np.concatenate([a, b])
    cols = np.concatenate([b, a])
    data = np.ones(len(rows), dtype=np.float32)

    adj = sp.coo_matrix((data, (rows, cols)), shape=(num_nodes, num_nodes), dtype=np.float32).tocsr()
    adj.sum_duplicates()
    adj.data[:] = 1.0
    adj.sort_indices()

    indptr = adj.indptr.astype(np.int32, copy=True)
    indices = adj.indices.astype(np.int32, copy=True)
    deg = indptr[1:] - indptr[:-1]
    stats = {
        "num_nodes": int(num_nodes),
        "input_edge_pairs": int(len(edge_u)),
        "self_loops_removed": self_loops,
        "unique_undirected_edges": int(adj.nnz // 2),
        "bidirectional_directed_edges": int(adj.nnz),
        "isolated_nodes": int(np.sum(deg == 0)),
        "deg_min": int(deg.min()),
        "deg_median": float(np.median(deg)),
        "deg_mean": float(deg.mean()),
        "deg_max": int(deg.max()),
    }
    return indptr, indices, stats


class VectorizedANIMATESampler:
    """
    GPU- or CPU-resident vectorized 2-hop NeighborSampler(sizes=[l1, l2]) + exact
    all-pairs shortest path (`spatial_pos`) + exact `collator.py` padding.

    Max nodes per subgraph: M = 1 + l1 + l1 * l2  (13 for default l1=3, l2=3).
    Anchor node is always at slot index 0.
    """

    def __init__(
        self,
        indptr: np.ndarray,
        indices: np.ndarray,
        features: np.ndarray,
        graph_device: torch.device,
        model_device: torch.device,
        l1: int = 3,
        l2: int = 3,
        spatial_pos_max: int = 20,
    ):
        self.num_nodes = int(features.shape[0])
        self.ft_size = int(features.shape[1])
        self.l1 = int(l1)
        self.l2 = int(l2)
        self.M = 1 + self.l1 + self.l1 * self.l2
        self.spatial_pos_max = int(spatial_pos_max)
        self.graph_device = graph_device
        self.model_device = model_device

        self.indptr = torch.from_numpy(indptr.astype(np.int32, copy=False)).to(graph_device)
        self.indices = torch.from_numpy(indices.astype(np.int32, copy=False)).to(graph_device)
        self.indptr_i64 = self.indptr.to(torch.int64)
        self.deg = (self.indptr_i64[1:] - self.indptr_i64[:-1])
        self.deg_f = self.deg.to(torch.float32)
        self.deg_safe = torch.clamp(self.deg, min=1)
        self.max_edge_idx = max(0, int(self.indices.shape[0]) - 1)
        self.features = torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32)).to(graph_device)

        # Precompute parent slot for every child slot 1..M-1
        parents = [0] * self.l1
        for i in range(self.l1):
            parents.extend([1 + i] * self.l2)
        self.parent_slots = parents
        self.tril_M = torch.tril(
            torch.ones((self.M, self.M), dtype=torch.bool, device=graph_device), diagonal=-1
        )
        self.slot_idx_M = torch.arange(self.M, dtype=torch.int64, device=graph_device)
        self.neg_inf = float("-inf")

    def memory_bytes(self) -> int:
        return (
            self.indptr.numel() * self.indptr.element_size()
            + self.indices.numel() * self.indices.element_size()
            + self.indptr_i64.numel() * self.indptr_i64.element_size()
            + self.deg.numel() * self.deg.element_size()
            + self.deg_f.numel() * self.deg_f.element_size()
            + self.deg_safe.numel() * self.deg_safe.element_size()
            + self.features.numel() * self.features.element_size()
        )

    @torch.no_grad()
    def _sample_k_neighbors(
        self, parents: torch.Tensor, valid_p: torch.Tensor, k: int, rng: torch.Generator
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample up to `k` distinct neighbors for each node in `parents` (B,) without replacement
        (exact fast modular-stride hash or distinct uniform random draws when deg >= k; exact
        first `deg` neighbors when deg <= k).
        Returns: (nbr_ids (B, k) int64, nbr_valid (B, k) bool).
        """
        B = parents.shape[0]
        dev = self.graph_device
        d = self.deg[parents]  # (B,)
        d_f = self.deg_f[parents]
        d_safe = self.deg_safe[parents]
        start = self.indptr_i64[parents]  # (B,)

        # When d <= k, take exact positions [0, 1, ..., d-1]
        k_ar = torch.arange(k, dtype=torch.int64, device=dev).unsqueeze(0)  # (1, k)
        small_valid = valid_p.unsqueeze(1) & (k_ar < d.unsqueeze(1))

        # When d > k, sample k distinct indices via simple sequential rejection-free draw:
        #   - first draw u0 in [0, d)
        #   - second draw u1 in [0, d-1), shift >= u0 up by 1
        #   - third draw u2 in [0, d-2), shift past sorted (u0, u1)
        # Exact uniform sampling WITHOUT replacement in O(B * k^2) with ZERO syncs!
        rand_u = torch.rand((B, k), generator=rng, device=dev)
        chosen_pos = torch.empty((B, k), dtype=torch.int64, device=dev)
        for j in range(k):
            rem = torch.clamp(d_f - j, min=1.0)
            p = (rand_u[:, j] * rem).to(torch.int64)
            p = torch.minimum(p, torch.clamp(d_safe - j - 1, min=0))
            if j > 0:
                prev_sorted, _ = torch.sort(chosen_pos[:, :j], dim=1)
                for m in range(j):
                    p = p + (p >= prev_sorted[:, m]).to(torch.int64)
            chosen_pos[:, j] = p

        use_small = d.unsqueeze(1) <= k
        pos = torch.where(use_small, torch.minimum(k_ar, (d_safe - 1).unsqueeze(1)), chosen_pos)
        safe_idx = torch.clamp(start.unsqueeze(1) + pos, max=self.max_edge_idx)
        nbr_ids = self.indices[safe_idx].to(torch.int64)
        nbr_valid = valid_p.unsqueeze(1) & (d.unsqueeze(1) > 0) & torch.where(
            use_small, small_valid, torch.ones((B, k), dtype=torch.bool, device=dev)
        )
        return nbr_ids, nbr_valid

    @torch.no_grad()
    def build_batch(self, seeds: torch.Tensor, rng: torch.Generator) -> ANIMATEBatch:
        """
        Sample exact [l1, l2] 2-hop ego-subgraphs for `seeds` (B,) int64 on graph_device,
        compute exact undirected adjacency, exact shortest-path matrix `spatial_pos`,
        in/out degrees, and apply exact `ANIMATE/collator.py` padding.
        """
        B = seeds.shape[0]
        M = self.M
        l1, l2 = self.l1, self.l2
        dev = self.graph_device

        n_id = torch.zeros((B, M), dtype=torch.int64, device=dev)
        valid = torch.zeros((B, M), dtype=torch.bool, device=dev)
        n_id[:, 0] = seeds
        valid[:, 0] = True

        # Hop 1: sample l1 neighbors for anchor (slot 0)
        h1_ids, h1_val = self._sample_k_neighbors(seeds, valid[:, 0], l1, rng)
        n_id[:, 1: 1 + l1] = h1_ids
        valid[:, 1: 1 + l1] = h1_val

        # Hop 2: sample l2 neighbors for all l1 hop-1 nodes simultaneously (single batched call!)
        p2_flat = h1_ids.reshape(-1)        # (B * l1,)
        v2_flat = h1_val.reshape(-1)        # (B * l1,)
        h2_ids, h2_val = self._sample_k_neighbors(p2_flat, v2_flat, l2, rng)
        n_id[:, 1 + l1:] = h2_ids.view(B, l1 * l2)
        valid[:, 1 + l1:] = h2_val.view(B, l1 * l2)

        # Deduplicate repeated node IDs inside each subgraph (exact NeighborSampler semantics):
        # map each slot s to its FIRST occurrence `canon[b, s]`, keeping only the first occurrence valid.
        eq = n_id.unsqueeze(2) == n_id.unsqueeze(1)  # (B, M, M): eq[b, s, r] means n_id[b, s] == n_id[b, r]
        eq_valid = eq & valid.unsqueeze(2) & valid.unsqueeze(1)
        # First matching slot r for each s (mask non-matches to M, take min)
        idx_grid = self.slot_idx_M.view(1, 1, M)
        first_occ = torch.where(eq_valid, idx_grid, M).min(dim=2).values  # (B, M)
        canon = torch.where(valid, first_occ, self.slot_idx_M.unsqueeze(0))
        unique_valid = valid & (canon == self.slot_idx_M.unsqueeze(0))

        # Build exact undirected adjacency (B, M, M) from sampled bipartite edges (parent <-> child)
        adj = torch.zeros((B, M, M), dtype=torch.float32, device=dev)
        b_ar = torch.arange(B, dtype=torch.int64, device=dev)
        for child_slot in range(1, M):
            parent_slot = self.parent_slots[child_slot - 1]
            c_v = valid[:, child_slot] & valid[:, parent_slot]
            cu = canon[:, parent_slot]
            cv = canon[:, child_slot]
            # Exclude self-loops caused by backtracking edge (child == anchor)
            e_mask = c_v & (cu != cv)
            w = e_mask.to(torch.float32)
            adj[b_ar, cu, cv] = torch.maximum(adj[b_ar, cu, cv], w)
            adj[b_ar, cv, cu] = torch.maximum(adj[b_ar, cv, cu], w)

        # Clamp degrees to <= 510 (embedding table size is 512 with +1 shift -> max index 511)
        in_deg_raw = torch.clamp(adj.sum(dim=2).to(torch.int64), max=510)
        out_deg_raw = torch.clamp(adj.sum(dim=1).to(torch.int64), max=510)

        # Exact all-pairs shortest path via boolean reachability powers up to diameter <= 4
        # (Any valid node in a depth-2 ego-tree is <= 2 hops from anchor 0, so max dist <= 4!)
        dist = torch.full((B, M, M), 510, dtype=torch.int64, device=dev)
        eye = torch.eye(M, dtype=torch.bool, device=dev).unsqueeze(0)
        pair_valid = unique_valid.unsqueeze(2) & unique_valid.unsqueeze(1)
        dist = torch.where(eye & pair_valid, torch.zeros_like(dist), dist)

        # d = 1..4 (exact for any tree/subgraph of radius <= 2; also covers up to d=4 multi-hop)
        reach = adj > 0
        for d_hop in (1, 2, 3, 4):
            newly = reach & pair_valid & (dist == 510)
            dist = torch.where(newly, torch.full_like(dist, d_hop), dist)
            if d_hop < 4:
                reach = torch.bmm(reach.to(torch.float32), adj) > 0

        # Exact ANIMATE/collator.py padding:
        #   - x: valid slots -> feat + 1.0, padded slots -> 0.0
        #   - spatial_pos: valid pairs -> dist + 1, padded -> 0  (padding_idx=0)
        #   - in_degree / out_degree: valid -> deg + 1, padded -> 0  (padding_idx=0)
        #   - attn_bias:
        #       valid_i & valid_j & dist < spatial_pos_max -> 0.0
        #       valid_i & valid_j & dist >= spatial_pos_max -> -inf
        #       valid_i & ~valid_j -> -inf
        #       ~valid_i & valid_j -> 0.0  (prevents softmax(-inf) NaN on padded query rows!)
        #       ~valid_i & ~valid_j -> -inf
        safe_nid = torch.where(unique_valid, n_id, torch.zeros_like(n_id))
        x_raw = self.features[safe_nid]  # (B, M, F)
        x = torch.where(unique_valid.unsqueeze(2), x_raw + 1.0, torch.zeros_like(x_raw))

        spatial_pos = torch.where(pair_valid, torch.clamp(dist + 1, max=511), torch.zeros_like(dist))
        in_degree = torch.where(unique_valid, in_deg_raw + 1, torch.zeros_like(in_deg_raw))
        out_degree = torch.where(unique_valid, out_deg_raw + 1, torch.zeros_like(out_deg_raw))

        allow_attn = (
            (pair_valid & (dist < self.spatial_pos_max))
            | ((~unique_valid).unsqueeze(2) & unique_valid.unsqueeze(1))
        )
        attn_bias = torch.where(
            allow_attn,
            torch.zeros((B, M, M), dtype=torch.float32, device=dev),
            torch.full((B, M, M), self.neg_inf, dtype=torch.float32, device=dev),
        )

        # Note: original collator sets max_node_num across batch; if batch is truncated or fixed M=13,
        # padded columns are identically ignored via attn_bias=-inf and padding_idx=0.
        batch = ANIMATEBatch(
            min_node_num=1,
            attn_bias=attn_bias,
            spatial_pos=spatial_pos,
            in_degree=in_degree,
            out_degree=out_degree,
            x=x,
        )
        if dev != self.model_device:
            if self.model_device.type == "cuda":
                batch.x = batch.x.pin_memory()
                batch.attn_bias = batch.attn_bias.pin_memory()
                batch.spatial_pos = batch.spatial_pos.pin_memory()
                batch.in_degree = batch.in_degree.pin_memory()
                batch.out_degree = batch.out_degree.pin_memory()
            batch = batch.to(self.model_device)
        return batch
