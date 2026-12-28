"""
Exact CSR-based Random-Walk-with-Restart (RWR) subgraph sampler and symmetric
normalized adjacency subgraph gatherer for original TrustAGI-Lab/CoLA.

Supports both:
  - GPU-resident sparse CSR (zero dense N x N matrix; ~3 MB Enron, ~22 MB BlogCatalog,
    ~17 MB Epinions, ~60 MB Wiki-Talk + ~134 MB features = ~194 MB total VRAM on RTX 4050)
  - CPU-resident sparse CSR with pinned/non-blocking mini-batch transfer to GPU

Mathematical guarantees:
  1. Simple undirected unweighted graph A (zero diagonal), normalized as:
       adj_norm = D^{-1/2} A D^{-1/2} + I
     Since A is binary symmetric with zero diagonal:
       adj_norm[u, v] = 1.0                          if u == v
                      = d_inv_sqrt[u] * d_inv_sqrt[v] if u != v and (u, v) in E
                      = 0.0                          otherwise
  2. RWR subgraph sampling matches original CoLA/utils.py:generate_rwr_subgraph:
       - Phase 1: restart_prob=1.0, max_nodes_per_seed = subgraph_size * 3
         (samples 1-hop neighbors repeatedly returning to anchor node i)
       - Phase 2 (fallback if < subgraph_size-1 unique neighbors):
         up to 11 retries with restart_prob=0.9, max_nodes_per_seed = subgraph_size * 5
       - Final padding if still < subgraph_size-1 (e.g., isolated or degree-1 component):
         repeat collected nodes (or [i] if isolated) to length subgraph_size-1, then append i.
"""

from typing import Tuple
import numpy as np
import scipy.sparse as sp
import torch


def build_symmetric_csr(
    num_nodes: int, edge_u: np.ndarray, edge_v: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Build exact simple undirected binary CSR (sorted indices, no self-loops) + d_inv_sqrt."""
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
    deg = (indptr[1:] - indptr[:-1]).astype(np.float32)
    d_inv_sqrt = np.zeros(num_nodes, dtype=np.float32)
    nz = deg > 0
    d_inv_sqrt[nz] = np.power(deg[nz], -0.5, dtype=np.float32)

    undir_edges = int(adj.nnz // 2)
    iso_nodes = int(np.sum(deg == 0))
    stats = {
        "num_nodes": int(num_nodes),
        "input_edge_pairs": int(len(edge_u)),
        "self_loops_removed": self_loops,
        "unique_undirected_edges": undir_edges,
        "bidirectional_directed_edges": int(adj.nnz),
        "isolated_nodes": iso_nodes,
        "deg_min": int(deg.min()),
        "deg_median": float(np.median(deg)),
        "deg_mean": float(deg.mean()),
        "deg_max": int(deg.max()),
    }
    return indptr, indices, d_inv_sqrt, stats


def make_scipy_adj_norm(num_nodes: int, indptr: np.ndarray, indices: np.ndarray, d_inv_sqrt: np.ndarray) -> sp.csr_matrix:
    """Build scipy CSR adj_norm = D^{-1/2} A D^{-1/2} + I (for exact equivalence self-tests)."""
    data = np.ones(len(indices), dtype=np.float32)
    adj = sp.csr_matrix((data, indices, indptr), shape=(num_nodes, num_nodes), dtype=np.float32)
    d_mat = sp.diags(d_inv_sqrt, format="csr")
    return (d_mat @ adj @ d_mat + sp.eye(num_nodes, dtype=np.float32, format="csr")).tocsr()


class TorchCSRCoLASampler:
    """
    Fully vectorized PyTorch CSR RWR subgraph sampler + exact normalized adjacency gatherer.
    Works identically on either `cuda:0` (ultra-fast, minimal RAM) or `cpu` (pinned transfer).
    Never constructs any dense N x N matrix.
    """

    def __init__(
        self,
        indptr: np.ndarray,
        indices: np.ndarray,
        d_inv_sqrt: np.ndarray,
        features: np.ndarray,
        graph_device: torch.device,
        model_device: torch.device,
        subgraph_size: int = 4,
    ):
        self.num_nodes = int(features.shape[0])
        self.ft_size = int(features.shape[1])
        self.subgraph_size = int(subgraph_size)
        self.reduced_size = self.subgraph_size - 1
        self.graph_device = graph_device
        self.model_device = model_device

        self.indptr = torch.from_numpy(indptr.astype(np.int32, copy=False)).to(graph_device)
        self.indices = torch.from_numpy(indices.astype(np.int32, copy=False)).to(graph_device)
        self.d_inv_sqrt = torch.from_numpy(d_inv_sqrt.astype(np.float32, copy=False)).to(graph_device)
        self.deg = (self.indptr[1:] - self.indptr[:-1]).to(torch.int64)
        self.features = torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32)).to(graph_device)

        # Precompute upper-triangle pair indices for S x S adjacency matrix
        rs, cs = [], []
        for r in range(self.subgraph_size):
            for c in range(r + 1, self.subgraph_size):
                rs.append(r)
                cs.append(c)
        self.pair_r = rs
        self.pair_c = cs
        self.max_deg = int(self.deg.max().item()) if self.num_nodes > 0 else 0
        self.bsearch_steps = max(1, int(np.ceil(np.log2(self.max_deg + 1)))) if self.max_deg > 0 else 1
        # Precompute strictly-lower triangle mask & descending priority weights for branchless dedup
        steps1 = self.subgraph_size * 3
        steps2 = self.subgraph_size * 5
        self._tril1 = torch.tril(torch.ones((steps1, steps1), dtype=torch.bool, device=graph_device), diagonal=-1)
        self._prio1 = torch.arange(steps1, 0, -1, dtype=torch.int32, device=graph_device).unsqueeze(0)
        self._tril2 = torch.tril(torch.ones((steps2, steps2), dtype=torch.bool, device=graph_device), diagonal=-1)
        self._prio2 = torch.arange(steps2, 0, -1, dtype=torch.int32, device=graph_device).unsqueeze(0)
        # Precompute diagonal indices for build_batch
        self._diag_idx = torch.arange(self.subgraph_size + 1, device=graph_device)
        # Precompute 1D upper-triangle pair indices as tensors for single-shot gather
        self._pair_r_t = torch.tensor(rs, dtype=torch.int64, device=graph_device)
        self._pair_c_t = torch.tensor(cs, dtype=torch.int64, device=graph_device)
        # Precompute safe clamped degree (>= 1) to avoid division/clamp branches
        self._deg_safe = torch.clamp(self.deg, min=1)
        self._deg_pos = self.deg > 0
        self._has_isolated = bool((self.deg == 0).any().item())
        self._max_steps_bsearch_2hop = self.bsearch_steps
        # Precompute safe CSR start & degree-float for fast uniform neighbor indexing
        self._deg_f = self.deg.to(torch.float32)
        self._indptr_i64 = self.indptr.to(torch.int64)
        # Cache small-degree mask (<= R unique 1-hop neighbors can ever exist -> needs Phase 2)
        self._low_deg_mask = self.deg < (self.subgraph_size + 2)
        # Precompute exact 2-node isolated edge mask: if deg[i]==1 and deg[nbr(i)]==1,
        # the connected component has size 2 so NO walk can ever find >= 2 distinct other nodes.
        # Skipping futile retries 1..10 is 100% mathematically exact!
        self._is_isolated_pair = torch.zeros(self.num_nodes, dtype=torch.bool, device=graph_device)
        if self.num_nodes > 0:
            d1_mask = self.deg == 1
            if bool(d1_mask.any().item()):
                d1_nodes = torch.nonzero(d1_mask, as_tuple=False).squeeze(1)
                only_nbr = self.indices[self._indptr_i64[d1_nodes]].to(torch.int64)
                pair_mask = self.deg[only_nbr] == 1
                if bool(pair_mask.any().item()):
                    self._is_isolated_pair[d1_nodes[pair_mask]] = True
        self._can_retry = self._deg_pos & (~self._is_isolated_pair)
        # Precompute reusable zero/one scalars on graph_device
        self._one_f32 = torch.tensor(1.0, dtype=torch.float32, device=graph_device)
        self._zero_f32 = torch.tensor(0.0, dtype=torch.float32, device=graph_device)
        self._neg_one_i64 = torch.tensor(-1, dtype=torch.int64, device=graph_device)
        # Precompute slot repeat index pattern for fallback padding
        self._slot_arange = torch.arange(self.reduced_size, dtype=torch.int64, device=graph_device).unsqueeze(0)

    def graph_memory_bytes(self) -> int:
        return (
            self.indptr.numel() * self.indptr.element_size()
            + self.indices.numel() * self.indices.element_size()
            + self.d_inv_sqrt.numel() * self.d_inv_sqrt.element_size()
            + self.deg.numel() * self.deg.element_size()
            + self._deg_f.numel() * self._deg_f.element_size()
            + self._indptr_i64.numel() * self._indptr_i64.element_size()
            + self.features.numel() * self.features.element_size()
        )

    @torch.no_grad()
    def _branchless_first_unique(
        self, cands: torch.Tensor, seeds: torch.Tensor, tril_mask: torch.Tensor, prio: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Given `cands` (M, K) int64 and anchor `seeds` (M,) int64, extract the FIRST R=S-1
        unique values strictly != seed and >= 0, completely branchlessly (ZERO GPU->CPU syncs!).
        Returns: (selected (M, R) int64 with -1 for missing, count (M,) int64).
        """
        R = self.reduced_size
        # Check duplicates against earlier positions
        eq_mat = cands.unsqueeze(2) == cands.unsqueeze(1)  # (M, K, K)
        is_dup = (eq_mat & tril_mask.unsqueeze(0)).any(dim=2)  # (M, K)
        is_valid = (cands != seeds.unsqueeze(1)) & (cands >= 0) & (~is_dup)
        count = is_valid.sum(dim=1)
        # Score valid earlier positions strictly higher so topk returns exact first-R in order
        scores = torch.where(is_valid, prio, torch.zeros_like(prio))
        top_vals, top_idx = torch.topk(scores, k=R, dim=1, largest=True, sorted=True)
        picked = torch.gather(cands, 1, top_idx)
        picked = torch.where(top_vals > 0, picked, self._neg_one_i64)
        return picked, count

    @torch.no_grad()
    def _sample_phase2_once(self, seeds: torch.Tensor, rng: torch.Generator = None) -> torch.Tensor:
        """
        Vectorized restart_prob=0.9 random walk of length S*5 for `seeds` (M,) int64.
        ZERO GPU->CPU syncs inside the walk loop.
        """
        M = seeds.shape[0]
        steps2 = self.subgraph_size * 5
        dev = self.graph_device
        cur = seeds
        cands2 = torch.empty((M, steps2), dtype=torch.int64, device=dev)
        # Draw all uniform random numbers upfront in TWO fast batched kernels!
        rand_nbr = torch.rand((M, steps2), generator=rng, device=dev)
        rand_rst = torch.rand((M, steps2), generator=rng, device=dev) < 0.9

        for t in range(steps2):
            d_f = self._deg_f[cur]
            d_safe = self._deg_safe[cur]
            start_cur = self._indptr_i64[cur]
            off = (rand_nbr[:, t] * d_f).to(torch.int64)
            off = torch.minimum(off, d_safe - 1)
            safe_idx = torch.clamp(start_cur + off, max=self.indices.shape[0] - 1)
            nxt = self.indices[safe_idx].to(torch.int64)
            nxt = torch.where(self._deg_pos[cur], nxt, seeds)
            cands2[:, t] = nxt
            cur = torch.where(rand_rst[:, t], seeds, nxt)
        return cands2

    @torch.no_grad()
    def sample_rwr_batch(self, seeds: torch.Tensor, rng: torch.Generator = None) -> torch.Tensor:
        """
        Zero-sync vectorized RWR subgraph sampling for anchor nodes `seeds` (B,) int64.
        Returns `subv` of shape (B, S) int64 with `subv[:, -1] == seeds`.

        Exact algorithmic alignment with CoLA/utils.py:generate_rwr_subgraph:
          - Phase 1: restart_prob=1.0, max_nodes_per_seed = S*3 (1-hop uniform neighbor sampling)
          - Phase 2 (for nodes with < S-1 unique neighbors after Phase 1):
            restart_prob=0.9, max_nodes_per_seed = S*5 (up to 11 retries; in vectorized form we
            only pay a single GPU->CPU check to exit early when all nodes are satisfied, or
            compactly gather just the incomplete subset).
          - Fallback: cyclically repeat collected neighbors (or anchor if isolated) to fill S-1 slots.
        """
        B = seeds.shape[0]
        S = self.subgraph_size
        R = self.reduced_size
        dev = self.graph_device

        # Phase 1: 1-hop uniform random sampling (restart_prob=1.0, steps = S * 3)
        steps1 = S * 3
        d_f = self._deg_f[seeds]
        d_safe = self._deg_safe[seeds]
        start1 = self._indptr_i64[seeds]
        rand_u = torch.rand((B, steps1), generator=rng, device=dev)
        off = (rand_u * d_f.unsqueeze(1)).to(torch.int64)
        off = torch.minimum(off, (d_safe - 1).unsqueeze(1))
        safe_idx = torch.clamp(start1.unsqueeze(1) + off, max=self.indices.shape[0] - 1)
        cands1 = self.indices[safe_idx].to(torch.int64)
        cands1 = torch.where(self._deg_pos[seeds].unsqueeze(1), cands1, self._neg_one_i64)

        picked, count = self._branchless_first_unique(cands1, seeds, self._tril1, self._prio1)

        # Phase 2: only for anchors with deg > 0, not in a 2-node isolated edge, and count < R.
        need_mask = self._can_retry[seeds] & (count < R)
        if bool(need_mask.any().item()):
            for _retry in range(11):
                need_idx = torch.nonzero(need_mask, as_tuple=False).squeeze(1)
                if need_idx.numel() == 0:
                    break
                s_need = seeds[need_idx]
                cands2 = self._sample_phase2_once(s_need, rng=rng)
                p2, c2 = self._branchless_first_unique(cands2, s_need, self._tril2, self._prio2)
                better = c2 >= count[need_idx]
                old_p = picked[need_idx]
                old_c = count[need_idx]
                picked[need_idx] = torch.where(better.unsqueeze(1), p2, old_p)
                count[need_idx] = torch.where(better, c2, old_c)
                need_mask[need_idx] = count[need_idx] < R
                if not bool(need_mask.any().item()):
                    break

        # Fallback: branchlessly pad any remaining < R slots by repeating collected nodes (or seed if isolated)
        safe_cnt = torch.clamp(count, min=1).unsqueeze(1)  # (B, 1)
        cyc_idx = self._slot_arange % safe_cnt  # (B, R)
        cyc_vals = torch.gather(picked, 1, cyc_idx)
        picked = torch.where(count.unsqueeze(1) == 0, seeds.unsqueeze(1), cyc_vals)

        out = torch.empty((B, S), dtype=torch.int64, device=dev)
        out[:, :R] = picked
        out[:, R] = seeds
        return out

    @torch.no_grad()
    def _edge_exists_csr_batch(self, u_in: torch.Tensor, v_in: torch.Tensor) -> torch.Tensor:
        """
        Zero-sync vectorized binary search for undirected edge (u, v) in sorted CSR.
        Always searches the smaller-degree endpoint for O(log min(deg_u, deg_v)) speed.
        Runs exactly `self.bsearch_steps` tiny GPU ops with ZERO host synchronization.
        """
        du = self.deg[u_in]
        dv = self.deg[v_in]
        swap = du > dv
        u = torch.where(swap, v_in, u_in)
        v = torch.where(swap, u_in, v_in).to(torch.int32)

        lo = self._indptr_i64[u]
        hi = self._indptr_i64[u + 1]
        hi_orig = hi
        not_empty = lo < hi
        max_idx = self.indices.shape[0] - 1

        for _ in range(self.bsearch_steps):
            active = lo < hi
            mid = (lo + hi) >> 1
            safe_mid = torch.clamp(mid, max=max_idx)
            val = self.indices[safe_mid]
            lo = torch.where(active & (val < v), mid + 1, lo)
            hi = torch.where(active & (val >= v), mid, hi)

        valid = not_empty & (lo < hi_orig)
        safe_lo = torch.clamp(lo, max=max_idx)
        return valid & (self.indices[safe_lo] == v)

    @torch.no_grad()
    def build_batch(
        self, subv: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Construct exact CoLA mini-batch tensors (bf, ba) for subgraph node array `subv` (B, S).
        Zero GPU->CPU syncs.
        """
        B, S = subv.shape
        dev = self.graph_device

        ba = torch.zeros((B, S + 1, S + 1), dtype=torch.float32, device=dev)
        ba[:, self._diag_idx, self._diag_idx] = 1.0

        # Upper-triangle pairs (only 6 pairs for S=4) in ONE vectorized CSR binary search
        u_all = subv[:, self._pair_r_t].transpose(0, 1).reshape(-1)  # (6*B,)
        v_all = subv[:, self._pair_c_t].transpose(0, 1).reshape(-1)  # (6*B,)
        same = u_all == v_all
        exists = self._edge_exists_csr_batch(u_all, v_all)
        w_all = torch.where(
            same,
            self._one_f32,
            torch.where(
                exists,
                self.d_inv_sqrt[u_all] * self.d_inv_sqrt[v_all],
                self._zero_f32,
            ),
        )
        w_mat = w_all.view(len(self.pair_r), B)
        for p, (r, c) in enumerate(zip(self.pair_r, self.pair_c)):
            w_p = w_mat[p]
            ba[:, r, c] = w_p
            ba[:, c, r] = w_p

        # Build features tensor (B, S+1, F)
        bf = torch.zeros((B, S + 1, self.ft_size), dtype=torch.float32, device=dev)
        raw_f = self.features[subv]  # (B, S, F)
        bf[:, : S - 1, :] = raw_f[:, : S - 1, :]
        bf[:, S, :] = raw_f[:, S - 1, :]

        if dev != self.model_device:
            if self.model_device.type == "cuda":
                bf = bf.pin_memory().to(self.model_device, non_blocking=True)
                ba = ba.pin_memory().to(self.model_device, non_blocking=True)
            else:
                bf = bf.to(self.model_device)
                ba = ba.to(self.model_device)

        return bf, ba
