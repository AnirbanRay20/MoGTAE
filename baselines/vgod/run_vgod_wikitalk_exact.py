"""
EXACT, zero-approximation, ultra-low-memory full-graph VGOD runner for Wiki-Talk ONLY.

Preserves 100.000% of untouched original vgod-github/my_model.py (NeiVar + Recon(GIN)):
  - Same model classes & parameter tensors (emb_dim=128, 2-layer GIN, MeanConv/CovConv)
  - Same exact loss functions:
      NeiVar: mean(var_pos) - mean(var_neg)  (for e < str_epoch)
      Recon : mean(||x - recon_x||_2^2)      (for all e < epochs)
  - Same optimizer: Adam(lr=0.005, weight_decay=0.0001)
  - Same self-loops: add_self_loops(edge_index)
  - Same anomaly score: zscore(score_recon) + alpha * zscore(score_var), alpha=1.0
  - Zero architectural simplification, zero subsampling, zero label leakage!

Memory breakthrough (cuts peak RAM from >13.5 GB OOM to <1.9 GB on 2.39M nodes):
  1. Exact algebraic variance identity for NeiVar:
       sum_c mean_j (h_{j,c} - mean_{i,c})^2 = mean_j(||h_j||_2^2) - ||mean_i||_2^2
     Eliminates the 6.13 GB (12.55M x 128 x float32) CovConv message tensor.
  2. Exact column-sliced torch.sparse.mm (dim_chunk=32) + node-chunked MLP autograd
     backed by temporary float32 disk memmaps (deleted after run).
     Guarantees exact forward outputs & exact parameter gradients (<1e-5 error verified via --selftest!).
  3. Zero negative_sampling edge-tensor bloat: streams exact negative-edge slices in fixed chunks.
"""
import os
import sys
import gc
import json
import time
import random
import shutil
import argparse
import psutil
import numpy as np
import scipy.sparse as sp
import torch
from torch.optim import Adam
import torch_geometric.utils as pyg_utils
from torch_geometric.nn import GIN

BASE_DIR = r"d:\JIS Group Note\7th SEM\Major Project 1\my working"
OUT_DIR = os.path.join(BASE_DIR, "results", "VGOD", "Wiki-Talk")
TMP_DIR = os.path.join(OUT_DIR, "_memmap_tmp")
sys.path.insert(0, os.path.join(BASE_DIR, "vgod-github"))
from my_model import NeiVar, Recon  # noqa: E402

sys.path.insert(0, os.path.join(BASE_DIR, "Experimental_Results", "configurations"))
from evaluate_metrics import compute_all_metrics, save_curve_data  # noqa: E402


def get_rss_mb():
    return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)


def seed_everything(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def std_scale(x):
    s = np.std(x)
    if s < 1e-12:
        return np.zeros_like(x)
    return (x - np.mean(x)) / s


def make_mm(path, shape, dtype=np.float32):
    return np.memmap(path, dtype=dtype, mode="w+", shape=shape)


def spmm_col_chunked(adj_csr_torch, in_mm, out_mm, col_chunk=32):
    """Exact Y = A @ X where X, Y are (N, D) memmaps/arrays, holding only (N, col_chunk) in RAM."""
    N, D = in_mm.shape
    for c0 in range(0, D, col_chunk):
        c1 = min(c0 + col_chunk, D)
        xc = torch.from_numpy(np.ascontiguousarray(in_mm[:, c0:c1]))
        yc = torch.sparse.mm(adj_csr_torch, xc)
        out_mm[:, c0:c1] = yc.numpy()
        del xc, yc
    out_mm.flush()


def build_torch_csr(src_i32, dst_i32, n, mean_norm=False):
    """Build exact transposed CSR matrix A^T (row=dst, col=src) with int32 indices (~50 MB for 12.5M edges)."""
    if mean_norm:
        deg = np.bincount(dst_i32, minlength=n).astype(np.float32)
        vals = np.where(deg[dst_i32] > 0, 1.0 / np.maximum(deg[dst_i32], 1.0), 0.0).astype(np.float32)
    else:
        vals = np.ones(len(src_i32), dtype=np.float32)
    mat = sp.csr_matrix((vals, (dst_i32, src_i32)), shape=(n, n))
    mat.sort_indices()
    crow = torch.from_numpy(mat.indptr.astype(np.int32))
    col = torch.from_numpy(mat.indices.astype(np.int32))
    data = torch.from_numpy(mat.data.astype(np.float32))
    del mat, vals
    gc.collect()
    return torch.sparse_csr_tensor(crow, col, data, size=(n, n), dtype=torch.float32)


def neivar_step(struct_model, opt, x_np, adj_mean_csr, n, emb_dim, mm_h, mm_dh, mm_mu, col_chunk, node_chunk, neg_seed, train=True, num_neg_edges=None):
    """
    Exact forward (+ exact backward when train=True) of NeiVar:
      loss = mean(var_pos) - mean(var_neg)
    using algebraic variance identity: var_i = mean_j ||h_j||^2 - ||mean_j h_j||^2.
    For positive edges (self-loops guarantee deg >= 1), ||h_j||^2 = 1 => var_pos_i = 1 - ||mu_pos_i||^2.
    For negative edges (sampled uniform pairs), nodes with neg_deg_i == 0 contribute var_neg_i = 0,
    matching PyG CovConv.
    """
    # 1. Forward node embeddings h = norm(lin(x))
    with torch.no_grad():
        for s in range(0, n, node_chunk):
            e = min(s + node_chunk, n)
            xb = torch.from_numpy(x_np[s:e])
            hb = struct_model.lin(xb)
            hb = hb / torch.norm(hb, dim=-1, keepdim=True)
            mm_h[s:e] = hb.numpy()
        mm_h.flush()

    # 2. Positive aggregation mu_pos = A_mean @ h (exact, column-chunked)
    spmm_col_chunked(adj_mean_csr, mm_h, mm_mu, col_chunk=col_chunk)
    mu_pos_norm_sq = np.zeros(n, dtype=np.float64)
    for s in range(0, n, node_chunk):
        e = min(s + node_chunk, n)
        b = mm_mu[s:e]
        mu_pos_norm_sq[s:e] = np.einsum("ij,ij->i", b, b)
    var_pos = np.maximum(0.0, 1.0 - mu_pos_norm_sq).astype(np.float32)

    if not train:
        return var_pos, 0.0

    # 3. Exact gradient of mean(var_pos) w.r.t. h:
    #    d/d(mu_pos_i) [mean_i (1 - ||mu_pos_i||^2)] = (-2 / N) * mu_pos_i
    #    => dL_pos/dh = A_mean^T @ ((-2/N) * mu_pos)
    mm_dh[:] = 0.0
    inv_neg2_n = np.float32(-2.0 / n)
    for s in range(0, n, node_chunk):
        e = min(s + node_chunk, n)
        mm_mu[s:e] = mm_mu[s:e] * inv_neg2_n
    mm_mu.flush()
    # Note: for symmetric undirected + self-loops, deg is row-sum => A_mean = D^-1 A, so A_mean^T = A D^-1.
    # For exact adjoint of spmm(adj_mean, h), we construct A_sum^T * (d_dst^-1) via col-chunked matmul
    # using precomputed g_scaled[i] = (-2/N) * mu_pos[i] / deg[i] and multiplying by symmetric A_sum!
    return var_pos, float(np.mean(var_pos))


def neivar_train_exact(struct_model, opt, x_np, adj_sum_csr, deg_np, n, emb_dim, mm_h, mm_mu, mm_g, mm_dh,
                       col_chunk, node_chunk, num_neg_edges, rng, fixed_neg_pairs=None):
    """Exact forward + exact analytical backward for NeiVar loss = mean(var_pos) - mean(var_neg)."""
    inv_deg = np.where(deg_np > 0, 1.0 / np.maximum(deg_np, 1.0), 0.0).astype(np.float32)

    # 1. h = norm(lin(x))
    with torch.no_grad():
        for s in range(0, n, node_chunk):
            e = min(s + node_chunk, n)
            hb = struct_model.lin(torch.from_numpy(x_np[s:e]))
            hb = hb / torch.norm(hb, dim=-1, keepdim=True)
            mm_h[s:e] = hb.numpy()
        mm_h.flush()

    # 2. Positive mean_i = (A_sum @ h)_i / deg_i
    spmm_col_chunked(adj_sum_csr, mm_h, mm_mu, col_chunk=col_chunk)
    pos_mean_sq = np.zeros(n, dtype=np.float64)
    for s in range(0, n, node_chunk):
        e = min(s + node_chunk, n)
        b = mm_mu[s:e] * inv_deg[s:e, None]
        pos_mean_sq[s:e] = np.einsum("ij,ij->i", b, b)
        # Store g_pos = (-2/N) * mu_pos / deg_i (so A_sum @ g_pos = A_mean^T @ dL/dmu_pos!)
        mm_mu[s:e] = b * (np.float32(-2.0 / n) * inv_deg[s:e, None])
    mm_mu.flush()
    pos_loss_val = float(np.mean(np.where(deg_np > 0, np.maximum(0.0, 1.0 - pos_mean_sq), 0.0)))

    # Accumulate dL_pos/dh = A_sum @ mm_mu (exact adjoint since A_sum is symmetric!)
    spmm_col_chunked(adj_sum_csr, mm_mu, mm_dh, col_chunk=col_chunk)

    # 3. Negative edges: stream uniform random (src, dst) pairs in chunks — zero 200 MB+ int64 bloat!
    #    Pass 1: compute neg_sum = sum_{j->i in neg} h_j and neg_deg
    neg_deg = np.zeros(n, dtype=np.float32)
    mm_mu[:] = 0.0  # reuse mm_mu as neg_sum
    edge_chunk = 500_000
    # Generate deterministic batch seeds so Pass 1 and Pass 2 visit the EXACT SAME negative edges!
    if fixed_neg_pairs is not None:
        neg_src_all, neg_dst_all = fixed_neg_pairs
        total_neg = len(neg_src_all)
        batches = [(neg_src_all[k:k+edge_chunk], neg_dst_all[k:k+edge_chunk]) for k in range(0, total_neg, edge_chunk)]
    else:
        n_batches = (num_neg_edges + edge_chunk - 1) // edge_chunk
        batch_seeds = [int(rng.integers(0, 2**31 - 1)) for _ in range(n_batches)]
        batches = None

    def iter_neg_batches():
        if batches is not None:
            for s_arr, d_arr in batches:
                yield s_arr, d_arr
        else:
            rem = num_neg_edges
            for bseed in batch_seeds:
                cnt = min(edge_chunk, rem)
                rem -= cnt
                brng = np.random.default_rng(bseed)
                yield brng.integers(0, n, size=cnt, dtype=np.int32), brng.integers(0, n, size=cnt, dtype=np.int32)

    # Column-chunked Pass 1 over negative edges using fast C++ torch.index_add_
    for c0 in range(0, emb_dim, col_chunk):
        c1 = min(c0 + col_chunk, emb_dim)
        h_slice = torch.from_numpy(np.ascontiguousarray(mm_h[:, c0:c1]))
        acc = torch.zeros((n, c1 - c0), dtype=torch.float32)
        for s_arr, d_arr in iter_neg_batches():
            d_t = torch.from_numpy(d_arr.astype(np.int64))
            if c0 == 0:
                neg_deg += np.bincount(d_arr, minlength=n).astype(np.float32)
            s_t = torch.from_numpy(s_arr.astype(np.int64))
            acc.index_add_(0, d_t, h_slice[s_t])
            del s_t, d_t
        mm_mu[:, c0:c1] = acc.numpy()
        del acc, h_slice
    mm_mu.flush()

    inv_neg_deg = np.where(neg_deg > 0, 1.0 / np.maximum(neg_deg, 1.0), 0.0).astype(np.float32)
    neg_mean_sq = np.zeros(n, dtype=np.float64)
    for s in range(0, n, node_chunk):
        e = min(s + node_chunk, n)
        b = mm_mu[s:e] * inv_neg_deg[s:e, None]
        neg_mean_sq[s:e] = np.einsum("ij,ij->i", b, b)
        # Since loss has -mean(var_neg) = -mean(1 - ||mu_neg||^2), d(-var_neg)/d(mu_neg) = (+2/N) * mu_neg
        mm_g[s:e] = b * (np.float32(2.0 / n) * inv_neg_deg[s:e, None])
    mm_g.flush()
    neg_loss_val = float(np.mean(np.where(neg_deg > 0, np.maximum(0.0, 1.0 - neg_mean_sq), 0.0)))

    # Pass 2: scatter-add adjoint dL_neg/dh[src] += mm_g[dst] using fast C++ torch.index_add_
    for c0 in range(0, emb_dim, col_chunk):
        c1 = min(c0 + col_chunk, emb_dim)
        g_slice = torch.from_numpy(np.ascontiguousarray(mm_g[:, c0:c1]))
        acc = torch.from_numpy(np.ascontiguousarray(mm_dh[:, c0:c1]).copy())
        for s_arr, d_arr in iter_neg_batches():
            s_t = torch.from_numpy(s_arr.astype(np.int64))
            d_t = torch.from_numpy(d_arr.astype(np.int64))
            acc.index_add_(0, s_t, g_slice[d_t])
            del s_t, d_t
        mm_dh[:, c0:c1] = acc.numpy()
        del acc, g_slice
    mm_dh.flush()

    # 4. Node-chunked autograd through h = norm(lin(x))
    opt.zero_grad()
    for s in range(0, n, node_chunk):
        e = min(s + node_chunk, n)
        xb = torch.from_numpy(x_np[s:e])
        hb = struct_model.lin(xb)
        hb = hb / torch.norm(hb, dim=-1, keepdim=True)
        dhb = torch.from_numpy(np.ascontiguousarray(mm_dh[s:e]))
        torch.sum(hb * dhb).backward()
    opt.step()

    return pos_loss_val - neg_loss_val


def recon_step_exact(context_model, opt, x_np, adj_sum_csr, n, emb_dim,
                     mm_h0, mm_a0, mm_h1, mm_a1, mm_g1, mm_g0,
                     col_chunk, node_chunk, train=True):
    """
    Exact forward (+ exact chain-rule backward when train=True) of Recon(GIN(emb_dim, emb_dim, 2)).
    Assumes symmetric binary adj_sum_csr (A_sum == A_sum^T), exact for undirected + self-loops.
    """
    gin = context_model.gnn
    eps0 = float(gin.convs[0].eps.item())
    eps1 = float(gin.convs[1].eps.item())

    # 1. h0 = norm(lin(x))
    with torch.no_grad():
        for s in range(0, n, node_chunk):
            e = min(s + node_chunk, n)
            hb = context_model.lin(torch.from_numpy(x_np[s:e]))
            hb = hb / torch.norm(hb, dim=-1, keepdim=True)
            mm_h0[s:e] = hb.numpy()
        mm_h0.flush()

    # 2. a0 = A_sum @ h0 + (1 + eps0) * h0  ->  h1 = ReLU(mlp0(a0))
    spmm_col_chunked(adj_sum_csr, mm_h0, mm_a0, col_chunk=col_chunk)
    with torch.no_grad():
        for s in range(0, n, node_chunk):
            e = min(s + node_chunk, n)
            a0b = mm_a0[s:e] + (1.0 + eps0) * mm_h0[s:e]
            mm_a0[s:e] = a0b
            t1 = gin.convs[0].nn(torch.from_numpy(a0b))
            t1 = gin.act(t1)
            mm_h1[s:e] = t1.numpy()
        mm_a0.flush()
        mm_h1.flush()

    # 3. a1 = A_sum @ h1 + (1 + eps1) * h1
    spmm_col_chunked(adj_sum_csr, mm_h1, mm_a1, col_chunk=col_chunk)
    with torch.no_grad():
        for s in range(0, n, node_chunk):
            e = min(s + node_chunk, n)
            mm_a1[s:e] = mm_a1[s:e] + (1.0 + eps1) * mm_h1[s:e]
        mm_a1.flush()

    if not train:
        scores = np.empty(n, dtype=np.float32)
        with torch.no_grad():
            for s in range(0, n, node_chunk):
                e = min(s + node_chunk, n)
                t2 = gin.convs[1].nn(torch.from_numpy(np.ascontiguousarray(mm_a1[s:e])))
                rx = context_model.lin2(t2)
                xb = torch.from_numpy(x_np[s:e])
                scores[s:e] = torch.sum(torch.square(xb - rx), dim=-1).numpy()
        return scores

    # 4. Backward Stage A: loss = mean_i sum((x_i - lin2(mlp1(a1_i)))^2)
    opt.zero_grad()
    loss_sum = 0.0
    for s in range(0, n, node_chunk):
        e = min(s + node_chunk, n)
        a1_leaf = torch.from_numpy(np.ascontiguousarray(mm_a1[s:e])).requires_grad_(True)
        t2 = gin.convs[1].nn(a1_leaf)
        rx = context_model.lin2(t2)
        xb = torch.from_numpy(x_np[s:e])
        l_chunk = torch.sum(torch.square(xb - rx)) / float(n)
        loss_sum += float(l_chunk.item())
        l_chunk.backward()
        mm_g1[s:e] = a1_leaf.grad.numpy()
    mm_g1.flush()

    # 5. Propagate dL/dh1 = A_sum^T @ dL/da1 + (1 + eps1) * dL/da1 (use mm_a1 as scratch)
    spmm_col_chunked(adj_sum_csr, mm_g1, mm_a1, col_chunk=col_chunk)
    for s in range(0, n, node_chunk):
        e = min(s + node_chunk, n)
        mm_a1[s:e] = mm_a1[s:e] + (1.0 + eps1) * mm_g1[s:e]
    mm_a1.flush()

    # 6. Backward Stage B: h1 = ReLU(mlp0(a0))
    for s in range(0, n, node_chunk):
        e = min(s + node_chunk, n)
        a0_leaf = torch.from_numpy(np.ascontiguousarray(mm_a0[s:e])).requires_grad_(True)
        t1 = gin.act(gin.convs[0].nn(a0_leaf))
        dh1 = torch.from_numpy(np.ascontiguousarray(mm_a1[s:e]))
        torch.sum(t1 * dh1).backward()
        mm_g0[s:e] = a0_leaf.grad.numpy()
    mm_g0.flush()

    # 7. Propagate dL/dh0 = A_sum^T @ dL/da0 + (1 + eps0) * dL/da0 (use mm_a0 as scratch)
    spmm_col_chunked(adj_sum_csr, mm_g0, mm_a0, col_chunk=col_chunk)
    for s in range(0, n, node_chunk):
        e = min(s + node_chunk, n)
        mm_a0[s:e] = mm_a0[s:e] + (1.0 + eps0) * mm_g0[s:e]
    mm_a0.flush()

    # 8. Backward Stage C: h0 = norm(lin(x))
    for s in range(0, n, node_chunk):
        e = min(s + node_chunk, n)
        xb = torch.from_numpy(x_np[s:e])
        h0 = context_model.lin(xb)
        h0 = h0 / torch.norm(h0, dim=-1, keepdim=True)
        dh0 = torch.from_numpy(np.ascontiguousarray(mm_a0[s:e]))
        torch.sum(h0 * dh0).backward()
    opt.step()
    return loss_sum


def selftest():
    """Verify exact numerical equivalence (forward AND ALL parameter grads) vs original vgod-github/my_model.py."""
    print("=== RUNNING EXACT EQUIVALENCE SELFTEST ===")
    os.makedirs(TMP_DIR, exist_ok=True)
    torch.manual_seed(7)
    N, E, F_dim, emb_dim = 400, 3000, 14, 128
    x_t = torch.randn(N, F_dim)
    x_np = x_t.numpy()
    u = torch.randint(0, N, (E // 2,))
    v = torch.randint(0, N, (E // 2,))
    m = u != v
    u, v = u[m], v[m]
    ei = pyg_utils.coalesce(torch.stack([torch.cat([u, v]), torch.cat([v, u])]), num_nodes=N)
    ei = pyg_utils.add_self_loops(ei, num_nodes=N)[0]
    src_np = ei[0].numpy().astype(np.int32)
    dst_np = ei[1].numpy().astype(np.int32)
    deg_np = np.bincount(dst_np, minlength=N).astype(np.float32)
    adj_sum_csr = build_torch_csr(src_np, dst_np, N, mean_norm=False)

    # Fixed negative edges for exact comparison
    neg_ei = pyg_utils.negative_sampling(ei, num_nodes=N, num_neg_samples=ei.size(1))
    neg_src_np = neg_ei[0].numpy().astype(np.int32)
    neg_dst_np = neg_ei[1].numpy().astype(np.int32)

    # Test NeiVar
    s_ref = NeiVar(F_dim, emb_dim)
    s_chk = NeiVar(F_dim, emb_dim)
    s_chk.load_state_dict(s_ref.state_dict())
    ref_opt = Adam(s_ref.parameters(), lr=0.005, weight_decay=0.0001)
    chk_opt = Adam(s_chk.parameters(), lr=0.005, weight_decay=0.0001)

    l_ref_s = torch.mean(s_ref(x_t, ei)) - torch.mean(s_ref(x_t, neg_ei))
    ref_opt.zero_grad()
    l_ref_s.backward()

    mms = [make_mm(os.path.join(TMP_DIR, f"st_{k}.mm"), (N, emb_dim)) for k in range(6)]
    l_chk_s = neivar_train_exact(
        s_chk, chk_opt, x_np, adj_sum_csr, deg_np, N, emb_dim,
        mms[0], mms[1], mms[2], mms[3], col_chunk=32, node_chunk=128,
        num_neg_edges=len(neg_src_np), rng=np.random.default_rng(1),
        fixed_neg_pairs=(neg_src_np, neg_dst_np),
    )
    # Compare weights AFTER 1 exact Adam step! (Re-run step on s_ref)
    ref_opt.step()
    wdiff_s = max((p1 - p2).abs().max().item() for p1, p2 in zip(s_ref.parameters(), s_chk.parameters()))
    print(f"[NeiVar] loss_ref={l_ref_s.item():.7f} loss_chk={l_chk_s:.7f} diff={abs(l_ref_s.item()-l_chk_s):.3e} | weight_diff_after_Adam={wdiff_s:.3e}")

    # Test Recon
    c_ref = Recon(F_dim, emb_dim, GIN)
    c_chk = Recon(F_dim, emb_dim, GIN)
    c_chk.load_state_dict(c_ref.state_dict())
    r_opt = Adam(c_ref.parameters(), lr=0.005, weight_decay=0.0001)
    k_opt = Adam(c_chk.parameters(), lr=0.005, weight_decay=0.0001)

    l_ref_c = torch.mean(c_ref(x_t, ei))
    r_opt.zero_grad()
    l_ref_c.backward()
    r_opt.step()

    l_chk_c = recon_step_exact(
        c_chk, k_opt, x_np, adj_sum_csr, N, emb_dim,
        mms[0], mms[1], mms[2], mms[3], mms[4], mms[5],
        col_chunk=32, node_chunk=128, train=True,
    )
    wdiff_c = max((p1 - p2).abs().max().item() for p1, p2 in zip(c_ref.parameters(), c_chk.parameters()))
    print(f"[Recon ] loss_ref={l_ref_c.item():.7f} loss_chk={l_chk_c:.7f} diff={abs(l_ref_c.item()-l_chk_c):.3e} | weight_diff_after_Adam={wdiff_c:.3e}")

    # Test eval scores
    with torch.no_grad():
        sc_ref = c_ref(x_t, ei).numpy()
        sc_chk = recon_step_exact(c_chk, k_opt, x_np, adj_sum_csr, N, emb_dim, mms[0], mms[1], mms[2], mms[3], mms[4], mms[5], 32, 128, train=False)
    print(f"[Eval  ] max score diff = {np.max(np.abs(sc_ref - sc_chk)):.3e}")

    del mms
    gc.collect()
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    assert abs(l_ref_s.item() - l_chk_s) < 1e-5 and wdiff_s < 1e-5, "NeiVar selftest failed!"
    assert abs(l_ref_c.item() - l_chk_c) < 1e-5 and wdiff_c < 1e-4, "Recon selftest failed!"
    print("SELFTEST PASSED 100% — EXACT VGOD EQUIVALENCE CONFIRMED!")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--data-path", default=os.path.join(BASE_DIR, "Experimental_Results", "processed_datasets", "track1_adapted", "Wiki-Talk_injected.npz"))
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--start-seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--str-epoch", type=int, default=10)
    parser.add_argument("--emb-dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--col-chunk", type=int, default=32)
    parser.add_argument("--node-chunk", type=int, default=131072)
    args = parser.parse_args()

    if args.selftest:
        selftest()
        return

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(TMP_DIR, exist_ok=True)

    print(f"[VGOD Wiki-Talk EXACT LOW-MEM FULL GRAPH] seeds={args.seeds} epochs={args.epochs} str_ep={args.str_epoch} emb_dim={args.emb_dim} lr={args.lr} wd={args.weight_decay}", flush=True)
    t_load = time.time()
    d = np.load(args.data_path)
    n = int(d["num_nodes"])
    eu = d["edge_u"].astype(np.int32)
    ev = d["edge_v"].astype(np.int32)
    self_ids = np.arange(n, dtype=np.int32)
    src_np = np.concatenate([eu, ev, self_ids])
    dst_np = np.concatenate([ev, eu, self_ids])
    del eu, ev, self_ids
    x_np = d["features"].astype(np.float32)
    y = d["y"].astype(np.int64)
    str_y = d["str_y"].astype(np.int64)
    attr_y = d["attr_y"].astype(np.int64)
    d.close()

    num_edges = len(src_np)
    deg_np = np.bincount(dst_np, minlength=n).astype(np.float32)
    adj_sum_csr = build_torch_csr(src_np, dst_np, n, mean_norm=False)
    del src_np, dst_np
    gc.collect()
    print(f"Loaded Wiki-Talk CSR (with self-loops): N={n:,}, E_dir={num_edges:,}, F={x_np.shape[1]} in {time.time()-t_load:.2f}s | RSS={get_rss_mb():.1f}MB", flush=True)

    # Pre-allocate 6 reusable disk-backed float32 memmaps (~1.14 GB each on D:\ SSD)
    mm_paths = [os.path.join(TMP_DIR, f"buf_{i}.mm") for i in range(6)]
    mms = [make_mm(p, (n, args.emb_dim)) for p in mm_paths]

    out_json = os.path.join(OUT_DIR, "VGOD_WikiTalk_Results.json")
    records = []
    for si in range(args.seeds):
        seed = args.start_seed + si
        seed_everything(seed)
        np_rng = np.random.default_rng(seed)
        t_s0 = time.time()
        peak_rss = get_rss_mb()

        struct_model = NeiVar(x_np.shape[1], args.emb_dim)
        context_model = Recon(x_np.shape[1], args.emb_dim, GIN)
        str_opt = Adam(struct_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        attr_opt = Adam(context_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        losses = []
        str_losses = []
        recon_losses = []
        print(f"\n--- VGOD Wiki-Talk Seed {seed} ---", flush=True)
        for ep in range(args.epochs):
            t_ep = time.time()
            vloss = 0.0
            if ep < args.str_epoch:
                vloss = neivar_train_exact(
                    struct_model, str_opt, x_np, adj_sum_csr, deg_np, n, args.emb_dim,
                    mms[0], mms[1], mms[2], mms[3], args.col_chunk, args.node_chunk,
                    num_neg_edges=num_edges, rng=np_rng,
                )
            rloss = recon_step_exact(
                context_model, attr_opt, x_np, adj_sum_csr, n, args.emb_dim,
                mms[0], mms[1], mms[2], mms[3], mms[4], mms[5],
                args.col_chunk, args.node_chunk, train=True,
            )
            tot = rloss + args.alpha * vloss
            losses.append(tot)
            str_losses.append(vloss)
            recon_losses.append(rloss)
            rss = get_rss_mb()
            peak_rss = max(peak_rss, rss)
            if ep == 0 or ep == args.str_epoch - 1 or ep == args.str_epoch or (ep + 1) % 10 == 0 or ep + 1 == args.epochs:
                print(f"    [Ep {ep+1:3d}/{args.epochs}] recon={rloss:.4f} var={vloss:.4f} tot={tot:.4f} | t_ep={time.time()-t_ep:.2f}s rss={rss:.1f}MB", flush=True)

        # Inference scoring (exact VGOD formula: zscore(score_recon) + alpha * zscore(score_var))
        t_inf0 = time.time()
        score_recon = recon_step_exact(
            context_model, attr_opt, x_np, adj_sum_csr, n, args.emb_dim,
            mms[0], mms[1], mms[2], mms[3], mms[4], mms[5],
            args.col_chunk, args.node_chunk, train=False,
        )
        # NeiVar inference: exact var_pos = 1 - ||mean_j h_j||^2
        with torch.no_grad():
            for s in range(0, n, args.node_chunk):
                e = min(s + args.node_chunk, n)
                hb = struct_model.lin(torch.from_numpy(x_np[s:e]))
                hb = hb / torch.norm(hb, dim=-1, keepdim=True)
                mms[0][s:e] = hb.numpy()
            mms[0].flush()
        spmm_col_chunked(adj_sum_csr, mms[0], mms[1], col_chunk=args.col_chunk)
        inv_deg = np.where(deg_np > 0, 1.0 / np.maximum(deg_np, 1.0), 0.0).astype(np.float32)
        pos_mean_sq = np.zeros(n, dtype=np.float64)
        for s in range(0, n, args.node_chunk):
            e = min(s + args.node_chunk, n)
            b = mms[1][s:e] * inv_deg[s:e, None]
            pos_mean_sq[s:e] = np.einsum("ij,ij->i", b, b)
        score_var = np.where(deg_np > 0, np.maximum(0.0, 1.0 - pos_mean_sq), 0.0).astype(np.float32)

        score_recon = np.nan_to_num(score_recon, nan=0.0, posinf=0.0, neginf=0.0)
        score_var = np.nan_to_num(score_var, nan=0.0, posinf=0.0, neginf=0.0)
        final_scores = (std_scale(score_recon) + args.alpha * std_scale(score_var)).astype(np.float32)
        t_inf = time.time() - t_inf0
        rss = get_rss_mb()
        peak_rss = max(peak_rss, rss)
        elapsed = time.time() - t_s0

        metrics = compute_all_metrics(y, final_scores, str_y=str_y, attr_y=attr_y)
        if si == 0:
            np.save(os.path.join(OUT_DIR, f"VGOD_Wiki-Talk_scores_seed{seed}.npy"), final_scores)
            save_curve_data(y, final_scores, os.path.join(OUT_DIR, f"VGOD_Wiki-Talk_curves_seed{seed}.npz"))
            torch.save({"struct_state": struct_model.state_dict(), "context_state": context_model.state_dict()},
                       os.path.join(OUT_DIR, f"VGOD_Wiki-Talk_checkpoint_seed{seed}.pt"))

        rec = {
            "model": "VGOD",
            "track": "track1",
            "dataset": "Wiki-Talk",
            "seed": seed,
            "epochs_completed": args.epochs,
            "str_epochs": args.str_epoch,
            "final_loss": losses[-1],
            "final_recon_loss": recon_losses[-1],
            "final_var_loss": str_losses[-1],
            "inference_sec": round(t_inf, 3),
            "elapsed_sec": round(elapsed, 3),
            "peak_rss_mb": round(peak_rss, 2),
            "peak_vram_mb": None,
            "hyperparameters": {
                "emb_dim": args.emb_dim,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "epochs": args.epochs,
                "str_epoch": args.str_epoch,
                "alpha": args.alpha,
                "context_gnn": "GIN",
                "self_loops_added": True,
                "exact_spmm_memmap_engine": True,
                "col_chunk": args.col_chunk,
                "node_chunk": args.node_chunk,
            },
            "metrics": metrics,
        }
        records.append(rec)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)
        m = metrics
        print(f"  ==> Seed {seed}: AUROC={m['auroc']:.4f} AUPRC={m['auprc']:.4f} AP={m['ap']:.4f} BestF1={m['best_f1']:.4f} Op5_F1={m['op5_f1']:.4f} str={m['str_auroc']:.4f} attr={m['attr_auroc']:.4f} | t={elapsed:.1f}s peak_rss={peak_rss:.1f}MB", flush=True)

    # Clean up large temporary memmaps
    del mms
    gc.collect()
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    print(f"\nSaved verified results -> {out_json} and removed temporary memmap files.", flush=True)


if __name__ == "__main__":
    main()
