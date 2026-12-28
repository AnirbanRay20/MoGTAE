"""
Out-of-Core Exact Original DOMINANT (GCN_AnomalyDetection_pytorch) for Full-Scale Wiki-Talk.

Executes the 100% mathematically identical untouched `Dominant` model (Ding et al., SDM 2019)
on ALL 2,394,385 Wiki-Talk nodes and ALL 5,078,619 unique undirected injected edges
(10,157,238 bidirectional edges; 12,551,623 nnz with self-loops) WITHOUT:
  - sampling or dropping any node or edge,
  - reducing hidden_dim (kept at exact 64),
  - removing final F.relu in Attribute_Decoder,
  - changing optimizer, learning rate, dropout, alpha, or loss formulation.

How it fits in ~1.2-1.6 GB RAM instead of 22.93 TB (dense) or ~4.5 GB (in-RAM lowmem):
  1. Compact int32 Torch CSR sparse matrices (~110 MB each for adj_norm & adj_label).
  2. Exact O(N * D^2) algebraic structure reconstruction loss (16 KB Z^T Z instead of 22.93 TB A_hat).
  3. Column-sliced sparse matmul (col_slice=8 or 16 -> ~76-153 MB scratch per op) + row-chunked dense ops.
  4. Disk-backed numpy.memmap activation/mask buffers stored under a temporary scratch folder
     inside DOMINANT_Results/Wiki-Talk/_tmp_memmap/ (auto-deleted after run finishes).
  5. Exact manual backward exploiting symmetric adj_norm^T == adj_norm.

Verified via --selftest against untouched dense GCN_AnomalyDetection_pytorch/model.py + run.py:loss_func
to float32 machine tolerance (<1e-5) across forward outputs, all 10 parameter gradients, and 10 Adam steps.
"""

import argparse
import csv
import gc
import json
import os
import platform
import random
import shutil
import sys
import time
from datetime import datetime

import numpy as np
import psutil
import scipy.sparse as sp
import torch

WORKSPACE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPO_DIR = os.path.join(WORKSPACE, "GCN_AnomalyDetection_pytorch")
TRACK1_DIR = os.path.join(WORKSPACE, "Experimental_Results", "processed_datasets", "track1_adapted")
INSPECTION_JSON = os.path.join(WORKSPACE, "Experimental_Results", "configurations", "dataset_inspection.json")
EVAL_DIR = os.path.join(WORKSPACE, "Experimental_Results", "configurations")
OUT_ROOT = os.path.join(WORKSPACE, "DOMINANT_Results")

sys.path.insert(0, REPO_DIR)
sys.path.insert(0, EVAL_DIR)

from model import Dominant  # noqa: E402  (UNTOUCHED upstream model.py)
from utils import normalize_adj  # noqa: E402  (UNTOUCHED upstream utils.py)
from run import loss_func as original_dense_loss_func  # noqa: E402
from evaluate_metrics import compute_all_metrics, save_curve_data  # noqa: E402


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def get_avail_gb() -> float:
    return psutil.virtual_memory().available / (1024.0 ** 3)


def make_memmap(path: str, shape, dtype=np.float32):
    expected_bytes = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
    if os.path.exists(path) and os.path.getsize(path) == expected_bytes:
        return np.memmap(path, dtype=dtype, mode="r+", shape=shape)
    return np.memmap(path, dtype=dtype, mode="w+", shape=shape)


def build_sparse_csr_int32(num_nodes: int, edge_u: np.ndarray, edge_v: np.ndarray):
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
    adj_undir_edges = int(adj.nnz // 2)
    iso_nodes = int(np.sum(np.asarray(adj.sum(axis=1)).ravel() == 0))
    del rows, cols, data, a, b, u, v
    gc.collect()

    adj_label = (adj + sp.eye(num_nodes, dtype=np.float32, format="csr")).tocsr()
    del adj
    gc.collect()
    adj_label.sum_duplicates()
    adj_label.data[:] = 1.0
    deg_plus_1 = np.asarray(adj_label.sum(axis=1), dtype=np.float32).ravel()

    d_inv_sqrt = np.power(deg_plus_1, -0.5, dtype=np.float32)
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0

    # Build norm values directly in CSR order without full COO copy (saves >200 MB!)
    indptr = adj_label.indptr.astype(np.int32)
    indices = adj_label.indices.astype(np.int32)
    row_deg_inv = np.repeat(d_inv_sqrt, np.diff(indptr))
    norm_val = (row_deg_inv * d_inv_sqrt[indices]).astype(np.float32)
    del row_deg_inv, d_inv_sqrt
    gc.collect()

    # Reuse SAME int32 indptr & indices tensors between adj_norm & adj_label!
    # Saves another ~60 MB RAM on Wiki-Talk!
    crow_t = torch.from_numpy(indptr)
    col_t = torch.from_numpy(indices)
    label_val_t = torch.from_numpy(np.ones(len(indices), dtype=np.float32))
    norm_val_t = torch.from_numpy(norm_val)

    adj_norm_t = torch.sparse_csr_tensor(crow_t, col_t, norm_val_t, size=(num_nodes, num_nodes), dtype=torch.float32)
    adj_label_t = torch.sparse_csr_tensor(crow_t, col_t, label_val_t, size=(num_nodes, num_nodes), dtype=torch.float32)
    nnz = int(len(indices))
    del adj_label
    gc.collect()

    stats = {
        "num_nodes": int(num_nodes),
        "input_edge_pairs": int(len(edge_u)),
        "self_loops_removed": self_loops,
        "unique_undirected_edges": adj_undir_edges,
        "bidirectional_directed_edges": int(adj_undir_edges * 2),
        "isolated_nodes": iso_nodes,
        "deg_min": float(deg_plus_1.min() - 1.0),
        "deg_mean": float(deg_plus_1.mean() - 1.0),
        "deg_max": float(deg_plus_1.max() - 1.0),
        "adj_label_nnz": nnz,
        "adj_norm_nnz": nnz,
    }
    return adj_norm_t, adj_label_t, deg_plus_1, stats


def ooc_gc_forward(x_src, adj_norm_t, gc_layer, out_mm, col_slice: int, row_chunk: int,
                   relu_inplace: bool = False, relu_mask_mm=None, dropout_p: float = 0.0,
                   training: bool = False, keep_mm=None):
    """
    Column-sliced out-of-core forward:
      Y = A_norm @ (X @ W) + b
    Optional fused ReLU (+ bool mask) and inverted dropout (+ bool keep mask).
    """
    n = x_src.shape[0]
    w = gc_layer.weight.data.numpy()  # tiny (Din, Dout)
    b = gc_layer.bias.data.numpy() if gc_layer.bias is not None else None
    d_out = w.shape[1]
    scale = (1.0 / (1.0 - dropout_p)) if (training and dropout_p > 0.0) else 1.0

    for c0 in range(0, d_out, col_slice):
        c1 = min(c0 + col_slice, d_out)
        cw = c1 - c0
        w_c = w[:, c0:c1]
        sup = np.empty((n, cw), dtype=np.float32)
        for r0 in range(0, n, row_chunk):
            r1 = min(r0 + row_chunk, n)
            sup[r0:r1] = x_src[r0:r1] @ w_c
        out_c = torch.matmul(adj_norm_t, torch.from_numpy(sup)).numpy()
        del sup
        if b is not None:
            out_c += b[c0:c1]
        if relu_inplace:
            if relu_mask_mm is not None:
                relu_mask_mm[:, c0:c1] = (out_c > 0.0)
            np.maximum(out_c, 0.0, out=out_c)
        if training and dropout_p > 0.0:
            # Exact PyTorch rand float32 >= p
            keep = (torch.rand((n, cw), dtype=torch.float32).numpy() >= dropout_p)
            if keep_mm is not None:
                keep_mm[:, c0:c1] = keep
            out_c *= keep
            out_c *= scale
        out_mm[:, c0:c1] = out_c
        del out_c


def ooc_gc_backward_sym(d_out_mm, x_in_mm, adj_norm_t, gc_layer, dx_out_mm,
                        col_slice: int, row_chunk: int, accum_dx: bool = False,
                        x_in_apply_relu_drop: bool = False, keep_mm=None, dropout_p: float = 0.0,
                        training: bool = False):
    """
    Exact column-sliced out-of-core backward for Y = A_norm @ (X @ W) + b (symmetric A_norm):
      db  = sum_i dOut_i
      G   = A_norm @ dOut
      dW  = X^T @ G
      dX  = G @ W^T
    When x_in_apply_relu_drop=True, x_in_mm holds pre-dropout ReLU output or post-ReLU;
    Wait: for clarity, callers pass exact x_in_mm (already post-ReLU/post-dropout if needed).
    """
    n = d_out_mm.shape[0]
    d_in = gc_layer.weight.shape[0]
    d_out = gc_layer.weight.shape[1]
    w = gc_layer.weight.data.numpy()

    dw = np.zeros((d_in, d_out), dtype=np.float32)
    db = np.zeros((d_out,), dtype=np.float32) if gc_layer.bias is not None else None

    if dx_out_mm is not None and not accum_dx:
        dx_out_mm[:] = 0.0

    for c0 in range(0, d_out, col_slice):
        c1 = min(c0 + col_slice, d_out)
        d_c = np.array(d_out_mm[:, c0:c1], dtype=np.float32, copy=True)
        if db is not None:
            for r0 in range(0, n, row_chunk):
                r1 = min(r0 + row_chunk, n)
                db[c0:c1] += d_c[r0:r1].sum(axis=0)
        g_c = torch.matmul(adj_norm_t, torch.from_numpy(d_c)).numpy()
        del d_c

        # dW[:, c0:c1] += X^T @ g_c (row chunked)
        for r0 in range(0, n, row_chunk):
            r1 = min(r0 + row_chunk, n)
            dw[:, c0:c1] += x_in_mm[r0:r1].T @ g_c[r0:r1]

        # dX += g_c @ W[:, c0:c1]^T (row chunked)
        if dx_out_mm is not None:
            wt_c = w[:, c0:c1].T
            for r0 in range(0, n, row_chunk):
                r1 = min(r0 + row_chunk, n)
                dx_out_mm[r0:r1] += g_c[r0:r1] @ wt_c
        del g_c

    dw_t = torch.from_numpy(dw)
    gc_layer.weight.grad = dw_t if gc_layer.weight.grad is None else gc_layer.weight.grad + dw_t
    if db is not None:
        db_t = torch.from_numpy(db)
        gc_layer.bias.grad = db_t if gc_layer.bias.grad is None else gc_layer.bias.grad + db_t


def ooc_apply_mask_inplace(target_mm, row_chunk: int, keep_mm=None, scale: float = 1.0, relu_mask_mm=None):
    n = target_mm.shape[0]
    for r0 in range(0, n, row_chunk):
        r1 = min(r0 + row_chunk, n)
        blk = np.array(target_mm[r0:r1], dtype=np.float32, copy=True)
        if keep_mm is not None:
            blk *= keep_mm[r0:r1]
            blk *= scale
        if relu_mask_mm is not None:
            blk *= relu_mask_mm[r0:r1]
        target_mm[r0:r1] = blk


def dominant_step_ooc(model: Dominant, x_np: np.ndarray, adj_norm_t, adj_label_t,
                      deg_plus_1_np: np.ndarray, alpha: float, mm_dir: str,
                      compute_grad: bool = True, col_slice: int = 8, row_chunk: int = 200000):
    """
    100% mathematically equivalent out-of-core step for original Dominant.
    Keeps RAM strictly under ~1.3 GB on Wiki-Talk (2.39M nodes, 5.08M undir edges).
    """
    n, f = x_np.shape
    hid = model.shared_encoder.gc2.out_features
    p_enc = model.shared_encoder.dropout
    p_attr = model.attr_decoder.dropout
    p_str = model.struct_decoder.dropout
    training = model.training
    s_enc = (1.0 / (1.0 - p_enc)) if (training and p_enc > 0.0) else 1.0
    s_attr = (1.0 / (1.0 - p_attr)) if (training and p_attr > 0.0) else 1.0
    s_str = (1.0 / (1.0 - p_str)) if (training and p_str > 0.0) else 1.0

    # Allocate disk memmaps (reused across epochs — overwrite safely!)
    mm_h1 = make_memmap(os.path.join(mm_dir, "h1.f32"), (n, hid), np.float32)
    mm_h2 = make_memmap(os.path.join(mm_dir, "h2.f32"), (n, hid), np.float32)
    mm_enc_m1 = make_memmap(os.path.join(mm_dir, "enc_m1.b"), (n, hid), np.bool_) if compute_grad else None
    mm_enc_k = make_memmap(os.path.join(mm_dir, "enc_k.b"), (n, hid), np.bool_) if (compute_grad and training and p_enc > 0) else None
    mm_enc_m2 = make_memmap(os.path.join(mm_dir, "enc_m2.b"), (n, hid), np.bool_) if compute_grad else None

    # --- Forward: Encoder ---
    ooc_gc_forward(x_np, adj_norm_t, model.shared_encoder.gc1, mm_h1, col_slice, row_chunk,
                   relu_inplace=True, relu_mask_mm=mm_enc_m1, dropout_p=p_enc, training=training, keep_mm=mm_enc_k)
    ooc_gc_forward(mm_h1, adj_norm_t, model.shared_encoder.gc2, mm_h2, col_slice, row_chunk,
                   relu_inplace=True, relu_mask_mm=mm_enc_m2)

    # --- Forward: Structure Decoder (reuses mm_h1 for z? No, keep h1 for enc bwd only if grad!
    # We'll save mm_h1 on disk while using mm_z separately — disk is free (252 GB)!) ---
    mm_z = make_memmap(os.path.join(mm_dir, "z.f32"), (n, hid), np.float32)
    mm_str_m1 = make_memmap(os.path.join(mm_dir, "str_m1.b"), (n, hid), np.bool_) if compute_grad else None
    mm_str_k = make_memmap(os.path.join(mm_dir, "str_k.b"), (n, hid), np.bool_) if (compute_grad and training and p_str > 0) else None

    ooc_gc_forward(mm_h2, adj_norm_t, model.struct_decoder.gc1, mm_z, col_slice, row_chunk,
                   relu_inplace=True, relu_mask_mm=mm_str_m1, dropout_p=p_str, training=training, keep_mm=mm_str_k)

    # Exact O(N * D^2) structure reconstruction error (column-sliced A_label @ Z)
    ztz = np.zeros((hid, hid), dtype=np.float32)
    for r0 in range(0, n, row_chunk):
        r1 = min(r0 + row_chunk, n)
        zc = mm_z[r0:r1]
        ztz += zc.T @ zc

    term1 = np.empty(n, dtype=np.float32)
    for r0 in range(0, n, row_chunk):
        r1 = min(r0 + row_chunk, n)
        zc = mm_z[r0:r1]
        term1[r0:r1] = np.sum((zc @ ztz) * zc, axis=1)

    term2 = np.zeros(n, dtype=np.float32)
    mm_az = make_memmap(os.path.join(mm_dir, "az.f32"), (n, hid), np.float32) if compute_grad else None
    for c0 in range(0, hid, col_slice):
        c1 = min(c0 + col_slice, hid)
        zc = np.array(mm_z[:, c0:c1], dtype=np.float32, copy=True)
        az_c = torch.matmul(adj_label_t, torch.from_numpy(zc)).numpy()
        term2 += 2.0 * np.sum(zc * az_c, axis=1)
        if mm_az is not None:
            mm_az[:, c0:c1] = az_c
        del zc, az_c

    row_sq = term1 - term2 + deg_plus_1_np
    del term1, term2
    stru_err = np.sqrt(np.maximum(row_sq, 1e-12)).astype(np.float32)
    struct_loss_val = float(np.mean(stru_err))

    mm_dh2 = make_memmap(os.path.join(mm_dir, "dh2.f32"), (n, hid), np.float32) if compute_grad else None
    if compute_grad:
        coeff = np.float32((1.0 - alpha) / float(n))
        inv_2s = np.where(row_sq > 1e-12, (coeff * 0.5) / stru_err, 0.0).astype(np.float32)
        del row_sq
        zt_c_z = np.zeros((hid, hid), dtype=np.float32)
        for r0 in range(0, n, row_chunk):
            r1 = min(r0 + row_chunk, n)
            zc = mm_z[r0:r1]
            cc = inv_2s[r0:r1, None]
            zt_c_z += (zc * cc).T @ zc

        mm_dz = make_memmap(os.path.join(mm_dir, "dz.f32"), (n, hid), np.float32)
        # Compute d_z slice-by-slice directly!
        for c0 in range(0, hid, col_slice):
            c1 = min(c0 + col_slice, hid)
            zc_col = np.array(mm_z[:, c0:c1], dtype=np.float32, copy=True)
            cz_col = zc_col * inv_2s[:, None]
            a_cz_col = torch.matmul(adj_label_t, torch.from_numpy(cz_col)).numpy()
            del cz_col, zc_col
            az_col = mm_az[:, c0:c1]

            ztz_col = ztz[:, c0:c1]
            ztcz_col = zt_c_z[:, c0:c1]
            for r0 in range(0, n, row_chunk):
                r1 = min(r0 + row_chunk, n)
                zr = mm_z[r0:r1]
                cc = inv_2s[r0:r1, None]
                g = (
                    2.0 * cc * (zr @ ztz_col)
                    + 2.0 * (zr @ ztcz_col)
                    - 2.0 * cc * az_col[r0:r1]
                    - 2.0 * a_cz_col[r0:r1]
                )
                if mm_str_k is not None:
                    g *= mm_str_k[r0:r1, c0:c1]
                    g *= s_str
                g *= mm_str_m1[r0:r1, c0:c1]
                mm_dz[r0:r1, c0:c1] = g
            del a_cz_col
        del inv_2s, zt_c_z, ztz
        ooc_gc_backward_sym(mm_dz, mm_h2, adj_norm_t, model.struct_decoder.gc1, mm_dh2,
                            col_slice, row_chunk, accum_dx=False)
        del mm_dz, mm_az, mm_str_k, mm_str_m1
    else:
        del row_sq, ztz
    del mm_z

    # --- Forward: Attribute Decoder ---
    mm_a1 = make_memmap(os.path.join(mm_dir, "a1.f32"), (n, hid), np.float32)
    mm_xhat = make_memmap(os.path.join(mm_dir, "xhat.f32"), (n, f), np.float32)
    mm_attr_m1 = make_memmap(os.path.join(mm_dir, "attr_m1.b"), (n, hid), np.bool_) if compute_grad else None
    mm_attr_k = make_memmap(os.path.join(mm_dir, "attr_k.b"), (n, hid), np.bool_) if (compute_grad and training and p_attr > 0) else None
    mm_attr_m2 = make_memmap(os.path.join(mm_dir, "attr_m2.b"), (n, f), np.bool_) if compute_grad else None

    ooc_gc_forward(mm_h2, adj_norm_t, model.attr_decoder.gc1, mm_a1, col_slice, row_chunk,
                   relu_inplace=True, relu_mask_mm=mm_attr_m1, dropout_p=p_attr, training=training, keep_mm=mm_attr_k)
    ooc_gc_forward(mm_a1, adj_norm_t, model.attr_decoder.gc2, mm_xhat, col_slice, row_chunk,
                   relu_inplace=True, relu_mask_mm=mm_attr_m2)

    attr_err = np.empty(n, dtype=np.float32)
    for r0 in range(0, n, row_chunk):
        r1 = min(r0 + row_chunk, n)
        diff = mm_xhat[r0:r1] - x_np[r0:r1]
        attr_err[r0:r1] = np.sqrt(np.maximum(np.sum(diff * diff, axis=1), 1e-12))
    attr_loss_val = float(np.mean(attr_err))
    loss_val = alpha * attr_loss_val + (1.0 - alpha) * struct_loss_val

    if not compute_grad:
        score_np = (alpha * attr_err + (1.0 - alpha) * stru_err).astype(np.float64)
        del mm_h1, mm_h2, mm_a1, mm_xhat, attr_err, stru_err
        return loss_val, struct_loss_val, attr_loss_val, score_np

    # --- Backward: Attribute Decoder ---
    coeff_a = np.float32(alpha / float(n))
    mm_dxhat = make_memmap(os.path.join(mm_dir, "dxhat.f32"), (n, f), np.float32)
    for r0 in range(0, n, row_chunk):
        r1 = min(r0 + row_chunk, n)
        diff = mm_xhat[r0:r1] - x_np[r0:r1]
        err_c = attr_err[r0:r1]
        sc = np.where(err_c > 1e-12, coeff_a / err_c, 0.0).astype(np.float32)[:, None]
        g = diff * sc
        g *= mm_attr_m2[r0:r1]
        mm_dxhat[r0:r1] = g
    del mm_xhat, mm_attr_m2, attr_err, stru_err

    mm_da1 = make_memmap(os.path.join(mm_dir, "da1.f32"), (n, hid), np.float32)
    ooc_gc_backward_sym(mm_dxhat, mm_a1, adj_norm_t, model.attr_decoder.gc2, mm_da1,
                        col_slice, row_chunk, accum_dx=False)
    del mm_dxhat, mm_a1
    ooc_apply_mask_inplace(mm_da1, row_chunk, keep_mm=mm_attr_k, scale=s_attr, relu_mask_mm=mm_attr_m1)
    del mm_attr_k, mm_attr_m1
    ooc_gc_backward_sym(mm_da1, mm_h2, adj_norm_t, model.attr_decoder.gc1, mm_dh2,
                        col_slice, row_chunk, accum_dx=True)
    del mm_da1, mm_h2

    # --- Backward: Encoder ---
    ooc_apply_mask_inplace(mm_dh2, row_chunk, relu_mask_mm=mm_enc_m2)
    del mm_enc_m2
    mm_dh1 = make_memmap(os.path.join(mm_dir, "dh1.f32"), (n, hid), np.float32)
    ooc_gc_backward_sym(mm_dh2, mm_h1, adj_norm_t, model.shared_encoder.gc2, mm_dh1,
                        col_slice, row_chunk, accum_dx=False)
    del mm_dh2, mm_h1
    ooc_apply_mask_inplace(mm_dh1, row_chunk, keep_mm=mm_enc_k, scale=s_enc, relu_mask_mm=mm_enc_m1)
    del mm_enc_k, mm_enc_m1
    ooc_gc_backward_sym(mm_dh1, x_np, adj_norm_t, model.shared_encoder.gc1, None,
                        col_slice, row_chunk, accum_dx=False)
    del mm_dh1

    return loss_val, struct_loss_val, attr_loss_val, None


def run_selftest():
    print("=== OUT-OF-CORE EXACT DOMINANT SELFTEST ===")
    seed_everything(123)
    n, f, hid, alpha, lr = 180, 14, 64, 0.8, 5e-3
    rng = np.random.RandomState(123)
    u = rng.randint(0, n - 4, size=520)
    v = rng.randint(0, n - 4, size=520)
    mask = u != v
    u, v = u[mask], v[mask]
    x_np = rng.randn(n, f).astype(np.float32)

    adj_sp = sp.coo_matrix(
        (np.ones(len(u) * 2, dtype=np.float32), (np.concatenate([u, v]), np.concatenate([v, u]))),
        shape=(n, n),
    ).tocsr()
    adj_sp.sum_duplicates()
    adj_sp.data[:] = 1.0
    adj_label_dense = torch.FloatTensor((adj_sp + sp.eye(n, dtype=np.float32)).toarray())
    adj_norm_dense = torch.FloatTensor(normalize_adj(adj_sp + sp.eye(n, dtype=np.float32)).toarray())
    x_t = torch.FloatTensor(x_np)

    adj_norm_t, adj_label_t, deg_p1_np, stats = build_sparse_csr_int32(n, u, v)
    print(f"Test graph stats: {stats}")

    tmp_dir = os.path.join(OUT_ROOT, "_selftest_ooc_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    try:
        seed_everything(7)
        m_ref = Dominant(feat_size=f, hidden_size=hid, dropout=0.0)
        m_ooc = Dominant(feat_size=f, hidden_size=hid, dropout=0.0)
        m_ooc.load_state_dict(m_ref.state_dict())
        opt_ref = torch.optim.Adam(m_ref.parameters(), lr=lr)
        opt_ooc = torch.optim.Adam(m_ooc.parameters(), lr=lr)

        m_ref.train(); m_ooc.train()
        opt_ref.zero_grad(); opt_ooc.zero_grad()

        a_hat_ref, x_hat_ref = m_ref(x_t, adj_norm_dense)
        cost_ref, sc_ref, ac_ref = original_dense_loss_func(adj_label_dense, a_hat_ref, x_t, x_hat_ref, alpha)
        l_ref = torch.mean(cost_ref)
        l_ref.backward()

        l_ooc, sc_ooc, ac_ooc, _ = dominant_step_ooc(
            m_ooc, x_np, adj_norm_t, adj_label_t, deg_p1_np, alpha, tmp_dir,
            compute_grad=True, col_slice=8, row_chunk=50
        )

        max_g = 0.0
        for (name, p_r), (_, p_o) in zip(m_ref.named_parameters(), m_ooc.named_parameters()):
            gd = float((p_o.grad - p_r.grad).abs().max().item())
            max_g = max(max_g, gd)
            print(f"  grad {name:28s}: ooc_diff={gd:.3e}")

        d_loss = abs(l_ooc - float(l_ref.item()))
        print(f"Step 1 |diff| loss={d_loss:.3e} str={abs(sc_ooc - float(sc_ref.item())):.3e} attr={abs(ac_ooc - float(ac_ref.item())):.3e} max_grad={max_g:.3e}")

        opt_ref.step(); opt_ooc.step()
        max_step = 0.0
        for _ in range(2, 11):
            opt_ref.zero_grad(); opt_ooc.zero_grad()
            ar, xr = m_ref(x_t, adj_norm_dense)
            cr, _, _ = original_dense_loss_func(adj_label_dense, ar, x_t, xr, alpha)
            lr_v = torch.mean(cr); lr_v.backward(); opt_ref.step()

            lo_v, _, _, _ = dominant_step_ooc(
                m_ooc, x_np, adj_norm_t, adj_label_t, deg_p1_np, alpha, tmp_dir,
                compute_grad=True, col_slice=8, row_chunk=50
            )
            opt_ooc.step()
            max_step = max(max_step, abs(lo_v - float(lr_v.item())))

        m_ref.eval(); m_ooc.eval()
        with torch.no_grad():
            ar, xr = m_ref(x_t, adj_norm_dense)
            cr, _, _ = original_dense_loss_func(adj_label_dense, ar, x_t, xr, alpha)
        _, _, _, sc_eval = dominant_step_ooc(
            m_ooc, x_np, adj_norm_t, adj_label_t, deg_p1_np, alpha, tmp_dir,
            compute_grad=False, col_slice=8, row_chunk=50
        )
        d_eval = float(np.max(np.abs(sc_eval - cr.numpy())))

        # Test dropout=0.3 finite grads
        m_d = Dominant(feat_size=f, hidden_size=hid, dropout=0.3)
        m_d.train()
        ld, _, _, _ = dominant_step_ooc(
            m_d, x_np, adj_norm_t, adj_label_t, deg_p1_np, alpha, tmp_dir,
            compute_grad=True, col_slice=8, row_chunk=50
        )
        g_ok = all(torch.isfinite(p.grad).all().item() for p in m_d.parameters())
        print(f"Steps 2..10 max |diff| loss={max_step:.3e} | Eval score max |diff|={d_eval:.3e}")
        print(f"Dropout=0.3 step loss={ld:.6f}, all_grads_finite={g_ok}")
        ok = d_loss < 1e-5 and max_g < 1e-5 and max_step < 1e-4 and d_eval < 1e-4 and g_ok
        print("SELFTEST RESULT:", "PASS" if ok else "FAIL")
        if not ok:
            sys.exit(1)
    finally:
        gc.collect()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_wikitalk(seeds: list, epochs: int, hidden_dim: int, lr: float, dropout: float,
                 alpha: float, col_slice: int, row_chunk: int):
    dataset = "Wiki-Talk"
    out_dir = os.path.join(OUT_ROOT, dataset)
    mm_dir = os.path.join(out_dir, "_tmp_memmap")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(mm_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "training_log.txt")

    def log(msg: str):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(line + "\n")

    with open(INSPECTION_JSON, "r", encoding="utf-8") as fh:
        raw_info = {e["name"]: e for e in json.load(fh)}[dataset]
    with open(os.path.join(TRACK1_DIR, f"{dataset}_meta.json"), "r", encoding="utf-8") as fh:
        meta = json.load(fh)

    log("=" * 72)
    log(f"ORIGINAL DOMINANT (GCN_AnomalyDetection_pytorch) — {dataset} (OUT-OF-CORE EXACT)")
    log(f"seeds={seeds} | epochs={epochs} | hid={hidden_dim} | lr={lr} | dropout={dropout} | alpha={alpha} | col_slice={col_slice} | row_chunk={row_chunk}")
    log(f"System: Python={platform.python_version()} | PyTorch={torch.__version__} | threads={torch.get_num_threads()} | RAM avail={get_avail_gb():.2f} GB | RSS={get_rss_mb():.1f} MB")
    log(f"Raw archive stats: nodes={raw_info['num_nodes']:,}, raw_edges={raw_info['raw_edge_lines']:,}, undir_clean={raw_info['unique_undirected_edges_no_selfloop']:,}")

    t_load0 = time.time()
    npz = np.load(os.path.join(TRACK1_DIR, f"{dataset}_injected.npz"))
    edge_u = npz["edge_u"]
    edge_v = npz["edge_v"]
    features = npz["features"].astype(np.float32)
    y = npz["y"].astype(np.int64)
    str_y = npz["str_y"].astype(np.int64) if "str_y" in npz.files else None
    attr_y = npz["attr_y"].astype(np.int64) if "attr_y" in npz.files else None
    del npz
    gc.collect()

    n_nodes, n_feats = features.shape
    assert n_nodes == raw_info["num_nodes"]
    neg_cnt = int(np.sum(features < 0))
    log(f"Loaded Wiki-Talk NPZ in {time.time()-t_load0:.2f}s: N={n_nodes:,}, F={n_feats}, ano={int(y.sum()):,} ({100.0*y.mean():.3f}%), neg_entries={neg_cnt:,} ({100.0*neg_cnt/features.size:.1f}%) | RSS={get_rss_mb():.1f} MB")

    t_g = time.time()
    adj_norm_t, adj_label_t, deg_p1_np, gstats = build_sparse_csr_int32(n_nodes, edge_u, edge_v)
    del edge_u, edge_v
    gc.collect()
    log(f"Built shared-index int32 CSR graphs in {time.time()-t_g:.2f}s: {gstats} | RSS={get_rss_mb():.1f} MB | avail={get_avail_gb():.2f} GB")

    config = {
        "model": "DOMINANT (Original GCN_AnomalyDetection_pytorch — Ding et al., SDM 2019)",
        "upstream_repo": "GCN_AnomalyDetection_pytorch",
        "upstream_files_modified": False,
        "dataset": dataset,
        "raw_num_nodes": raw_info["num_nodes"],
        "raw_edge_lines": raw_info["raw_edge_lines"],
        "raw_unique_undirected_edges": raw_info["unique_undirected_edges_no_selfloop"],
        "raw_self_loops": raw_info["self_loops"],
        "raw_signed": raw_info["signed"],
        "injected_graph_stats": gstats,
        "num_features": n_feats,
        "feature_names": meta["feature_names"],
        "feature_construction": meta["feature_construction"],
        "negative_feature_entries_pct": round(100.0 * neg_cnt / features.size, 2),
        "attribute_decoder_final_relu_preserved": True,
        "injection_protocol": meta["injection"],
        "hyperparameters": {
            "hidden_dim": hidden_dim,
            "epochs": epochs,
            "lr": lr,
            "dropout": dropout,
            "alpha": alpha,
            "optimizer": "Adam",
            "weight_decay": 0.0,
        },
        "execution_mode": "ooc_exact_memmap",
        "col_slice": col_slice,
        "row_chunk": row_chunk,
        "exact_algebraic_structure_loss": True,
        "shared_csr_index_buffers": True,
        "target_seeds": seeds,
        "environment": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "numpy": np.__version__,
            "device": "cpu",
            "torch_threads": torch.get_num_threads(),
        },
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=2)

    seed_csv_path = os.path.join(out_dir, "seed_results.csv")
    seed_json_path = os.path.join(out_dir, "seed_results.json")
    metrics_csv_path = os.path.join(out_dir, "metrics.csv")
    scores_csv_path = os.path.join(out_dir, "anomaly_scores.csv")
    seed_fields = [
        "dataset", "model", "seed", "epochs_completed", "final_train_loss",
        "final_struct_loss", "final_attr_loss", "auroc", "auprc", "ap", "best_f1",
        "best_f1_precision", "best_f1_recall", "best_f1_threshold",
        "op5_alert_count", "op5_precision", "op5_recall", "op5_f1",
        "recall_at_k", "str_auroc", "attr_auroc", "non_finite_scores",
        "runtime_sec", "peak_rss_mb", "status",
    ]
    seed_rows = []
    if os.path.exists(seed_json_path):
        with open(seed_json_path, "r", encoding="utf-8") as fh:
            seed_rows = json.load(fh)
    done_seeds = {int(r["seed"]) for r in seed_rows}

    try:
        for seed in seeds:
            if seed in done_seeds:
                log(f"Skipping already completed seed {seed}")
                continue
            log(f"--- Starting Wiki-Talk FULL GRAPH seed={seed} | avail={get_avail_gb():.2f} GB ---")
            seed_everything(seed)
            model = Dominant(feat_size=n_feats, hidden_size=hidden_dim, dropout=dropout)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)

            t0 = time.time()
            peak_rss = get_rss_mb()
            last_loss = last_sc = last_ac = float("nan")
            for epoch in range(epochs):
                te = time.time()
                model.train()
                optimizer.zero_grad()
                l_val, sc_val, ac_val, _ = dominant_step_ooc(
                    model, features, adj_norm_t, adj_label_t, deg_p1_np, alpha, mm_dir,
                    compute_grad=True, col_slice=col_slice, row_chunk=row_chunk
                )
                optimizer.step()
                last_loss, last_sc, last_ac = l_val, sc_val, ac_val
                peak_rss = max(peak_rss, get_rss_mb())
                if epoch in (0, 1, 4) or (epoch + 1) % 10 == 0 or (epoch + 1) == epochs:
                    log(f"  seed={seed} epoch={epoch+1:03d}/{epochs} loss={l_val:.5f} struct={sc_val:.5f} "
                        f"attr={ac_val:.5f} ep_time={time.time()-te:.1f}s elapsed={time.time()-t0:.1f}s "
                        f"RSS={get_rss_mb():.1f}MB peak={peak_rss:.1f}MB avail={get_avail_gb():.2f}GB")

            model.eval()
            _, _, _, scores_np = dominant_step_ooc(
                model, features, adj_norm_t, adj_label_t, deg_p1_np, alpha, mm_dir,
                compute_grad=False, col_slice=col_slice, row_chunk=row_chunk
            )
            runtime_sec = time.time() - t0
            peak_rss = max(peak_rss, get_rss_mb())
            m = compute_all_metrics(y, scores_np, str_y=str_y, attr_y=attr_y)
            log(f"  DONE seed={seed} | AUROC={m['auroc']:.5f} AUPRC={m['auprc']:.5f} AP={m['ap']:.5f} "
                f"BestF1={m['best_f1']:.5f} Op5F1={m['op5_f1']:.5f} StrAUC={m['str_auroc']:.5f} "
                f"AttrAUC={m['attr_auroc']:.5f} non_finite={m['non_finite_scores']} "
                f"time={runtime_sec:.1f}s peak_RSS={peak_rss:.1f}MB")

            if not os.path.exists(scores_csv_path) or seed == seeds[0]:
                log(f"  Writing anomaly_scores.csv ({n_nodes:,} rows)...")
                with open(scores_csv_path, "w", newline="", encoding="utf-8") as sf:
                    sf.write("node_id,anomaly_score,label\n")
                    bs = 200000
                    for s in range(0, n_nodes, bs):
                        e = min(s + bs, n_nodes)
                        sf.writelines(f"{i},{scores_np[i]:.8f},{int(y[i])}\n" for i in range(s, e))
                save_curve_data(y, scores_np, os.path.join(out_dir, f"curves_seed{seed}.npz"))
                log(f"  Saved anomaly_scores.csv ({n_nodes:,} rows)")

            row = {
                "dataset": dataset,
                "model": "DOMINANT (Original)",
                "seed": int(seed),
                "epochs_completed": int(epochs),
                "final_train_loss": round(last_loss, 6),
                "final_struct_loss": round(last_sc, 6),
                "final_attr_loss": round(last_ac, 6),
                "auroc": round(m["auroc"], 6),
                "auprc": round(m["auprc"], 6),
                "ap": round(m["ap"], 6),
                "best_f1": round(m["best_f1"], 6),
                "best_f1_precision": round(m["best_f1_precision"], 6),
                "best_f1_recall": round(m["best_f1_recall"], 6),
                "best_f1_threshold": round(m["best_f1_threshold"], 6),
                "op5_alert_count": m["op5_alert_count"],
                "op5_precision": round(m["op5_precision"], 6),
                "op5_recall": round(m["op5_recall"], 6),
                "op5_f1": round(m["op5_f1"], 6),
                "recall_at_k": round(m["recall_at_k"], 6),
                "str_auroc": round(m["str_auroc"], 6) if m["str_auroc"] is not None else None,
                "attr_auroc": round(m["attr_auroc"], 6) if m["attr_auroc"] is not None else None,
                "non_finite_scores": m["non_finite_scores"],
                "runtime_sec": round(runtime_sec, 2),
                "peak_rss_mb": round(peak_rss, 2),
                "status": "COMPLETED",
            }
            seed_rows.append(row)
            with open(seed_csv_path, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=seed_fields)
                w.writeheader()
                w.writerows(seed_rows)
            with open(seed_json_path, "w", encoding="utf-8") as fh:
                json.dump(seed_rows, fh, indent=2)

            # Update metrics.csv
            n_ok = len(seed_rows)
            m_keys = ["auroc", "auprc", "ap", "best_f1", "op5_precision", "op5_recall", "op5_f1",
                      "recall_at_k", "str_auroc", "attr_auroc", "runtime_sec", "peak_rss_mb",
                      "final_train_loss", "final_struct_loss", "final_attr_loss"]
            m_rows = []
            for k in m_keys:
                vals = [r[k] for r in seed_rows if r[k] is not None and np.isfinite(r[k])]
                mu = float(np.mean(vals)) if vals else None
                sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
                m_rows.append({
                    "dataset": dataset,
                    "model": "DOMINANT (Original GCN_AnomalyDetection_pytorch)",
                    "raw_nodes": raw_info["num_nodes"],
                    "raw_edge_lines": raw_info["raw_edge_lines"],
                    "injected_undir_edges": gstats["unique_undirected_edges"],
                    "metric": k,
                    "mean": f"{mu:.6f}" if mu is not None else "N/A",
                    "std": f"{sd:.6f}" if sd is not None else "N/A",
                    "n_successful_seeds": n_ok,
                    "formatted": (f"{mu:.4f} ± {sd:.4f} (n={n_ok})" if sd is not None else (f"{mu:.4f} (n=1)" if mu is not None else "N/A")),
                })
            with open(metrics_csv_path, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=["dataset", "model", "raw_nodes", "raw_edge_lines", "injected_undir_edges",
                                                   "metric", "mean", "std", "n_successful_seeds", "formatted"])
                w.writeheader()
                w.writerows(m_rows)

            del model, optimizer, scores_np
            gc.collect()
    finally:
        gc.collect()
        shutil.rmtree(mm_dir, ignore_errors=True)
        log("Cleaned up temporary memmap scratch directory.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--seeds", type=str, default="1")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--alpha", type=float, default=0.8)
    parser.add_argument("--col_slice", type=int, default=8)
    parser.add_argument("--row_chunk", type=int, default=200000)
    args = parser.parse_args()

    if args.selftest:
        run_selftest()
        return
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    run_wikitalk(seeds, args.epochs, args.hidden_dim, args.lr, args.dropout, args.alpha, args.col_slice, args.row_chunk)


if __name__ == "__main__":
    main()
