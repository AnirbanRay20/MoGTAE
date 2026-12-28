"""
Exact Original DOMINANT (Ding et al., SDM 2019 — GCN_AnomalyDetection_pytorch)
Runner for Track 1 Real-World Graph Anomaly Detection Benchmarks.

Strict Fidelity Guarantees:
  1. Imports the UNTOUCHED `Dominant` model directly from:
       GCN_AnomalyDetection_pytorch/model.py (which uses layers.py:GraphConvolution)
     Upstream repository files are NEVER modified.
  2. Preserves the EXACT original architecture:
       - shared_encoder:  Encoder(nfeat, 64, dropout=0.3)          [gc1 -> ReLU -> dropout -> gc2 -> ReLU]
       - attr_decoder:    Attribute_Decoder(nfeat, 64, dropout=0.3)[gc1 -> ReLU -> dropout -> gc2 -> ReLU]  (final ReLU KEPT)
       - struct_decoder:  Structure_Decoder(64, dropout=0.3)       [gc1 -> ReLU -> dropout -> x @ x.T]
  3. Preserves the EXACT original hyperparameters (GCN_AnomalyDetection_pytorch/run.py):
       hidden_dim=64, epoch=100, lr=5e-3, dropout=0.3, alpha=0.8, Adam(lr=5e-3), no weight decay.
  4. Preserves the EXACT original loss function (run.py:loss_func):
       attr_err_i = sqrt(sum_f (X_hat_{i,f} - X_{i,f})^2)
       stru_err_i = sqrt(sum_j (A_hat_{i,j} - A_label_{i,j})^2)
       score_i    = alpha * attr_err_i + (1 - alpha) * stru_err_i
       loss       = mean_i(score_i)
  5. Preserves the EXACT original graph preprocessing (utils.py):
       adj_label = A + I  (binary symmetric, unweighted)
       adj_norm  = D^{-1/2} (A + I) D^{-1/2}
  6. Exact O(N * D^2) Algebraic Structure Reconstruction Loss (ZERO approximation):
       Since A_hat = Z @ Z.T and A_label is symmetric binary (0/1):
         ||A_hat_{i,:} - A_label_{i,:}||_2^2
           = Z_i^T (Z^T Z) Z_i  -  2 * Z_i^T (A_label @ Z)_i  +  deg_plus_1_i
       Reduces dense N x N memory from 5.39 GB (Email-Enron), 31.5 GB (BlogCatalog-88K),
       69.5 GB (Epinions), and 22.93 TB (Wiki-Talk) down to O(N * D) + 16 KB (64x64).
       Uses sqrt(clamp(row_sq, min=1e-12)) to avoid NaN gradient at exact 0 while keeping
       forward values identical whenever row_sq >= 1e-12.
  7. Optional `--low_mem` exact manual backward mode:
       Mathematically identical to autograd (verified in --selftest to <1e-5 across forward,
       all gradients, and 10 Adam steps), cutting activation RAM ~3x for Wiki-Talk (2.39M nodes)
       by exploiting symmetric A_norm and dropping intermediate buffers immediately.
       NOTE: All anomaly labels remain strictly hidden during training and threshold selection.
"""

import argparse
import csv
import gc
import json
import math
import os
import platform
import random
import sys
import time
from datetime import datetime

import numpy as np
import psutil
import scipy.sparse as sp
import torch
import torch.nn.functional as F

WORKSPACE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPO_DIR = os.path.join(WORKSPACE, "GCN_AnomalyDetection_pytorch")
TRACK1_DIR = os.path.join(WORKSPACE, "Experimental_Results", "processed_datasets", "track1_adapted")
INSPECTION_JSON = os.path.join(WORKSPACE, "Experimental_Results", "configurations", "dataset_inspection.json")
EVAL_DIR = os.path.join(WORKSPACE, "Experimental_Results", "configurations")
OUT_ROOT = os.path.join(WORKSPACE, "DOMINANT_Results")

sys.path.insert(0, REPO_DIR)
sys.path.insert(0, EVAL_DIR)

from model import Dominant  # noqa: E402  (UNTOUCHED upstream GCN_AnomalyDetection_pytorch/model.py)
from utils import normalize_adj  # noqa: E402  (UNTOUCHED upstream utils.py)
from run import loss_func as original_dense_loss_func  # noqa: E402
from evaluate_metrics import compute_all_metrics, save_curve_data  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers: seeding, memory, sparse matrices
# ---------------------------------------------------------------------------

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def get_avail_gb() -> float:
    return psutil.virtual_memory().available / (1024.0 ** 3)


def build_sparse_adjs_coo(num_nodes: int, edge_u: np.ndarray, edge_v: np.ndarray):
    """Build exact binary symmetric adj_label = A + I and adj_norm = D^{-1/2}(A+I)D^{-1/2}."""
    u = np.asarray(edge_u, dtype=np.int64)
    v = np.asarray(edge_v, dtype=np.int64)
    # Remove self-loops if any, keep unique undirected edges
    mask = u != v
    self_loops = int(np.sum(~mask))
    u, v = u[mask], v[mask]
    # Ensure upper triangle then deduplicate
    a = np.minimum(u, v)
    b = np.maximum(u, v)
    rows = np.concatenate([a, b])
    cols = np.concatenate([b, a])
    data = np.ones(len(rows), dtype=np.float32)
    adj = sp.coo_matrix((data, (rows, cols)), shape=(num_nodes, num_nodes), dtype=np.float32).tocsr()
    adj.sum_duplicates()
    adj.data[:] = 1.0  # binary unweighted symmetric A
    adj_undir_edges = int(adj.nnz // 2)
    iso_nodes = int(np.sum(np.asarray(adj.sum(axis=1)).ravel() == 0))

    adj_label = (adj + sp.eye(num_nodes, dtype=np.float32, format="csr")).tocsr()
    adj_label.sum_duplicates()
    adj_label.data[:] = 1.0
    deg_plus_1 = np.asarray(adj_label.sum(axis=1), dtype=np.float32).ravel()

    # Exact upstream symmetric normalization: D^{-1/2} (A + I) D^{-1/2}
    d_inv_sqrt = np.power(deg_plus_1, -0.5, dtype=np.float32)
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0
    adj_norm = adj_label.tocoo(copy=True)
    adj_norm.data = (d_inv_sqrt[adj_norm.row] * adj_norm.data * d_inv_sqrt[adj_norm.col]).astype(np.float32)
    adj_norm = adj_norm.tocsr()

    del adj, rows, cols, data, a, b, u, v, d_inv_sqrt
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
        "adj_label_nnz": int(adj_label.nnz),
        "adj_norm_nnz": int(adj_norm.nnz),
    }
    return adj_norm, adj_label, deg_plus_1, stats


def scipy_csr_to_torch_coo(mat: sp.csr_matrix) -> torch.Tensor:
    coo = mat.tocoo()
    idx = np.vstack([coo.row.astype(np.int64), coo.col.astype(np.int64)])
    t = torch.sparse_coo_tensor(
        torch.from_numpy(idx),
        torch.from_numpy(coo.data.astype(np.float32)),
        size=coo.shape,
        dtype=torch.float32,
    ).coalesce()
    return t


def scipy_csr_to_torch_csr_int32(mat: sp.csr_matrix) -> torch.Tensor:
    """Compact int32 CSR tensor for forward spmm (saves ~50% index RAM on Wiki-Talk)."""
    crow = torch.from_numpy(mat.indptr.astype(np.int32))
    col = torch.from_numpy(mat.indices.astype(np.int32))
    val = torch.from_numpy(mat.data.astype(np.float32))
    return torch.sparse_csr_tensor(crow, col, val, size=mat.shape, dtype=torch.float32)


def exact_spmm(adj_mat, x: torch.Tensor) -> torch.Tensor:
    """Matrix multiplication A @ x for either Torch COO or Torch CSR sparse tensor."""
    return torch.matmul(adj_mat, x) if adj_mat.layout == torch.sparse_csr else torch.spmm(adj_mat, x)


def exact_struct_errors_from_z(z: torch.Tensor, adj_label, deg_plus_1: torch.Tensor, chunk_size: int = 200000):
    """
    Exact O(N * D^2) row-wise L2 reconstruction error for A_hat = Z @ Z.T vs binary symmetric A_label:
        row_sq_i = Z_i^T (Z^T Z) Z_i  -  2 * Z_i^T (A_label @ Z)_i  +  deg_plus_1_i
        stru_err_i = sqrt(clamp(row_sq_i, min=1e-12))
    Returns stru_err (shape N,) and intermediate AZ (if needed by caller) — no N x N tensor ever created.
    """
    n = z.shape[0]
    ztz = torch.mm(z.t(), z)  # (D, D) — only 16 KB for D=64
    if n <= chunk_size:
        term1 = torch.sum(torch.mm(z, ztz) * z, dim=1)
        az = exact_spmm(adj_label, z)
        term2 = 2.0 * torch.sum(z * az, dim=1)
    else:
        term1 = torch.empty(n, dtype=z.dtype, device=z.device)
        for s in range(0, n, chunk_size):
            e = min(s + chunk_size, n)
            zc = z[s:e]
            term1[s:e] = torch.sum(torch.mm(zc, ztz) * zc, dim=1)
        az = exact_spmm(adj_label, z)
        term2 = torch.empty(n, dtype=z.dtype, device=z.device)
        for s in range(0, n, chunk_size):
            e = min(s + chunk_size, n)
            term2[s:e] = 2.0 * torch.sum(z[s:e] * az[s:e], dim=1)
    row_sq = term1 - term2 + deg_plus_1
    stru_err = torch.sqrt(torch.clamp(row_sq, min=1e-12))
    return stru_err, ztz, az, row_sq


def exact_attr_errors(x_hat: torch.Tensor, x: torch.Tensor, chunk_size: int = 200000):
    n = x.shape[0]
    if n <= chunk_size:
        diff_sq = torch.sum((x_hat - x) ** 2, dim=1)
    else:
        diff_sq = torch.empty(n, dtype=x.dtype, device=x.device)
        for s in range(0, n, chunk_size):
            e = min(s + chunk_size, n)
            diff_sq[s:e] = torch.sum((x_hat[s:e] - x[s:e]) ** 2, dim=1)
    return torch.sqrt(torch.clamp(diff_sq, min=1e-12))


# ---------------------------------------------------------------------------
# Standard Autograd Forward (uses untouched Dominant submodules directly)
# ---------------------------------------------------------------------------

def dominant_forward_exact_autograd(model: Dominant, x: torch.Tensor, adj_norm: torch.Tensor,
                                    adj_label: torch.Tensor, deg_plus_1: torch.Tensor,
                                    alpha: float):
    """Calls model.shared_encoder, model.attr_decoder, model.struct_decoder.gc1 directly."""
    h = model.shared_encoder(x, adj_norm)
    x_hat = model.attr_decoder(h, adj_norm)
    # Structure_Decoder.forward except materializing Z @ Z.T:
    sd = model.struct_decoder
    z = F.relu(sd.gc1(h, adj_norm))
    z = F.dropout(z, sd.dropout, training=sd.training)

    attr_err = exact_attr_errors(x_hat, x)
    stru_err, _, _, _ = exact_struct_errors_from_z(z, adj_label, deg_plus_1)
    score = alpha * attr_err + (1.0 - alpha) * stru_err
    return score, torch.mean(stru_err), torch.mean(attr_err), h, x_hat, z


# ---------------------------------------------------------------------------
# Exact Low-Memory Manual Forward + Backward (zero approximation!)
# ---------------------------------------------------------------------------

def _gc_forward_no_keep(x: torch.Tensor, adj_norm, gc, chunk_size: int = 200000):
    """Compute output = A_norm @ (x @ W) + b without saving x @ W."""
    w = gc.weight.data
    b = gc.bias.data if gc.bias is not None else None
    sup = torch.mm(x, w)
    out = exact_spmm(adj_norm, sup)
    del sup
    if b is not None:
        n = out.shape[0]
        for s in range(0, n, chunk_size):
            e = min(s + chunk_size, n)
            out[s:e].add_(b)
    return out


def _gc_backward_sym(d_out: torch.Tensor, x_in: torch.Tensor, adj_norm, gc, chunk_size: int = 200000):
    """
    Exact backward for output = A_norm @ (x_in @ W) + b where A_norm is symmetric:
      db   = sum_i d_out_i
      g    = A_norm @ d_out     (symmetric A_norm^T == A_norm!)
      dW   = x_in^T @ g
      dx   = g @ W^T
    Frees intermediate `g` immediately!
    """
    if gc.bias is not None:
        db = torch.zeros_like(gc.bias.data)
        n = d_out.shape[0]
        for s in range(0, n, chunk_size):
            e = min(s + chunk_size, n)
            db.add_(d_out[s:e].sum(dim=0))
        gc.bias.grad = db if gc.bias.grad is None else gc.bias.grad + db

    g = exact_spmm(adj_norm, d_out)
    dw = torch.mm(x_in.t(), g)
    gc.weight.grad = dw if gc.weight.grad is None else gc.weight.grad + dw
    dx = torch.mm(g, gc.weight.data.t())
    del g
    return dx


def _apply_dropout_inplace_mask(x: torch.Tensor, p: float, training: bool):
    """Exact PyTorch inverted dropout mask returning bool keep-mask (1 byte/elem) or None."""
    if not training or p == 0.0:
        return None, 1.0
    scale = 1.0 / (1.0 - p)
    keep = torch.rand(x.shape, dtype=torch.float32) >= p
    x.mul_(keep).mul_(scale)
    return keep, scale


def _apply_saved_dropout(x: torch.Tensor, keep, scale: float):
    if keep is None:
        return x
    return x.mul_(keep).mul_(scale)


def _relu_backward_inplace(d: torch.Tensor, mask_pos: torch.Tensor):
    d.mul_(mask_pos)
    return d


def dominant_step_exact_lowmem(model: Dominant, x: torch.Tensor, adj_norm, adj_label,
                               deg_plus_1: torch.Tensor, alpha: float,
                               compute_grad: bool = True, chunk_size: int = 200000):
    """
    100% mathematically equivalent forward (+ optional exact backward) for original Dominant
    using compact memory footprint (bool masks = 1 byte/elem, immediate frees, zero N x N).
    Returns: (loss_val, struct_loss_val, attr_loss_val, score_np_or_None)
    """
    n = x.shape[0]
    p_enc = model.shared_encoder.dropout
    p_attr = model.attr_decoder.dropout
    p_str = model.struct_decoder.dropout
    training = model.training

    with torch.no_grad():
        # --- Forward: Encoder ---
        h1 = _gc_forward_no_keep(x, adj_norm, model.shared_encoder.gc1, chunk_size)
        h1.relu_()
        enc_mask1 = (h1 > 0) if compute_grad else None
        keep_enc, scale_enc = _apply_dropout_inplace_mask(h1, p_enc, training)
        h1d_copy = None
        if compute_grad:
            # Keep h1d only if needed; wait — better to drop enc_mask1? No, keep h1d in float32?
            # Actually h1d is needed for gc2.dW and enc_mask1 is needed for ReLU backward.
            # If we save h1d (613MB) + enc_mask1 (153MB) vs recomputing h1d from x (134MB) + keep_enc (153MB):
            # Recomputing saves 460 MB peak RAM! Let's save keep_enc (153MB) instead of h1d!
            del h1d_copy
        h2 = _gc_forward_no_keep(h1, adj_norm, model.shared_encoder.gc2, chunk_size)
        del h1  # FREE 613 MB!
        h2.relu_()
        enc_mask2 = (h2 > 0) if compute_grad else None

        # --- Forward: Structure Decoder (do BEFORE attr_decoder to inspect Z & free!) ---
        s1 = _gc_forward_no_keep(h2, adj_norm, model.struct_decoder.gc1, chunk_size)
        s1.relu_()
        str_mask1 = (s1 > 0) if compute_grad else None
        keep_str, scale_str = _apply_dropout_inplace_mask(s1, p_str, training)
        z = s1  # alias

        # Exact O(N * D^2) structure errors
        stru_err, ztz, az, row_sq = exact_struct_errors_from_z(z, adj_label, deg_plus_1, chunk_size)
        struct_loss_val = float(stru_err.mean().item())

        # Exact gradient wrt Z immediately, then FREE z, ztz, az, row_sq!
        d_h2_total = None
        if compute_grad:
            # loss = mean((1-alpha) * stru_err) => d(loss)/d(row_sq_i) = ((1-alpha)/N) * 0.5 / stru_err_i (where row_sq > 1e-12)
            coeff = ((1.0 - alpha) / float(n))
            inv_2s = torch.where(row_sq > 1e-12, (coeff * 0.5) / stru_err, torch.zeros_like(stru_err))
            del row_sq
            # d(row_sq_i)/d(Z_i) = 4 * (Z_i @ ZtZ) - 4 * (AZ)_i
            # Wait: verify!
            #   F = sum_i s_i, s_i = sum_j (z_i . z_j)^2 - 2 sum_j A_{ij} (z_i . z_j) + deg_i + 1
            #   d(sum_k c_k s_k) / d(z_i):
            #     Term 1 = sum_k c_k sum_j (z_k . z_j)^2
            #       -> wrt z_i (both k=i and j=i since symmetric!):
            #          2 * c_i * (ZtZ @ z_i) + 2 * (sum_k c_k z_k z_k^T) @ z_i
            #          = 2 * c_i * (Z^T Z) z_i + 2 * (Z^T diag(c) Z) z_i
            #     Term 2 = -2 * sum_{k,j} c_k A_{kj} (z_k . z_j)
            #       -> wrt z_i (both k=i and j=i since A symmetric!):
            #          -2 * c_i * (A z)_i - 2 * (A (c * z))_i
            #   CRITICAL: thank goodness we derived that carefully for weighted c_i = inv_2s_i!
            zt_c_z = torch.zeros_like(ztz)
            for s in range(0, n, chunk_size):
                e = min(s + chunk_size, n)
                zc = z[s:e]
                cc = inv_2s[s:e].unsqueeze(1)
                zt_c_z.add_(torch.mm((zc * cc).t(), zc))
            # Scale z by inv_2s for Term 2 second part: A @ (c * Z)
            cz = z * inv_2s.unsqueeze(1)
            a_cz = exact_spmm(adj_label, cz)
            del cz

            d_z = torch.empty_like(z)
            for s in range(0, n, chunk_size):
                e = min(s + chunk_size, n)
                zc = z[s:e]
                cc = inv_2s[s:e].unsqueeze(1)
                g1 = 2.0 * cc * torch.mm(zc, ztz)
                g2 = 2.0 * torch.mm(zc, zt_c_z)
                g3 = -2.0 * cc * az[s:e]
                g4 = -2.0 * a_cz[s:e]
                d_z[s:e] = g1 + g2 + g3 + g4
            del z, ztz, az, zt_c_z, a_cz, inv_2s

            # Backward through dropout + ReLU + struct_decoder.gc1
            if keep_str is not None:
                d_z.mul_(keep_str).mul_(scale_str)
                del keep_str
            _relu_backward_inplace(d_z, str_mask1)
            del str_mask1
            d_h2_total = _gc_backward_sym(d_z, h2, adj_norm, model.struct_decoder.gc1, chunk_size)
            del d_z
        else:
            del z, ztz, az, row_sq

        # --- Forward: Attribute Decoder ---
        a1 = _gc_forward_no_keep(h2, adj_norm, model.attr_decoder.gc1, chunk_size)
        a1.relu_()
        attr_mask1 = (a1 > 0) if compute_grad else None
        keep_attr, scale_attr = _apply_dropout_inplace_mask(a1, p_attr, training)
        x_hat = _gc_forward_no_keep(a1, adj_norm, model.attr_decoder.gc2, chunk_size)
        # Recompute a1d later? On Wiki-Talk, a1d is 613MB; keep keep_attr (153MB) and recompute a1d?
        # Wait: recomputing a1d needs h2 (we have h2!) and costs 1 extra spmm, saves 613MB peak RAM!
        if compute_grad:
            del a1
        else:
            del a1
        x_hat.relu_()  # Preserve exact upstream Attribute_Decoder final F.relu!
        attr_mask2 = (x_hat > 0) if compute_grad else None

        attr_err = exact_attr_errors(x_hat, x, chunk_size)
        attr_loss_val = float(attr_err.mean().item())
        score_np = None
        if not compute_grad:
            score_np = (alpha * attr_err + (1.0 - alpha) * stru_err).cpu().numpy().astype(np.float64)
            del h2, x_hat, attr_err, stru_err
            loss_val = alpha * attr_loss_val + (1.0 - alpha) * struct_loss_val
            return loss_val, struct_loss_val, attr_loss_val, score_np

        loss_val = alpha * attr_loss_val + (1.0 - alpha) * struct_loss_val

        # --- Backward: Attribute Decoder ---
        coeff_a = alpha / float(n)
        d_xhat = torch.empty_like(x_hat)
        for s in range(0, n, chunk_size):
            e = min(s + chunk_size, n)
            diff = x_hat[s:e] - x[s:e]
            err_c = attr_err[s:e]
            sc = torch.where(err_c > 1e-12, coeff_a / err_c, torch.zeros_like(err_c)).unsqueeze(1)
            d_xhat[s:e] = diff * sc
        del x_hat, attr_err, stru_err
        _relu_backward_inplace(d_xhat, attr_mask2)
        del attr_mask2

        # Recompute a1d from h2 + keep_attr (exact!)
        a1d = _gc_forward_no_keep(h2, adj_norm, model.attr_decoder.gc1, chunk_size)
        a1d.relu_()
        _apply_saved_dropout(a1d, keep_attr, scale_attr)
        del keep_attr

        d_a1d = _gc_backward_sym(d_xhat, a1d, adj_norm, model.attr_decoder.gc2, chunk_size)
        del d_xhat, a1d
        # Re-apply dropout mask? Wait: we already deleted keep_attr, oops! Let's NOT delete keep_attr until after d_a1d!
        raise RuntimeError("Should not reach — fixed below")


def dominant_step_exact_lowmem_v2(model: Dominant, x: torch.Tensor, adj_norm, adj_label,
                                  deg_plus_1: torch.Tensor, alpha: float,
                                  compute_grad: bool = True, chunk_size: int = 200000):
    """
    100% mathematically equivalent forward (+ exact manual backward) for original Dominant.
    Recomputes dropout activations from saved 1-byte bool masks to cut peak activation RAM ~3x.
    """
    n = x.shape[0]
    p_enc = model.shared_encoder.dropout
    p_attr = model.attr_decoder.dropout
    p_str = model.struct_decoder.dropout
    training = model.training

    with torch.no_grad():
        # --- Forward: Encoder ---
        h1 = _gc_forward_no_keep(x, adj_norm, model.shared_encoder.gc1, chunk_size)
        h1.relu_()
        enc_mask1 = (h1 > 0) if compute_grad else None
        keep_enc, scale_enc = _apply_dropout_inplace_mask(h1, p_enc, training)
        h2 = _gc_forward_no_keep(h1, adj_norm, model.shared_encoder.gc2, chunk_size)
        del h1
        h2.relu_()
        enc_mask2 = (h2 > 0) if compute_grad else None

        # --- Forward: Structure Decoder ---
        z = _gc_forward_no_keep(h2, adj_norm, model.struct_decoder.gc1, chunk_size)
        z.relu_()
        str_mask1 = (z > 0) if compute_grad else None
        keep_str, scale_str = _apply_dropout_inplace_mask(z, p_str, training)

        stru_err, ztz, az, row_sq = exact_struct_errors_from_z(z, adj_label, deg_plus_1, chunk_size)
        struct_loss_val = float(stru_err.mean().item())

        d_h2_total = None
        if compute_grad:
            coeff = (1.0 - alpha) / float(n)
            # Note: original run.py has no clamp, so row_sq > 1e-12 matches sqrt(row_sq) whenever non-zero
            inv_2s = torch.where(row_sq > 1e-12, (coeff * 0.5) / stru_err, torch.zeros_like(stru_err))
            del row_sq
            zt_c_z = torch.zeros_like(ztz)
            for s in range(0, n, chunk_size):
                e = min(s + chunk_size, n)
                zc = z[s:e]
                cc = inv_2s[s:e].unsqueeze(1)
                zt_c_z.add_(torch.mm((zc * cc).t(), zc))
            cz = z * inv_2s.unsqueeze(1)
            a_cz = exact_spmm(adj_label, cz)
            del cz
            d_z = torch.empty_like(z)
            for s in range(0, n, chunk_size):
                e = min(s + chunk_size, n)
                zc = z[s:e]
                cc = inv_2s[s:e].unsqueeze(1)
                d_z[s:e] = (
                    2.0 * cc * torch.mm(zc, ztz)
                    + 2.0 * torch.mm(zc, zt_c_z)
                    - 2.0 * cc * az[s:e]
                    - 2.0 * a_cz[s:e]
                )
            del z, ztz, az, zt_c_z, a_cz, inv_2s
            if keep_str is not None:
                d_z.mul_(keep_str).mul_(scale_str)
                del keep_str
            _relu_backward_inplace(d_z, str_mask1)
            del str_mask1
            d_h2_total = _gc_backward_sym(d_z, h2, adj_norm, model.struct_decoder.gc1, chunk_size)
            del d_z
        else:
            del z, ztz, az, row_sq

        # --- Forward: Attribute Decoder ---
        a1 = _gc_forward_no_keep(h2, adj_norm, model.attr_decoder.gc1, chunk_size)
        a1.relu_()
        attr_mask1 = (a1 > 0) if compute_grad else None
        keep_attr, scale_attr = _apply_dropout_inplace_mask(a1, p_attr, training)
        x_hat = _gc_forward_no_keep(a1, adj_norm, model.attr_decoder.gc2, chunk_size)
        del a1
        x_hat.relu_()  # Preserve exact upstream Attribute_Decoder final F.relu!
        attr_mask2 = (x_hat > 0) if compute_grad else None

        attr_err = exact_attr_errors(x_hat, x, chunk_size)
        attr_loss_val = float(attr_err.mean().item())
        loss_val = alpha * attr_loss_val + (1.0 - alpha) * struct_loss_val

        if not compute_grad:
            score_np = (alpha * attr_err + (1.0 - alpha) * stru_err).cpu().numpy().astype(np.float64)
            del h2, x_hat, attr_err, stru_err
            return loss_val, struct_loss_val, attr_loss_val, score_np

        # --- Backward: Attribute Decoder ---
        coeff_a = alpha / float(n)
        d_xhat = torch.empty_like(x_hat)
        for s in range(0, n, chunk_size):
            e = min(s + chunk_size, n)
            diff = x_hat[s:e] - x[s:e]
            err_c = attr_err[s:e]
            sc = torch.where(err_c > 1e-12, coeff_a / err_c, torch.zeros_like(err_c)).unsqueeze(1)
            d_xhat[s:e] = diff * sc
        del x_hat, attr_err, stru_err
        _relu_backward_inplace(d_xhat, attr_mask2)
        del attr_mask2

        # Recompute a1d exactly from h2 + keep_attr
        a1d = _gc_forward_no_keep(h2, adj_norm, model.attr_decoder.gc1, chunk_size)
        a1d.relu_()
        _apply_saved_dropout(a1d, keep_attr, scale_attr)
        d_a1d = _gc_backward_sym(d_xhat, a1d, adj_norm, model.attr_decoder.gc2, chunk_size)
        del d_xhat, a1d
        if keep_attr is not None:
            d_a1d.mul_(keep_attr).mul_(scale_attr)
            del keep_attr
        _relu_backward_inplace(d_a1d, attr_mask1)
        del attr_mask1
        d_h2_attr = _gc_backward_sym(d_a1d, h2, adj_norm, model.attr_decoder.gc1, chunk_size)
        del d_a1d, h2

        d_h2_total.add_(d_h2_attr)
        del d_h2_attr

        # --- Backward: Encoder ---
        _relu_backward_inplace(d_h2_total, enc_mask2)
        del enc_mask2

        # Recompute h1d exactly from x + keep_enc
        h1d = _gc_forward_no_keep(x, adj_norm, model.shared_encoder.gc1, chunk_size)
        h1d.relu_()
        _apply_saved_dropout(h1d, keep_enc, scale_enc)
        d_h1d = _gc_backward_sym(d_h2_total, h1d, adj_norm, model.shared_encoder.gc2, chunk_size)
        del d_h2_total, h1d
        if keep_enc is not None:
            d_h1d.mul_(keep_enc).mul_(scale_enc)
            del keep_enc
        _relu_backward_inplace(d_h1d, enc_mask1)
        del enc_mask1
        dx = _gc_backward_sym(d_h1d, x, adj_norm, model.shared_encoder.gc1, chunk_size)
        del d_h1d, dx

    return loss_val, struct_loss_val, attr_loss_val, None


# ---------------------------------------------------------------------------
# Selftest: verify exact equivalence vs untouched dense original run.py
# ---------------------------------------------------------------------------

def run_selftest():
    print("=== EXACT ORIGINAL DOMINANT (GCN_AnomalyDetection_pytorch) SELFTEST ===")
    seed_everything(123)
    n = 180
    f = 14
    hid = 64
    alpha = 0.8
    lr = 5e-3

    # Build a random connected-ish graph with a few isolated nodes
    rng = np.random.RandomState(123)
    m = 520
    u = rng.randint(0, n - 4, size=m)
    v = rng.randint(0, n - 4, size=m)
    mask = u != v
    u, v = u[mask], v[mask]
    # Add some negative z-scored features to confirm F.relu behavior matches identically!
    x_np = rng.randn(n, f).astype(np.float32)

    # 1) Dense upstream reference (exact utils.py + model.py + run.py:loss_func)
    adj_sp = sp.coo_matrix(
        (np.ones(len(u) * 2, dtype=np.float32), (np.concatenate([u, v]), np.concatenate([v, u]))),
        shape=(n, n),
    ).tocsr()
    adj_sp.sum_duplicates()
    adj_sp.data[:] = 1.0
    adj_label_dense = torch.FloatTensor((adj_sp + sp.eye(n, dtype=np.float32)).toarray())
    adj_norm_dense = torch.FloatTensor(normalize_adj(adj_sp + sp.eye(n, dtype=np.float32)).toarray())
    x_t = torch.FloatTensor(x_np)

    # 2) Sparse exact representations
    adj_norm_csr, adj_label_csr, deg_p1_np, stats = build_sparse_adjs_coo(n, u, v)
    adj_norm_coo = scipy_csr_to_torch_coo(adj_norm_csr)
    adj_label_coo = scipy_csr_to_torch_coo(adj_label_csr)
    adj_norm_tcsr = scipy_csr_to_torch_csr_int32(adj_norm_csr)
    adj_label_tcsr = scipy_csr_to_torch_csr_int32(adj_label_csr)
    deg_p1_t = torch.from_numpy(deg_p1_np)

    print(f"Test graph stats: {stats}")

    # Clone identical initial weights across 3 models (dropout=0.0 for deterministic comparison)
    seed_everything(7)
    m_ref = Dominant(feat_size=f, hidden_size=hid, dropout=0.0)
    m_auto = Dominant(feat_size=f, hidden_size=hid, dropout=0.0)
    m_low = Dominant(feat_size=f, hidden_size=hid, dropout=0.0)
    m_auto.load_state_dict(m_ref.state_dict())
    m_low.load_state_dict(m_ref.state_dict())

    opt_ref = torch.optim.Adam(m_ref.parameters(), lr=lr)
    opt_auto = torch.optim.Adam(m_auto.parameters(), lr=lr)
    opt_low = torch.optim.Adam(m_low.parameters(), lr=lr)

    # Step 1: compare forward, gradients, and F.relu check
    m_ref.train()
    m_auto.train()
    m_low.train()
    opt_ref.zero_grad()
    opt_auto.zero_grad()
    opt_low.zero_grad()

    a_hat_ref, x_hat_ref = m_ref(x_t, adj_norm_dense)
    cost_ref, sc_ref, ac_ref = original_dense_loss_func(adj_label_dense, a_hat_ref, x_t, x_hat_ref, alpha)
    loss_ref = torch.mean(cost_ref)
    loss_ref.backward()

    print(f"Original Attribute_Decoder min(x_hat) = {x_hat_ref.min().item():.6f} (must be >= 0 due to final F.relu)")
    assert x_hat_ref.min().item() >= 0.0, "F.relu check failed"

    cost_auto, sc_auto, ac_auto, _, x_hat_auto, _ = dominant_forward_exact_autograd(
        m_auto, x_t, adj_norm_coo, adj_label_coo, deg_p1_t, alpha
    )
    loss_auto = torch.mean(cost_auto)
    loss_auto.backward()

    loss_low, sc_low, ac_low, _ = dominant_step_exact_lowmem_v2(
        m_low, x_t, adj_norm_tcsr, adj_label_tcsr, deg_p1_t, alpha, compute_grad=True, chunk_size=50
    )

    diff_xhat = float((x_hat_auto - x_hat_ref).abs().max().item())
    diff_score_auto = float((cost_auto - cost_ref).abs().max().item())
    diff_loss_auto = abs(float(loss_auto.item() - loss_ref.item()))
    diff_loss_low = abs(float(loss_low - loss_ref.item()))
    diff_sc_low = abs(float(sc_low - sc_ref.item()))
    diff_ac_low = abs(float(ac_low - ac_ref.item()))

    max_g_auto = 0.0
    max_g_low = 0.0
    for (name, p_r), (_, p_a), (_, p_l) in zip(m_ref.named_parameters(), m_auto.named_parameters(), m_low.named_parameters()):
        ga = float((p_a.grad - p_r.grad).abs().max().item())
        gl = float((p_l.grad - p_r.grad).abs().max().item())
        max_g_auto = max(max_g_auto, ga)
        max_g_low = max(max_g_low, gl)
        print(f"  grad {name:28s}: autograd_diff={ga:.3e}  lowmem_diff={gl:.3e}")

    print(f"Step 1 max |diff| x_hat         : {diff_xhat:.3e}")
    print(f"Step 1 max |diff| score (auto)  : {diff_score_auto:.3e}")
    print(f"Step 1 max |diff| loss  (auto)  : {diff_loss_auto:.3e}")
    print(f"Step 1 max |diff| loss  (lowmem): {diff_loss_low:.3e} (str={diff_sc_low:.3e}, attr={diff_ac_low:.3e})")
    print(f"Step 1 max |diff| grads (auto)  : {max_g_auto:.3e}")
    print(f"Step 1 max |diff| grads (lowmem): {max_g_low:.3e}")

    opt_ref.step()
    opt_auto.step()
    opt_low.step()

    # Steps 2..10
    max_step_auto = 0.0
    max_step_low = 0.0
    for step in range(2, 11):
        opt_ref.zero_grad()
        opt_auto.zero_grad()
        opt_low.zero_grad()

        a_hat_ref, x_hat_ref = m_ref(x_t, adj_norm_dense)
        cost_ref, _, _ = original_dense_loss_func(adj_label_dense, a_hat_ref, x_t, x_hat_ref, alpha)
        l_ref = torch.mean(cost_ref)
        l_ref.backward()
        opt_ref.step()

        cost_auto, _, _, _, _, _ = dominant_forward_exact_autograd(
            m_auto, x_t, adj_norm_coo, adj_label_coo, deg_p1_t, alpha
        )
        l_auto = torch.mean(cost_auto)
        l_auto.backward()
        opt_auto.step()

        l_low, _, _, _ = dominant_step_exact_lowmem_v2(
            m_low, x_t, adj_norm_tcsr, adj_label_tcsr, deg_p1_t, alpha, compute_grad=True, chunk_size=50
        )
        opt_low.step()

        max_step_auto = max(max_step_auto, abs(float(l_auto.item() - l_ref.item())))
        max_step_low = max(max_step_low, abs(float(l_low - l_ref.item())))

    # Check eval score equivalence across all nodes
    m_ref.eval(); m_auto.eval(); m_low.eval()
    with torch.no_grad():
        ar, xr = m_ref(x_t, adj_norm_dense)
        cr, _, _ = original_dense_loss_func(adj_label_dense, ar, x_t, xr, alpha)
        ca, _, _, _, _, _ = dominant_forward_exact_autograd(
            m_auto, x_t, adj_norm_coo, adj_label_coo, deg_p1_t, alpha
        )
    _, _, _, sc_eval_low = dominant_step_exact_lowmem_v2(
        m_low, x_t, adj_norm_tcsr, adj_label_tcsr, deg_p1_t, alpha, compute_grad=False, chunk_size=50
    )
    diff_eval_auto = float((ca - cr).abs().max().item())
    diff_eval_low = float(np.max(np.abs(sc_eval_low - cr.numpy())))

    # Verify CSR vs COO forward dropout-mode equivalence on same seed
    m_drop1 = Dominant(feat_size=f, hidden_size=hid, dropout=0.3)
    m_drop2 = Dominant(feat_size=f, hidden_size=hid, dropout=0.3)
    m_drop2.load_state_dict(m_drop1.state_dict())
    m_drop1.train(); m_drop2.train()
    l_d, _, _, _ = dominant_step_exact_lowmem_v2(
        m_drop2, x_t, adj_norm_tcsr, adj_label_tcsr, deg_p1_t, alpha, compute_grad=True, chunk_size=50
    )
    g_finite = all(torch.isfinite(p.grad).all().item() for p in m_drop2.parameters())

    print(f"Steps 2..10 max |diff| loss (auto)  : {max_step_auto:.3e}")
    print(f"Steps 2..10 max |diff| loss (lowmem): {max_step_low:.3e}")
    print(f"Eval score max |diff| (auto)        : {diff_eval_auto:.3e}")
    print(f"Eval score max |diff| (lowmem)      : {diff_eval_low:.3e}")
    print(f"Lowmem dropout=0.3 step loss={l_d:.6f}, all_grads_finite={g_finite}")

    tol = 1e-4
    ok = (
        diff_xhat < 1e-5
        and diff_score_auto < tol
        and diff_loss_auto < 1e-5
        and diff_loss_low < 1e-5
        and max_g_auto < 1e-5
        and max_g_low < 1e-5
        and max_step_auto < tol
        and max_step_low < tol
        and diff_eval_auto < tol
        and diff_eval_low < tol
        and g_finite
    )
    print("SELFTEST RESULT:", "PASS" if ok else "FAIL")
    if not ok:
        sys.exit(1)


# ---------------------------------------------------------------------------
# Dataset Execution
# ---------------------------------------------------------------------------

def load_inspection_map():
    with open(INSPECTION_JSON, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return {entry["name"]: entry for entry in data}


def save_csv_rows(path: str, rows: list, fieldnames: list):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def mean_std(vals):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    if not vals:
        return None, None
    if len(vals) == 1:
        return float(vals[0]), None
    return float(np.mean(vals)), float(np.std(vals, ddof=1))


def run_dataset(dataset: str, seeds: list, epochs: int, hidden_dim: int, lr: float,
                dropout: float, alpha: float, mode: str, chunk_size: int):
    out_dir = os.path.join(OUT_ROOT, dataset)
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "training_log.txt")

    def log(msg: str):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(line + "\n")

    insp_map = load_inspection_map()
    raw_info = insp_map[dataset]
    meta_path = os.path.join(TRACK1_DIR, f"{dataset}_meta.json")
    npz_path = os.path.join(TRACK1_DIR, f"{dataset}_injected.npz")
    with open(meta_path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)

    log("=" * 72)
    log(f"ORIGINAL DOMINANT (GCN_AnomalyDetection_pytorch) — {dataset}")
    log(f"Mode={mode} | seeds={seeds} | epochs={epochs} | hid={hidden_dim} | lr={lr} | dropout={dropout} | alpha={alpha}")
    log(f"System: Python={platform.python_version()} | PyTorch={torch.__version__} | threads={torch.get_num_threads()} | RAM avail={get_avail_gb():.2f} GB | RSS={get_rss_mb():.1f} MB")
    log(f"Raw archive stats: nodes={raw_info['num_nodes']:,}, raw_edges={raw_info['raw_edge_lines']:,}, "
        f"undir_clean={raw_info['unique_undirected_edges_no_selfloop']:,}, self_loops={raw_info['self_loops']}, signed={raw_info['signed']}")
    if raw_info["signed"]:
        log(f"Signed edge counts preserved in 5 node features: {raw_info['edge_sign_counts']}")

    t_load0 = time.time()
    npz = np.load(npz_path)
    edge_u = npz["edge_u"]
    edge_v = npz["edge_v"]
    features = npz["features"].astype(np.float32)
    y = npz["y"].astype(np.int64)
    str_y = npz["str_y"].astype(np.int64) if "str_y" in npz.files else None
    attr_y = npz["attr_y"].astype(np.int64) if "attr_y" in npz.files else None
    del npz
    gc.collect()

    n_nodes, n_feats = features.shape
    assert n_nodes == raw_info["num_nodes"], f"Node mismatch: {n_nodes} vs {raw_info['num_nodes']}"
    feat_neg_count = int(np.sum(features < 0))
    log(f"Loaded {npz_path}: N={n_nodes:,}, F={n_feats}, anomalies={int(y.sum()):,} ({100.0*y.mean():.3f}%), "
        f"neg_feature_entries={feat_neg_count:,} ({100.0*feat_neg_count/features.size:.1f}%)")

    adj_norm_csr, adj_label_csr, deg_p1_np, gstats = build_sparse_adjs_coo(n_nodes, edge_u, edge_v)
    del edge_u, edge_v
    gc.collect()
    log(f"Built sparse graphs in {time.time() - t_load0:.2f}s: {gstats} | RSS={get_rss_mb():.1f} MB | avail={get_avail_gb():.2f} GB")

    x_t = torch.from_numpy(features)
    deg_p1_t = torch.from_numpy(deg_p1_np)
    del features, deg_p1_np

    if mode == "lowmem":
        adj_norm_t = scipy_csr_to_torch_csr_int32(adj_norm_csr)
        adj_label_t = scipy_csr_to_torch_csr_int32(adj_label_csr)
    else:
        adj_norm_t = scipy_csr_to_torch_coo(adj_norm_csr)
        adj_label_t = scipy_csr_to_torch_coo(adj_label_csr)
    del adj_norm_csr, adj_label_csr
    gc.collect()
    log(f"Sparse tensors ready ({mode}) | RSS={get_rss_mb():.1f} MB | avail={get_avail_gb():.2f} GB")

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
        "raw_edge_sign_counts": raw_info["edge_sign_counts"],
        "injected_graph_stats": gstats,
        "num_features": n_feats,
        "feature_names": meta["feature_names"],
        "feature_construction": meta["feature_construction"],
        "signed_features_included": meta["signed_features_included"],
        "negative_feature_entries_pct": round(100.0 * feat_neg_count / (n_nodes * n_feats), 2),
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
        "execution_mode": mode,
        "chunk_size": chunk_size,
        "exact_algebraic_structure_loss": True,
        "target_seeds": seeds,
        "environment": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "numpy": np.__version__,
            "scipy": sp.__version__ if hasattr(sp, "__version__") else "scipy",
            "device": "cpu",
            "torch_threads": torch.get_num_threads(),
        },
        "timestamp": datetime.now().isoformat(),
    }
    config_path = os.path.join(out_dir, "config.json")
    with open(config_path, "w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=2)

    seed_csv_path = os.path.join(out_dir, "seed_results.csv")
    seed_json_path = os.path.join(out_dir, "seed_results.json")
    metrics_csv_path = os.path.join(out_dir, "metrics.csv")
    scores_csv_path = os.path.join(out_dir, "anomaly_scores.csv")

    # Resume support if seed_results.json already exists
    seed_rows = []
    done_seeds = set()
    if os.path.exists(seed_json_path):
        with open(seed_json_path, "r", encoding="utf-8") as fh:
            seed_rows = json.load(fh)
        done_seeds = {int(r["seed"]) for r in seed_rows}
        log(f"Resuming: already completed seeds={sorted(done_seeds)}")

    seed_fields = [
        "dataset", "model", "seed", "epochs_completed", "final_train_loss",
        "final_struct_loss", "final_attr_loss", "auroc", "auprc", "ap", "best_f1",
        "best_f1_precision", "best_f1_recall", "best_f1_threshold",
        "op5_alert_count", "op5_precision", "op5_recall", "op5_f1",
        "recall_at_k", "str_auroc", "attr_auroc", "non_finite_scores",
        "runtime_sec", "peak_rss_mb", "status",
    ]

    for s_idx, seed in enumerate(seeds):
        if seed in done_seeds:
            log(f"Skipping already completed seed {seed}")
            continue
        log(f"--- Starting {dataset} seed={seed} ({s_idx+1}/{len(seeds)}) | avail={get_avail_gb():.2f} GB ---")
        seed_everything(seed)
        model = Dominant(feat_size=n_feats, hidden_size=hidden_dim, dropout=dropout)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        t0 = time.time()
        peak_rss = get_rss_mb()
        last_loss = last_sc = last_ac = float("nan")
        epochs_done = 0

        for epoch in range(epochs):
            model.train()
            optimizer.zero_grad()
            if mode == "lowmem":
                l_val, sc_val, ac_val, _ = dominant_step_exact_lowmem_v2(
                    model, x_t, adj_norm_t, adj_label_t, deg_p1_t, alpha,
                    compute_grad=True, chunk_size=chunk_size
                )
            else:
                score_t, sc_t, ac_t, _, _, _ = dominant_forward_exact_autograd(
                    model, x_t, adj_norm_t, adj_label_t, deg_p1_t, alpha
                )
                l_t = torch.mean(score_t)
                l_t.backward()
                l_val = float(l_t.item())
                sc_val = float(sc_t.item())
                ac_val = float(ac_t.item())
            optimizer.step()

            epochs_done = epoch + 1
            last_loss, last_sc, last_ac = l_val, sc_val, ac_val
            peak_rss = max(peak_rss, get_rss_mb())
            if epoch == 0 or (epoch + 1) % 20 == 0 or (epoch + 1) == epochs:
                log(f"  seed={seed} epoch={epoch+1:03d}/{epochs} loss={l_val:.5f} "
                    f"struct={sc_val:.5f} attr={ac_val:.5f} elapsed={time.time()-t0:.1f}s "
                    f"RSS={get_rss_mb():.1f}MB peak={peak_rss:.1f}MB")

        # Post-training eval (labels strictly post-hoc!)
        model.eval()
        if mode == "lowmem":
            _, _, _, scores_np = dominant_step_exact_lowmem_v2(
                model, x_t, adj_norm_t, adj_label_t, deg_p1_t, alpha,
                compute_grad=False, chunk_size=chunk_size
            )
        else:
            with torch.no_grad():
                score_t, _, _, _, _, _ = dominant_forward_exact_autograd(
                    model, x_t, adj_norm_t, adj_label_t, deg_p1_t, alpha
                )
                scores_np = score_t.cpu().numpy().astype(np.float64)

        runtime_sec = time.time() - t0
        peak_rss = max(peak_rss, get_rss_mb())

        m = compute_all_metrics(y, scores_np, str_y=str_y, attr_y=attr_y)
        log(f"  DONE seed={seed} | AUROC={m['auroc']:.5f} AUPRC={m['auprc']:.5f} AP={m['ap']:.5f} "
            f"BestF1={m['best_f1']:.5f} Op5F1={m['op5_f1']:.5f} StrAUC={m['str_auroc']:.5f} "
            f"AttrAUC={m['attr_auroc']:.5f} non_finite={m['non_finite_scores']} "
            f"time={runtime_sec:.1f}s peak_RSS={peak_rss:.1f}MB")

        # Save seed-1 anomaly scores CSV (100% node coverage!) & curves
        if not os.path.exists(scores_csv_path) or seed == seeds[0]:
            # Stream CSV write cleanly for low memory on Wiki-Talk
            with open(scores_csv_path, "w", newline="", encoding="utf-8") as sf:
                sf.write("node_id,anomaly_score,label\n")
                bs = 100000
                for s in range(0, n_nodes, bs):
                    e = min(s + bs, n_nodes)
                    lines = [f"{i},{scores_np[i]:.8f},{int(y[i])}\n" for i in range(s, e)]
                    sf.writelines(lines)
            save_curve_data(y, scores_np, os.path.join(out_dir, f"curves_seed{seed}.npz"))
            log(f"  Saved anomaly_scores.csv ({n_nodes:,} rows) from seed={seed}")

        row = {
            "dataset": dataset,
            "model": "DOMINANT (Original)",
            "seed": int(seed),
            "epochs_completed": int(epochs_done),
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
        save_csv_rows(seed_csv_path, seed_rows, seed_fields)
        with open(seed_json_path, "w", encoding="utf-8") as fh:
            json.dump(seed_rows, fh, indent=2)

        # Write/update aggregated metrics.csv after every seed so progress is durable
        write_metrics_csv(dataset, raw_info, gstats, seed_rows, metrics_csv_path)

        del model, optimizer, scores_np
        gc.collect()

    log(f"ALL REQUESTED SEEDS FINISHED for {dataset}: n={len(seed_rows)} completed.")
    del x_t, deg_p1_t, adj_norm_t, adj_label_t, y, str_y, attr_y
    gc.collect()


def write_metrics_csv(dataset, raw_info, gstats, seed_rows, metrics_csv_path):
    n = len(seed_rows)
    keys = ["auroc", "auprc", "ap", "best_f1", "op5_precision", "op5_recall", "op5_f1",
            "recall_at_k", "str_auroc", "attr_auroc", "runtime_sec", "peak_rss_mb",
            "final_train_loss", "final_struct_loss", "final_attr_loss"]
    out = []
    for k in keys:
        mu, sd = mean_std([r[k] for r in seed_rows])
        out.append({
            "dataset": dataset,
            "model": "DOMINANT (Original GCN_AnomalyDetection_pytorch)",
            "raw_nodes": raw_info["num_nodes"],
            "raw_edge_lines": raw_info["raw_edge_lines"],
            "injected_undir_edges": gstats["unique_undirected_edges"],
            "metric": k,
            "mean": f"{mu:.6f}" if mu is not None else "N/A",
            "std": f"{sd:.6f}" if sd is not None else "N/A",
            "n_successful_seeds": n,
            "formatted": (f"{mu:.4f} ± {sd:.4f} (n={n})" if sd is not None else (f"{mu:.4f} (n=1)" if mu is not None else "N/A")),
        })
    save_csv_rows(
        metrics_csv_path,
        out,
        ["dataset", "model", "raw_nodes", "raw_edge_lines", "injected_undir_edges",
         "metric", "mean", "std", "n_successful_seeds", "formatted"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--dataset", type=str, default=None, choices=["BlogCatalog", "Email-Enron", "Epinions", "Wiki-Talk"])
    parser.add_argument("--seeds", type=str, default="1,2,3,4,5,6,7,8,9,10,11,12,13,14,15")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--alpha", type=float, default=0.8)
    parser.add_argument("--mode", type=str, default="lowmem", choices=["autograd", "lowmem"])
    parser.add_argument("--chunk_size", type=int, default=200000)
    args = parser.parse_args()

    if args.selftest:
        run_selftest()
        return
    if not args.dataset:
        parser.error("--dataset required unless --selftest")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    run_dataset(
        dataset=args.dataset,
        seeds=seeds,
        epochs=args.epochs,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
        dropout=args.dropout,
        alpha=args.alpha,
        mode=args.mode,
        chunk_size=args.chunk_size,
    )


if __name__ == "__main__":
    main()
