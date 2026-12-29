"""Canonical Track 2 adapter for original unmodified DOMINANT (GCN_AnomalyDetection_pytorch).

Uses exact O(N*D^2) algebraic inner-product structural reconstruction loss and preserves upstream
final F.relu in Attribute_Decoder. Zero upstream files modified.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import scipy.sparse as sp
import torch

ROOT = Path(__file__).resolve().parents[2]
DOM_REPO = ROOT / "local_archive/upstream_repos/GCN_AnomalyDetection_pytorch"

from benchmark.adapters.registry import BaseGADAdapter
from benchmark.datasets.loader import GraphInputs, build_simple_undirected_csr


def _to_torch_csr(mat: sp.csr_matrix, device: str) -> torch.Tensor:
    mat = mat.tocsr().astype(np.float32)
    crow = torch.from_numpy(mat.indptr.astype(np.int64))
    col = torch.from_numpy(mat.indices.astype(np.int64))
    val = torch.from_numpy(mat.data.astype(np.float32))
    return torch.sparse_csr_tensor(crow, col, val, size=mat.shape, device=device)


class DOMINANTTrack2Adapter(BaseGADAdapter):
    model_family = "dominant"
    model_variant = "DOMINANT (exact-csr)"

    def prepare_model_inputs(self, graph: GraphInputs, config: Dict[str, Any]) -> Dict[str, Any]:
        n = graph.num_nodes
        adj = build_simple_undirected_csr(n, graph.edge_u, graph.edge_v)
        adj_label = (adj + sp.eye(n, dtype=np.float32)).tocsr()
        adj_label.data[:] = 1.0
        deg = np.asarray(adj_label.sum(axis=1)).ravel().astype(np.float32)
        d_inv_sqrt = np.zeros_like(deg)
        nz = deg > 0
        d_inv_sqrt[nz] = np.power(deg[nz], -0.5)
        adj_norm = (sp.diags(d_inv_sqrt) @ adj_label @ sp.diags(d_inv_sqrt)).tocsr()
        return {"n": n, "x": graph.features.astype(np.float32), "adj_norm": adj_norm, "adj_label": adj_label, "deg_p1": deg}

    def build_model(self, inputs: Dict[str, Any], config: Dict[str, Any], device: str):
        if str(DOM_REPO) not in sys.path:
            sys.path.insert(0, str(DOM_REPO))
        from model import Dominant  # UNTOUCHED upstream!
        return Dominant(feat_size=inputs["x"].shape[1], hidden_size=int(config.get("hidden_dim", 64)), dropout=float(config.get("dropout", 0.3))).to(device)

    def _forward_exact(self, model, x, adj_norm_t, adj_label_t, deg_p1_t, alpha: float):
        h = model.shared_encoder(x, adj_norm_t)
        x_hat = model.attr_decoder(h, adj_norm_t)
        z = torch.relu(model.struct_decoder.gc1(h, adj_norm_t))
        z = torch.nn.functional.dropout(z, model.struct_decoder.dropout, training=model.training)
        # Exact O(N * D^2) identity for ||Z Z^T - A_label||_2
        ztz = z.T @ z
        term1 = torch.sum((z @ ztz) * z, dim=1)
        az = torch.sparse.mm(adj_label_t, z)
        term2 = 2.0 * torch.sum(z * az, dim=1)
        row_sq = torch.clamp(term1 - term2 + deg_p1_t, min=1e-12)
        stru_err = torch.sqrt(row_sq)
        attr_err = torch.sqrt(torch.clamp(torch.sum((x_hat - x) ** 2, dim=1), min=1e-12))
        scores = alpha * attr_err + (1.0 - alpha) * stru_err
        return scores, scores.mean()

    def fit(self, model, inputs: Dict[str, Any], config: Dict[str, Any], seed: int, device: str) -> Dict[str, Any]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        x = torch.from_numpy(inputs["x"]).float().to(device)
        adj_norm_t = _to_torch_csr(inputs["adj_norm"], device)
        adj_label_t = _to_torch_csr(inputs["adj_label"], device)
        deg_p1_t = torch.from_numpy(inputs["deg_p1"]).float().to(device)
        alpha = float(config.get("alpha", 0.8))
        epochs = int(config.get("epochs", 100))
        opt = torch.optim.Adam(model.parameters(), lr=float(config.get("lr", 5e-3)), weight_decay=float(config.get("weight_decay", 0.0)))
        t0 = time.perf_counter()
        final_loss = 0.0
        for _ in range(epochs):
            model.train()
            opt.zero_grad()
            _, loss = self._forward_exact(model, x, adj_norm_t, adj_label_t, deg_p1_t, alpha)
            loss.backward()
            opt.step()
            final_loss = float(loss.detach().cpu())
        return {"epochs": epochs, "batch_size": inputs["n"], "train_sec": time.perf_counter() - t0, "final_loss": final_loss}

    def score_nodes(self, model, inputs: Dict[str, Any], config: Dict[str, Any], device: str) -> np.ndarray:
        model.eval()
        x = torch.from_numpy(inputs["x"]).float().to(device)
        adj_norm_t = _to_torch_csr(inputs["adj_norm"], device)
        adj_label_t = _to_torch_csr(inputs["adj_label"], device)
        deg_p1_t = torch.from_numpy(inputs["deg_p1"]).float().to(device)
        alpha = float(config.get("alpha", 0.8))
        with torch.no_grad():
            scores, _ = self._forward_exact(model, x, adj_norm_t, adj_label_t, deg_p1_t, alpha)
            return scores.cpu().numpy().astype(np.float64)
