"""Canonical Track 1 & Track 2 adapter for DONE (ExactDONENet) from contributions/anemone_done_prem/.

Preserves exact dual attribute/structure autoencoders, exponential error weighting, and scoring weights.
Applies clean `setdiag(0); eliminate_zeros()` via canonical `build_simple_undirected_csr()` before adding `sp.eye(n)`.
"""
from __future__ import annotations

import gc
import time
from typing import Any, Dict

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn

from benchmark.adapters.registry import BaseGADAdapter
from benchmark.datasets.loader import GraphInputs, build_simple_undirected_csr


class ExactDONENet(nn.Module):
    """Verbatim architecture from contributions/anemone_done_prem/scripts/run_done_{3,4}_datasets.py."""
    def __init__(self, feat_dim: int, struct_dim: int, hid_dim: int = 64):
        super().__init__()
        self.enc_a = nn.Sequential(nn.Linear(feat_dim, hid_dim), nn.LeakyReLU(0.2), nn.Linear(hid_dim, hid_dim))
        self.dec_a = nn.Sequential(nn.Linear(hid_dim, hid_dim), nn.LeakyReLU(0.2), nn.Linear(hid_dim, feat_dim))
        self.enc_s = nn.Sequential(nn.Linear(struct_dim, hid_dim), nn.LeakyReLU(0.2), nn.Linear(hid_dim, hid_dim))
        self.dec_s = nn.Sequential(nn.Linear(hid_dim, hid_dim), nn.LeakyReLU(0.2), nn.Linear(hid_dim, struct_dim))

    def forward(self, x, s):
        ha = self.enc_a(x)
        hs = self.enc_s(s)
        return ha, self.dec_a(ha), hs, self.dec_s(hs)


class DONEAdapter(BaseGADAdapter):
    model_family = "done"
    model_variant = "DONE (ExactDONENet)"

    def prepare_model_inputs(self, graph: GraphInputs, config: Dict[str, Any]) -> Dict[str, Any]:
        n = graph.num_nodes
        x_np = graph.features.astype(np.float32)
        x_np = ((x_np - x_np.mean(axis=0, keepdims=True)) / (x_np.std(axis=0, keepdims=True) + 1e-8)).astype(np.float32)

        adj = build_simple_undirected_csr(n, graph.edge_u, graph.edge_v)
        adj = (adj + sp.eye(n, dtype=np.float32)).tocsr()
        deg = np.asarray(adj.sum(axis=1)).ravel().astype(np.float32)
        deg_inv_sqrt = np.zeros_like(deg)
        nz = deg > 0
        deg_inv_sqrt[nz] = np.power(deg[nz], -0.5)
        norm_adj = (sp.diags(deg_inv_sqrt) @ adj @ sp.diags(deg_inv_sqrt)).tocsr()

        if graph.track == "Track 2" and n <= 3000:
            s_np = norm_adj.toarray().astype(np.float32)
        else:
            s1 = (norm_adj @ x_np).astype(np.float32)
            s2 = (norm_adj @ s1).astype(np.float32)
            s_np = np.hstack([s1, s2]).astype(np.float32)
            if graph.track == "Track 1":
                s_np = ((s_np - s_np.mean(axis=0, keepdims=True)) / (s_np.std(axis=0, keepdims=True) + 1e-8)).astype(np.float32)
            del s1, s2
        del adj, norm_adj
        gc.collect()
        return {"n": n, "x": x_np, "s": s_np}

    def build_model(self, inputs: Dict[str, Any], config: Dict[str, Any], device: str) -> nn.Module:
        return ExactDONENet(inputs["x"].shape[1], inputs["s"].shape[1], hid_dim=int(config.get("hid_dim", 64))).to(device)

    def fit(self, model: nn.Module, inputs: Dict[str, Any], config: Dict[str, Any], seed: int, device: str) -> Dict[str, Any]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        n = inputs["n"]
        x = torch.from_numpy(inputs["x"]).float()
        s = torch.from_numpy(inputs["s"]).float()
        opt = torch.optim.Adam(model.parameters(), lr=float(config.get("lr", 1e-3)), weight_decay=float(config.get("wd", 1e-4)))
        if n < 20000:
            epochs = 100 if n < 5000 else 60
            bs = n
        elif n <= 250000:
            epochs, bs = 60, 32768
        else:
            epochs, bs = int(config.get("wt_epochs", 15)), 65536

        t0 = time.perf_counter()
        final_loss = 0.0
        for _ in range(epochs):
            model.train()
            perm = torch.randperm(n) if bs < n else None
            for i in range(0, n, bs):
                idx = perm[i:i + bs] if perm is not None else slice(None)
                xb, sb = x[idx].to(device), s[idx].to(device)
                opt.zero_grad()
                ha, xh, hs, sh = model(xb, sb)
                ea = torch.mean((xb - xh) ** 2, dim=1)
                es = torch.mean((sb - sh) ** 2, dim=1)
                ec = torch.mean((ha - hs) ** 2, dim=1)
                et = ea + es + ec
                w = torch.exp(-et.detach() / (torch.mean(et.detach()) + 1e-8))
                loss = torch.mean(w * (0.4 * ea + 0.4 * es + 0.2 * ec))
                loss.backward()
                opt.step()
                final_loss = float(loss.detach().cpu())
        return {"epochs": epochs, "batch_size": bs, "train_sec": time.perf_counter() - t0, "final_loss": final_loss}

    def score_nodes(self, model: nn.Module, inputs: Dict[str, Any], config: Dict[str, Any], device: str) -> np.ndarray:
        model.eval()
        n = inputs["n"]
        x = torch.from_numpy(inputs["x"]).float()
        s = torch.from_numpy(inputs["s"]).float()
        bs = n if n < 20000 else (32768 if n <= 250000 else 65536)
        eal, esl, ecl = [], [], []
        with torch.no_grad():
            for i in range(0, n, bs):
                xb, sb = x[i:i + bs].to(device), s[i:i + bs].to(device)
                ha, xh, hs, sh = model(xb, sb)
                eal.append(torch.mean((xb - xh) ** 2, dim=1).cpu().numpy())
                esl.append(torch.mean((sb - sh) ** 2, dim=1).cpu().numpy())
                ecl.append(torch.mean((ha - hs) ** 2, dim=1).cpu().numpy())
        ea, es, ec = np.concatenate(eal), np.concatenate(esl), np.concatenate(ecl)
        ea = (ea - ea.mean()) / (ea.std() + 1e-8)
        es = (es - es.mean()) / (es.std() + 1e-8)
        ec = (ec - ec.mean()) / (ec.std() + 1e-8)
        return (0.4 * ea + 0.4 * es + 0.2 * ec).astype(np.float64)
