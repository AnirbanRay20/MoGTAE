"""Canonical Track 1 & Track 2 adapter for PREM variants contributed in contributions/anemone_done_prem/.

Preserves exact model classes:
  - Track 1: EnhancedPREMNet (PREM-Enhanced — dual encoders + LayerNorm + aux decoders + structural prior)
  - Track 2: ExactPREMNet (PREM — precomputed 1-hop/2-hop ego aggregation + contrastive margin loss)
"""
from __future__ import annotations

import gc
import time
from typing import Any, Dict

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmark.adapters.registry import BaseGADAdapter
from benchmark.datasets.loader import GraphInputs, build_simple_undirected_csr


def _robust_zscore(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    return (arr - np.mean(arr)) / (np.std(arr) + 1e-8)


class EnhancedPREMNet(nn.Module):
    def __init__(self, node_dim: int, ego_dim: int, hid_dim: int = 128, dropout: float = 0.15):
        super().__init__()
        self.enc_node = nn.Sequential(
            nn.Linear(node_dim, hid_dim), nn.LayerNorm(hid_dim), nn.PReLU(),
            nn.Dropout(dropout), nn.Linear(hid_dim, hid_dim), nn.LayerNorm(hid_dim),
        )
        self.enc_ego = nn.Sequential(
            nn.Linear(ego_dim, hid_dim), nn.LayerNorm(hid_dim), nn.PReLU(),
            nn.Dropout(dropout), nn.Linear(hid_dim, hid_dim), nn.LayerNorm(hid_dim),
        )
        self.dec_node = nn.Sequential(nn.Linear(hid_dim, hid_dim), nn.PReLU(), nn.Linear(hid_dim, node_dim))
        self.dec_ego = nn.Sequential(nn.Linear(hid_dim, hid_dim), nn.PReLU(), nn.Linear(hid_dim, ego_dim))

    def forward(self, x, x_ego):
        hn, he = self.enc_node(x), self.enc_ego(x_ego)
        return F.normalize(hn, dim=-1), F.normalize(he, dim=-1), self.dec_node(hn), self.dec_ego(he)


class ExactPREMNet(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int = 64):
        super().__init__()
        self.enc_node = nn.Sequential(nn.Linear(in_dim, hid_dim), nn.PReLU(), nn.Linear(hid_dim, hid_dim))
        self.enc_ego = nn.Sequential(nn.Linear(in_dim, hid_dim), nn.PReLU(), nn.Linear(hid_dim, hid_dim))

    def forward(self, x, x_ego):
        return F.normalize(self.enc_node(x), dim=-1), F.normalize(self.enc_ego(x_ego), dim=-1)


class PREMAdapter(BaseGADAdapter):
    model_family = "prem"

    def prepare_model_inputs(self, graph: GraphInputs, config: Dict[str, Any]) -> Dict[str, Any]:
        adj = build_simple_undirected_csr(graph.num_nodes, graph.edge_u, graph.edge_v)
        deg = np.asarray(adj.sum(axis=1)).ravel().astype(np.float32)
        deg_inv = np.zeros_like(deg)
        deg_inv[deg > 0] = 1.0 / deg[deg > 0]
        p_mat = (sp.diags(deg_inv) @ adj).tocsr()
        x_raw = graph.features.astype(np.float32)
        x_norm = ((x_raw - x_raw.mean(axis=0, keepdims=True)) / (x_raw.std(axis=0, keepdims=True) + 1e-8)).astype(np.float32)
        e1 = p_mat @ x_norm
        e2 = p_mat @ e1

        if graph.track == "Track 1":
            log_deg = np.log1p(deg)
            nbr_avg_deg = p_mat @ log_deg
            deg_diff = log_deg - nbr_avg_deg
            deg_ratio = (log_deg + 1e-4) / (nbr_avg_deg + 1e-4)
            deg_2hop = p_mat @ nbr_avg_deg
            struct_feats = np.stack([log_deg, nbr_avg_deg, deg_diff, deg_ratio, deg_2hop], axis=1).astype(np.float32)
            x_full = np.hstack([x_norm, struct_feats]).astype(np.float32)
            x_ego_full = np.hstack([0.6 * e1 + 0.4 * e2, np.abs(x_norm - e1), struct_feats]).astype(np.float32)
            x_full = (x_full - x_full.mean(axis=0, keepdims=True)) / (x_full.std(axis=0, keepdims=True) + 1e-8)
            x_ego_full = (x_ego_full - x_ego_full.mean(axis=0, keepdims=True)) / (x_ego_full.std(axis=0, keepdims=True) + 1e-8)
            prior = (
                _robust_zscore(log_deg) + _robust_zscore(deg_diff)
                + _robust_zscore(np.linalg.norm(x_norm - e1, axis=1))
                + _robust_zscore(np.linalg.norm(x_norm, axis=1))
            )
            del adj, p_mat, e1, e2
            gc.collect()
            return {"mode": "enhanced", "n": graph.num_nodes, "x": x_full, "e": x_ego_full, "prior": prior}

        x_ego = (0.5 * e1 + 0.5 * e2).astype(np.float32)
        del adj, p_mat, e1, e2
        gc.collect()
        return {"mode": "exact", "n": graph.num_nodes, "x": x_norm, "e": x_ego}

    def build_model(self, inputs: Dict[str, Any], config: Dict[str, Any], device: str) -> nn.Module:
        if inputs["mode"] == "enhanced":
            self.model_variant = "PREM-Enhanced"
            return EnhancedPREMNet(inputs["x"].shape[1], inputs["e"].shape[1], hid_dim=int(config.get("t1_hid_dim", 128)), dropout=float(config.get("t1_dropout", 0.15))).to(device)
        self.model_variant = "PREM (ExactPREMNet)"
        return ExactPREMNet(inputs["x"].shape[1], hid_dim=int(config.get("t2_hid_dim", 64))).to(device)

    def fit(self, model: nn.Module, inputs: Dict[str, Any], config: Dict[str, Any], seed: int, device: str) -> Dict[str, Any]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        n = inputs["n"]
        x = torch.from_numpy(inputs["x"]).float()
        e = torch.from_numpy(inputs["e"]).float()
        t0 = time.perf_counter()

        if inputs["mode"] == "enhanced":
            gamma = float(config.get("t1_gamma", 0.4))
            recon_w = float(config.get("t1_recon_weight", 0.6))
            if n < 20000:
                epochs, bs = 140, n
            elif n <= 250000:
                epochs, bs = 80, 32768
            else:
                epochs, bs = int(config.get("t1_wt_epochs", 18)), 65536
            opt = torch.optim.AdamW(model.parameters(), lr=float(config.get("t1_lr", 2e-3)), weight_decay=float(config.get("t1_wd", 1e-4)))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
            final_loss = 0.0
            for _ in range(epochs):
                model.train()
                perm = torch.randperm(n) if bs < n else None
                for i in range(0, n, bs):
                    idx = perm[i:i + bs] if perm is not None else slice(None)
                    xb, eb = x[idx].to(device), e[idx].to(device)
                    opt.zero_grad()
                    zn, ze, xh, eh = model(xb, eb)
                    neg = torch.randperm(xb.size(0), device=device)
                    con = -torch.mean((zn * ze).sum(-1) - gamma * (zn * ze[neg]).sum(-1))
                    rec = F.mse_loss(xh, xb) + F.mse_loss(eh, eb)
                    loss = con + recon_w * rec
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    final_loss = float(loss.detach().cpu())
                sched.step()
            return {"epochs": epochs, "batch_size": bs, "train_sec": time.perf_counter() - t0, "final_loss": final_loss}

        gamma = float(config.get("t2_gamma", 0.5))
        epochs = 120 if n < 5000 else 80
        opt = torch.optim.Adam(model.parameters(), lr=float(config.get("t2_lr", 1e-3)), weight_decay=float(config.get("t2_wd", 1e-4)))
        xd, ed = x.to(device), e.to(device)
        final_loss = 0.0
        for _ in range(epochs):
            model.train()
            opt.zero_grad()
            zn, ze = model(xd, ed)
            neg = torch.randperm(n, device=device)
            loss = -torch.mean((zn * ze).sum(-1) - gamma * (zn * ze[neg]).sum(-1))
            loss.backward()
            opt.step()
            final_loss = float(loss.detach().cpu())
        return {"epochs": epochs, "batch_size": n, "train_sec": time.perf_counter() - t0, "final_loss": final_loss}

    def score_nodes(self, model: nn.Module, inputs: Dict[str, Any], config: Dict[str, Any], device: str) -> np.ndarray:
        model.eval()
        n = inputs["n"]
        x = torch.from_numpy(inputs["x"]).float()
        e = torch.from_numpy(inputs["e"]).float()
        if inputs["mode"] == "enhanced":
            bs = n if n < 20000 else (32768 if n <= 250000 else 65536)
            cs, rns, res = [], [], []
            with torch.no_grad():
                for i in range(0, n, bs):
                    xb, eb = x[i:i + bs].to(device), e[i:i + bs].to(device)
                    zn, ze, xh, eh = model(xb, eb)
                    cs.append((1.0 - (zn * ze).sum(-1)).cpu().numpy())
                    rns.append(torch.mean((xb - xh) ** 2, dim=1).cpu().numpy())
                    res.append(torch.mean((eb - eh) ** 2, dim=1).cpu().numpy())
            return (
                0.35 * _robust_zscore(np.concatenate(cs))
                + 0.30 * _robust_zscore(np.concatenate(rns))
                + 0.25 * _robust_zscore(np.concatenate(res))
                + 0.10 * _robust_zscore(inputs["prior"])
            )
        with torch.no_grad():
            zn, ze = model(x.to(device), e.to(device))
            return (1.0 - (zn * ze).sum(-1)).cpu().numpy().astype(np.float64)
