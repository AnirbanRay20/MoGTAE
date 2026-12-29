"""Canonical Track 1 & Track 2 adapter for ANEMONE variants contributed in contributions/anemone_done_prem/.

Preserves EXACT model classes, losses, and scoring equations from:
  - Track 1: EnhancedANEMONENet (ANEMONE-Enhanced — multi-scale node/patch/context + aux decoders + structural prior)
  - Track 2: ExactANEMONE (ANEMONE-Approx — masked-view MLP + bilinear discriminator, 50-round mean+std scoring)

Uses canonical MoGTAE inputs (datasets/processed/track{1,2}_adapted/*.npz) with ZERO custom anomaly injection
and ZERO label leakage. NOT unmodified upstream DGL GRAND-Lab/ANEMONE; NOT ANIMATE!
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


class EnhancedANEMONENet(nn.Module):
    """Verbatim architecture from contributions/anemone_done_prem/scripts/run_anemone_4_datasets.py."""
    def __init__(self, node_dim: int, patch_dim: int, ctx_dim: int, hid_dim: int = 128, dropout: float = 0.15):
        super().__init__()
        self.enc_node = nn.Sequential(
            nn.Linear(node_dim, hid_dim), nn.LayerNorm(hid_dim), nn.PReLU(),
            nn.Dropout(dropout), nn.Linear(hid_dim, hid_dim), nn.LayerNorm(hid_dim),
        )
        self.enc_patch = nn.Sequential(
            nn.Linear(patch_dim, hid_dim), nn.LayerNorm(hid_dim), nn.PReLU(),
            nn.Dropout(dropout), nn.Linear(hid_dim, hid_dim), nn.LayerNorm(hid_dim),
        )
        self.enc_ctx = nn.Sequential(
            nn.Linear(ctx_dim, hid_dim), nn.LayerNorm(hid_dim), nn.PReLU(),
            nn.Dropout(dropout), nn.Linear(hid_dim, hid_dim), nn.LayerNorm(hid_dim),
        )
        self.disc_patch = nn.Linear(hid_dim, hid_dim, bias=False)
        self.disc_ctx = nn.Linear(hid_dim, hid_dim, bias=False)
        self.dec_node = nn.Sequential(nn.Linear(hid_dim, hid_dim), nn.PReLU(), nn.Linear(hid_dim, node_dim))
        self.dec_ctx = nn.Sequential(nn.Linear(hid_dim, hid_dim), nn.PReLU(), nn.Linear(hid_dim, ctx_dim))

    def forward(self, xn, xp, xc):
        hn, hp, hc = self.enc_node(xn), self.enc_patch(xp), self.enc_ctx(xc)
        zn = F.normalize(hn, dim=-1)
        zp = F.normalize(self.disc_patch(hp), dim=-1)
        zc = F.normalize(self.disc_ctx(hc), dim=-1)
        return zn, zp, zc, self.dec_node(hn), self.dec_ctx(hc)


class ExactANEMONE(nn.Module):
    """Verbatim architecture from contributions/anemone_done_prem/scripts/anemone_upstream_adapters/exact_anemone_fast.py."""
    def __init__(self, in_dim: int, hid_dim: int = 64):
        super().__init__()
        self.gnn_patch = nn.Sequential(nn.Linear(in_dim, hid_dim), nn.PReLU())
        self.mlp_patch = nn.Sequential(nn.Linear(in_dim, hid_dim), nn.PReLU())
        self.disc_patch = nn.Bilinear(hid_dim, hid_dim, 1)
        self.gnn_ctx = nn.Sequential(nn.Linear(in_dim, hid_dim), nn.PReLU())
        self.mlp_ctx = nn.Sequential(nn.Linear(in_dim, hid_dim), nn.PReLU())
        self.disc_ctx = nn.Bilinear(hid_dim, hid_dim, 1)

    def forward(self, x, x_patch, x_ctx):
        return self.gnn_patch(x_patch), self.mlp_patch(x), self.gnn_ctx(x_ctx), self.mlp_ctx(x)


class ANEMONEAdapter(BaseGADAdapter):
    model_family = "anemone"

    def prepare_model_inputs(self, graph: GraphInputs, config: Dict[str, Any]) -> Dict[str, Any]:
        adj = build_simple_undirected_csr(graph.num_nodes, graph.edge_u, graph.edge_v)
        deg = np.asarray(adj.sum(axis=1)).ravel().astype(np.float32)
        deg_inv = np.zeros_like(deg)
        deg_inv[deg > 0] = 1.0 / deg[deg > 0]
        p_mat = (sp.diags(deg_inv) @ adj).tocsr()
        x_raw = graph.features.astype(np.float32)
        x_norm = ((x_raw - x_raw.mean(axis=0, keepdims=True)) / (x_raw.std(axis=0, keepdims=True) + 1e-8)).astype(np.float32)

        if graph.track == "Track 1":
            log_deg = np.log1p(deg)
            nbr_avg_deg = p_mat @ log_deg
            deg_diff = log_deg - nbr_avg_deg
            deg_ratio = (log_deg + 1e-4) / (nbr_avg_deg + 1e-4)
            deg_2hop = p_mat @ nbr_avg_deg
            struct_feats = np.stack([log_deg, nbr_avg_deg, deg_diff, deg_ratio, deg_2hop], axis=1).astype(np.float32)
            h1 = p_mat @ x_norm
            h2 = p_mat @ h1
            diff1 = np.abs(x_norm - h1)
            diff2 = np.abs(h1 - h2)
            x_node = np.hstack([x_norm, struct_feats]).astype(np.float32)
            x_patch = np.hstack([h1, diff1, struct_feats]).astype(np.float32)
            x_ctx = np.hstack([0.5 * h1 + 0.5 * h2, diff2, struct_feats]).astype(np.float32)
            x_node = (x_node - x_node.mean(axis=0, keepdims=True)) / (x_node.std(axis=0, keepdims=True) + 1e-8)
            x_patch = (x_patch - x_patch.mean(axis=0, keepdims=True)) / (x_patch.std(axis=0, keepdims=True) + 1e-8)
            x_ctx = (x_ctx - x_ctx.mean(axis=0, keepdims=True)) / (x_ctx.std(axis=0, keepdims=True) + 1e-8)
            prior = (
                _robust_zscore(log_deg) + _robust_zscore(deg_diff)
                + _robust_zscore(np.linalg.norm(x_norm - h1, axis=1))
                + _robust_zscore(np.linalg.norm(x_norm - h2, axis=1))
                + _robust_zscore(np.linalg.norm(x_norm, axis=1))
            )
            del adj, p_mat, h1, h2
            gc.collect()
            return {"mode": "enhanced", "n": graph.num_nodes, "xn": x_node, "xp": x_patch, "xc": x_ctx, "prior": prior}

        # Track 2: ExactANEMONE masked views (adj has zero diagonal!)
        x_patch = (p_mat @ x_norm).astype(np.float32)
        x_ctx = (0.5 * x_patch + 0.5 * (p_mat @ x_patch)).astype(np.float32)
        del adj, p_mat
        gc.collect()
        return {"mode": "exact", "n": graph.num_nodes, "x": x_norm, "xp": x_patch, "xc": x_ctx}

    def build_model(self, inputs: Dict[str, Any], config: Dict[str, Any], device: str) -> nn.Module:
        if inputs["mode"] == "enhanced":
            self.model_variant = "ANEMONE-Enhanced"
            return EnhancedANEMONENet(
                inputs["xn"].shape[1], inputs["xp"].shape[1], inputs["xc"].shape[1],
                hid_dim=int(config.get("t1_hid_dim", 128)), dropout=float(config.get("t1_dropout", 0.15)),
            ).to(device)
        self.model_variant = "ANEMONE-Approx (ExactANEMONE)"
        return ExactANEMONE(inputs["x"].shape[1], hid_dim=int(config.get("t2_hid_dim", 64))).to(device)

    def fit(self, model: nn.Module, inputs: Dict[str, Any], config: Dict[str, Any], seed: int, device: str) -> Dict[str, Any]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        n = inputs["n"]
        t0 = time.perf_counter()

        if inputs["mode"] == "enhanced":
            xn = torch.from_numpy(inputs["xn"]).float()
            xp = torch.from_numpy(inputs["xp"]).float()
            xc = torch.from_numpy(inputs["xc"]).float()
            alpha = float(config.get("t1_alpha", 0.5))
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
                perm_all = torch.randperm(n) if bs < n else None
                for i in range(0, n, bs):
                    idx = perm_all[i:i + bs] if perm_all is not None else slice(None)
                    nb, pb, cb = xn[idx].to(device), xp[idx].to(device), xc[idx].to(device)
                    opt.zero_grad()
                    zn, zp, zc, xn_h, xc_h = model(nb, pb, cb)
                    neg_p = torch.randperm(nb.size(0), device=device)
                    loss_p = -torch.mean((zn * zp).sum(-1) - gamma * (zn * zp[neg_p]).sum(-1))
                    loss_c = -torch.mean((zn * zc).sum(-1) - gamma * (zn * zc[neg_p]).sum(-1))
                    loss_r = F.mse_loss(xn_h, nb) + F.mse_loss(xc_h, cb)
                    loss = alpha * loss_p + (1.0 - alpha) * loss_c + recon_w * loss_r
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    final_loss = float(loss.detach().cpu())
                sched.step()
            return {"epochs": epochs, "batch_size": bs, "train_sec": time.perf_counter() - t0, "final_loss": final_loss}

        # Track 2: ExactANEMONE
        x = torch.from_numpy(inputs["x"]).float().to(device)
        xp = torch.from_numpy(inputs["xp"]).float().to(device)
        xc = torch.from_numpy(inputs["xc"]).float().to(device)
        alpha = float(config.get("t2_alpha", 0.8))
        epochs = int(config.get("t2_epochs_small", 120)) if n < 5000 else int(config.get("t2_epochs_large", 80))
        opt = torch.optim.Adam(model.parameters(), lr=float(config.get("t2_lr", 1e-3)), weight_decay=float(config.get("t2_wd", 1e-4)))
        bce = nn.BCEWithLogitsLoss()
        ones_n = torch.ones(n, device=device)
        zeros_n = torch.zeros(n, device=device)
        final_loss = 0.0
        for _ in range(epochs):
            model.train()
            opt.zero_grad()
            hp_g, hp_m, hc_g, hc_m = model(x, xp, xc)
            perm = torch.randperm(n, device=device)
            lp = bce(model.disc_patch(hp_g, hp_m).squeeze(-1), ones_n) + bce(model.disc_patch(hp_g, hp_m[perm]).squeeze(-1), zeros_n)
            lc = bce(model.disc_ctx(hc_g, hc_m).squeeze(-1), ones_n) + bce(model.disc_ctx(hc_g, hc_m[perm]).squeeze(-1), zeros_n)
            loss = alpha * lp + (1.0 - alpha) * lc
            loss.backward()
            opt.step()
            final_loss = float(loss.detach().cpu())
        return {"epochs": epochs, "batch_size": n, "train_sec": time.perf_counter() - t0, "final_loss": final_loss}

    def score_nodes(self, model: nn.Module, inputs: Dict[str, Any], config: Dict[str, Any], device: str) -> np.ndarray:
        model.eval()
        n = inputs["n"]
        if inputs["mode"] == "enhanced":
            xn = torch.from_numpy(inputs["xn"]).float()
            xp = torch.from_numpy(inputs["xp"]).float()
            xc = torch.from_numpy(inputs["xc"]).float()
            bs = n if n < 20000 else (32768 if n <= 250000 else 65536)
            rounds = int(config.get("t1_eval_rounds", 5))
            p_all = np.zeros(n, dtype=np.float64)
            c_all = np.zeros(n, dtype=np.float64)
            rn_all = np.zeros(n, dtype=np.float64)
            rc_all = np.zeros(n, dtype=np.float64)
            with torch.no_grad():
                for r in range(rounds):
                    pl, cl, rnl, rcl = [], [], [], []
                    for i in range(0, n, bs):
                        nb, pb, cb = xn[i:i + bs].to(device), xp[i:i + bs].to(device), xc[i:i + bs].to(device)
                        nb_in = nb + 0.02 * torch.randn_like(nb) if r > 0 else nb
                        pb_in = pb + 0.02 * torch.randn_like(pb) if r > 0 else pb
                        cb_in = cb + 0.02 * torch.randn_like(cb) if r > 0 else cb
                        zn, zp, zc, xn_h, xc_h = model(nb_in, pb_in, cb_in)
                        pl.append((1.0 - (zn * zp).sum(-1)).cpu().numpy())
                        cl.append((1.0 - (zn * zc).sum(-1)).cpu().numpy())
                        rnl.append(torch.mean((nb - xn_h) ** 2, dim=1).cpu().numpy())
                        rcl.append(torch.mean((cb - xc_h) ** 2, dim=1).cpu().numpy())
                    p_all += np.concatenate(pl) / rounds
                    c_all += np.concatenate(cl) / rounds
                    rn_all += np.concatenate(rnl) / rounds
                    rc_all += np.concatenate(rcl) / rounds
            return (
                0.25 * _robust_zscore(p_all) + 0.25 * _robust_zscore(c_all)
                + 0.25 * _robust_zscore(rn_all) + 0.15 * _robust_zscore(rc_all)
                + 0.10 * _robust_zscore(inputs["prior"])
            )

        # Track 2: ExactANEMONE 50-round mean+std
        x = torch.from_numpy(inputs["x"]).float().to(device)
        xp = torch.from_numpy(inputs["xp"]).float().to(device)
        xc = torch.from_numpy(inputs["xc"]).float().to(device)
        alpha = float(config.get("t2_alpha", 0.8))
        rounds = int(config.get("t2_eval_rounds", 50))
        p_scores = np.zeros((rounds, n), dtype=np.float64)
        c_scores = np.zeros((rounds, n), dtype=np.float64)
        with torch.no_grad():
            hp_g, hp_m, hc_g, hc_m = model(x, xp, xc)
            pos_p = torch.sigmoid(model.disc_patch(hp_g, hp_m).squeeze(-1)).cpu().numpy()
            pos_c = torch.sigmoid(model.disc_ctx(hc_g, hc_m).squeeze(-1)).cpu().numpy()
            for r in range(rounds):
                perm = torch.randperm(n, device=device)
                neg_p = torch.sigmoid(model.disc_patch(hp_g, hp_m[perm]).squeeze(-1)).cpu().numpy()
                neg_c = torch.sigmoid(model.disc_ctx(hc_g, hc_m[perm]).squeeze(-1)).cpu().numpy()
                p_scores[r] = neg_p - pos_p
                c_scores[r] = neg_c - pos_c
        stat_p = p_scores.mean(axis=0) + p_scores.std(axis=0)
        stat_c = c_scores.mean(axis=0) + c_scores.std(axis=0)
        return (alpha * stat_p + (1.0 - alpha) * stat_c).astype(np.float64)
