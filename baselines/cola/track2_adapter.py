"""Canonical Track 2 adapter for original unmodified CoLA (TrustAGI-Lab/CoLA).

Uses exact CSR RWR sampler from baselines/cola/cola_sampler.py and imports untouched CoLA/model.py.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
COLA_REPO = ROOT / "local_archive/upstream_repos/CoLA"
COLA_HELPERS = ROOT / "baselines/cola"

from benchmark.adapters.registry import BaseGADAdapter
from benchmark.datasets.loader import GraphInputs


class CoLATrack2Adapter(BaseGADAdapter):
    model_family = "cola"
    model_variant = "CoLA (csr-rwr)"

    def prepare_model_inputs(self, graph: GraphInputs, config: Dict[str, Any]) -> Dict[str, Any]:
        if str(COLA_HELPERS) not in sys.path:
            sys.path.insert(0, str(COLA_HELPERS))
        from cola_sampler import TorchCSRCoLASampler, build_symmetric_csr
        indptr, indices, d_inv_sqrt, stats = build_symmetric_csr(graph.num_nodes, graph.edge_u, graph.edge_v)
        return {
            "n": graph.num_nodes, "indptr": indptr, "indices": indices, "d_inv_sqrt": d_inv_sqrt,
            "features": graph.features.astype(np.float32), "sampler_cls": TorchCSRCoLASampler, "stats": stats,
        }

    def build_model(self, inputs: Dict[str, Any], config: Dict[str, Any], device: str):
        if str(COLA_REPO) not in sys.path:
            sys.path.insert(0, str(COLA_REPO))
        import importlib
        cola_mod = importlib.import_module("model")
        # Ensure we got CoLA's Model (not DOMINANT/ANEMONE cached under 'model')
        if not hasattr(cola_mod, "AvgReadout"):
            import importlib.util
            spec = importlib.util.spec_from_file_location("cola_upstream_model", COLA_REPO / "model.py")
            cola_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cola_mod)
        return cola_mod.Model(
            inputs["features"].shape[1], int(config.get("embedding_dim", 64)),
            "prelu", int(config.get("negsamp_ratio", 1)), str(config.get("readout", "avg")),
        ).to(device)

    def fit(self, model, inputs: Dict[str, Any], config: Dict[str, Any], seed: int, device: str) -> Dict[str, Any]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        dev = torch.device(device)
        n = inputs["n"]
        sg_size = int(config.get("subgraph_size", 4))
        negsamp = int(config.get("negsamp_ratio", 1))
        epochs = int(config.get("t2_epochs", 100))
        bs = min(int(config.get("t2_batch_size", 300)), n)
        sampler = inputs["sampler_cls"](
            inputs["indptr"], inputs["indices"], inputs["d_inv_sqrt"], inputs["features"],
            graph_device=dev, model_device=dev, subgraph_size=sg_size,
        )
        opt = torch.optim.Adam(model.parameters(), lr=float(config.get("lr", 3e-3)), weight_decay=float(config.get("weight_decay", 0.0)))
        bce = nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor([negsamp], device=dev))
        t0 = time.perf_counter()
        final_loss = 0.0
        for _ in range(epochs):
            model.train()
            perm = torch.randperm(n, device=dev)
            tot, cnt = 0.0, 0
            for i in range(0, n, bs):
                bn = perm[i:i + bs]
                cur = bn.numel()
                if cur < 2:
                    continue
                subv = sampler.sample_rwr_batch(bn)
                bf, ba = sampler.build_batch(subv)
                lbl = torch.cat([torch.ones(cur, device=dev), torch.zeros(cur * negsamp, device=dev)])
                opt.zero_grad()
                logits = model(bf, ba).squeeze(-1)
                loss = bce(logits, lbl).mean()
                loss.backward()
                opt.step()
                tot += float(loss.detach().cpu()) * cur
                cnt += cur
            final_loss = tot / max(1, cnt)
        return {"epochs": epochs, "batch_size": bs, "train_sec": time.perf_counter() - t0, "final_loss": final_loss}

    def score_nodes(self, model, inputs: Dict[str, Any], config: Dict[str, Any], device: str) -> np.ndarray:
        dev = torch.device(device)
        n = inputs["n"]
        sg_size = int(config.get("subgraph_size", 4))
        rounds = int(config.get("t2_eval_rounds", 32))
        bs = min(int(config.get("t2_batch_size", 300)), n)
        sampler = inputs["sampler_cls"](
            inputs["indptr"], inputs["indices"], inputs["d_inv_sqrt"], inputs["features"],
            graph_device=dev, model_device=dev, subgraph_size=sg_size,
        )
        model.eval()
        running = np.zeros(n, dtype=np.float64)
        all_idx = torch.arange(n, dtype=torch.long, device=dev)
        with torch.no_grad():
            for _ in range(rounds):
                for i in range(0, n, bs):
                    bn = all_idx[i:i + bs]
                    cur = bn.numel()
                    subv = sampler.sample_rwr_batch(bn)
                    bf, ba = sampler.build_batch(subv)
                    if cur == 1:
                        # Handle singleton final batch safely
                        bf = bf.repeat(2, 1, 1)
                        ba = ba.repeat(2, 1, 1)
                        lg = torch.sigmoid(model(bf, ba).squeeze(-1)).cpu().numpy()
                        s = -(lg[0:1] - lg[2:3])
                    else:
                        lg = torch.sigmoid(model(bf, ba).squeeze(-1)).cpu().numpy()
                        s = -(lg[:cur] - lg[cur:2 * cur])
                    running[i:i + cur] += s
        return running / rounds
