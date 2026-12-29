"""Canonical Track 2 adapter for original unmodified ANIMATE (hujingtao/ANIMATE GraphMAE).

Uses exact vectorized [3,3] CSR ego-subgraph sampler + exact APSP from baselines/animate/animate_sampler.py
with documented optimizer.zero_grad() and SP zero-denominator clamp fixes.
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
ANIM_MODEL = ROOT / "local_archive/upstream_repos/ANIMATE/model/GraphMAE_Transformer.py"
ANIM_HELPERS = ROOT / "baselines/animate"

from benchmark.adapters.registry import BaseGADAdapter
from benchmark.datasets.loader import GraphInputs


class ANIMATETrack2Adapter(BaseGADAdapter):
    model_family = "animate"
    model_variant = "ANIMATE (csr-apsp)"

    def prepare_model_inputs(self, graph: GraphInputs, config: Dict[str, Any]) -> Dict[str, Any]:
        if str(ANIM_HELPERS) not in sys.path:
            sys.path.insert(0, str(ANIM_HELPERS))
        from animate_sampler import VectorizedANIMATESampler, build_symmetric_csr
        x = graph.features.astype(np.float32)
        x = ((x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, keepdims=True) + 1e-8)).astype(np.float32)
        indptr, indices, stats = build_symmetric_csr(graph.num_nodes, graph.edge_u, graph.edge_v)
        return {"n": graph.num_nodes, "indptr": indptr, "indices": indices, "features": x, "sampler_cls": VectorizedANIMATESampler, "stats": stats}

    def build_model(self, inputs: Dict[str, Any], config: Dict[str, Any], device: str):
        spec = importlib.util.spec_from_file_location("animate_upstream_graphmae", ANIM_MODEL)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.GraphMAE(
            in_dim=inputs["features"].shape[1],
            emb_dim=int(config.get("t2_emb_dim", 128)),
            ffn_dim=int(config.get("t2_ffn_dim", 64)),
            num_heads=int(config.get("num_heads", 8)),
            n_encoder_layers=int(config.get("t2_enc_layers", 2)),
            n_decoder_layers=int(config.get("t2_dec_layers", 1)),
            dropout_rate=float(config.get("dropout_rate", 0.1)),
            intput_dropout_rate=float(config.get("dropout_rate", 0.1)),
            attention_dropout_rate=float(config.get("dropout_rate", 0.1)),
            return_all=True,
            mask_rate=float(config.get("mask_rate", 0.5)),
        ).to(device)

    def fit(self, model, inputs: Dict[str, Any], config: Dict[str, Any], seed: int, device: str) -> Dict[str, Any]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        dev = torch.device(device)
        n = inputs["n"]
        epochs = int(config.get("t2_epochs", 25))
        bs = min(int(config.get("t2_batch_size", 256)), n)
        sampler = inputs["sampler_cls"](
            inputs["indptr"], inputs["indices"], inputs["features"],
            graph_device=dev, model_device=dev, l1=int(config.get("l1", 3)), l2=int(config.get("l2", 3)),
        )
        opt = torch.optim.Adam(model.parameters(), lr=float(config.get("lr", 1e-3)), weight_decay=float(config.get("weight_decay", 1e-4)))
        t0 = time.perf_counter()
        rng = torch.Generator(device=dev).manual_seed(seed)
        final_loss = 0.0
        for _ in range(epochs):
            model.train()
            perm = torch.randperm(n, device=dev)
            tot, cnt = 0.0, 0
            for i in range(0, n, bs):
                bn = perm[i:i + bs]
                cur = bn.numel()
                batch = sampler.build_batch(bn, rng)
                batch.to(dev)
                opt.zero_grad(set_to_none=True)  # Documented fix for missing zero_grad in upstream train.py
                out_mask, node_idx_mask, gmask = model(batch)
                if node_idx_mask is None or node_idx_mask.numel() == 0 or out_mask.numel() == 0:
                    continue
                target_x = batch.x[gmask] if gmask is not None else batch.x
                target_x = target_x[:, node_idx_mask, :]
                loss = torch.mean((target_x - out_mask) ** 2)
                loss.backward()
                opt.step()
                tot += float(loss.detach().cpu()) * cur
                cnt += cur
            final_loss = tot / max(1, cnt)
        return {"epochs": epochs, "batch_size": bs, "train_sec": time.perf_counter() - t0, "final_loss": final_loss}

    def score_nodes(self, model, inputs: Dict[str, Any], config: Dict[str, Any], device: str) -> np.ndarray:
        dev = torch.device(device)
        n = inputs["n"]
        rounds = int(config.get("t2_eval_rounds", 16))
        bs = min(int(config.get("t2_batch_size", 256)), n)
        sampler = inputs["sampler_cls"](
            inputs["indptr"], inputs["indices"], inputs["features"],
            graph_device=dev, model_device=dev, l1=int(config.get("l1", 3)), l2=int(config.get("l2", 3)),
        )
        model.eval()
        running = np.zeros(n, dtype=np.float64)
        all_idx = torch.arange(n, dtype=torch.long, device=dev)
        rng = torch.Generator(device=dev).manual_seed(12345)
        with torch.no_grad():
            for _ in range(rounds):
                for i in range(0, n, bs):
                    bn = all_idx[i:i + bs]
                    cur = bn.numel()
                    batch = sampler.build_batch(bn, rng)
                    batch.to(dev)
                    recon = model.evaluation(batch)
                    # Anchor node is always at slot index 0
                    err = torch.mean((batch.x[:, 0, :] - recon[:, 0, :]) ** 2, dim=1)
                    running[i:i + cur] += err.cpu().numpy().astype(np.float64)
        return running / rounds
