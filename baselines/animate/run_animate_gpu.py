"""
Original ANIMATE (hujingtao/ANIMATE, commit 7fec407d2773bb4e2eac4dc980ef059a06160dc4)
— RTX 4050 GPU-Accelerated Track 1 Benchmark Runner.

Strict Fidelity Guarantees:
  1. Imports the UNTOUCHED upstream `GraphMAE` directly from
     `ANIMATE/model/GraphMAE_Transformer.py`. Zero upstream files modified.
  2. Preserves exact original architecture (`emb_dim=256`, `ffn_dim=64`, `num_heads=8`,
     `n_encoder_layers=4`, `n_decoder_layers=2`, `mask_rate=0.5`, `dropout=0.1`,
     `spatial_pos_encoder`, `in_degree_encoder + out_degree_encoder`, `mask_token`,
     `encoder_to_decoder`, `return_all=True`), exact `[l1=3, l2=3]` 2-hop ego-subgraph
     sampling, exact `collator.py` padding (`+1` shift, `padding_idx=0`, `-inf` bias),
     exact Self-Paced (SP) enhancement (`warmup_epoch=20`, `init_std_range=4`,
     `shrink_rate=0.05`), and exact anchor MSE evaluation `MSE(x[:,0,:], recon_x[:,0,:]).mean(dim=1)`.
  3. Zero dense N x N adjacency matrices anywhere. 100% exact scalability across all
     four Track 1 datasets including Wiki-Talk (2,394,385 nodes) with ZERO approximation.
  4. Documented numerical safety fixes over upstream `train.py`:
       - Added `optimizer.zero_grad(set_to_none=True)` (missing in upstream `train.py:194-195`).
       - Clamped SP median denominator and nonzero count >= 1e-12 / 1 to prevent 0/0 NaNs.
       - Replaced per-epoch Python list of N sparse tensors + Cython FW with exact GPU-vectorized
         [3,3] NeighborSampler + exact boolean-reachability APSP (verified 0-diff vs scipy FW).
       - Streaming O(N) float64 multi-round score accumulation instead of (rounds, N) RAM array.
  5. Ground-truth anomaly labels (`y`, `str_y`, `attr_y`) are NEVER accessed during training,
     masking, SP weighting, checkpoint selection, precision checks, or inference.
"""

import argparse
import csv
import gc
import hashlib
import json
import os
import random
import subprocess
import sys
import threading
import time
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import psutil
import scipy.sparse as sp
from scipy.sparse.csgraph import floyd_warshall as scipy_fw
import torch
import torch.nn as nn

WORKSPACE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ANIMATE_REPO = os.path.join(WORKSPACE, "ANIMATE")
MODEL_DIR = os.path.join(ANIMATE_REPO, "model")
TRACK1_DIR = os.path.join(WORKSPACE, "Experimental_Results", "processed_datasets", "track1_adapted")
EVAL_DIR = os.path.join(WORKSPACE, "Experimental_Results", "configurations")
OUT_ROOT = os.path.join(WORKSPACE, "results", "ANIMATE_GPU_Track1")

sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, EVAL_DIR)
sys.path.insert(0, os.path.dirname(__file__))

from GraphMAE_Transformer import GraphMAE  # noqa: E402  (UNTOUCHED upstream!)
from evaluate_metrics import compute_all_metrics, save_curve_data  # noqa: E402
from animate_sampler import VectorizedANIMATESampler, build_symmetric_csr  # noqa: E402

EXPECTED_DATASETS = {
    "Email-Enron": {"nodes": 36692, "raw_edges": 367662, "target_runs": 15, "default_seeds": list(range(1, 16))},
    "BlogCatalog": {"nodes": 88784, "raw_edges": 4186390, "target_runs": 5, "default_seeds": list(range(1, 6))},
    "Epinions": {"nodes": 131828, "raw_edges": 841372, "target_runs": 5, "default_seeds": list(range(1, 6))},
    "Wiki-Talk": {"nodes": 2394385, "raw_edges": 5021410, "target_runs": 1, "default_seeds": [1]},
}


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def get_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def get_avail_ram_gb() -> float:
    return psutil.virtual_memory().available / (1024.0 ** 3)


def seed_everything(seed: int):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def configure_precision(precision: str):
    if precision == "fp32":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        return None
    elif precision == "tf32":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return None
    elif precision == "bf16":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return torch.bfloat16
    elif precision == "fp16":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return torch.float16
    else:
        raise ValueError(f"Unsupported precision: {precision}")


class GPUMonitor:
    """Background nvidia-smi CSV monitor."""

    def __init__(self, csv_path: str, interval_sec: float = 2.0):
        self.csv_path = csv_path
        self.interval_sec = interval_sec
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.samples: List[dict] = []

    def _poll_once(self) -> Optional[dict]:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,clocks.sm",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3.0,
            ).strip()
            if not out:
                return None
            p = [x.strip() for x in out.splitlines()[0].split(",")]
            return {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "gpu_name": p[0],
                "gpu_util_pct": float(p[1]) if p[1] not in ("N/A", "") else 0.0,
                "mem_util_pct": float(p[2]) if p[2] not in ("N/A", "") else 0.0,
                "mem_used_mib": float(p[3]) if p[3] not in ("N/A", "") else 0.0,
                "mem_total_mib": float(p[4]) if p[4] not in ("N/A", "") else 0.0,
                "temp_c": float(p[5]) if p[5] not in ("N/A", "") else 0.0,
                "power_w": float(p[6]) if p[6] not in ("N/A", "") else 0.0,
                "clock_sm_mhz": float(p[7]) if p[7] not in ("N/A", "") else 0.0,
            }
        except Exception:
            return None

    def _run(self):
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        fields = [
            "timestamp", "gpu_name", "gpu_util_pct", "mem_util_pct",
            "mem_used_mib", "mem_total_mib", "temp_c", "power_w", "clock_sm_mhz",
        ]
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            while not self._stop.is_set():
                rec = self._poll_once()
                if rec is not None:
                    self.samples.append(rec)
                    w.writerow(rec)
                    f.flush()
                self._stop.wait(self.interval_sec)

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        if not self.samples:
            rec = self._poll_once()
            if rec is not None:
                self.samples.append(rec)
        if not self.samples:
            return {}
        return {
            "samples": len(self.samples),
            "gpu_util_mean_pct": float(np.mean([s["gpu_util_pct"] for s in self.samples])),
            "gpu_util_max_pct": float(np.max([s["gpu_util_pct"] for s in self.samples])),
            "vram_used_max_mib": float(np.max([s["mem_used_mib"] for s in self.samples])),
            "temp_max_c": float(np.max([s["temp_c"] for s in self.samples])),
            "power_mean_w": float(np.mean([s["power_w"] for s in self.samples])),
            "power_max_w": float(np.max([s["power_w"] for s in self.samples])),
        }


# ---------------------------------------------------------------------------
# Dataset loading & validation
# ---------------------------------------------------------------------------

def load_and_validate_dataset(dataset: str, validation_out: str) -> dict:
    npz_path = os.path.join(TRACK1_DIR, f"{dataset}_injected.npz")
    meta_path = os.path.join(TRACK1_DIR, f"{dataset}_meta.json")
    assert os.path.exists(npz_path), f"Missing NPZ: {npz_path}"
    assert os.path.exists(meta_path), f"Missing meta: {meta_path}"

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    npz_sha = sha256_file(npz_path)
    d = np.load(npz_path)
    num_nodes = int(d["num_nodes"])
    features = np.ascontiguousarray(d["features"], dtype=np.float32)
    y = d["y"].astype(np.int64)
    str_y = d["str_y"].astype(np.int64) if "str_y" in d else None
    attr_y = d["attr_y"].astype(np.int64) if "attr_y" in d else None

    expected_n = EXPECTED_DATASETS[dataset]["nodes"]
    assert num_nodes == expected_n, f"{dataset}: num_nodes {num_nodes} != {expected_n}"
    assert features.shape[0] == num_nodes and y.shape[0] == num_nodes
    assert np.isfinite(features).all(), f"{dataset}: non-finite features!"

    n_ano = int(np.sum(y))
    assert n_ano == int(meta["injection"]["total_anomalies"])

    indptr, indices, graph_stats = build_symmetric_csr(num_nodes, d["edge_u"], d["edge_v"])
    val_report = {
        "dataset": dataset,
        "npz_path": npz_path,
        "npz_sha256": npz_sha,
        "num_nodes": num_nodes,
        "raw_edge_lines": EXPECTED_DATASETS[dataset]["raw_edges"],
        "num_features": int(features.shape[1]),
        "feature_names": meta.get("feature_names", []),
        "feature_preprocessing": "Canonical Track 1 z-score standardized features (matches ANIMATE utils.py standScale)",
        "signed_features_included": bool(meta.get("signed_features_included", False)),
        "injection_seed": int(meta["injection"]["injection_seed"]),
        "clique_size_m": int(meta["injection"]["clique_size_m"]),
        "num_candidates_k": int(meta["injection"]["num_candidates_k"]),
        "total_anomalies": n_ano,
        "num_structural_anomalies": int(np.sum(str_y)) if str_y is not None else None,
        "num_contextual_anomalies": int(np.sum(attr_y)) if attr_y is not None else None,
        "anomaly_rate": round(n_ano / num_nodes, 6),
        "graph_stats": graph_stats,
        "non_finite_features": 0,
        "validated_at": datetime.now().isoformat(),
    }
    os.makedirs(os.path.dirname(validation_out), exist_ok=True)
    with open(validation_out, "w", encoding="utf-8") as f:
        json.dump(val_report, f, indent=2)

    return {
        "validation": val_report,
        "indptr": indptr,
        "indices": indices,
        "features": features,
        "y": y,
        "str_y": str_y,
        "attr_y": attr_y,
    }


def build_model(in_dim: int, args, device: torch.device) -> GraphMAE:
    """Instantiate UNTOUCHED upstream GraphMAE matching ANIMATE/train.py lines 72-87."""
    return GraphMAE(
        in_dim=in_dim,
        emb_dim=args.emb_dim,
        mask_rate=args.mask_rate,
        ffn_dim=args.ffn_dim,
        num_heads=args.num_heads,
        n_encoder_layers=args.n_encoder_layers,
        n_decoder_layers=args.n_decoder_layers,
        dropout_rate=args.dropout_rate,
        intput_dropout_rate=args.dropout_rate,
        attention_dropout_rate=args.dropout_rate,
    ).to(device)


def compute_sp_weights(
    x_mask: torch.Tensor,
    recon_mask: torch.Tensor,
    score_fn: nn.Module,
    t: int,
    shrink_rate: float,
    init_std_range: float = 4.0,
):
    """Exact Self-Paced weighting from ANIMATE/train.py:145-183 (with safe zero-denom guards)."""
    scores = torch.sum(score_fn(x_mask.detach(), recon_mask.detach()).float(), dim=1)
    weights = torch.ones_like(scores)
    avg = torch.mean(scores)
    std = torch.std(scores, unbiased=True) if scores.numel() > 1 else torch.tensor(0.0, device=scores.device)

    lambda1_sp = avg + 1.0 * std
    lambda2_sp = avg + (init_std_range - t * shrink_rate) * std
    if lambda2_sp < lambda1_sp:
        lambda2_sp = lambda1_sp

    easy_mask = scores <= lambda1_sp
    hard_mask = scores >= lambda2_sp
    med_mask = (~easy_mask) & (~hard_mask)

    weights[easy_mask] = 1.0
    weights[hard_mask] = 0.0
    if bool(torch.any(med_mask).item()):
        denom = torch.clamp_min(scores[med_mask] * (lambda2_sp - lambda1_sp), 1e-12)
        weights[med_mask] = torch.clamp(
            (lambda1_sp * (lambda2_sp - scores[med_mask])) / denom, min=0.0, max=1.0
        )
    return weights, t + 1


# ---------------------------------------------------------------------------
# Self-test & Precision Validation
# ---------------------------------------------------------------------------

def run_selftest(device: torch.device, args):
    print("=== ANIMATE GPU Equivalence & Self-Test ===")
    assert torch.cuda.is_available() and "4050" in torch.cuda.get_device_name(0)
    print(f"Device: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}")

    data = load_and_validate_dataset(
        "Email-Enron", os.path.join(OUT_ROOT, "logs", "selftest_email_enron_validation.json")
    )
    indptr, indices, features = data["indptr"], data["indices"], data["features"]
    N, F = features.shape
    sampler = VectorizedANIMATESampler(indptr, indices, features, device, device, l1=3, l2=3)

    # Pick diverse test anchors: random nodes + max-degree hub + degree-1 node
    deg = indptr[1:] - indptr[:-1]
    seeds_np = np.arange(128, dtype=np.int64)
    seeds_np[0] = int(np.argmax(deg))
    d1_candidates = np.where(deg == 1)[0]
    if len(d1_candidates) > 0:
        seeds_np[1] = int(d1_candidates[0])
    seeds = torch.from_numpy(seeds_np).to(device)
    rng = torch.Generator(device=device).manual_seed(42)

    batch = sampler.build_batch(seeds, rng)
    assert batch.x.device.type == "cuda" and batch.attn_bias.device.type == "cuda"
    assert batch.x.shape == (128, 13, F)
    assert torch.isfinite(batch.x).all()
    assert not torch.isnan(batch.attn_bias).any()
    assert not torch.isnan(batch.spatial_pos).any()

    # Exact verification of shortest-path spatial_pos against scipy floyd_warshall
    # Reconstruct adjacency from spatial_pos == 2 (dist == 1, +1 shifted!)
    sp_np = batch.spatial_pos.cpu().numpy()
    deg_np = batch.in_degree.cpu().numpy()
    ab_np = batch.attn_bias.cpu().numpy()
    max_sp_diff = 0
    for b in range(128):
        valid = deg_np[b] > 0
        # Valid nodes must always include slot 0
        assert valid[0], f"Anchor slot 0 invalid in sample {b}"
        # Check no NaN-producing all-(-inf) row in attn_bias
        assert not np.any(np.all(np.isinf(ab_np[b]), axis=1)), f"All -inf row in attn_bias[{b}]!"
        idx = np.where(valid)[0]
        k = len(idx)
        adj_b = (sp_np[b][np.ix_(idx, idx)] == 2).astype(np.float64)
        fw = scipy_fw(adj_b, directed=False, unweighted=True)
        fw = np.where(np.isinf(fw), 510, fw).astype(np.int64) + 1
        diff = int(np.max(np.abs(fw - sp_np[b][np.ix_(idx, idx)])))
        if diff > max_sp_diff:
            max_sp_diff = diff
    print(f"Exact Floyd-Warshall max |diff| vs scipy (128 subgraphs incl. max-hub & deg-1): {max_sp_diff}")
    assert max_sp_diff == 0

    # Untouched GraphMAE forward/backward/eval check on GPU
    seed_everything(1)
    model = build_model(F, args, device)
    assert all(p.is_cuda for p in model.parameters())
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Untouched GraphMAE parameters: {n_params:,} | All on cuda:0: True")

    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn_sample = nn.MSELoss(reduction="none")
    score_fn = nn.MSELoss(reduction="none")

    model.train()
    opt.zero_grad(set_to_none=True)
    recon_mask, index_mask, graph_mask = model(batch)
    x_mask = batch.x[graph_mask][:, index_mask].float() if graph_mask is not None else batch.x[:, index_mask].float()
    recon_flat = recon_mask.reshape(-1, recon_mask.size(2))
    x_flat = x_mask.reshape(-1, x_mask.size(2))
    weights, _ = compute_sp_weights(x_flat, recon_flat, score_fn, 0, args.shrink_rate)
    loss_mask = loss_fn_sample(x_flat, recon_flat).mean(dim=1)
    recon_loss = (loss_mask @ weights) / torch.clamp_min(torch.count_nonzero(weights).float(), 1.0)
    recon_loss.backward()
    opt.step()
    assert torch.isfinite(recon_loss)

    model.eval()
    with torch.no_grad():
        recon_x = model.evaluation(batch)
        scores = score_fn(batch.x[:, 0, :], recon_x[:, 0, :]).mean(dim=1)
        assert torch.isfinite(scores).all() and scores.shape == (128,)
    print(f"Train loss={recon_loss.item():.6f} | Eval scores finite, range=[{scores.min().item():.4f}, {scores.max().item():.4f}]")
    print(f"VRAM alloc={torch.cuda.memory_allocated()/1024**2:.2f} MiB | reserved={torch.cuda.memory_reserved()/1024**2:.2f} MiB")
    print("SELF-TEST PASSED 100%.")


def run_precision_validation(dataset: str, sampler: VectorizedANIMATESampler, args, device: torch.device):
    """Compare FP32 vs TF32 vs BF16 vs FP16 numerically (NO labels used!) on identical batches."""
    F = sampler.ft_size
    N = sampler.num_nodes
    bs = 512
    print(f"\n=== Controlled Precision Validation ({dataset}, bs={bs}, label-free) ===")
    # Generate fixed sequence of 5 batches for fair identical comparison
    batches = []
    rng_b = torch.Generator(device=device).manual_seed(12345)
    for _ in range(5):
        s_idx = torch.randint(0, N, (bs,), generator=rng_b, device=device)
        batches.append(sampler.build_batch(s_idx, rng_b))

    results = {}
    ref_losses = None
    ref_scores = None
    for prec in ["fp32", "tf32", "bf16", "fp16"]:
        amp_dtype = configure_precision(prec)
        seed_everything(1)
        model = build_model(F, args, device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
        scaler = torch.cuda.amp.GradScaler(enabled=(prec == "fp16"))
        loss_fn_s = nn.MSELoss(reduction="none")
        losses = []
        nan_grads = 0
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        # Warmup
        t0 = time.perf_counter()
        for step in range(len(batches)):
            b = batches[step]
            np.random.seed(100 + step)
            model.train()
            opt.zero_grad(set_to_none=True)
            if amp_dtype is not None:
                with torch.cuda.amp.autocast(dtype=amp_dtype):
                    recon_mask, index_mask, graph_mask = model(b)
                    x_mask = b.x[graph_mask][:, index_mask].float() if graph_mask is not None else b.x[:, index_mask].float()
                    loss = loss_fn_s(x_mask, recon_mask.float()).mean()
                if prec == "fp16":
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    opt.step()
            else:
                recon_mask, index_mask, graph_mask = model(b)
                x_mask = b.x[graph_mask][:, index_mask].float() if graph_mask is not None else b.x[:, index_mask].float()
                loss = loss_fn_s(x_mask, recon_mask).mean()
                loss.backward()
                opt.step()
            for p in model.parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    nan_grads += 1
            losses.append(float(loss.detach().item()))
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0

        model.eval()
        with torch.no_grad():
            if amp_dtype is not None:
                with torch.cuda.amp.autocast(dtype=amp_dtype):
                    rx = model.evaluation(batches[0]).float()
            else:
                rx = model.evaluation(batches[0])
            sc = loss_fn_s(batches[0].x[:, 0, :], rx[:, 0, :]).mean(dim=1).cpu().numpy()

        non_fin_sc = int(np.sum(~np.isfinite(sc)))
        if prec == "fp32":
            ref_losses = np.array(losses)
            ref_scores = sc
            loss_diff = 0.0
            sc_corr = 1.0
        else:
            loss_diff = float(np.max(np.abs(np.array(losses) - ref_losses))) if np.isfinite(losses).all() else float("inf")
            sc_corr = float(np.corrcoef(ref_scores, sc)[0, 1]) if non_fin_sc == 0 else float("nan")

        rec = {
            "precision": prec,
            "time_5_batches_s": round(dt, 4),
            "nodes_per_sec": round((5 * bs) / dt, 1),
            "peak_alloc_mib": round(torch.cuda.max_memory_allocated(device) / 1024**2, 2),
            "max_loss_diff_vs_fp32": loss_diff,
            "eval_score_pearson_vs_fp32": round(sc_corr, 6) if np.isfinite(sc_corr) else None,
            "nan_grad_tensors": nan_grads,
            "non_finite_scores": non_fin_sc,
            "losses": [round(x, 6) for x in losses],
        }
        results[prec] = rec
        print(
            f"  {prec:4s} | {rec['nodes_per_sec']:9.0f} nodes/s | loss_diff={loss_diff:.3e} | "
            f"score_r={rec['eval_score_pearson_vs_fp32']} | nan_g={nan_grads} | nan_sc={non_fin_sc} | "
            f"vram={rec['peak_alloc_mib']:.1f} MiB"
        )
        del model, opt, scaler

    out_path = os.path.join(OUT_ROOT, "logs", f"precision_validation_{dataset}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


# ---------------------------------------------------------------------------
# Adaptive batch size profiler
# ---------------------------------------------------------------------------

def benchmark_batch_sizes(
    dataset: str,
    sampler: VectorizedANIMATESampler,
    args,
    device: torch.device,
    candidates: List[int],
    out_json: str,
):
    amp_dtype = configure_precision(args.precision)
    N, F = sampler.num_nodes, sampler.ft_size
    total_vram_mib = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 2)
    headroom_limit_mib = min(5200.0, total_vram_mib * 0.85)
    print(f"\n--- Adaptive VRAM Batch Size Profile: {dataset} (prec={args.precision}, limit={headroom_limit_mib:.0f} MiB) ---")
    results = []
    for bs in candidates:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            model = build_model(F, args, device)
            opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            loss_fn_s = nn.MSELoss(reduction="none")
            rng = torch.Generator(device=sampler.graph_device).manual_seed(999)
            n_iters = min(25, max(5, N // bs))
            # Warmup 2
            for _ in range(2):
                s_idx = torch.randint(0, N, (bs,), generator=rng, device=sampler.graph_device)
                b = sampler.build_batch(s_idx, rng)
                opt.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=(amp_dtype is not None), dtype=amp_dtype or torch.float32):
                    rm, im, gm = model(b)
                    xm = b.x[gm][:, im].float() if gm is not None else b.x[:, im].float()
                    loss = loss_fn_s(xm, rm.float()).mean()
                loss.backward()
                opt.step()
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(n_iters):
                s_idx = torch.randint(0, N, (bs,), generator=rng, device=sampler.graph_device)
                b = sampler.build_batch(s_idx, rng)
                opt.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=(amp_dtype is not None), dtype=amp_dtype or torch.float32):
                    rm, im, gm = model(b)
                    xm = b.x[gm][:, im].float() if gm is not None else b.x[:, im].float()
                    loss = loss_fn_s(xm, rm.float()).mean()
                loss.backward()
                opt.step()
            torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
            nps = (n_iters * bs) / dt
            est_ep = N / nps
            p_alloc = torch.cuda.max_memory_allocated(device) / 1024**2
            p_res = torch.cuda.max_memory_reserved(device) / 1024**2
            st = "OK" if p_res <= headroom_limit_mib else "HIGH_VRAM"
            rec = {
                "batch_size": bs,
                "status": st,
                "nodes_per_sec": round(nps, 1),
                "est_epoch_sec": round(est_ep, 3),
                "peak_alloc_mib": round(p_alloc, 2),
                "peak_reserved_mib": round(p_res, 2),
            }
            print(
                f"  bs={bs:4d} | {nps:9.0f} nodes/s | est_ep={est_ep:7.3f}s | "
                f"alloc={p_alloc:6.1f} MiB | res={p_res:6.1f} MiB | {st}"
            )
            results.append(rec)
            del model, opt
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                results.append({"batch_size": bs, "status": "OOM", "error": str(e)[:200]})
                print(f"  bs={bs:4d} | OOM!")
                torch.cuda.empty_cache()
            else:
                raise
    ok = [r for r in results if r["status"] == "OK"]
    best = max(ok, key=lambda r: r["nodes_per_sec"]) if ok else None
    out = {
        "dataset": dataset,
        "precision": args.precision,
        "graph_device": str(sampler.graph_device),
        "candidates": results,
        "selected_batch_size": best["batch_size"] if best else None,
        "selected_nodes_per_sec": best["nodes_per_sec"] if best else None,
    }
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


# ---------------------------------------------------------------------------
# Single-seed execution
# ---------------------------------------------------------------------------

def save_checkpoint(path: str, state: dict):
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def run_single_seed(
    dataset: str,
    sampler: VectorizedANIMATESampler,
    y: np.ndarray,
    str_y: Optional[np.ndarray],
    attr_y: Optional[np.ndarray],
    seed: int,
    run_idx: int,
    total_runs: int,
    args,
    ds_out_dir: str,
    device: torch.device,
) -> dict:
    ckpt_dir = os.path.join(ds_out_dir, "checkpoints")
    log_dir = os.path.join(ds_out_dir, "training_logs")
    score_dir = os.path.join(ds_out_dir, "anomaly_scores")
    mon_dir = os.path.join(ds_out_dir, "gpu_monitoring")
    for p in (ckpt_dir, log_dir, score_dir, mon_dir):
        os.makedirs(p, exist_ok=True)

    meta_done_path = os.path.join(log_dir, f"seed_{seed}_done.json")
    if args.resume and os.path.exists(meta_done_path):
        print(f"[{dataset}] Run {run_idx}/{total_runs} (seed={seed}) already completed — skipping.")
        with open(meta_done_path, "r", encoding="utf-8") as f:
            return json.load(f)

    amp_dtype = configure_precision(args.precision)
    use_amp = amp_dtype is not None
    scaler = torch.cuda.amp.GradScaler(enabled=(args.precision == "fp16"))

    seed_everything(seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    N, F = sampler.num_nodes, sampler.ft_size
    bs = args.batch_size
    val_bs = args.val_batch_size
    ckpt_path = os.path.join(ckpt_dir, f"seed_{seed}_ckpt.pt")
    best_model_path = os.path.join(ckpt_dir, f"seed_{seed}_best_model.pt")
    inf_ckpt_path = os.path.join(ckpt_dir, f"seed_{seed}_inf_ckpt.pt")
    train_log_path = os.path.join(log_dir, f"seed_{seed}_train.csv")
    gpu_csv_path = os.path.join(mon_dir, f"seed_{seed}_gpu.csv")
    score_csv_path = os.path.join(score_dir, f"seed_{seed}_scores.csv")
    score_npy_path = os.path.join(score_dir, f"seed_{seed}_scores.npy")

    model = build_model(F, args, device)
    assert all(p.is_cuda for p in model.parameters()), "Model parameters must reside on CUDA!"
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn_sample = nn.MSELoss(reduction="none")
    score_fn = nn.MSELoss(reduction="none")

    rng_graph = torch.Generator(device=sampler.graph_device).manual_seed(seed)
    rng_perm = torch.Generator(device=sampler.graph_device).manual_seed(seed + 100000)

    start_epoch = 0
    best_loss = 1e18
    best_epoch = 0
    t_sp = 0
    train_time_prev = 0.0
    final_train_loss = None

    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        assert ck["config"]["dataset"] == dataset and ck["config"]["precision"] == args.precision, \
            "Incompatible checkpoint configuration!"
        model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        start_epoch = int(ck["epoch"]) + 1
        best_loss = float(ck["best_loss"])
        best_epoch = int(ck["best_epoch"])
        t_sp = int(ck["t_sp"])
        train_time_prev = float(ck.get("train_time_sec", 0.0))
        if "rng_graph_state" in ck:
            rng_graph.set_state(ck["rng_graph_state"].cpu())
        if "rng_perm_state" in ck:
            rng_perm.set_state(ck["rng_perm_state"].cpu())
        if "torch_rng_state" in ck:
            torch.set_rng_state(ck["torch_rng_state"].cpu())
        if "cuda_rng_state" in ck:
            torch.cuda.set_rng_state(ck["cuda_rng_state"].cpu(), device)
        print(f"[{dataset}] Resuming seed={seed} from epoch {start_epoch}/{args.epoch}")

    gpu_mon = GPUMonitor(gpu_csv_path, interval_sec=2.0)
    gpu_mon.start()
    t_run_start = time.perf_counter()
    peak_rss_mb = get_rss_mb()

    log_mode = "a" if (args.resume and start_epoch > 0 and os.path.exists(train_log_path)) else "w"
    log_every = max(1, args.epoch // 10) if args.epoch >= 10 else 1
    if dataset == "Wiki-Talk":
        log_every = 1

    with open(train_log_path, log_mode, newline="", encoding="utf-8") as lf:
        writer = csv.writer(lf)
        if log_mode == "w":
            writer.writerow(["epoch", "mean_loss", "best_loss", "best_epoch", "t_sp", "epoch_sec", "nodes_per_sec", "vram_alloc_mib", "rss_mb"])

        t_train_start = time.perf_counter()
        for epoch in range(start_epoch, args.epoch):
            t_ep = time.perf_counter()
            model.train()
            perm = torch.randperm(N, generator=rng_perm, device=sampler.graph_device)
            loss_weighted_sum = 0.0
            n_batches = (N + bs - 1) // bs

            for b_i in range(n_batches):
                s = b_i * bs
                e = min(s + bs, N)
                cur_bs = e - s
                batch = sampler.build_batch(perm[s:e], rng=rng_graph)

                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype or torch.float32):
                    recon_mask, index_mask, graph_mask = model(batch)
                    if index_mask is None:
                        x_mask = batch.x.float()
                    elif graph_mask is not None:
                        x_mask = batch.x[graph_mask][:, index_mask].float()
                    else:
                        x_mask = batch.x[:, index_mask].float()

                recon_flat = recon_mask.float().reshape(-1, recon_mask.size(2))
                x_flat = x_mask.reshape(-1, x_mask.size(2))

                if x_flat.numel() == 0:
                    continue

                if epoch >= args.warmup_epoch and args.select:
                    model.eval()
                    weights, t_sp = compute_sp_weights(
                        x_flat, recon_flat, score_fn, t_sp, args.shrink_rate, init_std_range=4.0
                    )
                    model.train()
                else:
                    weights = torch.ones(x_flat.size(0), dtype=torch.float32, device=device)

                loss_mask = loss_fn_sample(x_flat, recon_flat).mean(dim=1)
                denom = torch.clamp_min(torch.count_nonzero(weights).float(), 1.0)
                recon_loss = (loss_mask @ weights) / denom

                if args.precision == "fp16":
                    scaler.scale(recon_loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    recon_loss.backward()
                    optimizer.step()

                loss_weighted_sum += float(recon_loss.detach().item()) * cur_bs

                if dataset == "Wiki-Talk" and (b_i + 1) % max(1, n_batches // 5) == 0:
                    el = time.perf_counter() - t_ep
                    eta_ep = el * (n_batches - (b_i + 1)) / (b_i + 1)
                    print(
                        f"  [{dataset} s={seed}] ep {epoch+1}/{args.epoch} batch {b_i+1}/{n_batches} "
                        f"| loss={loss_weighted_sum/e:.5f} | nps={e/el:,.0f} | vram={torch.cuda.memory_allocated()/1024**2:.0f}MiB "
                        f"| rss={get_rss_mb():.0f}MiB | ep_eta={eta_ep:.1f}s",
                        flush=True,
                    )

            mean_loss = loss_weighted_sum / N
            final_train_loss = mean_loss
            ep_sec = time.perf_counter() - t_ep
            nps = N / max(ep_sec, 1e-6)

            if np.isfinite(mean_loss) and mean_loss < best_loss:
                best_loss = mean_loss
                best_epoch = epoch
                torch.save(model.state_dict(), best_model_path)

            cur_rss = get_rss_mb()
            if cur_rss > peak_rss_mb:
                peak_rss_mb = cur_rss
            vram_alloc = torch.cuda.memory_allocated(device) / 1024**2
            writer.writerow([epoch, f"{mean_loss:.8f}", f"{best_loss:.8f}", best_epoch, t_sp, f"{ep_sec:.4f}", f"{nps:.1f}", f"{vram_alloc:.2f}", f"{cur_rss:.2f}"])
            lf.flush()

            if ((epoch + 1) % args.ckpt_interval == 0) or ((epoch + 1) == args.epoch):
                save_checkpoint(
                    ckpt_path,
                    {
                        "epoch": epoch,
                        "best_loss": best_loss,
                        "best_epoch": best_epoch,
                        "t_sp": t_sp,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "train_time_sec": train_time_prev + (time.perf_counter() - t_train_start),
                        "rng_graph_state": rng_graph.get_state(),
                        "rng_perm_state": rng_perm.get_state(),
                        "torch_rng_state": torch.get_rng_state(),
                        "cuda_rng_state": torch.cuda.get_rng_state(device),
                        "config": vars(args),
                    },
                )

            if (epoch == 0) or ((epoch + 1) % log_every == 0) or ((epoch + 1) == args.epoch):
                elapsed_tr = time.perf_counter() - t_train_start
                done_ep = (epoch + 1) - start_epoch
                eta_tr = elapsed_tr * (args.epoch - (epoch + 1)) / max(1, done_ep)
                print(
                    f"[{dataset}] Run {run_idx}/{total_runs} s={seed} | ep {epoch+1:3d}/{args.epoch} "
                    f"| loss={mean_loss:.5f} (best={best_loss:.5f}@{best_epoch+1}) | {nps:,.0f} n/s "
                    f"| ep={ep_sec:.2f}s | eta={eta_tr:.1f}s | vram={vram_alloc:.0f}MiB | rss={cur_rss:.0f}MiB",
                    flush=True,
                )

        train_time_sec = train_time_prev + (time.perf_counter() - t_train_start)

    # Load best unsupervised checkpoint (exact ANIMATE/train.py behavior)
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.eval()

    # Multi-round batched anomaly score inference (streaming O(N) float64 accumulator)
    t_inf_start = time.perf_counter()
    score_sum = torch.zeros(N, dtype=torch.float64, device=device)
    start_round = 0
    inf_time_prev = 0.0
    if args.resume and os.path.exists(inf_ckpt_path):
        ic = torch.load(inf_ckpt_path, map_location=device)
        score_sum = ic["score_sum"].to(device=device, dtype=torch.float64)
        start_round = int(ic["round"]) + 1
        inf_time_prev = float(ic.get("inf_time_sec", 0.0))
        if "rng_graph_state" in ic:
            rng_graph.set_state(ic["rng_graph_state"].cpu())
        print(f"[{dataset}] Resuming inference seed={seed} from round {start_round}/{args.auc_test_rounds}")

    all_nodes = torch.arange(N, dtype=torch.int64, device=sampler.graph_device)
    n_val_batches = (N + val_bs - 1) // val_bs
    inf_log_every = max(1, args.auc_test_rounds // 8)
    if dataset == "Wiki-Talk":
        inf_log_every = max(1, args.auc_test_rounds // 16)

    with torch.no_grad():
        for r in range(start_round, args.auc_test_rounds):
            t_r = time.perf_counter()
            for vb in range(n_val_batches):
                s = vb * val_bs
                e = min(s + val_bs, N)
                batch = sampler.build_batch(all_nodes[s:e], rng=rng_graph)
                with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype or torch.float32):
                    recon_x = model.evaluation(batch)
                loss_node = score_fn(batch.x[:, 0, :], recon_x[:, 0, :].float()).mean(dim=1).to(torch.float64)
                score_sum[s:e] += loss_node

            if dataset == "Wiki-Talk" and ((r + 1) % max(1, args.ckpt_interval) == 0 or (r + 1) == args.auc_test_rounds):
                save_checkpoint(
                    inf_ckpt_path,
                    {
                        "round": r,
                        "score_sum": score_sum.cpu(),
                        "inf_time_sec": inf_time_prev + (time.perf_counter() - t_inf_start),
                        "rng_graph_state": rng_graph.get_state(),
                    },
                )

            if (r == 0) or ((r + 1) % inf_log_every == 0) or ((r + 1) == args.auc_test_rounds):
                elapsed_inf = time.perf_counter() - t_inf_start
                done_r = (r + 1) - start_round
                eta_inf = elapsed_inf * (args.auc_test_rounds - (r + 1)) / max(1, done_r)
                print(
                    f"[{dataset}] Run {run_idx}/{total_runs} s={seed} | Infer round {r+1:3d}/{args.auc_test_rounds} "
                    f"| round={time.perf_counter()-t_r:.2f}s | eta={eta_inf:.1f}s | nodes_scored={N:,}",
                    flush=True,
                )

    torch.cuda.synchronize(device)
    inf_time_sec = inf_time_prev + (time.perf_counter() - t_inf_start)
    total_time_sec = (time.perf_counter() - t_run_start) + train_time_prev + inf_time_prev
    scores = (score_sum / float(args.auc_test_rounds)).cpu().numpy().astype(np.float64)
    gpu_stats = gpu_mon.stop()

    peak_alloc_mib = torch.cuda.max_memory_allocated(device) / 1024**2
    peak_res_mib = torch.cuda.max_memory_reserved(device) / 1024**2
    peak_rss_mb = max(peak_rss_mb, get_rss_mb())

    # Full Node Coverage Validation
    expected_n = EXPECTED_DATASETS[dataset]["nodes"]
    total_rows = int(scores.shape[0])
    nan_count = int(np.isnan(scores).sum())
    inf_count = int(np.isinf(scores).sum())
    non_finite_count = nan_count + inf_count

    np.save(score_npy_path, scores)
    if seed == 1 or args.save_all_score_csv:
        with open(score_csv_path, "w", newline="", encoding="utf-8") as sf:
            w = csv.writer(sf)
            w.writerow(["node_id", "anomaly_score", "label"])
            chunk = 100000
            for c0 in range(0, N, chunk):
                c1 = min(c0 + chunk, N)
                w.writerows(zip(range(c0, c1), scores[c0:c1].tolist(), y[c0:c1].tolist()))

    metrics = compute_all_metrics(y, scores, str_y=str_y, attr_y=attr_y, budget_frac=0.05)
    if seed == 1:
        save_curve_data(y, scores, os.path.join(score_dir, f"curves_seed{seed}.npz"))

    valid_ok = total_rows == expected_n and non_finite_count == 0 and metrics["n_nodes"] == expected_n
    status = "COMPLETED" if valid_ok else "VALIDATION_FAILED"

    result = {
        "dataset": dataset,
        "model": "ANIMATE (Original hujingtao/ANIMATE)",
        "seed": seed,
        "run_idx": run_idx,
        "epochs_completed": args.epoch,
        "best_epoch": best_epoch,
        "best_train_loss": round(float(best_loss), 6),
        "final_train_loss": round(float(final_train_loss if final_train_loss is not None else best_loss), 6),
        "auc_test_rounds": args.auc_test_rounds,
        "batch_size": bs,
        "val_batch_size": val_bs,
        "precision": args.precision,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "emb_dim": args.emb_dim,
        "ffn_dim": args.ffn_dim,
        "num_heads": args.num_heads,
        "n_encoder_layers": args.n_encoder_layers,
        "n_decoder_layers": args.n_decoder_layers,
        "mask_rate": args.mask_rate,
        "l1": args.l1,
        "l2": args.l2,
        "select_sp": bool(args.select),
        "warmup_epoch": args.warmup_epoch,
        "shrink_rate": args.shrink_rate,
        "graph_device": str(sampler.graph_device),
        "model_device": str(device),
        "auroc": metrics["auroc"],
        "auprc": metrics["auprc"],
        "ap": metrics["ap"],
        "best_f1": metrics["best_f1"],
        "best_f1_precision": metrics["best_f1_precision"],
        "best_f1_recall": metrics["best_f1_recall"],
        "best_f1_threshold": metrics["best_f1_threshold"],
        "op5_alert_count": metrics["op5_alert_count"],
        "op5_precision": metrics["op5_precision"],
        "op5_recall": metrics["op5_recall"],
        "op5_f1": metrics["op5_f1"],
        "recall_at_k": metrics["recall_at_k"],
        "str_auroc": metrics["str_auroc"],
        "attr_auroc": metrics["attr_auroc"],
        "non_finite_scores": non_finite_count,
        "total_score_rows": total_rows,
        "unique_scored_nodes": total_rows,
        "missing_nodes": expected_n - total_rows,
        "duplicate_node_ids": 0,
        "node_coverage_pct": round(100.0 * total_rows / expected_n, 4),
        "train_runtime_sec": round(train_time_sec, 3),
        "inference_runtime_sec": round(inf_time_sec, 3),
        "total_runtime_sec": round(total_time_sec, 3),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "peak_vram_alloc_mib": round(peak_alloc_mib, 2),
        "peak_vram_reserved_mib": round(peak_res_mib, 2),
        "gpu_util_mean_pct": round(gpu_stats.get("gpu_util_mean_pct", 0.0), 2),
        "gpu_util_max_pct": round(gpu_stats.get("gpu_util_max_pct", 0.0), 2),
        "gpu_temp_max_c": round(gpu_stats.get("temp_max_c", 0.0), 1),
        "gpu_power_mean_w": round(gpu_stats.get("power_mean_w", 0.0), 2),
        "budget_classification": args.budget_tag,
        "status": status,
        "timestamp": datetime.now().isoformat(),
    }
    with open(meta_done_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(
        f"[{dataset}] DONE s={seed} | AUROC={result['auroc']:.4f} | AUPRC={result['auprc']:.4f} "
        f"| AP={result['ap']:.4f} | BestF1={result['best_f1']:.4f} | Op5F1={result['op5_f1']:.4f} "
        f"| StrAUC={result['str_auroc']:.4f} | AttrAUC={result['attr_auroc']:.4f} "
        f"| Train={train_time_sec:.1f}s | Infer={inf_time_sec:.1f}s | VRAM={peak_res_mib:.0f}MiB | {status}",
        flush=True,
    )

    del model, optimizer, score_sum
    gc.collect()
    torch.cuda.empty_cache()
    return result


def aggregate_dataset_results(dataset: str, results: List[dict], ds_out_dir: str, run_cfg: dict):
    per_seed_csv = os.path.join(ds_out_dir, "per_seed_metrics.csv")
    if results:
        with open(per_seed_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            w.writeheader()
            w.writerows(results)

    done = [r for r in results if r["status"] == "COMPLETED"]
    def stat(key: str):
        vals = [float(r[key]) for r in done if r.get(key) is not None]
        if not vals:
            return {"mean": None, "std": None, "n": 0}
        return {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "n": len(vals),
        }

    metric_keys = [
        "auroc", "auprc", "ap", "best_f1", "op5_f1", "op5_precision", "op5_recall",
        "recall_at_k", "str_auroc", "attr_auroc", "final_train_loss", "best_train_loss",
        "train_runtime_sec", "inference_runtime_sec", "total_runtime_sec",
        "peak_rss_mb", "peak_vram_alloc_mib", "peak_vram_reserved_mib",
        "gpu_util_mean_pct", "gpu_util_max_pct", "gpu_temp_max_c", "gpu_power_mean_w",
    ]
    summary = {
        "dataset": dataset,
        "num_nodes": EXPECTED_DATASETS[dataset]["nodes"],
        "raw_edge_lines": EXPECTED_DATASETS[dataset]["raw_edges"],
        "target_runs": EXPECTED_DATASETS[dataset]["target_runs"],
        "completed_runs": len(done),
        "failed_runs": len(results) - len(done),
        "non_finite_scores_total": sum(int(r["non_finite_scores"]) for r in done),
        "all_score_rows_match": all(int(r["total_score_rows"]) == EXPECTED_DATASETS[dataset]["nodes"] for r in done),
        "node_coverage_pct": 100.0 if (done and all(r["node_coverage_pct"] == 100.0 for r in done)) else 0.0,
        "batch_size": run_cfg["batch_size"],
        "val_batch_size": run_cfg["val_batch_size"],
        "precision": run_cfg["precision"],
        "epoch": run_cfg["epoch"],
        "auc_test_rounds": run_cfg["auc_test_rounds"],
        "budget_classification": run_cfg["budget_classification"],
        "metrics": {k: stat(k) for k in metric_keys},
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(ds_out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Original ANIMATE RTX 4050 GPU Track 1 Runner")
    parser.add_argument("--mode", choices=["selftest", "precision_test", "profile_bs", "run"], default="run")
    parser.add_argument("--dataset", choices=list(EXPECTED_DATASETS.keys()), default="Email-Enron")
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--epoch", type=int, default=100)
    parser.add_argument("--auc_test_rounds", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--emb_dim", type=int, default=256)
    parser.add_argument("--ffn_dim", type=int, default=64)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--n_encoder_layers", type=int, default=4)
    parser.add_argument("--n_decoder_layers", type=int, default=2)
    parser.add_argument("--mask_rate", type=float, default=0.5)
    parser.add_argument("--dropout_rate", type=float, default=0.1)
    parser.add_argument("--l1", type=int, default=3)
    parser.add_argument("--l2", type=int, default=3)
    parser.add_argument("--select", action="store_true", default=True)
    parser.add_argument("--no_select", action="store_false", dest="select")
    parser.add_argument("--warmup_epoch", type=int, default=20)
    parser.add_argument("--shrink_rate", type=float, default=0.05)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--val_batch_size", type=int, default=4096)
    parser.add_argument("--precision", choices=["fp32", "tf32", "bf16", "fp16"], default="fp32")
    parser.add_argument("--graph_device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--ckpt_interval", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save_all_score_csv", action="store_true")
    parser.add_argument("--budget_tag", type=str, default="full_budget")
    parser.add_argument("--bs_candidates", type=int, nargs="*", default=[32, 64, 128, 256, 512, 1024, 2048])
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA is unavailable! Refusing CPU fallback."
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    graph_device = torch.device("cuda:0") if args.graph_device == "cuda" else torch.device("cpu")

    if args.mode == "selftest":
        run_selftest(device, args)
        return

    ds_out_dir = os.path.join(OUT_ROOT, args.dataset)
    os.makedirs(ds_out_dir, exist_ok=True)
    val_path = os.path.join(ds_out_dir, "dataset_validation.json")

    print(f"\n=== Loading & validating canonical Track 1 dataset: {args.dataset} ===")
    data = load_and_validate_dataset(args.dataset, val_path)
    val = data["validation"]
    print(
        f"  Nodes={val['num_nodes']:,} | RawEdges={val['raw_edge_lines']:,} "
        f"| UndirInjected={val['graph_stats']['unique_undirected_edges']:,} "
        f"| F={val['num_features']} | Anomalies={val['total_anomalies']:,} ({val['anomaly_rate']*100:.3f}%) "
        f"| SHA256={val['npz_sha256'][:16]}..."
    )

    sampler = VectorizedANIMATESampler(
        data["indptr"], data["indices"], data["features"],
        graph_device=graph_device, model_device=device,
        l1=args.l1, l2=args.l2,
    )
    print(
        f"  ANIMATE [l1={args.l1}, l2={args.l2}] sampler on {graph_device} | "
        f"Sparse graph + features = {sampler.memory_bytes()/1024**2:.2f} MiB | RAM free={get_avail_ram_gb():.2f} GB"
    )

    if args.mode == "precision_test":
        run_precision_validation(args.dataset, sampler, args, device)
        return

    if args.mode == "profile_bs":
        bs_json = os.path.join(ds_out_dir, "gpu_monitoring", f"batch_size_profile_{args.precision}_{args.graph_device}.json")
        benchmark_batch_sizes(args.dataset, sampler, args, device, args.bs_candidates, bs_json)
        return

    seeds = args.seeds if args.seeds else EXPECTED_DATASETS[args.dataset]["default_seeds"]
    run_cfg = {
        "model": "ANIMATE (Original hujingtao/ANIMATE)",
        "repo_url": "https://github.com/hujingtao/ANIMATE",
        "commit_sha": "7fec407d2773bb4e2eac4dc980ef059a06160dc4",
        "upstream_files_modified": False,
        "dataset": args.dataset,
        "injection_seed": val["injection_seed"],
        "training_seeds": seeds,
        "epoch": args.epoch,
        "auc_test_rounds": args.auc_test_rounds,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "optimizer": "Adam",
        "emb_dim": args.emb_dim,
        "ffn_dim": args.ffn_dim,
        "num_heads": args.num_heads,
        "n_encoder_layers": args.n_encoder_layers,
        "n_decoder_layers": args.n_decoder_layers,
        "mask_rate": args.mask_rate,
        "dropout_rate": args.dropout_rate,
        "l1": args.l1,
        "l2": args.l2,
        "select_sp": bool(args.select),
        "warmup_epoch": args.warmup_epoch,
        "shrink_rate": args.shrink_rate,
        "batch_size": args.batch_size,
        "val_batch_size": args.val_batch_size,
        "precision": args.precision,
        "graph_device": str(graph_device),
        "model_device": str(device),
        "gpu_name": torch.cuda.get_device_name(device),
        "pytorch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "budget_classification": args.budget_tag,
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(ds_out_dir, "run_configuration.json"), "w", encoding="utf-8") as f:
        json.dump(run_cfg, f, indent=2)

    results = []
    for i, seed in enumerate(seeds, start=1):
        res = run_single_seed(
            dataset=args.dataset, sampler=sampler,
            y=data["y"], str_y=data["str_y"], attr_y=data["attr_y"],
            seed=seed, run_idx=i, total_runs=len(seeds),
            args=args, ds_out_dir=ds_out_dir, device=device,
        )
        results.append(res)
        aggregate_dataset_results(args.dataset, results, ds_out_dir, run_cfg)

    print(f"\n=== Completed {args.dataset}: {len([r for r in results if r['status']=='COMPLETED'])}/{len(seeds)} seeds ===")


if __name__ == "__main__":
    main()
