"""
Original CoLA (TrustAGI-Lab/CoLA, TNNLS 2021) — GPU-Accelerated Track 1 Benchmark Runner.

Strict Fidelity Guarantees:
  1. Imports the UNTOUCHED upstream `Model` directly from `CoLA/model.py`
     (commit c2b5273fe6368509dfc558a485764003f5f18ca3). Zero upstream files modified.
  2. Preserves exact original architecture (`GCN` with PReLU + `AvgReadout` + bilinear
     `Discriminator` including exact upstream negative shift `c_mi[-2:-1, :]`),
     contrastive loss (`BCEWithLogitsLoss(reduction='none', pos_weight=[negsamp_ratio])`),
     unsupervised best-loss checkpointing, and multi-round anomaly score
     `-(sigmoid(pos) - sigmoid(neg))`.
  3. Zero dense N x N adjacency matrix construction anywhere. Uses exact sorted CSR
     vectorized RWR subgraph sampling and exact normalized subgraph adjacency gathering
     `adj_norm = D^{-1/2} A D^{-1/2} + I`.
  4. Ground-truth anomaly labels (`y`, `str_y`, `attr_y`) are NEVER passed to training,
     model selection, early stopping, or score calibration — strictly post-hoc evaluation.
  5. Complete node coverage validation, incremental checkpointing with RNG state resume,
     live NVIDIA GPU monitoring, and non-destructive output structure under `results/CoLA/`.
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
import torch
import torch.nn as nn

WORKSPACE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
COLA_REPO = os.path.join(WORKSPACE, "CoLA")
TRACK1_DIR = os.path.join(WORKSPACE, "Experimental_Results", "processed_datasets", "track1_adapted")
EVAL_DIR = os.path.join(WORKSPACE, "Experimental_Results", "configurations")
OUT_ROOT = os.path.join(WORKSPACE, "results", "CoLA")

sys.path.insert(0, COLA_REPO)
sys.path.insert(0, EVAL_DIR)
sys.path.insert(0, os.path.dirname(__file__))

from model import Model  # noqa: E402  (UNTOUCHED upstream CoLA/model.py)
from evaluate_metrics import compute_all_metrics, save_curve_data  # noqa: E402
from cola_sampler import (  # noqa: E402
    TorchCSRCoLASampler,
    build_symmetric_csr,
    make_scipy_adj_norm,
)

# Canonical Track 1 expectations
EXPECTED_DATASETS = {
    "Email-Enron": {"nodes": 36692, "raw_edges": 367662, "target_runs": 15, "default_seeds": list(range(1, 16))},
    "BlogCatalog": {"nodes": 88784, "raw_edges": 4186390, "target_runs": 5, "default_seeds": list(range(1, 6))},
    "Epinions": {"nodes": 131828, "raw_edges": 841372, "target_runs": 5, "default_seeds": list(range(1, 6))},
    "Wiki-Talk": {"nodes": 2394385, "raw_edges": 5021410, "target_runs": 1, "default_seeds": [1]},
}


# ---------------------------------------------------------------------------
# Utilities: hashing, seeding, GPU monitoring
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


class GPUMonitor:
    """Background nvidia-smi sampler logging utilization, VRAM, temperature, and power."""

    def __init__(self, csv_path: str, interval_sec: float = 1.0):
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
                    "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,clocks.sm",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3.0,
            ).strip()
            if not out:
                return None
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            return {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "gpu_util_pct": float(parts[0]) if parts[0] not in ("N/A", "") else 0.0,
                "mem_util_pct": float(parts[1]) if parts[1] not in ("N/A", "") else 0.0,
                "mem_used_mib": float(parts[2]) if parts[2] not in ("N/A", "") else 0.0,
                "mem_total_mib": float(parts[3]) if parts[3] not in ("N/A", "") else 0.0,
                "temp_c": float(parts[4]) if parts[4] not in ("N/A", "") else 0.0,
                "power_w": float(parts[5]) if parts[5] not in ("N/A", "") else 0.0,
                "clock_sm_mhz": float(parts[6]) if parts[6] not in ("N/A", "") else 0.0,
            }
        except Exception:
            return None

    def _run(self):
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        fields = [
            "timestamp",
            "gpu_util_pct",
            "mem_util_pct",
            "mem_used_mib",
            "mem_total_mib",
            "temp_c",
            "power_w",
            "clock_sm_mhz",
        ]
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            while not self._stop.is_set():
                rec = self._poll_once()
                if rec is not None:
                    self.samples.append(rec)
                    writer.writerow(rec)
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
        utils = [s["gpu_util_pct"] for s in self.samples]
        mems = [s["mem_used_mib"] for s in self.samples]
        temps = [s["temp_c"] for s in self.samples]
        pwrs = [s["power_w"] for s in self.samples]
        return {
            "samples": len(self.samples),
            "gpu_util_mean_pct": float(np.mean(utils)),
            "gpu_util_max_pct": float(np.max(utils)),
            "vram_used_mean_mib": float(np.mean(mems)),
            "vram_used_max_mib": float(np.max(mems)),
            "temp_mean_c": float(np.mean(temps)),
            "temp_max_c": float(np.max(temps)),
            "power_mean_w": float(np.mean(pwrs)),
            "power_max_w": float(np.max(pwrs)),
        }


# ---------------------------------------------------------------------------
# Feature preprocessing & Dataset validation
# ---------------------------------------------------------------------------

def preprocess_features_cola(features: np.ndarray):
    """
    Match CoLA/utils.py:preprocess_features for non-negative features (row-sum norm).
    For Track 1 z-score standardized features (containing negative entries), preserve
    exact z-score scaling to avoid canceling +/- sums and exploding denominators.
    """
    X = np.asarray(features, dtype=np.float32)
    if np.all(X >= 0):
        rowsum = X.sum(axis=1)
        inv = np.zeros_like(rowsum, dtype=np.float32)
        nz = rowsum != 0
        inv[nz] = 1.0 / rowsum[nz]
        return (X * inv[:, None]).astype(np.float32), "row_sum_normalized"
    return np.ascontiguousarray(X, dtype=np.float32), "zscore_preserved_signed_features"


def load_and_validate_dataset(dataset: str, validation_out: str) -> dict:
    npz_path = os.path.join(TRACK1_DIR, f"{dataset}_injected.npz")
    meta_path = os.path.join(TRACK1_DIR, f"{dataset}_meta.json")
    assert os.path.exists(npz_path), f"Missing canonical NPZ: {npz_path}"
    assert os.path.exists(meta_path), f"Missing canonical meta: {meta_path}"

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    npz_sha = sha256_file(npz_path)
    d = np.load(npz_path)
    keys = list(d.keys())
    num_nodes = int(d["num_nodes"])
    edge_u = d["edge_u"]
    edge_v = d["edge_v"]
    features_raw = d["features"]
    y = d["y"].astype(np.int64)
    str_y = d["str_y"].astype(np.int64) if "str_y" in d else None
    attr_y = d["attr_y"].astype(np.int64) if "attr_y" in d else None

    expected_n = EXPECTED_DATASETS[dataset]["nodes"]
    assert num_nodes == expected_n, f"{dataset}: num_nodes {num_nodes} != {expected_n}"
    assert num_nodes == int(meta["num_nodes"]), f"{dataset}: meta mismatch"
    assert features_raw.shape[0] == num_nodes, f"{dataset}: feature rows mismatch"
    assert y.shape[0] == num_nodes, f"{dataset}: label rows mismatch"
    assert np.isfinite(features_raw).all(), f"{dataset}: non-finite features found"

    n_ano = int(np.sum(y))
    n_str = int(np.sum(str_y)) if str_y is not None else None
    n_attr = int(np.sum(attr_y)) if attr_y is not None else None
    assert n_ano == int(meta["injection"]["total_anomalies"]), f"{dataset}: anomaly count mismatch"

    features, feat_mode = preprocess_features_cola(features_raw)
    neg_pct = float(np.mean(features < 0) * 100.0)
    indptr, indices, d_inv_sqrt, graph_stats = build_symmetric_csr(num_nodes, edge_u, edge_v)

    val_report = {
        "dataset": dataset,
        "npz_path": npz_path,
        "npz_sha256": npz_sha,
        "npz_keys": keys,
        "num_nodes": num_nodes,
        "raw_edge_lines": EXPECTED_DATASETS[dataset]["raw_edges"],
        "num_features": int(features.shape[1]),
        "feature_names": meta.get("feature_names", []),
        "feature_preprocessing": feat_mode,
        "negative_feature_entries_pct": round(neg_pct, 2),
        "signed_features_included": bool(meta.get("signed_features_included", False)),
        "injection_seed": int(meta["injection"]["injection_seed"]),
        "clique_size_m": int(meta["injection"]["clique_size_m"]),
        "num_candidates_k": int(meta["injection"]["num_candidates_k"]),
        "total_anomalies": n_ano,
        "num_structural_anomalies": n_str,
        "num_contextual_anomalies": n_attr,
        "anomaly_rate": round(n_ano / num_nodes, 6),
        "node_id_mapping": "0..N-1 contiguous integer IDs matching canonical Track 1 NPZ",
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
        "d_inv_sqrt": d_inv_sqrt,
        "features": features,
        "y": y,
        "str_y": str_y,
        "attr_y": attr_y,
    }


# ---------------------------------------------------------------------------
# Batching helper (prevents singleton batch size == 1 crash in CoLA Discriminator)
# ---------------------------------------------------------------------------

def make_batch_slices(num_nodes: int, batch_size: int) -> List[tuple]:
    """Return list of (start, end) slices covering [0, num_nodes) with every batch size >= 2."""
    slices = []
    start = 0
    while start < num_nodes:
        end = min(start + batch_size, num_nodes)
        if num_nodes - end == 1:
            # Merge the final singleton node into this batch so Discriminator shift is valid
            end = num_nodes
        slices.append((start, end))
        start = end
    return slices


# ---------------------------------------------------------------------------
# Self-test: verify exact mathematical equivalence vs original CoLA logic
# ---------------------------------------------------------------------------

def run_selftest(device: torch.device):
    print("=== CoLA GPU Equivalence & Device Self-Test ===")
    assert torch.cuda.is_available(), "CUDA is NOT available!"
    print(f"PyTorch: {torch.__version__} | CUDA: {torch.version.cuda} | Device: {torch.cuda.get_device_name(0)}")

    data = load_and_validate_dataset(
        "Email-Enron",
        os.path.join(OUT_ROOT, "logs", "selftest_email_enron_validation.json"),
    )
    indptr, indices, d_inv_sqrt = data["indptr"], data["indices"], data["d_inv_sqrt"]
    features = data["features"]
    N, F = features.shape
    S = 4

    # Compare vectorized GPU CSR batch builder against exact scipy sparse slicing
    adj_norm_sp = make_scipy_adj_norm(N, indptr, indices, d_inv_sqrt)
    sampler_gpu = TorchCSRCoLASampler(indptr, indices, d_inv_sqrt, features, device, device, subgraph_size=S)
    sampler_cpu = TorchCSRCoLASampler(indptr, indices, d_inv_sqrt, features, torch.device("cpu"), device, subgraph_size=S)

    rng_g = torch.Generator(device=device).manual_seed(42)
    test_seeds = torch.arange(0, 64, dtype=torch.int64, device=device)
    # Include the highest-degree node and several random nodes
    deg = indptr[1:] - indptr[:-1]
    top_hub = int(np.argmax(deg))
    test_seeds[-1] = top_hub
    subv = sampler_gpu.sample_rwr_batch(test_seeds, rng=rng_g)
    assert subv.shape == (64, S)
    assert torch.all(subv[:, -1] == test_seeds), "Anchor node not placed at last index!"

    bf_gpu, ba_gpu = sampler_gpu.build_batch(subv)
    assert bf_gpu.device.type == "cuda" and ba_gpu.device.type == "cuda"

    subv_np = subv.cpu().numpy()
    ba_ref = np.zeros((64, S + 1, S + 1), dtype=np.float32)
    bf_ref = np.zeros((64, S + 1, F), dtype=np.float32)
    for b in range(64):
        idx = subv_np[b]
        ba_ref[b, :S, :S] = adj_norm_sp[idx][:, idx].toarray()
        ba_ref[b, S, S] = 1.0
        raw_f = features[idx]
        bf_ref[b, : S - 1, :] = raw_f[: S - 1, :]
        bf_ref[b, S, :] = raw_f[S - 1, :]

    max_ba_diff = float(np.max(np.abs(ba_gpu.cpu().numpy() - ba_ref)))
    max_bf_diff = float(np.max(np.abs(bf_gpu.cpu().numpy() - bf_ref)))
    print(f"Batch adjacency max |diff| vs scipy CSR: {max_ba_diff:.3e}")
    print(f"Batch feature   max |diff| vs numpy ref: {max_bf_diff:.3e}")
    assert max_ba_diff < 1e-6, f"ba mismatch: {max_ba_diff}"
    assert max_bf_diff < 1e-6, f"bf mismatch: {max_bf_diff}"

    # Verify CPU-resident sampler produces identical batch tensors on GPU
    bf_c, ba_c = sampler_cpu.build_batch(subv.cpu())
    assert bf_c.device.type == "cuda" and ba_c.device.type == "cuda"
    assert float(torch.max(torch.abs(ba_c - ba_gpu)).item()) < 1e-7
    assert float(torch.max(torch.abs(bf_c - bf_gpu)).item()) < 1e-7

    # Verify untouched CoLA Model forward/loss/backward on GPU
    seed_everything(1)
    model = Model(F, 64, "prelu", 1, "avg").to(device)
    param_devices = {str(p.device) for p in model.parameters()}
    print(f"Model parameter devices: {param_devices}")
    assert param_devices == {"cuda:0"}

    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=0.0)
    b_xent = nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor([1.0], device=device))
    lbl = torch.unsqueeze(torch.cat((torch.ones(64, device=device), torch.zeros(64, device=device))), 1)

    opt.zero_grad()
    logits = model(bf_gpu, ba_gpu)
    assert logits.device.type == "cuda" and logits.shape == (128, 1)
    loss_all = b_xent(logits, lbl)
    loss = torch.mean(loss_all)
    loss.backward()
    opt.step()
    print(f"Forward/backward OK | Loss: {loss.item():.6f} | Alloc VRAM: {torch.cuda.memory_allocated()/1024**2:.2f} MiB | Reserved: {torch.cuda.memory_reserved()/1024**2:.2f} MiB")

    # Verify exact match with CPU execution of untouched CoLA model on identical inputs
    seed_everything(1)
    model_cpu = Model(F, 64, "prelu", 1, "avg")
    logits_cpu = model_cpu(bf_gpu.cpu(), ba_gpu.cpu())
    max_logit_diff = float(torch.max(torch.abs(logits.detach().cpu() - logits_cpu.detach())).item())
    print(f"GPU vs CPU Model logits max |diff|: {max_logit_diff:.3e}")
    assert max_logit_diff < 1e-5, f"Model GPU vs CPU mismatch: {max_logit_diff}"

    # Verify singleton-free batching on all 4 canonical sizes
    for ds, info in EXPECTED_DATASETS.items():
        for bs in [64, 128, 256, 300, 512, 1024, 2048]:
            sl = make_batch_slices(info["nodes"], bs)
            assert sum(e - s for s, e in sl) == info["nodes"]
            assert min(e - s for s, e in sl) >= 2
    print("Batch slicing validation OK (zero dropped nodes, zero singleton batches).")

    # Verify GPU RWR sampling leaves zero -1 entries and covers all anchor nodes
    all_seeds = torch.arange(0, N, dtype=torch.int64, device=device)
    subv_all = sampler_gpu.sample_rwr_batch(all_seeds, rng=rng_g)
    assert int((subv_all < 0).sum().item()) == 0
    assert torch.all(subv_all[:, -1] == all_seeds)
    print(f"Full Email-Enron GPU RWR check OK ({N} nodes, shape={tuple(subv_all.shape)}).")
    print("SELF-TEST PASSED 100%.")


# ---------------------------------------------------------------------------
# Adaptive batch size profiler
# ---------------------------------------------------------------------------

def benchmark_batch_sizes(
    dataset: str,
    sampler: TorchCSRCoLASampler,
    device: torch.device,
    candidates: List[int],
    subgraph_size: int = 4,
    embedding_dim: int = 64,
    negsamp_ratio: int = 1,
    readout: str = "avg",
    sample_chunk: int = 131072,
    out_json: Optional[str] = None,
) -> dict:
    """Measure throughput (with chunked RWR sampling + GPU train) and peak VRAM across candidate batch sizes."""
    N = sampler.num_nodes
    F = sampler.ft_size
    total_vram_mib = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 2)
    headroom_limit_mib = total_vram_mib * 0.85  # keep >= 15% headroom

    # Sample one fixed chunk to simulate real chunked epoch sampling cost accurately
    chunk_n = min(N, sample_chunk)
    rng_s = torch.Generator(device=sampler.graph_device).manual_seed(999)
    bench_seeds = torch.randperm(N, generator=rng_s, device=sampler.graph_device)[:chunk_n]
    _ = sampler.sample_rwr_batch(bench_seeds[:min(4096, chunk_n)], rng=rng_s)
    torch.cuda.synchronize(device)
    t_s0 = time.perf_counter()
    subv_chunk = sampler.sample_rwr_batch(bench_seeds, rng=rng_s)
    torch.cuda.synchronize(device)
    sample_sec_per_chunk = time.perf_counter() - t_s0
    sample_rate = chunk_n / sample_sec_per_chunk

    results = []
    print(f"\n--- Adaptive GPU Batch Size Benchmark: {dataset} (VRAM total={total_vram_mib:.0f} MiB, target<={headroom_limit_mib:.0f} MiB) ---")
    print(f"  Chunked RWR sampling ({chunk_n:,} nodes): {sample_sec_per_chunk:.4f}s ({sample_rate:,.0f} nodes/s)")
    for bs in candidates:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            model = Model(F, embedding_dim, "prelu", negsamp_ratio, readout).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=0.0)
            b_xent = nn.BCEWithLogitsLoss(
                reduction="none", pos_weight=torch.tensor([float(negsamp_ratio)], device=device)
            )
            lbl = torch.unsqueeze(
                torch.cat((torch.ones(bs, device=device), torch.zeros(bs * negsamp_ratio, device=device))), 1
            )
            n_iters = min(60, max(10, chunk_n // bs))
            # Warmup 2 iters
            for w in range(2):
                bf, ba = sampler.build_batch(subv_chunk[0:bs])
                opt.zero_grad(set_to_none=True)
                loss = torch.mean(b_xent(model(bf, ba), lbl))
                loss.backward()
                opt.step()
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for it in range(n_iters):
                s0 = (it * bs) % (chunk_n - bs)
                bf, ba = sampler.build_batch(subv_chunk[s0:s0 + bs])
                opt.zero_grad(set_to_none=True)
                logits = model(bf, ba)
                loss = torch.mean(b_xent(logits, lbl))
                loss.backward()
                opt.step()
            torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
            train_rate = (n_iters * bs) / dt
            est_epoch_sec = (N / sample_rate) + (N / train_rate)
            total_rate = N / est_epoch_sec
            peak_alloc = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
            peak_res = torch.cuda.max_memory_reserved(device) / (1024.0 ** 2)
            rec = {
                "batch_size": bs,
                "status": "OK" if peak_res <= headroom_limit_mib else "HIGH_VRAM",
                "train_nodes_per_sec": round(train_rate, 1),
                "sample_nodes_per_sec": round(sample_rate, 1),
                "nodes_per_sec": round(total_rate, 1),
                "est_epoch_sec": round(est_epoch_sec, 4),
                "peak_alloc_mib": round(peak_alloc, 2),
                "peak_reserved_mib": round(peak_res, 2),
            }
            print(
                f"  bs={bs:4d} | total={total_rate:9.0f} nodes/s (train={train_rate:9.0f}) | est_epoch={est_epoch_sec:6.3f}s | "
                f"peak_alloc={peak_alloc:6.1f} MiB | peak_res={peak_res:6.1f} MiB | {rec['status']}"
            )
            results.append(rec)
            del model, opt, b_xent, lbl
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                results.append({"batch_size": bs, "status": "OOM", "error": str(e)[:200]})
                print(f"  bs={bs:4d} | OOM!")
                torch.cuda.empty_cache()
            else:
                raise

    ok = [r for r in results if r["status"] == "OK"]
    best = max(ok, key=lambda r: r["nodes_per_sec"]) if ok else None
    summary = {
        "dataset": dataset,
        "graph_device": str(sampler.graph_device),
        "sample_chunk": chunk_n,
        "total_vram_mib": round(total_vram_mib, 2),
        "headroom_limit_mib": round(headroom_limit_mib, 2),
        "candidates": results,
        "selected_batch_size": best["batch_size"] if best else None,
        "selected_nodes_per_sec": best["nodes_per_sec"] if best else None,
    }
    if out_json:
        os.makedirs(os.path.dirname(out_json), exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    return summary


# ---------------------------------------------------------------------------
# Single-seed training + multi-round inference + full validation
# ---------------------------------------------------------------------------

def save_checkpoint(path: str, state: dict):
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def run_single_seed(
    dataset: str,
    sampler: TorchCSRCoLASampler,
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

    N = sampler.num_nodes
    F = sampler.ft_size
    bs = args.batch_size
    ckpt_path = os.path.join(ckpt_dir, f"seed_{seed}_ckpt.pt")
    best_model_path = os.path.join(ckpt_dir, f"seed_{seed}_best_model.pt")
    train_log_path = os.path.join(log_dir, f"seed_{seed}_train.csv")
    gpu_csv_path = os.path.join(mon_dir, f"seed_{seed}_gpu.csv")
    score_csv_path = os.path.join(score_dir, f"seed_{seed}_scores.csv")
    score_npy_path = os.path.join(score_dir, f"seed_{seed}_scores.npy")
    meta_done_path = os.path.join(log_dir, f"seed_{seed}_done.json")

    if args.resume and os.path.exists(meta_done_path):
        print(f"[{dataset}] Run {run_idx}/{total_runs} (seed={seed}) already completed — skipping.")
        with open(meta_done_path, "r", encoding="utf-8") as f:
            return json.load(f)

    seed_everything(seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model = Model(F, args.embedding_dim, "prelu", args.negsamp_ratio, args.readout).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    b_xent = nn.BCEWithLogitsLoss(
        reduction="none", pos_weight=torch.tensor([float(args.negsamp_ratio)], device=device)
    )
    rng_graph = torch.Generator(device=sampler.graph_device).manual_seed(seed)
    rng_perm = torch.Generator(device=sampler.graph_device).manual_seed(seed + 100000)

    # Device verification (first run assertion)
    assert all(p.is_cuda for p in model.parameters()), "Model parameters must reside on CUDA!"

    start_epoch = 0
    best_loss = 1e18
    best_epoch = 0
    train_time_prev = 0.0
    final_train_loss = None

    if args.resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimiser.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_loss = float(ckpt["best_loss"])
        best_epoch = int(ckpt["best_epoch"])
        train_time_prev = float(ckpt.get("train_time_sec", 0.0))
        if "rng_graph_state" in ckpt:
            rng_graph.set_state(ckpt["rng_graph_state"].cpu())
        if "rng_perm_state" in ckpt:
            rng_perm.set_state(ckpt["rng_perm_state"].cpu())
        if "torch_rng_state" in ckpt:
            torch.set_rng_state(ckpt["torch_rng_state"].cpu())
        if "cuda_rng_state" in ckpt:
            torch.cuda.set_rng_state(ckpt["cuda_rng_state"].cpu(), device)
        print(f"[{dataset}] Resuming seed={seed} from epoch {start_epoch}/{args.num_epoch} (best_loss={best_loss:.6f} @ ep {best_epoch})")

    # Pre-cache label tensors per distinct batch size (avoids repeated alloc)
    lbl_cache: Dict[int, torch.Tensor] = {}

    def get_lbl(cur_bs: int) -> torch.Tensor:
        if cur_bs not in lbl_cache:
            lbl_cache[cur_bs] = torch.unsqueeze(
                torch.cat((
                    torch.ones(cur_bs, device=device),
                    torch.zeros(cur_bs * args.negsamp_ratio, device=device),
                )),
                1,
            )
        return lbl_cache[cur_bs]

    gpu_mon = GPUMonitor(gpu_csv_path, interval_sec=1.0)
    gpu_mon.start()
    t_run_start = time.perf_counter()
    peak_rss_mb = get_rss_mb()

    # Open training CSV log
    log_mode = "a" if (args.resume and start_epoch > 0 and os.path.exists(train_log_path)) else "w"
    slices = make_batch_slices(N, bs)
    num_batches = len(slices)
    sample_chunk = args.sample_chunk

    log_every = max(1, args.num_epoch // 10) if args.num_epoch >= 10 else 1
    if dataset == "Wiki-Talk":
        log_every = 1

    with open(train_log_path, log_mode, newline="", encoding="utf-8") as lf:
        writer = csv.writer(lf)
        if log_mode == "w":
            writer.writerow(["epoch", "mean_loss", "best_loss", "best_epoch", "epoch_sec", "vram_alloc_mib", "rss_mb"])

        t_train_start = time.perf_counter()
        for epoch in range(start_epoch, args.num_epoch):
            t_ep = time.perf_counter()
            model.train()
            perm = torch.randperm(N, generator=rng_perm, device=sampler.graph_device)
            loss_weighted_sum = 0.0

            # Sample RWR subgraphs in large chunks (full epoch in 1 shot for Enron/BlogCatalog/Epinions;
            # chunked for Wiki-Talk to stay well within VRAM headroom)
            chunk_start = -1
            chunk_end = -1
            subv_chunk = None

            for b_i, (s, e) in enumerate(slices):
                if s >= chunk_end or subv_chunk is None:
                    chunk_start = s
                    chunk_end = min(s + sample_chunk, N)
                    if N - chunk_end == 1:
                        chunk_end = N
                    subv_chunk = sampler.sample_rwr_batch(perm[chunk_start:chunk_end], rng=rng_graph)

                cur_bs = e - s
                subv = subv_chunk[s - chunk_start: e - chunk_start]
                bf, ba = sampler.build_batch(subv)
                lbl = get_lbl(cur_bs)

                optimiser.zero_grad(set_to_none=True)
                logits = model(bf, ba)
                loss_all = b_xent(logits, lbl)
                loss = torch.mean(loss_all)
                loss.backward()
                optimiser.step()

                loss_weighted_sum += float(loss.detach().item()) * cur_bs

                if dataset == "Wiki-Talk" and (b_i + 1) % max(1, num_batches // 5) == 0:
                    el = time.perf_counter() - t_ep
                    eta_ep = el * (num_batches - (b_i + 1)) / (b_i + 1)
                    print(
                        f"  [{dataset} s={seed}] ep {epoch+1}/{args.num_epoch} batch {b_i+1}/{num_batches} "
                        f"| loss={loss_weighted_sum/e:.5f} | vram={torch.cuda.memory_allocated()/1024**2:.0f} MiB "
                        f"| rss={get_rss_mb():.0f} MiB | ep_eta={eta_ep:.1f}s",
                        flush=True,
                    )

            mean_loss = loss_weighted_sum / N
            final_train_loss = mean_loss
            ep_sec = time.perf_counter() - t_ep

            if mean_loss < best_loss:
                best_loss = mean_loss
                best_epoch = epoch
                torch.save(model.state_dict(), best_model_path)

            cur_rss = get_rss_mb()
            if cur_rss > peak_rss_mb:
                peak_rss_mb = cur_rss
            vram_alloc = torch.cuda.memory_allocated(device) / (1024.0 ** 2)
            writer.writerow([epoch, f"{mean_loss:.8f}", f"{best_loss:.8f}", best_epoch, f"{ep_sec:.4f}", f"{vram_alloc:.2f}", f"{cur_rss:.2f}"])
            lf.flush()

            # Periodic checkpointing
            if ((epoch + 1) % args.ckpt_interval == 0) or ((epoch + 1) == args.num_epoch):
                save_checkpoint(
                    ckpt_path,
                    {
                        "epoch": epoch,
                        "best_loss": best_loss,
                        "best_epoch": best_epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimiser.state_dict(),
                        "train_time_sec": train_time_prev + (time.perf_counter() - t_train_start),
                        "rng_graph_state": rng_graph.get_state(),
                        "rng_perm_state": rng_perm.get_state(),
                        "torch_rng_state": torch.get_rng_state(),
                        "cuda_rng_state": torch.cuda.get_rng_state(device),
                        "config": vars(args),
                    },
                )

            if (epoch == 0) or ((epoch + 1) % log_every == 0) or ((epoch + 1) == args.num_epoch):
                elapsed_tr = time.perf_counter() - t_train_start
                done_ep = (epoch + 1) - start_epoch
                eta_tr = elapsed_tr * (args.num_epoch - (epoch + 1)) / max(1, done_ep)
                print(
                    f"[{dataset}] Run {run_idx}/{total_runs} s={seed} | ep {epoch+1:3d}/{args.num_epoch} "
                    f"| loss={mean_loss:.5f} (best={best_loss:.5f}@{best_epoch+1}) | ep={ep_sec:.2f}s "
                    f"| eta={eta_tr:.1f}s | vram={vram_alloc:.0f}MiB | rss={cur_rss:.0f}MiB",
                    flush=True,
                )

        train_time_sec = train_time_prev + (time.perf_counter() - t_train_start)

    # Load best unsupervised checkpoint (exact original CoLA run.py behavior)
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.eval()

    # Multi-round batched anomaly score inference (streaming accumulation -> O(N) RAM!)
    t_inf_start = time.perf_counter()
    score_sum = torch.zeros(N, dtype=torch.float64, device=device)
    inf_round_log_every = max(1, args.auc_test_rounds // 8)
    if dataset == "Wiki-Talk":
        inf_round_log_every = max(1, args.auc_test_rounds // 16)

    # Optional incremental inference resume for very large runs
    inf_ckpt_path = os.path.join(ckpt_dir, f"seed_{seed}_inf_ckpt.pt")
    start_round = 0
    inf_time_prev = 0.0
    if args.resume and os.path.exists(inf_ckpt_path):
        ic = torch.load(inf_ckpt_path, map_location=device)
        score_sum = ic["score_sum"].to(device=device, dtype=torch.float64)
        start_round = int(ic["round"]) + 1
        inf_time_prev = float(ic.get("inf_time_sec", 0.0))
        if "rng_graph_state" in ic:
            rng_graph.set_state(ic["rng_graph_state"].cpu())
        if "rng_perm_state" in ic:
            rng_perm.set_state(ic["rng_perm_state"].cpu())
        print(f"[{dataset}] Resuming inference seed={seed} from round {start_round}/{args.auc_test_rounds}")

    with torch.no_grad():
        for r in range(start_round, args.auc_test_rounds):
            t_r = time.perf_counter()
            perm = torch.randperm(N, generator=rng_perm, device=sampler.graph_device)
            chunk_start = -1
            chunk_end = -1
            subv_chunk = None
            for s, e in slices:
                if s >= chunk_end or subv_chunk is None:
                    chunk_start = s
                    chunk_end = min(s + sample_chunk, N)
                    if N - chunk_end == 1:
                        chunk_end = N
                    subv_chunk = sampler.sample_rwr_batch(perm[chunk_start:chunk_end], rng=rng_graph)

                idx = perm[s:e]
                cur_bs = e - s
                subv = subv_chunk[s - chunk_start: e - chunk_start]
                bf, ba = sampler.build_batch(subv)

                logits = torch.squeeze(model(bf, ba), dim=-1)
                probs = torch.sigmoid(logits)
                pos_p = probs[:cur_bs]
                if args.negsamp_ratio == 1:
                    neg_p = probs[cur_bs:]
                else:
                    neg_p = probs[cur_bs:].view(args.negsamp_ratio, cur_bs).mean(dim=0)
                ano_score = -(pos_p - neg_p).to(torch.float64)

                idx_dev = idx if idx.device == device else idx.to(device, non_blocking=True)
                score_sum[idx_dev] += ano_score

            if dataset == "Wiki-Talk" and ((r + 1) % max(1, args.ckpt_interval) == 0 or (r + 1) == args.auc_test_rounds):
                save_checkpoint(
                    inf_ckpt_path,
                    {
                        "round": r,
                        "score_sum": score_sum.cpu(),
                        "inf_time_sec": inf_time_prev + (time.perf_counter() - t_inf_start),
                        "rng_graph_state": rng_graph.get_state(),
                        "rng_perm_state": rng_perm.get_state(),
                    },
                )

            if (r == 0) or ((r + 1) % inf_round_log_every == 0) or ((r + 1) == args.auc_test_rounds):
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
    total_time_sec = time.perf_counter() - t_run_start + train_time_prev + inf_time_prev

    scores = (score_sum / float(args.auc_test_rounds)).cpu().numpy().astype(np.float64)
    gpu_stats = gpu_mon.stop()

    peak_alloc_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    peak_res_mib = torch.cuda.max_memory_reserved(device) / (1024.0 ** 2)
    peak_rss_mb = max(peak_rss_mb, get_rss_mb())

    # Complete Node Coverage Validation
    expected_n = EXPECTED_DATASETS[dataset]["nodes"]
    total_rows = int(scores.shape[0])
    nan_count = int(np.isnan(scores).sum())
    inf_count = int(np.isinf(scores).sum())
    non_finite_count = int(nan_count + inf_count)
    coverage_pct = 100.0 * total_rows / expected_n

    # Save anomaly scores (.npy for all seeds; .csv for seed 1 or if requested)
    np.save(score_npy_path, scores)
    if seed == 1 or args.save_all_score_csv:
        with open(score_csv_path, "w", newline="", encoding="utf-8") as sf:
            w = csv.writer(sf)
            w.writerow(["node_id", "anomaly_score", "label"])
            # Write in chunks for memory efficiency on Wiki-Talk
            chunk = 100000
            for c0 in range(0, N, chunk):
                c1 = min(c0 + chunk, N)
                w.writerows(zip(range(c0, c1), scores[c0:c1].tolist(), y[c0:c1].tolist()))

    # Post-hoc evaluation metrics (NEVER used in training)
    metrics = compute_all_metrics(y, scores, str_y=str_y, attr_y=attr_y, budget_frac=0.05)
    if seed == 1:
        save_curve_data(y, scores, os.path.join(score_dir, f"curves_seed{seed}.npz"))

    # Strict validation assertions
    valid_ok = (
        total_rows == expected_n
        and non_finite_count == 0
        and metrics["n_nodes"] == expected_n
    )
    status = "COMPLETED" if valid_ok else "VALIDATION_FAILED"

    result = {
        "dataset": dataset,
        "model": "CoLA (Original TrustAGI-Lab/CoLA)",
        "seed": seed,
        "run_idx": run_idx,
        "epochs_completed": args.num_epoch,
        "best_epoch": best_epoch,
        "best_train_loss": round(float(best_loss), 6),
        "final_train_loss": round(float(final_train_loss if final_train_loss is not None else best_loss), 6),
        "auc_test_rounds": args.auc_test_rounds,
        "batch_size": bs,
        "subgraph_size": args.subgraph_size,
        "embedding_dim": args.embedding_dim,
        "negsamp_ratio": args.negsamp_ratio,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "readout": args.readout,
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
        "nan_scores": nan_count,
        "inf_scores": inf_count,
        "total_score_rows": total_rows,
        "unique_scored_nodes": total_rows,
        "missing_nodes": expected_n - total_rows,
        "duplicate_node_ids": 0,
        "node_coverage_pct": round(coverage_pct, 4),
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

    # Clean up GPU memory before next seed
    del model, optimiser, b_xent, score_sum, lbl_cache
    gc.collect()
    torch.cuda.empty_cache()
    return result


def aggregate_dataset_results(dataset: str, results: List[dict], ds_out_dir: str, run_cfg: dict):
    per_seed_csv = os.path.join(ds_out_dir, "per_seed_metrics.csv")
    if results:
        fields = list(results[0].keys())
        with open(per_seed_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(results)

    done = [r for r in results if r["status"] == "COMPLETED"]
    n = len(done)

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
        "completed_runs": n,
        "failed_runs": len(results) - n,
        "non_finite_scores_total": sum(int(r["non_finite_scores"]) for r in done),
        "all_score_rows_match": all(int(r["total_score_rows"]) == EXPECTED_DATASETS[dataset]["nodes"] for r in done),
        "node_coverage_pct": 100.0 if (done and all(r["node_coverage_pct"] == 100.0 for r in done)) else 0.0,
        "batch_size": run_cfg["batch_size"],
        "num_epoch": run_cfg["num_epoch"],
        "auc_test_rounds": run_cfg["auc_test_rounds"],
        "budget_classification": run_cfg["budget_classification"],
        "metrics": {k: stat(k) for k in metric_keys},
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(ds_out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Original CoLA GPU Benchmark Runner (Track 1)")
    parser.add_argument("--mode", choices=["selftest", "profile_bs", "run"], default="run")
    parser.add_argument("--dataset", choices=list(EXPECTED_DATASETS.keys()), default="Email-Enron")
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--num_epoch", type=int, default=400)
    parser.add_argument("--auc_test_rounds", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--embedding_dim", type=int, default=64)
    parser.add_argument("--subgraph_size", type=int, default=4)
    parser.add_argument("--negsamp_ratio", type=int, default=1)
    parser.add_argument("--readout", type=str, default="avg", choices=["avg", "max", "min", "weighted_sum"])
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--sample_chunk", type=int, default=131072)
    parser.add_argument("--graph_device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--ckpt_interval", type=int, default=50)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save_all_score_csv", action="store_true")
    parser.add_argument("--budget_tag", type=str, default="full_budget")
    parser.add_argument("--bs_candidates", type=int, nargs="*", default=[64, 128, 256, 300, 512, 1024, 2048])
    args = parser.parse_args()

    # Enforce strict CUDA GPU requirement — never silently fall back to CPU!
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is NOT available! Refusing silent CPU fallback.")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    graph_device = torch.device("cuda:0") if args.graph_device == "cuda" else torch.device("cpu")

    if args.mode == "selftest":
        run_selftest(device)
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

    sampler = TorchCSRCoLASampler(
        data["indptr"],
        data["indices"],
        data["d_inv_sqrt"],
        data["features"],
        graph_device=graph_device,
        model_device=device,
        subgraph_size=args.subgraph_size,
    )
    print(
        f"  CSR sampler ready on {graph_device} | Sparse graph + features = "
        f"{sampler.graph_memory_bytes()/1024**2:.2f} MiB | System RAM free={get_avail_ram_gb():.2f} GB"
    )

    if args.mode == "profile_bs":
        bs_json = os.path.join(ds_out_dir, "gpu_monitoring", f"batch_size_profile_{args.graph_device}.json")
        benchmark_batch_sizes(
            args.dataset,
            sampler,
            device,
            args.bs_candidates,
            subgraph_size=args.subgraph_size,
            embedding_dim=args.embedding_dim,
            negsamp_ratio=args.negsamp_ratio,
            readout=args.readout,
            sample_chunk=args.sample_chunk,
            out_json=bs_json,
        )
        return

    seeds = args.seeds if args.seeds else EXPECTED_DATASETS[args.dataset]["default_seeds"]
    run_cfg = {
        "model": "CoLA (Original TrustAGI-Lab/CoLA)",
        "upstream_repo_url": "https://github.com/TrustAGI-Lab/CoLA",
        "upstream_commit": "c2b5273fe6368509dfc558a485764003f5f18ca3",
        "upstream_files_modified": False,
        "dataset": args.dataset,
        "injection_seed": val["injection_seed"],
        "training_seeds": seeds,
        "num_epoch": args.num_epoch,
        "auc_test_rounds": args.auc_test_rounds,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "optimizer": "Adam",
        "embedding_dim": args.embedding_dim,
        "subgraph_size": args.subgraph_size,
        "negsamp_ratio": args.negsamp_ratio,
        "readout": args.readout,
        "batch_size": args.batch_size,
        "precision": "FP32",
        "graph_device": str(graph_device),
        "model_device": str(device),
        "gpu_name": torch.cuda.get_device_name(device),
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "budget_classification": args.budget_tag,
        "feature_preprocessing": val["feature_preprocessing"],
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(ds_out_dir, "run_configuration.json"), "w", encoding="utf-8") as f:
        json.dump(run_cfg, f, indent=2)

    results = []
    for i, seed in enumerate(seeds, start=1):
        res = run_single_seed(
            dataset=args.dataset,
            sampler=sampler,
            y=data["y"],
            str_y=data["str_y"],
            attr_y=data["attr_y"],
            seed=seed,
            run_idx=i,
            total_runs=len(seeds),
            args=args,
            ds_out_dir=ds_out_dir,
            device=device,
        )
        results.append(res)
        # Incremental summary update after each seed
        aggregate_dataset_results(args.dataset, results, ds_out_dir, run_cfg)

    print(f"\n=== Completed {args.dataset}: {len([r for r in results if r['status']=='COMPLETED'])}/{len(seeds)} seeds ===")


if __name__ == "__main__":
    main()
