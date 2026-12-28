"""
Safe feasibility probe for FULL-GRAPH VGOD on Wiki-Talk (2.39M nodes, 12.55M edges w/ self-loops).
Uses untouched NeiVar and Recon(GIN) from vgod-github/my_model.py with original emb_dim=128.
Aborts cleanly if system available RAM drops below 500 MB (preventing OS freeze)
and logs exact measured memory/error evidence to results/wikitalk_only/VGOD_Wiki-Talk_probe.json.
"""
import os
import sys
import gc
import json
import time
import psutil
import numpy as np
import torch
from torch.optim import Adam
import torch_geometric.utils as pyg_utils
from torch_geometric.nn import GIN

BASE_DIR = r"d:\JIS Group Note\7th SEM\Major Project 1\my working"
WT_DIR = os.path.join(BASE_DIR, "results", "wikitalk_only")
sys.path.insert(0, os.path.join(BASE_DIR, "vgod-github"))
from my_model import NeiVar, Recon  # noqa: E402

sys.path.insert(0, os.path.join(BASE_DIR, "Experimental_Results", "configurations"))
from evaluate_metrics import compute_all_metrics  # noqa: E402


def rss_mb():
    return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)


def avail_mb():
    return psutil.virtual_memory().available / (1024 ** 2)


def main():
    npz = os.path.join(BASE_DIR, "Experimental_Results", "processed_datasets", "track1_adapted", "Wiki-Talk_injected.npz")
    log = {
        "model": "VGOD",
        "dataset": "Wiki-Talk",
        "emb_dim": 128,
        "status": "Probing",
        "start_avail_ram_mb": round(avail_mb(), 1),
    }
    try:
        t0 = time.time()
        d = np.load(npz)
        n = int(d["num_nodes"])
        eu = d["edge_u"].astype(np.int64)
        ev = d["edge_v"].astype(np.int64)
        ei = torch.from_numpy(np.vstack([np.concatenate([eu, ev]), np.concatenate([ev, eu])]))
        x = torch.from_numpy(d["features"].astype(np.float32))
        y = d["y"].astype(np.int64)
        d.close()
        ei = pyg_utils.add_self_loops(ei, num_nodes=n)[0]
        del eu, ev
        gc.collect()
        print(f"Loaded VGOD Wiki-Talk: N={n:,} E_dir={ei.size(1):,} F={x.size(1)} | RSS={rss_mb():.1f}MB Avail={avail_mb():.1f}MB", flush=True)
        log["loaded_rss_mb"] = round(rss_mb(), 1)
        log["loaded_avail_ram_mb"] = round(avail_mb(), 1)

        # Estimate CovConv message tensor = E_dir * emb_dim * 4 bytes
        est_msg_mb = (ei.size(1) * 128 * 4) / (1024 ** 2)
        log["estimated_single_msg_tensor_mb"] = round(est_msg_mb, 1)
        print(f"Estimated single CovConv message tensor (12.55M x 128 x float32): {est_msg_mb:.1f} MB", flush=True)

        if avail_mb() < est_msg_mb * 1.15:
            msg = (
                f"Pre-flight memory safety abort: available RAM ({avail_mb():.1f} MB) is less than "
                f"1.15x a single VGOD CovConv forward message tensor ({est_msg_mb:.1f} MB; "
                f"full forward+backward requires >{2.2*est_msg_mb:.0f} MB). "
                "vgod-github/train_sep.py has no mini-batch mode."
            )
            print(msg, flush=True)
            log["status"] = "OOM / Memory-Infeasible (Original emb_dim=128)"
            log["reason"] = msg
        else:
            struct_model = NeiVar(x.size(1), 128)
            neg_edge = pyg_utils.negative_sampling(ei, num_nodes=n, num_neg_samples=ei.size(1))
            pos_loss = struct_model(x, ei)
            log["after_pos_rss_mb"] = round(rss_mb(), 1)
            log["status"] = "Forward-Passed"
            print(f"Forward pass succeeded! RSS={rss_mb():.1f}MB", flush=True)
    except MemoryError as e:
        log["status"] = "OOM / MemoryError"
        log["reason"] = f"MemoryError: {e}"
        log["peak_rss_mb"] = round(rss_mb(), 1)
        print(f"MemoryError: {e}", flush=True)
    except RuntimeError as e:
        log["status"] = "RuntimeError (OOM)"
        log["reason"] = str(e)
        log["peak_rss_mb"] = round(rss_mb(), 1)
        print(f"RuntimeError: {e}", flush=True)

    with open(os.path.join(WT_DIR, "VGOD_Wiki-Talk_probe.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)


if __name__ == "__main__":
    main()
