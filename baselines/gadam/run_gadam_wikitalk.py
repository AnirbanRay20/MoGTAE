"""
Isolated, memory-efficient full-graph GADAM runner for Wiki-Talk ONLY.
Imports untouched LocalModel and GlobalModel from GADAM/model.py.
Uses exact original hyperparameters: out_dim=64, local_lr=1e-3, global_lr=5e-4,
local_epochs=100, global_epochs=50 (configurable via CLI), ano_topk=0.05, nor_topk=0.30.
Saves ALL outputs strictly inside results/wikitalk_only/.
Zero label leakage during training.
"""
import os
import sys
import gc
import json
import time
import argparse
import numpy as np
import psutil
import torch
import torch.nn as nn
import dgl

BASE_DIR = r"d:\JIS Group Note\7th SEM\Major Project 1\my working"
WT_DIR = os.path.join(BASE_DIR, "results", "wikitalk_only")
sys.path.insert(0, os.path.join(BASE_DIR, "GADAM"))
import model as gadam_model  # noqa: E402
from model import LocalModel, GlobalModel  # noqa: E402
from utils import seed_everything  # noqa: E402

sys.path.insert(0, os.path.join(BASE_DIR, "Experimental_Results", "configurations"))
from evaluate_metrics import compute_all_metrics, save_curve_data  # noqa: E402


# PyTorch 2.1 compatibility shim (original GADAM/utils.py line 47 omits size=(1,))
def _idx_sample_compat(idxes):
    num_idx = len(idxes)
    random_add = torch.randint(low=1, high=num_idx, size=(1,), device="cpu")[0]
    idx = torch.arange(0, num_idx)
    return torch.remainder(idx + random_add, num_idx)


gadam_model.idx_sample = _idx_sample_compat


def get_rss_mb():
    return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)


def load_wikitalk_dgl(npz_path):
    t0 = time.time()
    d = np.load(npz_path)
    n = int(d["num_nodes"])
    eu = d["edge_u"].astype(np.int32)
    ev = d["edge_v"].astype(np.int32)
    src = np.concatenate([eu, ev])
    dst = np.concatenate([ev, eu])
    del eu, ev
    feats = torch.from_numpy(d["features"].astype(np.float32))
    y = d["y"].astype(np.int64)
    str_y = d["str_y"].astype(np.int64)
    attr_y = d["attr_y"].astype(np.int64)
    d.close()
    g = dgl.graph((src, dst), num_nodes=n, idtype=torch.int32)
    del src, dst
    gc.collect()
    g.ndata["feat"] = feats
    print(f"Loaded Wiki-Talk DGL graph in {time.time()-t0:.2f}s: N={n:,}, E={g.num_edges():,}, F={feats.shape[1]}, RSS={get_rss_mb():.1f}MB", flush=True)
    return g, y, str_y, attr_y


def run_seed(graph, y, str_y, attr_y, args, seed):
    seed_everything(seed)
    t_start = time.time()
    peak_rss = get_rss_mb()

    # Reuse graph directly (reset ndata['pos'] each seed) to avoid duplicating 10.16M edges in RAM
    if "pos" in graph.ndata:
        del graph.ndata["pos"]
    if "neg" in graph.ndata:
        del graph.ndata["neg"]
    if "pos_diff" in graph.ndata:
        del graph.ndata["pos_diff"]
    feats = graph.ndata["feat"]
    in_feats = feats.shape[1]

    def init_xavier(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)

    # Phase 1: LocalModel (LIM)
    local_net = LocalModel(graph, in_feats, args.out_dim, nn.PReLU())
    local_net.apply(init_xavier)
    local_opt = torch.optim.Adam(local_net.parameters(), lr=args.local_lr, weight_decay=args.weight_decay)

    local_ckpt = os.path.join(WT_DIR, "checkpoints", f"GADAM_WT_local_s{seed}.pt")
    best_local = float("inf")
    local_losses = []
    t_loc0 = time.time()
    for ep in range(args.local_epochs):
        t_ep = time.time()
        local_net.train()
        local_opt.zero_grad()
        loss, l1, l2 = local_net(feats)
        loss.backward()
        local_opt.step()
        lv = float(loss.item())
        local_losses.append(lv)
        if lv < best_local:
            best_local = lv
            torch.save(local_net.state_dict(), local_ckpt)
        rss = get_rss_mb()
        if rss > peak_rss:
            peak_rss = rss
        if ep == 0 or (ep + 1) % 20 == 0 or ep + 1 == args.local_epochs:
            print(f"    [Local ep {ep+1:3d}/{args.local_epochs}] loss={lv:.4f} t_ep={time.time()-t_ep:.2f}s rss={rss:.1f}MB", flush=True)
    t_loc = time.time() - t_loc0

    local_net.load_state_dict(torch.load(local_ckpt, map_location="cpu"))
    local_net.eval()
    with torch.no_grad():
        h_loc, mean_h_loc = local_net.encoder(feats)
        pos = local_net.discriminator(h_loc, mean_h_loc).detach()
        graph.ndata["pos"] = pos
        scores_loc = -pos
        num_nodes = graph.num_nodes()
        _, ano_idx = torch.topk(scores_loc, max(1, int(num_nodes * args.ano_topk)))
        _, nor_idx = torch.topk(-scores_loc, max(1, int(num_nodes * args.nor_topk)))
        center = h_loc[nor_idx].mean(dim=0).detach()
        del h_loc, mean_h_loc, scores_loc
    del local_net, local_opt
    gc.collect()

    # Phase 2: GlobalModel
    global_net = GlobalModel(graph, in_feats, args.out_dim, nn.PReLU(), nor_idx, ano_idx, center)
    if not torch.isfinite(global_net.pre_attn).all():
        global_net.pre_attn = torch.nan_to_num(global_net.pre_attn, nan=0.5, posinf=0.0, neginf=1.0)
    global_net.apply(init_xavier)
    global_opt = torch.optim.Adam(global_net.parameters(), lr=args.global_lr, weight_decay=args.weight_decay)

    global_ckpt = os.path.join(WT_DIR, "checkpoints", f"GADAM_WT_global_s{seed}.pt")
    best_global = float("inf")
    global_losses = []
    t_glb0 = time.time()
    for ep in range(args.global_epochs):
        t_ep = time.time()
        global_net.train()
        global_opt.zero_grad()
        loss, scores = global_net(feats, ep)
        loss.backward()
        global_opt.step()
        lv = float(loss.item())
        global_losses.append(lv)
        if lv < best_global:
            best_global = lv
            torch.save(global_net.state_dict(), global_ckpt)
        rss = get_rss_mb()
        if rss > peak_rss:
            peak_rss = rss
        if ep == 0 or (ep + 1) % 10 == 0 or ep + 1 == args.global_epochs:
            print(f"    [Global ep {ep+1:3d}/{args.global_epochs}] loss={lv:.4f} t_ep={time.time()-t_ep:.2f}s rss={rss:.1f}MB", flush=True)
    t_glb = time.time() - t_glb0

    t_inf0 = time.time()
    with torch.no_grad():
        global_net.eval()
        _, scores = global_net(feats, args.global_epochs - 1)
        final_scores = -(scores.detach() + pos).cpu().numpy().astype(np.float32)
    t_inf = time.time() - t_inf0

    elapsed = time.time() - t_start
    metrics = compute_all_metrics(y, final_scores, str_y=str_y, attr_y=attr_y)

    # Save seed 1 scores/curves for reproducibility and plotting
    if seed == args.start_seed:
        np.save(os.path.join(WT_DIR, "scores", f"GADAM_Wiki-Talk_scores_seed{seed}.npy"), final_scores)
        save_curve_data(y, final_scores, os.path.join(WT_DIR, "scores", f"GADAM_Wiki-Talk_curves_seed{seed}.npz"))
    else:
        # Remove extra checkpoints to keep disk clean (keep seed 1)
        for p in (local_ckpt, global_ckpt):
            if os.path.exists(p):
                os.remove(p)

    del global_net, global_opt, nor_idx, ano_idx, center, pos, final_scores
    gc.collect()

    return {
        "model": "GADAM",
        "track": "track1",
        "dataset": "Wiki-Talk",
        "seed": seed,
        "local_epochs": args.local_epochs,
        "global_epochs": args.global_epochs,
        "train_local_sec": round(t_loc, 3),
        "train_global_sec": round(t_glb, 3),
        "inference_sec": round(t_inf, 3),
        "elapsed_sec": round(elapsed, 3),
        "peak_rss_mb": round(peak_rss, 2),
        "final_local_loss": local_losses[-1],
        "best_local_loss": best_local,
        "final_global_loss": global_losses[-1],
        "best_global_loss": best_global,
        "hyperparameters": {
            "out_dim": args.out_dim,
            "local_lr": args.local_lr,
            "global_lr": args.global_lr,
            "local_epochs": args.local_epochs,
            "global_epochs": args.global_epochs,
            "weight_decay": args.weight_decay,
            "ano_topk": args.ano_topk,
            "nor_topk": args.nor_topk,
        },
        "metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default=os.path.join(BASE_DIR, "Experimental_Results", "processed_datasets", "track1_adapted", "Wiki-Talk_injected.npz"))
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--start-seed", type=int, default=1)
    parser.add_argument("--local-epochs", type=int, default=100)
    parser.add_argument("--global-epochs", type=int, default=50)
    parser.add_argument("--local-lr", type=float, default=1e-3)
    parser.add_argument("--global-lr", type=float, default=5e-4)
    parser.add_argument("--out-dim", type=int, default=64)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--ano-topk", type=float, default=0.05)
    parser.add_argument("--nor-topk", type=float, default=0.30)
    args = parser.parse_args()

    out_json = os.path.join(WT_DIR, "GADAM_Wiki-Talk_results.json")
    print(f"[GADAM Wiki-Talk FULL GRAPH] seeds={args.seeds} local_ep={args.local_epochs} global_ep={args.global_epochs}", flush=True)
    graph, y, str_y, attr_y = load_wikitalk_dgl(args.data_path)

    records = []
    for i in range(args.seeds):
        seed = args.start_seed + i
        print(f"\n--- Seed {seed} ---", flush=True)
        rec = run_seed(graph, y, str_y, attr_y, args, seed)
        records.append(rec)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)
        m = rec["metrics"]
        print(f"  ==> Seed {seed}: AUROC={m['auroc']:.4f} AUPRC={m['auprc']:.4f} AP={m['ap']:.4f} BestF1={m['best_f1']:.4f} Op5_F1={m['op5_f1']:.4f} str={m['str_auroc']:.4f} attr={m['attr_auroc']:.4f} | t={rec['elapsed_sec']:.1f}s peak_rss={rec['peak_rss_mb']:.1f}MB", flush=True)


if __name__ == "__main__":
    main()
