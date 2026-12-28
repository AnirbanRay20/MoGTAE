"""
Faithful runner for GADAM (Boosting Graph Anomaly Detection with Adaptive Message Passing).
Imports original LocalModel and GlobalModel directly from GADAM/model.py without modifying the repository.
Supports both:
  - Track 1 adapted .npz graphs (BlogCatalog-88K, Email-Enron, Epinions, Wiki-Talk)
  - Track 2 official GADAM/PyGOD .bin graphs (BlogCatalog-5K, books, disney, reddit, etc.)
Labels are NEVER used during training or pseudo-label selection; metrics are computed strictly post-hoc.
"""
import os
import sys
import json
import time
import random
import argparse
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import dgl
from dgl.data.utils import load_graphs

# Import untouched original GADAM modules
BASE_DIR = r"d:\JIS Group Note\7th SEM\Major Project 1\my working"
sys.path.insert(0, os.path.join(BASE_DIR, "GADAM"))
import model as gadam_model  # noqa: E402
from model import LocalModel, GlobalModel  # noqa: E402
from utils import seed_everything  # noqa: E402

# PyTorch 2.1 compatibility shim (do NOT modify original GADAM/utils.py):
# Original utils.py line 47 calls torch.randint(low=1, high=num_idx, device='cpu')
# without the required size=(1,) argument in PyTorch >= 2.0.
def _idx_sample_compat(idxes):
    num_idx = len(idxes)
    random_add = torch.randint(low=1, high=num_idx, size=(1,), device="cpu")[0]
    idx = torch.arange(0, num_idx)
    return torch.remainder(idx + random_add, num_idx)

gadam_model.idx_sample = _idx_sample_compat

sys.path.insert(0, os.path.join(BASE_DIR, "Experimental_Results", "configurations"))
from evaluate_metrics import compute_all_metrics, save_curve_data  # noqa: E402

try:
    import psutil
    def get_rss_mb():
        return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
except ImportError:
    def get_rss_mb():
        return None


def load_track1_as_dgl(npz_path):
    d = np.load(npz_path)
    n = int(d["num_nodes"])
    eu = d["edge_u"].astype(np.int64)
    ev = d["edge_v"].astype(np.int64)
    # Bidirectional edges for undirected graph
    src = np.concatenate([eu, ev])
    dst = np.concatenate([ev, eu])
    g = dgl.graph((src, dst), num_nodes=n)
    g.ndata["feat"] = torch.from_numpy(d["features"].astype(np.float32))
    y = d["y"].astype(np.int64)
    str_y = d["str_y"].astype(np.int64) if "str_y" in d else None
    attr_y = d["attr_y"].astype(np.int64) if "attr_y" in d else None
    return g, y, str_y, attr_y


def load_track2_bin_as_dgl(bin_path):
    g = load_graphs(bin_path)[0][0]
    g = g.clone()
    g.ndata["feat"] = g.ndata["feat"].float()
    y = g.ndata["label"].cpu().numpy().astype(np.int64).reshape(-1)
    # Remove label from graph during training to guarantee zero leakage
    if "label" in g.ndata:
        del g.ndata["label"]
    return g, y, None, None


def run_single_seed(graph, y, str_y, attr_y, args, seed, out_dir, tmp_dir, save_scores=False):
    seed_everything(seed)
    t_start = time.time()
    peak_rss = get_rss_mb() or 0.0

    # Clone graph metadata safely so seeds don't leak pos/pos_diff
    g = graph.clone()
    feats = g.ndata["feat"]
    in_feats = feats.shape[1]

    def init_xavier(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)

    # --- Phase 1: LocalModel (LIM) ---
    local_net = LocalModel(g, in_feats, args.out_dim, nn.PReLU())
    local_net.apply(init_xavier)
    local_opt = torch.optim.Adam(local_net.parameters(), lr=args.local_lr, weight_decay=args.weight_decay)

    local_losses = []
    best_local = float("inf")
    local_ckpt = os.path.join(tmp_dir, f"best_local_{args.track}_{args.dataset}_s{seed}.pt")
    for epoch in range(args.local_epochs):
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
        if rss is not None and rss > peak_rss:
            peak_rss = rss

    local_net.load_state_dict(torch.load(local_ckpt, map_location="cpu"))
    local_net.eval()
    with torch.no_grad():
        # Ensure g.ndata['pos'] corresponds to best local checkpoint (matching original logic)
        h_loc, mean_h_loc = local_net.encoder(feats)
        pos = local_net.discriminator(h_loc, mean_h_loc).detach()
        g.ndata["pos"] = pos
        scores_loc = -pos
        num_nodes = g.num_nodes()
        num_ano = max(1, int(num_nodes * args.ano_topk))
        num_nor = max(1, int(num_nodes * args.nor_topk))
        _, ano_idx = torch.topk(scores_loc, num_ano)
        _, nor_idx = torch.topk(-scores_loc, num_nor)
        center = h_loc[nor_idx].mean(dim=0).detach()

    # Guard against zero variance in pre_attention for degenerate graphs
    global_net = GlobalModel(g, in_feats, args.out_dim, nn.PReLU(), nor_idx, ano_idx, center)
    if not torch.isfinite(global_net.pre_attn).all():
        global_net.pre_attn = torch.nan_to_num(global_net.pre_attn, nan=0.5, posinf=0.0, neginf=1.0)
    global_net.apply(init_xavier)
    global_opt = torch.optim.Adam(global_net.parameters(), lr=args.global_lr, weight_decay=args.weight_decay)

    global_losses = []
    best_global = float("inf")
    global_ckpt = os.path.join(tmp_dir, f"best_global_{args.track}_{args.dataset}_s{seed}.pt")
    final_scores = None
    for epoch in range(args.global_epochs):
        global_net.train()
        global_opt.zero_grad()
        loss, scores = global_net(feats, epoch)
        loss.backward()
        global_opt.step()
        lv = float(loss.item())
        global_losses.append(lv)
        if lv < best_global:
            best_global = lv
            torch.save(global_net.state_dict(), global_ckpt)
        # Original GADAM run.py uses final epoch mix_score = -(scores + pos)
        final_scores = -(scores.detach() + pos).cpu().numpy()
        rss = get_rss_mb()
        if rss is not None and rss > peak_rss:
            peak_rss = rss

    elapsed = time.time() - t_start
    # Clean temp checkpoints
    for p in (local_ckpt, global_ckpt):
        if os.path.exists(p):
            os.remove(p)

    metrics = compute_all_metrics(y, final_scores, str_y=str_y, attr_y=attr_y)
    record = {
        "model": "GADAM",
        "track": args.track,
        "dataset": args.dataset,
        "seed": seed,
        "local_epochs": args.local_epochs,
        "global_epochs": args.global_epochs,
        "final_local_loss": local_losses[-1],
        "best_local_loss": best_local,
        "final_global_loss": global_losses[-1],
        "best_global_loss": best_global,
        "elapsed_sec": round(elapsed, 3),
        "peak_rss_mb": round(peak_rss, 2) if peak_rss else None,
        "hyperparameters": {
            "out_dim": args.out_dim,
            "local_lr": args.local_lr,
            "global_lr": args.global_lr,
            "local_epochs": args.local_epochs,
            "global_epochs": args.global_epochs,
            "weight_decay": args.weight_decay,
            "ano_topk": args.ano_topk,
            "nor_topk": args.nor_topk,
            "beta_decay": 0.9,
            "neigh_weight": 1.0,
        },
        "metrics": metrics,
    }

    if save_scores:
        np.save(os.path.join(out_dir, f"GADAM_{args.track}_{args.dataset}_scores_seed{seed}.npy"), final_scores.astype(np.float32))
        order = np.lexsort((np.arange(len(final_scores)), -final_scores))
        np.save(os.path.join(out_dir, f"GADAM_{args.track}_{args.dataset}_ranking_seed{seed}.npy"), order.astype(np.int32))
        save_curve_data(y, final_scores, os.path.join(out_dir, f"GADAM_{args.track}_{args.dataset}_curves_seed{seed}.npz"))

    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", choices=["track1", "track2"], required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--seeds", type=int, default=15)
    parser.add_argument("--start-seed", type=int, default=1)
    parser.add_argument("--local-lr", type=float, default=1e-3)
    parser.add_argument("--global-lr", type=float, default=5e-4)
    parser.add_argument("--local-epochs", type=int, default=100)
    parser.add_argument("--global-epochs", type=int, default=50)
    parser.add_argument("--out-dim", type=int, default=64)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--ano-topk", type=float, default=0.05)
    parser.add_argument("--nor-topk", type=float, default=0.30)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tmp_dir = os.path.join(args.out_dir, "_tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    print(f"[GADAM] track={args.track} dataset={args.dataset} seeds={args.seeds} data={args.data_path}", flush=True)
    if args.track == "track1":
        graph, y, str_y, attr_y = load_track1_as_dgl(args.data_path)
    else:
        graph, y, str_y, attr_y = load_track2_bin_as_dgl(args.data_path)
    print(f"  Loaded graph: N={graph.num_nodes():,}, E={graph.num_edges():,}, F={graph.ndata['feat'].shape[1]}, ano={int(y.sum()):,} ({100*y.mean():.2f}%)", flush=True)

    records = []
    out_json = os.path.join(args.out_dir, f"GADAM_{args.track}_{args.dataset}_results.json")
    for i in range(args.seeds):
        seed = args.start_seed + i
        rec = run_single_seed(graph, y, str_y, attr_y, args, seed, args.out_dir, tmp_dir, save_scores=(i == 0))
        records.append(rec)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)
        m = rec["metrics"]
        print(
            f"  Seed {seed:2d}: AUROC={m['auroc']:.4f} AUPRC={m['auprc']:.4f} AP={m['ap']:.4f} "
            f"BestF1={m['best_f1']:.4f} Op5_F1={m['op5_f1']:.4f} | t={rec['elapsed_sec']:.2f}s rss={rec['peak_rss_mb']}MB",
            flush=True,
        )

    print(f"  Saved results -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
