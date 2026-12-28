"""
Faithful runner for VGOD (Unsupervised Graph Outlier Detection, ICDE 2023).
Imports original NeiVar and Recon directly from vgod-github/my_model.py without modifying the repository.
Supports both Track 1 adapted .npz graphs and Track 2 GADAM/PyGOD .bin graphs (converted to PyG Data).
Labels are NEVER used during training or threshold selection; metrics are computed strictly post-hoc.
"""
import os
import sys
import json
import time
import random
import argparse
import numpy as np
import torch
from torch.optim import Adam
import torch_geometric.utils as pyg_utils
from torch_geometric.data import Data
from torch_geometric.nn import GIN

BASE_DIR = r"d:\JIS Group Note\7th SEM\Major Project 1\my working"
sys.path.insert(0, os.path.join(BASE_DIR, "vgod-github"))
from my_model import NeiVar, Recon  # noqa: E402

sys.path.insert(0, os.path.join(BASE_DIR, "Experimental_Results", "configurations"))
from evaluate_metrics import compute_all_metrics, save_curve_data  # noqa: E402

try:
    import psutil
    def get_rss_mb():
        return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
except ImportError:
    def get_rss_mb():
        return None


def seed_everything(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_track1_as_pyg(npz_path):
    d = np.load(npz_path)
    n = int(d["num_nodes"])
    eu = d["edge_u"].astype(np.int64)
    ev = d["edge_v"].astype(np.int64)
    src = np.concatenate([eu, ev])
    dst = np.concatenate([ev, eu])
    edge_index = torch.from_numpy(np.vstack([src, dst]))
    x = torch.from_numpy(d["features"].astype(np.float32))
    y = d["y"].astype(np.int64)
    str_y = d["str_y"].astype(np.int64) if "str_y" in d else None
    attr_y = d["attr_y"].astype(np.int64) if "attr_y" in d else None
    return Data(x=x, edge_index=edge_index, num_nodes=n), y, str_y, attr_y


def load_track2_bin_as_pyg_from_npz(npz_path):
    d = np.load(npz_path)
    n = int(d["num_nodes"])
    src = d["edge_src"].astype(np.int64)
    dst = d["edge_dst"].astype(np.int64)
    edge_index = torch.from_numpy(np.vstack([src, dst]))
    x = torch.from_numpy(d["features"].astype(np.float32))
    y = d["y"].astype(np.int64)
    return Data(x=x, edge_index=edge_index, num_nodes=n), y, None, None


def std_scale(x):
    s = np.std(x)
    if s < 1e-12:
        return np.zeros_like(x)
    return (x - np.mean(x)) / s


def run_single_seed(data, edge_index, y, str_y, attr_y, args, seed, out_dir, save_scores=False):
    seed_everything(seed)
    t_start = time.time()
    peak_rss = get_rss_mb() or 0.0

    device = torch.device("cpu")
    x = data.x.to(device)
    ei = edge_index.to(device)

    input_dim = x.size(1)
    emb_dim = args.emb_dim
    lr = args.lr
    alpha = args.alpha

    struct_model = NeiVar(input_dim, emb_dim).to(device)
    context_model = Recon(input_dim, emb_dim, GIN).to(device)
    str_opt = Adam(struct_model.parameters(), lr=lr, weight_decay=args.weight_decay)
    attr_opt = Adam(context_model.parameters(), lr=lr, weight_decay=args.weight_decay)

    losses = []
    for e in range(args.epochs):
        var_loss = torch.tensor(0.0, device=device)
        if e < args.str_epoch:
            struct_model.train()
            neg_edge = pyg_utils.negative_sampling(ei, num_nodes=data.num_nodes, num_neg_samples=ei.size(1))
            pos_loss = struct_model(x, ei)
            neg_loss = struct_model(x, neg_edge)
            var_loss = torch.mean(pos_loss) - torch.mean(neg_loss)

        context_model.train()
        recon_loss = torch.mean(context_model(x, ei))

        attr_opt.zero_grad()
        recon_loss.backward()
        attr_opt.step()

        if e < args.str_epoch:
            str_opt.zero_grad()
            var_loss.backward()
            str_opt.step()

        losses.append(float((recon_loss + alpha * var_loss).item()))
        rss = get_rss_mb()
        if rss is not None and rss > peak_rss:
            peak_rss = rss

    with torch.no_grad():
        struct_model.eval()
        context_model.eval()
        score_recon = context_model(x, ei).cpu().numpy()
        score_var = struct_model(x, ei).cpu().numpy()
        score_recon = np.nan_to_num(score_recon, nan=0.0, posinf=0.0, neginf=0.0)
        score_var = np.nan_to_num(score_var, nan=0.0, posinf=0.0, neginf=0.0)
        final_scores = std_scale(score_recon) + alpha * std_scale(score_var)

    elapsed = time.time() - t_start
    metrics = compute_all_metrics(y, final_scores, str_y=str_y, attr_y=attr_y)
    record = {
        "model": "VGOD",
        "track": args.track,
        "dataset": args.dataset,
        "seed": seed,
        "epochs": args.epochs,
        "str_epochs": args.str_epoch,
        "final_loss": losses[-1],
        "elapsed_sec": round(elapsed, 3),
        "peak_rss_mb": round(peak_rss, 2) if peak_rss else None,
        "hyperparameters": {
            "emb_dim": emb_dim,
            "lr": lr,
            "weight_decay": args.weight_decay,
            "epochs": args.epochs,
            "str_epoch": args.str_epoch,
            "alpha": alpha,
            "context_gnn": "GIN",
            "self_loops_added": True,
        },
        "metrics": metrics,
    }

    if save_scores:
        np.save(os.path.join(out_dir, f"VGOD_{args.track}_{args.dataset}_scores_seed{seed}.npy"), final_scores.astype(np.float32))
        order = np.lexsort((np.arange(len(final_scores)), -final_scores))
        np.save(os.path.join(out_dir, f"VGOD_{args.track}_{args.dataset}_ranking_seed{seed}.npy"), order.astype(np.int32))
        save_curve_data(y, final_scores, os.path.join(out_dir, f"VGOD_{args.track}_{args.dataset}_curves_seed{seed}.npz"))

    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", choices=["track1", "track2"], required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--seeds", type=int, default=15)
    parser.add_argument("--start-seed", type=int, default=1)
    parser.add_argument("--emb-dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--str-epoch", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=1.0)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[VGOD] track={args.track} dataset={args.dataset} seeds={args.seeds} data={args.data_path}", flush=True)
    if args.track == "track1":
        data, y, str_y, attr_y = load_track1_as_pyg(args.data_path)
    else:
        data, y, str_y, attr_y = load_track2_bin_as_pyg_from_npz(args.data_path)

    # Matching original train_sep.py: add self-loops
    edge_index = pyg_utils.add_self_loops(data.edge_index, num_nodes=data.num_nodes)[0]
    print(f"  Loaded graph: N={data.num_nodes:,}, E_dir={edge_index.size(1):,}, F={data.x.size(1)}, ano={int(y.sum()):,} ({100*y.mean():.2f}%)", flush=True)

    records = []
    out_json = os.path.join(args.out_dir, f"VGOD_{args.track}_{args.dataset}_results.json")
    for i in range(args.seeds):
        seed = args.start_seed + i
        rec = run_single_seed(data, edge_index, y, str_y, attr_y, args, seed, args.out_dir, save_scores=(i == 0))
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
