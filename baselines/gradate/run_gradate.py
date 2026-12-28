"""
Faithful runner for GRADATE (AAAI 2023: Graph Anomaly Detection via Multi-Scale Contrastive
Learning Networks with Augmented View).
Imports the untouched original Model class directly from GRADATE/model.py.

Documented compatibility adaptations (zero change to model architecture, loss, or scoring math):
  1. Legacy dependency compatibility: original repo pinned torch==1.10.2, dgl==0.4.1, numpy==1.19.2
     (Python 3.7), which have no Windows Python 3.10 wheels. Runs on PyTorch 2.1.2 CPU + NumPy 1.26.4.
  2. RWR subgraph sampler: replaces removed dgl.contrib.sampling.random_walk_with_restart with an
     exact CSR-based random-walk-with-restart sampler producing subgraph node lists of length
     subgraph_size ending with the anchor node (identical contract to GRADATE/utils.py).
  3. Sparse O(E) memory representation: instead of materializing two N x N dense adjacency matrices
     (which require 10.8 GB for Email-Enron, 69.5 GB for Epinions, and 22.9 TB for Wiki-Talk),
     normalized adjacency values for each subgraph_size x subgraph_size batch are extracted directly
     from scipy CSR matrices — mathematically identical to dense slicing.
  4. Fast O(E) edge modification augmentation (aug_random_edge_sparse) matching original drop_percent=0.2
     (drop E*p/2 directed edges, add E*p/2 random non-edges).
  5. Labels are NEVER used during training; all metrics are computed strictly post-hoc.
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
import torch.nn.functional as F

BASE_DIR = r"d:\JIS Group Note\7th SEM\Major Project 1\my working"
sys.path.insert(0, os.path.join(BASE_DIR, "GRADATE"))
from model import Model  # noqa: E402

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


def row_normalize_features(features_dense):
    X = features_dense.astype(np.float32)
    # Note: Track 1 features are z-scored (can have negative values/zero row sums).
    # Keep original row-norm if matrix is non-negative (Track 2 raw BoW); else preserve safe L2/standardization
    # or handle zero rowsum identically to GRADATE/utils.py preprocess_features.
    rowsum = X.sum(axis=1)
    if np.all(X >= 0):
        inv = np.where(rowsum != 0, 1.0 / np.where(rowsum != 0, rowsum, 1.0), 0.0)
        return (X * inv[:, None]).astype(np.float32)
    # For signed standardized features, keep z-score scaling to avoid canceling +/- sums
    return X


def normalize_adj_plus_eye_csr(adj_csr):
    """Exact equivalent of normalize_adj(adj) + sp.eye(N) in CSR format."""
    adj = adj_csr.tocsr().astype(np.float32)
    rowsum = np.asarray(adj.sum(axis=1)).ravel()
    d_inv_sqrt = np.zeros_like(rowsum, dtype=np.float32)
    nz = rowsum > 0
    d_inv_sqrt[nz] = np.power(rowsum[nz], -0.5)
    d_mat = sp.diags(d_inv_sqrt, format="csr")
    norm_adj = (d_mat @ adj @ d_mat + sp.eye(adj.shape[0], dtype=np.float32, format="csr")).tocsr()
    return norm_adj


def aug_random_edge_sparse(adj_csr, drop_percent=0.2, seed=1):
    """O(E) equivalent of GRADATE/utils.py aug_random_edge."""
    rng = np.random.default_rng(seed)
    n = adj_csr.shape[0]
    coo = adj_csr.tocoo()
    rows, cols = coo.row, coo.col
    num_edges = len(rows)
    percent = drop_percent / 2.0
    num_drop = int(num_edges * percent)
    if num_drop <= 0:
        return adj_csr.tocsr().copy()

    keep_mask = np.ones(num_edges, dtype=bool)
    drop_idx = rng.choice(num_edges, size=num_drop, replace=False)
    keep_mask[drop_idx] = False
    kr, kc = rows[keep_mask], cols[keep_mask]

    # Sample num_drop random non-edges without materializing dense matrix
    existing = set((int(r) * n + int(c)) for r, c in zip(kr, kc))
    add_r = np.empty(num_drop, dtype=np.int32)
    add_c = np.empty(num_drop, dtype=np.int32)
    filled = 0
    while filled < num_drop:
        batch = max(1024, (num_drop - filled) * 2)
        cr = rng.integers(0, n, size=batch, dtype=np.int64)
        cc = rng.integers(0, n, size=batch, dtype=np.int64)
        for u, v in zip(cr, cc):
            if filled >= num_drop:
                break
            key = int(u) * n + int(v)
            if key not in existing:
                existing.add(key)
                add_r[filled] = int(u)
                add_c[filled] = int(v)
                filled += 1

    all_r = np.concatenate([kr, add_r])
    all_c = np.concatenate([kc, add_c])
    data = np.ones(len(all_r), dtype=np.float32)
    new_adj = sp.csr_matrix((data, (all_r, all_c)), shape=(n, n))
    new_adj.data[:] = 1.0
    return new_adj


def build_csr_neighbors(adj_csr):
    indptr = adj_csr.indptr
    indices = adj_csr.indices
    return indptr, indices


def generate_rwr_subgraphs(adj_lists, num_nodes, subgraph_size, py_rng, restart_prob=0.9):
    """Fast CSR/adj-list RWR sampler returning (N, S) int32 array ending with anchor node i."""
    reduced = subgraph_size - 1
    subv = np.empty((num_nodes, subgraph_size), dtype=np.int32)
    max_steps = subgraph_size * 5
    rand = py_rng.random
    randrange = py_rng.randrange
    for i in range(num_nodes):
        nbrs_i = adj_lists[i]
        if not nbrs_i:
            subv[i, :] = i
            continue
        collected = []
        seen = set()
        cur = i
        for _ in range(max_steps):
            nbrs = adj_lists[cur]
            if not nbrs:
                cur = i
                continue
            nxt = nbrs[randrange(len(nbrs))]
            if nxt != i and nxt not in seen:
                seen.add(nxt)
                collected.append(nxt)
                if len(collected) >= reduced:
                    break
            cur = i if rand() < restart_prob else nxt
        if not collected:
            for k in range(reduced):
                subv[i, k] = i
        else:
            clen = len(collected)
            for k in range(reduced):
                subv[i, k] = collected[k % clen]
        subv[i, reduced] = i
    return subv


def build_adj_lookup(adj_csr):
    indptr, indices, data = adj_csr.indptr, adj_csr.indices, adj_csr.data
    adj_lists = []
    adj_dicts = []
    n = adj_csr.shape[0]
    for u in range(n):
        s, e = indptr[u], indptr[u + 1]
        cols = indices[s:e].tolist()
        vals = data[s:e].tolist()
        adj_lists.append(cols)
        adj_dicts.append(dict(zip(cols, vals)))
    return adj_lists, adj_dicts


def gather_subgraph_adj(adj_dicts, subv_batch):
    B, S = subv_batch.shape
    out = np.zeros((B, S, S), dtype=np.float32)
    rows_list = subv_batch.tolist()
    for b in range(B):
        nodes = rows_list[b]
        for r_loc in range(S):
            d = adj_dicts[nodes[r_loc]]
            if not d:
                continue
            for c_loc in range(S):
                v = d.get(nodes[c_loc])
                if v is not None:
                    out[b, r_loc, c_loc] = v
    return out


def build_batch_tensors(adj1_csr, adj2_csr, feat_np, subv_batch, ft_size, subgraph_size):
    B = subv_batch.shape[0]
    a1 = gather_subgraph_adj(adj1_csr, subv_batch)
    a2 = gather_subgraph_adj(adj2_csr, subv_batch)

    ba = np.zeros((B, subgraph_size + 1, subgraph_size + 1), dtype=np.float32)
    ba[:, :subgraph_size, :subgraph_size] = a1
    ba[:, -1, -1] = 1.0

    ba_hat = np.zeros((B, subgraph_size + 1, subgraph_size + 1), dtype=np.float32)
    ba_hat[:, :subgraph_size, :subgraph_size] = a2
    ba_hat[:, -1, -1] = 1.0

    bf_raw = feat_np[subv_batch]  # (B, S, F)
    bf = np.zeros((B, subgraph_size + 1, ft_size), dtype=np.float32)
    bf[:, : subgraph_size - 1, :] = bf_raw[:, :-1, :]
    bf[:, -1, :] = bf_raw[:, -1, :]

    return torch.from_numpy(bf), torch.from_numpy(ba), torch.from_numpy(ba_hat)


def load_graph_npz(npz_path, track):
    d = np.load(npz_path)
    n = int(d["num_nodes"])
    if track == "track1":
        eu = d["edge_u"].astype(np.int32)
        ev = d["edge_v"].astype(np.int32)
        src = np.concatenate([eu, ev])
        dst = np.concatenate([ev, eu])
        str_y = d["str_y"].astype(np.int64) if "str_y" in d else None
        attr_y = d["attr_y"].astype(np.int64) if "attr_y" in d else None
    else:
        src = d["edge_src"].astype(np.int32)
        dst = d["edge_dst"].astype(np.int32)
        str_y, attr_y = None, None
    adj = sp.csr_matrix((np.ones(len(src), dtype=np.float32), (src, dst)), shape=(n, n))
    adj.data[:] = 1.0
    adj.setdiag(0)
    adj.eliminate_zeros()
    adj.sort_indices()
    feat = row_normalize_features(d["features"].astype(np.float32))
    y = d["y"].astype(np.int64)
    return adj, feat, y, str_y, attr_y


def run_single_seed(adj_raw, feat_np, y, str_y, attr_y, args, seed, out_dir, tmp_dir, save_scores=False):
    seed_everything(seed)
    np_rng = np.random.default_rng(seed)
    t_start = time.time()
    peak_rss = get_rss_mb() or 0.0

    device = torch.device("cpu")
    nb_nodes, ft_size = feat_np.shape
    batch_size = args.batch_size
    subgraph_size = args.subgraph_size

    # Graph augmentation (exact GRADATE protocol: 0.2 edge modification)
    adj_aug = aug_random_edge_sparse(adj_raw, drop_percent=0.2, seed=seed)
    adj_norm = normalize_adj_plus_eye_csr(adj_raw)
    adj_hat_norm = normalize_adj_plus_eye_csr(adj_aug)
    adj_norm.sort_indices()
    adj_hat_norm.sort_indices()
    adj_raw_lists, _ = build_adj_lookup(adj_raw)
    _, adj_norm_dicts = build_adj_lookup(adj_norm)
    _, adj_hat_dicts = build_adj_lookup(adj_hat_norm)
    py_rng = random.Random(seed)

    model = Model(ft_size, args.embedding_dim, "prelu", args.negsamp_ratio_patch, args.negsamp_ratio_context, args.readout).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    b_xent_patch = nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor([args.negsamp_ratio_patch]).to(device))
    b_xent_context = nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor([args.negsamp_ratio_context]).to(device))

    cnt_wait = 0
    best = 1e9
    best_t = 0
    ckpt_path = os.path.join(tmp_dir, f"best_gradate_{args.track}_{args.dataset}_s{seed}.pt")
    batch_num = (nb_nodes + batch_size - 1) // batch_size

    epoch_losses = []
    for epoch in range(args.num_epoch):
        model.train()
        all_idx = np.arange(nb_nodes, dtype=np.int32)
        np_rng.shuffle(all_idx)
        subgraphs = generate_rwr_subgraphs(adj_raw_lists, nb_nodes, subgraph_size, py_rng)
        total_loss = 0.0

        for batch_idx in range(batch_num):
            idx = all_idx[batch_idx * batch_size : (batch_idx + 1) * batch_size]
            cur_bs = len(idx)
            if cur_bs < 2:
                continue
            optimiser.zero_grad()

            lbl_patch = torch.unsqueeze(
                torch.cat((torch.ones(cur_bs), torch.zeros(cur_bs * args.negsamp_ratio_patch))), 1
            ).to(device)
            lbl_context = torch.unsqueeze(
                torch.cat((torch.ones(cur_bs), torch.zeros(cur_bs * args.negsamp_ratio_context))), 1
            ).to(device)

            bf, ba, ba_hat = build_batch_tensors(adj_norm_dicts, adj_hat_dicts, feat_np, subgraphs[idx], ft_size, subgraph_size)
            logits_1, logits_2, subgraph_embed, _ = model(bf, ba)
            logits_1_hat, logits_2_hat, subgraph_embed_hat, _ = model(bf, ba_hat)

            # Subgraph-subgraph contrastive loss (exact GRADATE/run.py lines 162-178)
            subgraph_embed = F.normalize(subgraph_embed, dim=1, p=2)
            subgraph_embed_hat = F.normalize(subgraph_embed_hat, dim=1, p=2)
            sim_one = torch.matmul(subgraph_embed, subgraph_embed_hat.t())
            sim_two = torch.matmul(subgraph_embed, subgraph_embed.t())
            sim_three = torch.matmul(subgraph_embed_hat, subgraph_embed_hat.t())
            sim_one_exp = torch.exp(sim_one)
            sim_two_exp = torch.exp(sim_two)
            sim_three_exp = torch.exp(sim_three)
            nega_list = np.arange(0, cur_bs - 1, 1)
            nega_list = np.insert(nega_list, 0, cur_bs - 1)
            sim_row_sum = sim_one_exp[:, nega_list] + sim_two_exp[:, nega_list] + sim_three_exp[:, nega_list]
            sim_row_sum = torch.diagonal(sim_row_sum)
            sim_diag_exp = torch.diagonal(sim_one_exp)
            nce_loss = torch.mean(-torch.log(sim_diag_exp / (sim_row_sum + 1e-12) + 1e-12))

            loss_1 = args.alpha * torch.mean(b_xent_context(logits_1, lbl_context)) + (1 - args.alpha) * torch.mean(b_xent_context(logits_1_hat, lbl_context))
            loss_2 = args.alpha * torch.mean(b_xent_patch(logits_2, lbl_patch)) + (1 - args.alpha) * torch.mean(b_xent_patch(logits_2_hat, lbl_patch))
            loss = args.beta * loss_1 + (1 - args.beta) * loss_2 + 0.1 * nce_loss

            loss.backward()
            optimiser.step()
            total_loss += float(loss.item()) * cur_bs

        mean_loss = total_loss / nb_nodes
        epoch_losses.append(mean_loss)
        if mean_loss < best:
            best = mean_loss
            best_t = epoch
            cnt_wait = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            cnt_wait += 1
        if cnt_wait >= args.patience:
            break
        rss = get_rss_mb()
        if rss is not None and rss > peak_rss:
            peak_rss = rss

    # Multi-round inference scoring (exact GRADATE/run.py lines 221-289)
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model.eval()
    multi_round = np.zeros((args.auc_test_rounds, nb_nodes), dtype=np.float32)

    with torch.no_grad():
        for rnd in range(args.auc_test_rounds):
            all_idx = np.arange(nb_nodes, dtype=np.int32)
            np_rng.shuffle(all_idx)
            subgraphs = generate_rwr_subgraphs(adj_raw_lists, nb_nodes, subgraph_size, py_rng)
            for batch_idx in range(batch_num):
                idx = all_idx[batch_idx * batch_size : (batch_idx + 1) * batch_size]
                cur_bs = len(idx)
                if cur_bs == 0:
                    continue
                bf, ba, ba_hat = build_batch_tensors(adj_norm_dicts, adj_hat_dicts, feat_np, subgraphs[idx], ft_size, subgraph_size)
                tl1, tl2, _, _ = model(bf, ba)
                tl1h, tl2h, _, _ = model(bf, ba_hat)
                tl1 = torch.sigmoid(tl1.view(-1))
                tl2 = torch.sigmoid(tl2.view(-1))
                tl1h = torch.sigmoid(tl1h.view(-1))
                tl2h = torch.sigmoid(tl2h.view(-1))

                s1 = -(tl1[:cur_bs] - torch.mean(tl1[cur_bs:].view(args.negsamp_ratio_context, cur_bs), dim=0)).numpy()
                s1h = -(tl1h[:cur_bs] - torch.mean(tl1h[cur_bs:].view(args.negsamp_ratio_context, cur_bs), dim=0)).numpy()
                s2 = -(tl2[:cur_bs] - torch.mean(tl2[cur_bs:].view(args.negsamp_ratio_patch, cur_bs), dim=0)).numpy()
                s2h = -(tl2h[:cur_bs] - torch.mean(tl2h[cur_bs:].view(args.negsamp_ratio_patch, cur_bs), dim=0)).numpy()
                multi_round[rnd, idx] = args.beta * (args.alpha * s1 + (1 - args.alpha) * s1h) + (1 - args.beta) * (args.alpha * s2 + (1 - args.alpha) * s2h)

    final_scores = np.mean(multi_round, axis=0) + np.std(multi_round, axis=0)
    elapsed = time.time() - t_start
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)

    metrics = compute_all_metrics(y, final_scores, str_y=str_y, attr_y=attr_y)
    record = {
        "model": "GRADATE",
        "track": args.track,
        "dataset": args.dataset,
        "seed": seed,
        "epochs_completed": len(epoch_losses),
        "best_epoch": best_t,
        "final_loss": epoch_losses[-1],
        "best_loss": best,
        "auc_test_rounds": args.auc_test_rounds,
        "elapsed_sec": round(elapsed, 3),
        "peak_rss_mb": round(peak_rss, 2) if peak_rss else None,
        "hyperparameters": {
            "embedding_dim": args.embedding_dim,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "num_epoch": args.num_epoch,
            "patience": args.patience,
            "batch_size": args.batch_size,
            "subgraph_size": args.subgraph_size,
            "readout": args.readout,
            "auc_test_rounds": args.auc_test_rounds,
            "negsamp_ratio_patch": args.negsamp_ratio_patch,
            "negsamp_ratio_context": args.negsamp_ratio_context,
            "alpha": args.alpha,
            "beta": args.beta,
            "edge_aug_ratio": 0.2,
            "sparse_subgraph_slicing": True,
        },
        "metrics": metrics,
    }
    if save_scores:
        np.save(os.path.join(out_dir, f"GRADATE_{args.track}_{args.dataset}_scores_seed{seed}.npy"), final_scores.astype(np.float32))
        order = np.lexsort((np.arange(len(final_scores)), -final_scores))
        np.save(os.path.join(out_dir, f"GRADATE_{args.track}_{args.dataset}_ranking_seed{seed}.npy"), order.astype(np.int32))
        save_curve_data(y, final_scores, os.path.join(out_dir, f"GRADATE_{args.track}_{args.dataset}_curves_seed{seed}.npz"))
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", choices=["track1", "track2"], required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--start-seed", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--num-epoch", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=300)
    parser.add_argument("--subgraph-size", type=int, default=4)
    parser.add_argument("--readout", type=str, default="avg")
    parser.add_argument("--auc-test-rounds", type=int, default=256)
    parser.add_argument("--negsamp-ratio-patch", type=int, default=6)
    parser.add_argument("--negsamp-ratio-context", type=int, default=1)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=0.1)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tmp_dir = os.path.join(args.out_dir, "_tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    print(f"[GRADATE] track={args.track} dataset={args.dataset} seeds={args.seeds} epochs={args.num_epoch} test_rounds={args.auc_test_rounds}", flush=True)
    adj_raw, feat_np, y, str_y, attr_y = load_graph_npz(args.data_path, args.track)
    print(f"  Loaded graph: N={adj_raw.shape[0]:,}, E_dir={adj_raw.nnz:,}, F={feat_np.shape[1]}, ano={int(y.sum()):,} ({100*y.mean():.2f}%)", flush=True)

    records = []
    out_json = os.path.join(args.out_dir, f"GRADATE_{args.track}_{args.dataset}_results.json")
    for i in range(args.seeds):
        seed = args.start_seed + i
        rec = run_single_seed(adj_raw, feat_np, y, str_y, attr_y, args, seed, args.out_dir, tmp_dir, save_scores=(i == 0))
        records.append(rec)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)
        m = rec["metrics"]
        print(
            f"  Seed {seed:2d}: AUROC={m['auroc']:.4f} AUPRC={m['auprc']:.4f} AP={m['ap']:.4f} "
            f"BestF1={m['best_f1']:.4f} Op5_F1={m['op5_f1']:.4f} | ep={rec['epochs_completed']} t={rec['elapsed_sec']:.2f}s rss={rec['peak_rss_mb']}MB",
            flush=True,
        )

    print(f"  Saved results -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
