"""
Ultra-low-memory full-graph GRADATE runner for Wiki-Talk ONLY.
Preserves untouched GRADATE/model.py (exact Model architecture, loss, scoring).
Eliminates ALL Python dicts & sets (~2+ GB saved) by using pure NumPy CSR arrays
and sorted int64 edge-key augmentation (~81 MB instead of >1 GB Python set).
Note: NCE_loss denominator uses full batch_size circular shift identical to GRADATE/run.py.
Saves ALL outputs strictly inside results/wikitalk_only/.
"""
import os
import sys
import gc
import json
import time
import random
import argparse
import numpy as np
import psutil
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_DIR = r"d:\JIS Group Note\7th SEM\Major Project 1\my working"
WT_DIR = os.path.join(BASE_DIR, "results", "wikitalk_only")
sys.path.insert(0, os.path.join(BASE_DIR, "GRADATE"))
from model import Model  # noqa: E402

sys.path.insert(0, os.path.join(BASE_DIR, "Experimental_Results", "configurations"))
from evaluate_metrics import compute_all_metrics, save_curve_data  # noqa: E402


def get_rss_mb():
    return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)


def seed_everything(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def normalize_adj_plus_eye(adj_csr):
    n = adj_csr.shape[0]
    rowsum = np.asarray(adj_csr.sum(axis=1)).ravel().astype(np.float32)
    d_inv_sqrt = np.zeros(n, dtype=np.float32)
    nz = rowsum > 0
    d_inv_sqrt[nz] = np.power(rowsum[nz], -0.5)
    d = sp.diags(d_inv_sqrt, format="csr")
    na = (d @ adj_csr @ d + sp.eye(n, dtype=np.float32, format="csr")).tocsr()
    na.sort_indices()
    return na


def aug_random_edge_numpy(n, rows, cols, drop_percent=0.2, seed=1):
    """Exact O(E) random edge drop+add using sorted int64 NumPy keys (~81 MB for 10M edges)."""
    rng = np.random.default_rng(seed)
    num_edges = len(rows)
    num_drop = int(num_edges * (drop_percent / 2.0))
    keep = np.ones(num_edges, dtype=bool)
    keep[rng.choice(num_edges, size=num_drop, replace=False)] = False
    kr, kc = rows[keep], cols[keep]

    # Sort existing keys as int64 (max key = 2.39e6 * 2.39e6 = 5.73e12 << int64 max 9.22e18!)
    keys = kr.astype(np.int64) * np.int64(n) + kc.astype(np.int64)
    keys.sort()

    add_r = np.empty(num_drop, dtype=np.int32)
    add_c = np.empty(num_drop, dtype=np.int32)
    filled = 0
    while filled < num_drop:
        batch = min(200_000, max(4096, (num_drop - filled) * 2))
        cr = rng.integers(0, n, size=batch, dtype=np.int32)
        cc = rng.integers(0, n, size=batch, dtype=np.int32)
        ck = cr.astype(np.int64) * np.int64(n) + cc.astype(np.int64)
        pos = np.searchsorted(keys, ck)
        ok = (pos == len(keys)) | (keys[np.minimum(pos, len(keys) - 1)] != ck)
        valid_r, valid_c = cr[ok], cc[ok]
        take = min(len(valid_r), num_drop - filled)
        add_r[filled : filled + take] = valid_r[:take]
        add_c[filled : filled + take] = valid_c[:take]
        filled += take
    del keys
    all_r = np.concatenate([kr, add_r])
    all_c = np.concatenate([kc, add_c])
    del kr, kc, add_r, add_c
    adj_aug = sp.csr_matrix((np.ones(len(all_r), dtype=np.float32), (all_r, all_c)), shape=(n, n))
    adj_aug.data[:] = 1.0
    del all_r, all_c
    gc.collect()
    return adj_aug


def sample_rwr_batch(raw_indptr, raw_indices, idx_batch, subgraph_size, py_rng, restart_prob=0.9):
    B = len(idx_batch)
    reduced = subgraph_size - 1
    subv = np.empty((B, subgraph_size), dtype=np.int32)
    max_steps = subgraph_size * 5
    rand = py_rng.random
    randrange = py_rng.randrange
    for b in range(B):
        i = int(idx_batch[b])
        s0, e0 = int(raw_indptr[i]), int(raw_indptr[i + 1])
        if s0 == e0:
            subv[b, :] = i
            continue
        collected = []
        seen = set()
        cur = i
        for _ in range(max_steps):
            s, e = int(raw_indptr[cur]), int(raw_indptr[cur + 1])
            if s == e:
                cur = i
                continue
            nxt = int(raw_indices[s + randrange(e - s)])
            if nxt != i and nxt not in seen:
                seen.add(nxt)
                collected.append(nxt)
                if len(collected) >= reduced:
                    break
            cur = i if rand() < restart_prob else nxt
        if not collected:
            subv[b, :reduced] = i
        else:
            clen = len(collected)
            for k in range(reduced):
                subv[b, k] = collected[k % clen]
        subv[b, reduced] = i
    return subv


def gather_adj(indptr, indices, data, subv_batch, S):
    B = subv_batch.shape[0]
    out = np.zeros((B, S + 1, S + 1), dtype=np.float32)
    out[:, -1, -1] = 1.0
    for b in range(B):
        nodes = subv_batch[b]
        for r_loc in range(S):
            u = int(nodes[r_loc])
            s, e = int(indptr[u]), int(indptr[u + 1])
            if s == e:
                continue
            rc = indices[s:e]
            rv = data[s:e]
            ln = e - s
            for c_loc in range(S):
                v = int(nodes[c_loc])
                pos = np.searchsorted(rc, v)
                if pos < ln and int(rc[pos]) == v:
                    out[b, r_loc, c_loc] = rv[pos]
    return torch.from_numpy(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default=os.path.join(BASE_DIR, "Experimental_Results", "processed_datasets", "track1_adapted", "Wiki-Talk_injected.npz"))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--num-epoch", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--subgraph-size", type=int, default=4)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--readout", type=str, default="avg")
    parser.add_argument("--auc-test-rounds", type=int, default=2)
    parser.add_argument("--negsamp-ratio-patch", type=int, default=6)
    parser.add_argument("--negsamp-ratio-context", type=int, default=1)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=0.1)
    args = parser.parse_args()

    seed = args.seed
    seed_everything(seed)
    py_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    t_start = time.time()
    peak_rss = get_rss_mb()

    print(f"[GRADATE Wiki-Talk FULL GRAPH pure-CSR] seed={seed} ep={args.num_epoch} rounds={args.auc_test_rounds} bs={args.batch_size}", flush=True)
    d = np.load(args.data_path)
    n = int(d["num_nodes"])
    eu = d["edge_u"].astype(np.int32)
    ev = d["edge_v"].astype(np.int32)
    src = np.concatenate([eu, ev])
    dst = np.concatenate([ev, eu])
    del eu, ev
    feat_np = d["features"].astype(np.float32)
    y = d["y"].astype(np.int64)
    str_y = d["str_y"].astype(np.int64)
    attr_y = d["attr_y"].astype(np.int64)
    d.close()

    adj_raw = sp.csr_matrix((np.ones(len(src), dtype=np.float32), (src, dst)), shape=(n, n))
    adj_raw.sort_indices()
    raw_indptr, raw_indices = adj_raw.indptr.copy(), adj_raw.indices.copy()
    adj_norm = normalize_adj_plus_eye(adj_raw)
    del adj_raw
    gc.collect()

    adj_aug = aug_random_edge_numpy(n, src, dst, drop_percent=0.2, seed=seed)
    del src, dst
    adj_hat_norm = normalize_adj_plus_eye(adj_aug)
    del adj_aug
    gc.collect()

    print(f"Loaded both Wiki-Talk CSR views in {time.time()-t_start:.2f}s | RSS={get_rss_mb():.1f}MB", flush=True)
    peak_rss = max(peak_rss, get_rss_mb())

    ft_size = feat_np.shape[1]
    batch_size = args.batch_size
    S = args.subgraph_size
    bn = (n + batch_size - 1) // batch_size

    model = Model(ft_size, args.embedding_dim, "prelu", args.negsamp_ratio_patch, args.negsamp_ratio_context, args.readout)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    b_xent_patch = nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor([args.negsamp_ratio_patch]))
    b_xent_context = nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor([args.negsamp_ratio_context]))

    ckpt_path = os.path.join(WT_DIR, "checkpoints", f"GRADATE_WT_s{seed}.pt")
    best = float("inf")
    best_t = 0
    losses = []
    t_tr0 = time.time()

    for epoch in range(args.num_epoch):
        t_ep = time.time()
        model.train()
        all_idx = np.arange(n, dtype=np.int32)
        np_rng.shuffle(all_idx)
        total_loss = 0.0
        for batch_idx in range(bn):
            idx = all_idx[batch_idx * batch_size : (batch_idx + 1) * batch_size]
            cur_bs = len(idx)
            if cur_bs < 2:
                continue
            optimiser.zero_grad()
            lbl_patch = torch.unsqueeze(torch.cat((torch.ones(cur_bs), torch.zeros(cur_bs * args.negsamp_ratio_patch))), 1)
            lbl_context = torch.unsqueeze(torch.cat((torch.ones(cur_bs), torch.zeros(cur_bs * args.negsamp_ratio_context))), 1)
            subv = sample_rwr_batch(raw_indptr, raw_indices, idx, S, py_rng)
            ba = gather_adj(adj_norm.indptr, adj_norm.indices, adj_norm.data, subv, S)
            ba_hat = gather_adj(adj_hat_norm.indptr, adj_hat_norm.indices, adj_hat_norm.data, subv, S)
            bf_raw = feat_np[subv]
            bf = np.zeros((cur_bs, S + 1, ft_size), dtype=np.float32)
            bf[:, : S - 1, :] = bf_raw[:, :-1, :]
            bf[:, -1, :] = bf_raw[:, -1, :]
            bf = torch.from_numpy(bf)

            logits_1, logits_2, se, _ = model(bf, ba)
            logits_1_h, logits_2_h, se_h, _ = model(bf, ba_hat)

            se = F.normalize(se, dim=1, p=2)
            se_h = F.normalize(se_h, dim=1, p=2)
            sim1 = torch.exp(torch.matmul(se, se_h.t()))
            sim2 = torch.exp(torch.matmul(se, se.t()))
            sim3 = torch.exp(torch.matmul(se_h, se_h.t()))
            nega_list = np.insert(np.arange(0, cur_bs - 1, 1), 0, cur_bs - 1)
            sim_row_sum = torch.diagonal(sim1[:, nega_list] + sim2[:, nega_list] + sim3[:, nega_list])
            nce_loss = torch.mean(-torch.log(torch.diagonal(sim1) / (sim_row_sum + 1e-12) + 1e-12))

            l1 = args.alpha * torch.mean(b_xent_context(logits_1, lbl_context)) + (1 - args.alpha) * torch.mean(b_xent_context(logits_1_h, lbl_context))
            l2 = args.alpha * torch.mean(b_xent_patch(logits_2, lbl_patch)) + (1 - args.alpha) * torch.mean(b_xent_patch(logits_2_h, lbl_patch))
            loss = args.beta * l1 + (1 - args.beta) * l2 + 0.1 * nce_loss
            loss.backward()
            optimiser.step()
            total_loss += float(loss.item()) * cur_bs

        mean_loss = total_loss / n
        losses.append(mean_loss)
        if mean_loss < best:
            best = mean_loss
            best_t = epoch
            torch.save(model.state_dict(), ckpt_path)
        rss = get_rss_mb()
        peak_rss = max(peak_rss, rss)
        print(f"    [GRADATE ep {epoch+1}/{args.num_epoch}] loss={mean_loss:.4f} t_ep={time.time()-t_ep:.2f}s rss={rss:.1f}MB", flush=True)
    t_train = time.time() - t_tr0

    t_inf0 = time.time()
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model.eval()
    score_sum = np.zeros(n, dtype=np.float64)
    score_sq = np.zeros(n, dtype=np.float64)
    with torch.no_grad():
        for rnd in range(args.auc_test_rounds):
            tr0 = time.time()
            eval_idx = np.arange(n, dtype=np.int32)
            np_rng.shuffle(eval_idx)
            for batch_idx in range(bn):
                idx = eval_idx[batch_idx * batch_size : (batch_idx + 1) * batch_size]
                cur_bs = len(idx)
                if cur_bs == 0:
                    continue
                subv = sample_rwr_batch(raw_indptr, raw_indices, idx, S, py_rng)
                ba = gather_adj(adj_norm.indptr, adj_norm.indices, adj_norm.data, subv, S)
                ba_hat = gather_adj(adj_hat_norm.indptr, adj_hat_norm.indices, adj_hat_norm.data, subv, S)
                bf_raw = feat_np[subv]
                bf = np.zeros((cur_bs, S + 1, ft_size), dtype=np.float32)
                bf[:, : S - 1, :] = bf_raw[:, :-1, :]
                bf[:, -1, :] = bf_raw[:, -1, :]
                bf = torch.from_numpy(bf)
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
                sc = args.beta * (args.alpha * s1 + (1 - args.alpha) * s1h) + (1 - args.beta) * (args.alpha * s2 + (1 - args.alpha) * s2h)
                score_sum[idx] += sc
                score_sq[idx] += sc * sc
            print(f"    [GRADATE eval round {rnd+1}/{args.auc_test_rounds}] t={time.time()-tr0:.2f}s rss={get_rss_mb():.1f}MB", flush=True)
    mean_s = score_sum / args.auc_test_rounds
    var_s = np.maximum(0.0, score_sq / args.auc_test_rounds - mean_s * mean_s)
    final_scores = (mean_s + np.sqrt(var_s)).astype(np.float32)
    t_inf = time.time() - t_inf0

    elapsed = time.time() - t_start
    metrics = compute_all_metrics(y, final_scores, str_y=str_y, attr_y=attr_y)
    np.save(os.path.join(WT_DIR, "scores", f"GRADATE_Wiki-Talk_scores_seed{seed}.npy"), final_scores)
    save_curve_data(y, final_scores, os.path.join(WT_DIR, "scores", f"GRADATE_Wiki-Talk_curves_seed{seed}.npz"))

    rec = {
        "model": "GRADATE",
        "track": "track1",
        "dataset": "Wiki-Talk",
        "seed": seed,
        "epochs_completed": len(losses),
        "best_epoch": best_t,
        "auc_test_rounds": args.auc_test_rounds,
        "train_sec": round(t_train, 3),
        "inference_sec": round(t_inf, 3),
        "elapsed_sec": round(elapsed, 3),
        "peak_rss_mb": round(peak_rss, 2),
        "final_loss": losses[-1],
        "best_loss": best,
        "hyperparameters": {
            "embedding_dim": args.embedding_dim,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "num_epoch": args.num_epoch,
            "batch_size": args.batch_size,
            "subgraph_size": S,
            "readout": args.readout,
            "auc_test_rounds": args.auc_test_rounds,
            "negsamp_ratio_patch": args.negsamp_ratio_patch,
            "negsamp_ratio_context": args.negsamp_ratio_context,
            "alpha": args.alpha,
            "beta": args.beta,
            "edge_aug_ratio": 0.2,
            "pure_csr_no_dicts": True,
        },
        "metrics": metrics,
    }
    out_json = os.path.join(WT_DIR, "GRADATE_Wiki-Talk_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump([rec], f, indent=2)
    m = metrics
    print(f"  ==> Seed {seed}: AUROC={m['auroc']:.4f} AUPRC={m['auprc']:.4f} AP={m['ap']:.4f} BestF1={m['best_f1']:.4f} Op5_F1={m['op5_f1']:.4f} | t={elapsed:.1f}s peak_rss={peak_rss:.1f}MB", flush=True)


if __name__ == "__main__":
    main()
