"""
Ultra-low-memory full-graph NLGAD runner for Wiki-Talk ONLY.
Preserves untouched NLGAD/model.py (exact Model architecture, loss, scoring).
Eliminates ALL Python dict overhead (~1.4+ GB saved) by using pure NumPy CSR arrays
(indptr, indices, data: ~122 MB total for 10.16M directed edges).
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
from sklearn.preprocessing import MinMaxScaler

BASE_DIR = r"d:\JIS Group Note\7th SEM\Major Project 1\my working"
WT_DIR = os.path.join(BASE_DIR, "results", "wikitalk_only")
sys.path.insert(0, os.path.join(BASE_DIR, "NLGAD"))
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


def load_wikitalk_csr(npz_path):
    t0 = time.time()
    d = np.load(npz_path)
    n = int(d["num_nodes"])
    eu = d["edge_u"].astype(np.int32)
    ev = d["edge_v"].astype(np.int32)
    src = np.concatenate([eu, ev])
    dst = np.concatenate([ev, eu])
    del eu, ev
    feat = d["features"].astype(np.float32)
    y = d["y"].astype(np.int64)
    str_y = d["str_y"].astype(np.int64)
    attr_y = d["attr_y"].astype(np.int64)
    d.close()

    # Build normalized CSR directly without keeping duplicate raw matrix
    data = np.ones(len(src), dtype=np.float32)
    adj = sp.csr_matrix((data, (src, dst)), shape=(n, n))
    del src, dst, data
    adj.sort_indices()
    raw_indptr = adj.indptr.copy()
    raw_indices = adj.indices.copy()

    rowsum = np.diff(raw_indptr).astype(np.float32)
    d_inv_sqrt = np.zeros(n, dtype=np.float32)
    nz = rowsum > 0
    d_inv_sqrt[nz] = np.power(rowsum[nz], -0.5)
    norm_adj = (sp.diags(d_inv_sqrt, format="csr") @ adj @ sp.diags(d_inv_sqrt, format="csr") + sp.eye(n, dtype=np.float32, format="csr")).tocsr()
    norm_adj.sort_indices()
    del adj, d_inv_sqrt, rowsum
    gc.collect()
    print(f"Loaded Wiki-Talk pure CSR in {time.time()-t0:.2f}s: N={n:,}, nnz_raw={len(raw_indices):,}, nnz_norm={norm_adj.nnz:,}, RSS={get_rss_mb():.1f}MB", flush=True)
    return n, raw_indptr, raw_indices, norm_adj.indptr, norm_adj.indices, norm_adj.data, feat, y, str_y, attr_y


def sample_rwr_batch(raw_indptr, raw_indices, idx_batch, subgraph_size, py_rng, restart_prob=0.9):
    """Per-batch CSR RWR sampling — zero full-graph subgraph matrix allocation!"""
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


def build_batch_csr(norm_indptr, norm_indices, norm_data, feat_np, subv_batch, ft_size, subgraph_size):
    B = subv_batch.shape[0]
    ba = np.zeros((B, subgraph_size + 1, subgraph_size + 1), dtype=np.float32)
    ba[:, -1, -1] = 1.0
    for b in range(B):
        nodes = subv_batch[b]
        for r_loc in range(subgraph_size):
            u = int(nodes[r_loc])
            s, e = int(norm_indptr[u]), int(norm_indptr[u + 1])
            if s == e:
                continue
            row_cols = norm_indices[s:e]
            row_vals = norm_data[s:e]
            for c_loc in range(subgraph_size):
                v = int(nodes[c_loc])
                pos = np.searchsorted(row_cols, v)
                if pos < (e - s) and int(row_cols[pos]) == v:
                    ba[b, r_loc, c_loc] = row_vals[pos]

    bf_raw = feat_np[subv_batch]
    bf = np.zeros((B, subgraph_size + 1, ft_size), dtype=np.float32)
    bf[:, : subgraph_size - 1, :] = bf_raw[:, :-1, :]
    bf[:, -1, :] = bf_raw[:, -1, :]
    return torch.from_numpy(bf), torch.from_numpy(ba)


def run_seed(n, raw_indptr, raw_indices, norm_indptr, norm_indices, norm_data, feat_np, y, str_y, attr_y, args, seed):
    seed_everything(seed)
    py_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    t_start = time.time()
    peak_rss = get_rss_mb()

    ft_size = feat_np.shape[1]
    batch_size = args.batch_size
    subgraph_size = args.subgraph_size

    model = Model(ft_size, args.embedding_dim, "prelu", args.negsamp_ratio_patch, args.negsamp_ratio_context, args.readout)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    b_xent_patch = nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor([args.negsamp_ratio_patch]))
    b_xent_context = nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor([args.negsamp_ratio_context]))

    ckpt_path = os.path.join(WT_DIR, "checkpoints", f"NLGAD_WT_s{seed}.pt")
    best = float("inf")
    best_t = 0
    all_idx = np.arange(n, dtype=np.int32)
    memorybank = []
    train_ano_score = torch.zeros((args.select_epoch, n), dtype=torch.float32)
    losses = []

    t_tr0 = time.time()
    selected_count = n
    for epoch in range(args.num_epoch):
        t_ep = time.time()
        if 0 < epoch <= args.select_epoch:
            k_drop = max(0, int(n - (epoch / args.select_epoch) ** 2 * n))
            if k_drop > 0:
                _, tmp = train_ano_score[epoch - 1].topk(k_drop, dim=0, largest=False, sorted=True)
                memorybank.append(tmp.numpy().astype(np.int32))
            else:
                memorybank.append(np.array([], dtype=np.int32))

        if epoch == args.select_epoch:
            arr = train_ano_score.detach().numpy()
            scaler = MinMaxScaler()
            arr = scaler.fit_transform(arr.T).T
            t_arr = torch.FloatTensor(arr)
            for idx_ep, mb_idx in enumerate(memorybank):
                if len(mb_idx) > 0:
                    t_arr[idx_ep, mb_idx] = 0.0
            nz_cnt = torch.count_nonzero(t_arr, dim=0)
            s_sum = torch.sum(t_arr, dim=0)
            avg_s = torch.where(nz_cnt > 0, s_sum / torch.clamp(nz_cnt, min=1), torch.zeros_like(s_sum))
            _, tr_list = avg_s.topk(int(0.80 * n), dim=0, largest=False, sorted=True)
            all_idx = tr_list.numpy().astype(np.int32)
            selected_count = len(all_idx)
            del memorybank, train_ano_score, t_arr, arr
            gc.collect()
            best = float("inf")
            best_t = epoch
            print(f"    [NLGAD normality selection at ep {epoch}] kept {selected_count:,}/{n:,} nodes (80%)", flush=True)

        model.train()
        np_rng.shuffle(all_idx)
        total_loss = 0.0
        batch_num = (len(all_idx) + batch_size - 1) // batch_size

        for batch_idx in range(batch_num):
            idx = all_idx[batch_idx * batch_size : (batch_idx + 1) * batch_size]
            cur_bs = len(idx)
            if cur_bs == 0:
                continue
            optimiser.zero_grad()
            lbl_patch = torch.unsqueeze(torch.cat((torch.ones(cur_bs), torch.zeros(cur_bs * args.negsamp_ratio_patch))), 1)
            lbl_context = torch.unsqueeze(torch.cat((torch.ones(cur_bs), torch.zeros(cur_bs * args.negsamp_ratio_context))), 1)
            subv = sample_rwr_batch(raw_indptr, raw_indices, idx, subgraph_size, py_rng)
            bf, ba = build_batch_csr(norm_indptr, norm_indices, norm_data, feat_np, subv, ft_size, subgraph_size)
            logits_1, logits_2 = model(bf, ba)
            loss_1 = torch.mean(b_xent_context(logits_1, lbl_context))
            loss_2 = torch.mean(b_xent_patch(logits_2, lbl_patch))
            loss = args.alpha * loss_1 + (1 - args.alpha) * loss_2

            if epoch < args.select_epoch:
                with torch.no_grad():
                    tl1 = torch.sigmoid(logits_1.view(-1))
                    tl2 = torch.sigmoid(logits_2.view(-1))
                    s1 = -(tl1[:cur_bs] - torch.mean(tl1[cur_bs:].view(args.negsamp_ratio_context, cur_bs), dim=0))
                    s2 = -(tl2[:cur_bs] - torch.mean(tl2[cur_bs:].view(args.negsamp_ratio_patch, cur_bs), dim=0))
                    train_ano_score[epoch, idx] = args.alpha * s1 + (1 - args.alpha) * s2

            loss.backward()
            optimiser.step()
            total_loss += float(loss.item()) * cur_bs

        mean_loss = total_loss / max(1, len(all_idx))
        losses.append(mean_loss)
        if mean_loss < best:
            best = mean_loss
            best_t = epoch
            torch.save(model.state_dict(), ckpt_path)
        rss = get_rss_mb()
        if rss > peak_rss:
            peak_rss = rss
        print(f"    [NLGAD ep {epoch+1:2d}/{args.num_epoch}] loss={mean_loss:.4f} t_ep={time.time()-t_ep:.2f}s rss={rss:.1f}MB", flush=True)
    t_train = time.time() - t_tr0

    # Multi-round inference
    t_inf0 = time.time()
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model.eval()
    eval_bn = (n + batch_size - 1) // batch_size
    score_sum = np.zeros(n, dtype=np.float64)
    score_sq = np.zeros(n, dtype=np.float64)
    with torch.no_grad():
        for rnd in range(args.auc_test_rounds):
            tr0 = time.time()
            eval_idx = np.arange(n, dtype=np.int32)
            np_rng.shuffle(eval_idx)
            for batch_idx in range(eval_bn):
                idx = eval_idx[batch_idx * batch_size : (batch_idx + 1) * batch_size]
                cur_bs = len(idx)
                if cur_bs == 0:
                    continue
                subv = sample_rwr_batch(raw_indptr, raw_indices, idx, subgraph_size, py_rng)
                bf, ba = build_batch_csr(norm_indptr, norm_indices, norm_data, feat_np, subv, ft_size, subgraph_size)
                tl1, tl2 = model(bf, ba)
                tl1 = torch.sigmoid(tl1.view(-1))
                tl2 = torch.sigmoid(tl2.view(-1))
                s1 = -(tl1[:cur_bs] - torch.mean(tl1[cur_bs:].view(args.negsamp_ratio_context, cur_bs), dim=0)).numpy()
                s2 = -(tl2[:cur_bs] - torch.mean(tl2[cur_bs:].view(args.negsamp_ratio_patch, cur_bs), dim=0)).numpy()
                sc = args.alpha * s1 + (1 - args.alpha) * s2
                score_sum[idx] += sc
                score_sq[idx] += sc * sc
            print(f"    [NLGAD eval round {rnd+1}/{args.auc_test_rounds}] t={time.time()-tr0:.2f}s rss={get_rss_mb():.1f}MB", flush=True)
    mean_s = score_sum / args.auc_test_rounds
    var_s = np.maximum(0.0, score_sq / args.auc_test_rounds - mean_s * mean_s)
    final_scores = (mean_s + np.sqrt(var_s)).astype(np.float32)
    t_inf = time.time() - t_inf0

    elapsed = time.time() - t_start
    metrics = compute_all_metrics(y, final_scores, str_y=str_y, attr_y=attr_y)
    np.save(os.path.join(WT_DIR, "scores", f"NLGAD_Wiki-Talk_scores_seed{seed}.npy"), final_scores)
    save_curve_data(y, final_scores, os.path.join(WT_DIR, "scores", f"NLGAD_Wiki-Talk_curves_seed{seed}.npz"))

    return {
        "model": "NLGAD",
        "track": "track1",
        "dataset": "Wiki-Talk",
        "seed": seed,
        "epochs_completed": len(losses),
        "select_epoch": args.select_epoch,
        "selected_normal_nodes": int(selected_count),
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
            "select_epoch": args.select_epoch,
            "batch_size": args.batch_size,
            "subgraph_size": args.subgraph_size,
            "readout": args.readout,
            "auc_test_rounds": args.auc_test_rounds,
            "negsamp_ratio_patch": args.negsamp_ratio_patch,
            "negsamp_ratio_context": args.negsamp_ratio_context,
            "alpha": args.alpha,
            "pure_csr_no_dicts": True,
        },
        "metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default=os.path.join(BASE_DIR, "Experimental_Results", "processed_datasets", "track1_adapted", "Wiki-Talk_injected.npz"))
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--start-seed", type=int, default=1)
    parser.add_argument("--num-epoch", type=int, default=5)
    parser.add_argument("--select-epoch", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--subgraph-size", type=int, default=4)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--readout", type=str, default="avg")
    parser.add_argument("--auc-test-rounds", type=int, default=2)
    parser.add_argument("--negsamp-ratio-patch", type=int, default=6)
    parser.add_argument("--negsamp-ratio-context", type=int, default=1)
    parser.add_argument("--alpha", type=float, default=0.6)
    args = parser.parse_args()

    out_json = os.path.join(WT_DIR, "NLGAD_Wiki-Talk_results.json")
    print(f"[NLGAD Wiki-Talk FULL GRAPH pure-CSR] seeds={args.seeds} ep={args.num_epoch} sel={args.select_epoch} rounds={args.auc_test_rounds} bs={args.batch_size}", flush=True)
    n, ri, rc, ni, nc, nd, feat, y, str_y, attr_y = load_wikitalk_csr(args.data_path)
    records = []
    for i in range(args.seeds):
        seed = args.start_seed + i
        rec = run_seed(n, ri, rc, ni, nc, nd, feat, y, str_y, attr_y, args, seed)
        records.append(rec)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)
        m = rec["metrics"]
        print(f"  ==> Seed {seed}: AUROC={m['auroc']:.4f} AUPRC={m['auprc']:.4f} AP={m['ap']:.4f} BestF1={m['best_f1']:.4f} Op5_F1={m['op5_f1']:.4f} | t={rec['elapsed_sec']:.1f}s peak_rss={rec['peak_rss_mb']:.1f}MB", flush=True)


if __name__ == "__main__":
    main()
