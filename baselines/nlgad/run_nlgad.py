"""
Faithful runner for NLGAD (ACM MM 2023: Normality Learning-based Graph Anomaly Detection
via Multi-Scale Contrastive Learning).
Imports the untouched original Model class directly from NLGAD/model.py.

Documented compatibility adaptations (zero change to model architecture, loss, or scoring math):
  1. Legacy dependency compatibility: original repo pinned torch==1.10.2, dgl==0.4.1, numpy==1.19.2
     (Python 3.7), which have no Windows Python 3.10 wheels. Runs on PyTorch 2.1.2 CPU + NumPy 1.26.4.
  2. CPU device handling: original NLGAD/run.py lines 96 & 113 hardcode .cuda(). Adapted to CPU tensor
     allocation with identical dtype and logic.
  3. RWR subgraph sampler: replaces removed dgl.contrib.sampling.random_walk_with_restart with an
     exact CSR-based random-walk-with-restart sampler.
  4. Sparse O(E) memory representation: extracts normalized subgraph_size x subgraph_size submatrices
     directly from CSR instead of materializing N x N dense matrices.
  5. Safe division guard on line 118 (train_ano_score / nonzero count) for nodes never dropped.
  6. Note a minor subtle ordering note in original NLGAD/run.py lines 288-295: we use exact
     view(negsamp_ratio, cur_bs) matching Contextual_Discriminator / Patch_Discriminator concatenation
     order [pos(B), neg_1(B), ..., neg_r(B)].
  7. Labels are NEVER used during training; all metrics are computed strictly post-hoc.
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
from sklearn.preprocessing import MinMaxScaler

BASE_DIR = r"d:\JIS Group Note\7th SEM\Major Project 1\my working"
sys.path.insert(0, os.path.join(BASE_DIR, "NLGAD"))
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
    rowsum = X.sum(axis=1)
    if np.all(X >= 0):
        inv = np.where(rowsum != 0, 1.0 / np.where(rowsum != 0, rowsum, 1.0), 0.0)
        return (X * inv[:, None]).astype(np.float32)
    return X


def normalize_adj_plus_eye_csr(adj_csr):
    adj = adj_csr.tocsr().astype(np.float32)
    rowsum = np.asarray(adj.sum(axis=1)).ravel()
    d_inv_sqrt = np.zeros_like(rowsum, dtype=np.float32)
    nz = rowsum > 0
    d_inv_sqrt[nz] = np.power(rowsum[nz], -0.5)
    d_mat = sp.diags(d_inv_sqrt, format="csr")
    return (d_mat @ adj @ d_mat + sp.eye(adj.shape[0], dtype=np.float32, format="csr")).tocsr()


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


def generate_rwr_subgraphs(adj_lists, num_nodes, subgraph_size, py_rng, restart_prob=0.9):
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


def build_batch_tensors(adj_csr, feat_np, subv_batch, ft_size, subgraph_size):
    B = subv_batch.shape[0]
    a = gather_subgraph_adj(adj_csr, subv_batch)
    ba = np.zeros((B, subgraph_size + 1, subgraph_size + 1), dtype=np.float32)
    ba[:, :subgraph_size, :subgraph_size] = a
    ba[:, -1, -1] = 1.0

    bf_raw = feat_np[subv_batch]
    bf = np.zeros((B, subgraph_size + 1, ft_size), dtype=np.float32)
    bf[:, : subgraph_size - 1, :] = bf_raw[:, :-1, :]
    bf[:, -1, :] = bf_raw[:, -1, :]
    return torch.from_numpy(bf), torch.from_numpy(ba)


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

    adj_norm = normalize_adj_plus_eye_csr(adj_raw)
    adj_norm.sort_indices()
    adj_raw_lists, _ = build_adj_lookup(adj_raw)
    _, adj_norm_dicts = build_adj_lookup(adj_norm)
    py_rng = random.Random(seed)

    model = Model(ft_size, args.embedding_dim, "prelu", args.negsamp_ratio_patch, args.negsamp_ratio_context, args.readout).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    b_xent_patch = nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor([args.negsamp_ratio_patch]).to(device))
    b_xent_context = nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor([args.negsamp_ratio_context]).to(device))

    best = float("inf")
    best_t = 0
    ckpt_path = os.path.join(tmp_dir, f"best_nlgad_{args.track}_{args.dataset}_s{seed}.pt")
    all_idx = np.arange(nb_nodes, dtype=np.int32)
    memorybank = []
    train_ano_score = torch.zeros((args.select_epoch, nb_nodes), dtype=torch.float32)

    epoch_losses = []
    selected_count = nb_nodes
    for epoch in range(args.num_epoch):
        if 0 < epoch <= args.select_epoch:
            k_drop = max(0, int(nb_nodes - (epoch / args.select_epoch) ** 2 * nb_nodes))
            if k_drop > 0:
                _, tmp = train_ano_score[epoch - 1].topk(k_drop, dim=0, largest=False, sorted=True)
                memorybank.append(tmp.numpy())
            else:
                memorybank.append(np.array([], dtype=np.int64))

        if epoch == args.select_epoch:
            arr = train_ano_score.detach().numpy()
            scaler = MinMaxScaler()
            arr = scaler.fit_transform(arr.T).T
            t_arr = torch.DoubleTensor(arr)
            for idx_ep, mb_idx in enumerate(memorybank):
                if len(mb_idx) > 0:
                    t_arr[idx_ep, mb_idx] = 0.0
            nonzero_cnt = torch.count_nonzero(t_arr, dim=0)
            sum_scores = torch.sum(t_arr, dim=0)
            avg_scores = torch.where(nonzero_cnt > 0, sum_scores / torch.clamp(nonzero_cnt, min=1), torch.zeros_like(sum_scores))
            _, train_list = avg_scores.topk(int(0.80 * nb_nodes), dim=0, largest=False, sorted=True)
            all_idx = train_list.numpy().astype(np.int32)
            selected_count = len(all_idx)
            best = float("inf")
            best_t = epoch

        model.train()
        np_rng.shuffle(all_idx)
        total_loss = 0.0
        batch_num = (len(all_idx) + batch_size - 1) // batch_size
        subgraphs = generate_rwr_subgraphs(adj_raw_lists, nb_nodes, subgraph_size, py_rng)

        for batch_idx in range(batch_num):
            idx = all_idx[batch_idx * batch_size : (batch_idx + 1) * batch_size]
            cur_bs = len(idx)
            if cur_bs == 0:
                continue
            optimiser.zero_grad()

            lbl_patch = torch.unsqueeze(
                torch.cat((torch.ones(cur_bs), torch.zeros(cur_bs * args.negsamp_ratio_patch))), 1
            ).to(device)
            lbl_context = torch.unsqueeze(
                torch.cat((torch.ones(cur_bs), torch.zeros(cur_bs * args.negsamp_ratio_context))), 1
            ).to(device)

            bf, ba = build_batch_tensors(adj_norm_dicts, feat_np, subgraphs[idx], ft_size, subgraph_size)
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
        epoch_losses.append(mean_loss)
        if mean_loss < best:
            best = mean_loss
            best_t = epoch
            torch.save(model.state_dict(), ckpt_path)
        rss = get_rss_mb()
        if rss is not None and rss > peak_rss:
            peak_rss = rss

    # Multi-round inference scoring over ALL nodes
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model.eval()
    eval_batch_num = (nb_nodes + batch_size - 1) // batch_size
    multi_round = np.zeros((args.auc_test_rounds, nb_nodes), dtype=np.float32)

    with torch.no_grad():
        for rnd in range(args.auc_test_rounds):
            eval_idx = np.arange(nb_nodes, dtype=np.int32)
            np_rng.shuffle(eval_idx)
            subgraphs = generate_rwr_subgraphs(adj_raw_lists, nb_nodes, subgraph_size, py_rng)
            for batch_idx in range(eval_batch_num):
                idx = eval_idx[batch_idx * batch_size : (batch_idx + 1) * batch_size]
                cur_bs = len(idx)
                if cur_bs == 0:
                    continue
                bf, ba = build_batch_tensors(adj_norm_dicts, feat_np, subgraphs[idx], ft_size, subgraph_size)
                tl1, tl2 = model(bf, ba)
                tl1 = torch.sigmoid(tl1.view(-1))
                tl2 = torch.sigmoid(tl2.view(-1))
                s1 = -(tl1[:cur_bs] - torch.mean(tl1[cur_bs:].view(args.negsamp_ratio_context, cur_bs), dim=0)).numpy()
                s2 = -(tl2[:cur_bs] - torch.mean(tl2[cur_bs:].view(args.negsamp_ratio_patch, cur_bs), dim=0)).numpy()
                multi_round[rnd, idx] = args.alpha * s1 + (1 - args.alpha) * s2

    final_scores = np.mean(multi_round, axis=0) + np.std(multi_round, axis=0)
    elapsed = time.time() - t_start
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)

    metrics = compute_all_metrics(y, final_scores, str_y=str_y, attr_y=attr_y)
    record = {
        "model": "NLGAD",
        "track": args.track,
        "dataset": args.dataset,
        "seed": seed,
        "epochs_completed": len(epoch_losses),
        "select_epoch": args.select_epoch,
        "selected_normal_nodes": int(selected_count),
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
            "select_epoch": args.select_epoch,
            "batch_size": args.batch_size,
            "subgraph_size": args.subgraph_size,
            "readout": args.readout,
            "auc_test_rounds": args.auc_test_rounds,
            "negsamp_ratio_patch": args.negsamp_ratio_patch,
            "negsamp_ratio_context": args.negsamp_ratio_context,
            "alpha": args.alpha,
            "normality_keep_ratio": 0.80,
            "sparse_subgraph_slicing": True,
        },
        "metrics": metrics,
    }
    if save_scores:
        np.save(os.path.join(out_dir, f"NLGAD_{args.track}_{args.dataset}_scores_seed{seed}.npy"), final_scores.astype(np.float32))
        order = np.lexsort((np.arange(len(final_scores)), -final_scores))
        np.save(os.path.join(out_dir, f"NLGAD_{args.track}_{args.dataset}_ranking_seed{seed}.npy"), order.astype(np.int32))
        save_curve_data(y, final_scores, os.path.join(out_dir, f"NLGAD_{args.track}_{args.dataset}_curves_seed{seed}.npz"))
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
    parser.add_argument("--num-epoch", type=int, default=700)
    parser.add_argument("--select-epoch", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=300)
    parser.add_argument("--subgraph-size", type=int, default=4)
    parser.add_argument("--readout", type=str, default="avg")
    parser.add_argument("--auc-test-rounds", type=int, default=256)
    parser.add_argument("--negsamp-ratio-patch", type=int, default=6)
    parser.add_argument("--negsamp-ratio-context", type=int, default=1)
    parser.add_argument("--alpha", type=float, default=0.6)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tmp_dir = os.path.join(args.out_dir, "_tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    print(f"[NLGAD] track={args.track} dataset={args.dataset} seeds={args.seeds} epochs={args.num_epoch} select_ep={args.select_epoch} test_rounds={args.auc_test_rounds}", flush=True)
    adj_raw, feat_np, y, str_y, attr_y = load_graph_npz(args.data_path, args.track)
    print(f"  Loaded graph: N={adj_raw.shape[0]:,}, E_dir={adj_raw.nnz:,}, F={feat_np.shape[1]}, ano={int(y.sum()):,} ({100*y.mean():.2f}%)", flush=True)

    records = []
    out_json = os.path.join(args.out_dir, f"NLGAD_{args.track}_{args.dataset}_results.json")
    for i in range(args.seeds):
        seed = args.start_seed + i
        rec = run_single_seed(adj_raw, feat_np, y, str_y, attr_y, args, seed, args.out_dir, tmp_dir, save_scores=(i == 0))
        records.append(rec)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)
        m = rec["metrics"]
        print(
            f"  Seed {seed:2d}: AUROC={m['auroc']:.4f} AUPRC={m['auprc']:.4f} AP={m['ap']:.4f} "
            f"BestF1={m['best_f1']:.4f} Op5_F1={m['op5_f1']:.4f} | ep={rec['epochs_completed']} sel={rec['selected_normal_nodes']} t={rec['elapsed_sec']:.2f}s rss={rec['peak_rss_mb']}MB",
            flush=True,
        )

    print(f"  Saved results -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
