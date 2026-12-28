import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, auc

from model import Model

warnings.filterwarnings("ignore")

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATASETS = ("Disney", "Books", "Reddit")


def generate_rws_subgraph_no_dgl(adj, subgraph_size):
    """dgl ছাড়াই হুবহু Random Walk with Restart (RWR) সাবগ্রাফ তৈরি করা"""
    n = adj.shape[0]
    indptr = adj.indptr
    indices = adj.indices
    subgraphs = []

    for node in range(n):
        sg = [node]
        cur = node
        steps = 0
        while len(sg) < subgraph_size and steps < subgraph_size * 10:
            steps += 1
            if np.random.rand() < 0.2:
                cur = node
            nbrs = indices[indptr[cur] : indptr[cur + 1]]
            if len(nbrs) > 0:
                cur = int(nbrs[np.random.randint(len(nbrs))])
                if cur not in sg:
                    sg.append(cur)
        while len(sg) < subgraph_size:
            sg.append(node)
        subgraphs.append(sg)
    return subgraphs


def compute_metrics(y_true, scores):
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    auroc = roc_auc_score(y_true, scores) * 100
    ap = average_precision_score(y_true, scores) * 100
    prec, rec, _ = precision_recall_curve(y_true, scores)
    auprc = auc(rec, prec) * 100
    f1 = (2 * prec * rec) / (prec + rec + 1e-12)
    best_f1 = np.max(f1) * 100
    return auroc, auprc, ap, best_f1


def load_pt_for_anemone(dataset_name):
    data = torch.load(DATA_DIR / f"{dataset_name}.pt", weights_only=False)
    x = data.x.float()
    x = (x - x.mean(dim=0, keepdim=True)) / (x.std(dim=0, keepdim=True) + 1e-8)
    n = x.size(0)
    edge_index = data.edge_index.numpy()
    adj = sp.csr_matrix((np.ones(edge_index.shape[1]), (edge_index[0], edge_index[1])), shape=(n, n))
    adj = adj + adj.T
    adj[adj > 1] = 1
    adj = adj + sp.eye(n)
    y = data.y.numpy().astype(int)
    return x, adj.tocsr(), y


def run_official_anemone(dataset_name, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)

    x, adj, y = load_pt_for_anemone(dataset_name)
    n, ft_size = x.shape
    epochs = 100 if n < 3000 else 60
    batch_size = min(300, n)
    subgraph_size = 4
    alpha = 0.8

    # Official Model signature: (n_in, n_h, activation, negsamp_round_patch, negsamp_round_context, readout)
    model = Model(ft_size, 64, "prelu", 1, 1, "avg")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    b_xent = torch.nn.BCEWithLogitsLoss()

    t0 = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        perm = np.random.permutation(n)
        subgraphs = generate_rws_subgraph_no_dgl(adj, subgraph_size)

        for idx in range(0, n, batch_size):
            batch_nodes = perm[idx : idx + batch_size]
            cur_bs = len(batch_nodes)
            if cur_bs < 2:
                continue

            ba = np.zeros((cur_bs, subgraph_size, subgraph_size), dtype=np.float32)
            bf = np.zeros((cur_bs, subgraph_size, ft_size), dtype=np.float32)
            added_adj_zero_row = np.zeros((cur_bs, 1, subgraph_size), dtype=np.float32)
            added_adj_zero_col = np.zeros((cur_bs, subgraph_size + 1, 1), dtype=np.float32)
            added_adj_zero_col[:, -1, :] = 1.0
            added_feat_zero_row = np.zeros((cur_bs, 1, ft_size), dtype=np.float32)

            for i, node in enumerate(batch_nodes):
                sg = subgraphs[node]
                ba[i] = adj[sg, :][:, sg].toarray()
                bf[i] = x[sg].numpy()

            ba = torch.FloatTensor(np.concatenate((np.concatenate((ba, added_adj_zero_row), axis=1), added_adj_zero_col), axis=2))
            bf = torch.FloatTensor(np.concatenate((bf, added_feat_zero_row), axis=1))

            lbl = torch.cat((torch.ones(cur_bs), torch.zeros(cur_bs)))
            optimizer.zero_grad()
            logits_1, logits_2 = model(bf, ba)
            loss_1 = b_xent(logits_1.squeeze(), lbl)
            loss_2 = b_xent(logits_2.squeeze(), lbl)
            loss = alpha * loss_1 + (1 - alpha) * loss_2
            loss.backward()
            optimizer.step()

    model.eval()
    auc_rounds = 50
    multi_round_score = np.zeros((auc_rounds, n))
    with torch.no_grad():
        for r in range(auc_rounds):
            subgraphs = generate_rws_subgraph_no_dgl(adj, subgraph_size)
            for idx in range(0, n, batch_size):
                batch_nodes = np.arange(idx, min(idx + batch_size, n))
                cur_bs = len(batch_nodes)
                ba = np.zeros((cur_bs, subgraph_size, subgraph_size), dtype=np.float32)
                bf = np.zeros((cur_bs, subgraph_size, ft_size), dtype=np.float32)
                added_adj_zero_row = np.zeros((cur_bs, 1, subgraph_size), dtype=np.float32)
                added_adj_zero_col = np.zeros((cur_bs, subgraph_size + 1, 1), dtype=np.float32)
                added_adj_zero_col[:, -1, :] = 1.0
                added_feat_zero_row = np.zeros((cur_bs, 1, ft_size), dtype=np.float32)

                for i, node in enumerate(batch_nodes):
                    sg = subgraphs[node]
                    ba[i] = adj[sg, :][:, sg].toarray()
                    bf[i] = x[sg].numpy()

                ba = torch.FloatTensor(np.concatenate((np.concatenate((ba, added_adj_zero_row), axis=1), added_adj_zero_col), axis=2))
                bf = torch.FloatTensor(np.concatenate((bf, added_feat_zero_row), axis=1))

                logits_1, logits_2 = model(bf, ba)
                s1 = torch.sigmoid(logits_1.squeeze()).numpy()
                s2 = torch.sigmoid(logits_2.squeeze()).numpy()
                score_1 = s1[cur_bs:] - s1[:cur_bs]
                score_2 = s2[cur_bs:] - s2[:cur_bs]
                multi_round_score[r, batch_nodes] = alpha * score_1 + (1 - alpha) * score_2

    final_scores = np.mean(multi_round_score, axis=0)
    rt = time.perf_counter() - t0
    return final_scores, y, rt


if __name__ == "__main__":
    results = []
    for d in DATASETS:
        print(f"Running Official ANEMONE on {d}...")
        scores, y, rt = run_official_anemone(d, seed=42)
        auroc, auprc, ap, best_f1 = compute_metrics(y, scores)
        results.append({
            "Dataset": d,
            "Model": "ANEMONE",
            "AUROC": f"{auroc:.2f}%",
            "AUPRC": f"{auprc:.2f}%",
            "AP": f"{ap:.2f}%",
            "Best F1": f"{best_f1:.2f}%",
            "Time (s)": f"{rt:.1f}s",
        })
        print(f"[{d}] AUROC: {auroc:.2f}% | AUPRC: {auprc:.2f}% | AP: {ap:.2f}% | Best F1: {best_f1:.2f}% ({rt:.1f}s)")

    df = pd.DataFrame(results)
    df.to_csv("anemone_3_datasets_results.csv", index=False)
    print("\n=== OFFICIAL ANEMONE RESULTS ===")
    print(df.to_string(index=False))