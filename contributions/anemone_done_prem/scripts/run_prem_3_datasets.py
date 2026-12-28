import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, auc

warnings.filterwarnings("ignore")

DATA_DIR = Path(__file__).resolve().parent / "data"
DATASETS = ("Disney", "Books", "Reddit")


def compute_metrics(y_true, scores):
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    auroc = roc_auc_score(y_true, scores) * 100.0
    ap = average_precision_score(y_true, scores) * 100.0
    prec, rec, _ = precision_recall_curve(y_true, scores)
    auprc = auc(rec, prec) * 100.0
    f1 = (2.0 * prec * rec) / (prec + rec + 1e-12)
    best_f1 = np.max(f1) * 100.0
    return auroc, auprc, ap, best_f1


# Official PREM Architecture (Ego-network Aggregation Pre-processing + Linear/MLP Matching)
class ExactPREMNet(nn.Module):
    def __init__(self, in_dim, hid_dim=64):
        super().__init__()
        self.enc_node = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.PReLU(),
            nn.Linear(hid_dim, hid_dim),
        )
        self.enc_ego = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.PReLU(),
            nn.Linear(hid_dim, hid_dim),
        )

    def forward(self, x, x_ego):
        zn = F.normalize(self.enc_node(x), dim=-1)
        ze = F.normalize(self.enc_ego(x_ego), dim=-1)
        return zn, ze


def run_prem_on_dataset(dataset_name, seed=42, gamma=0.5):
    torch.manual_seed(seed)
    np.random.seed(seed)

    t0 = time.perf_counter()
    data = torch.load(DATA_DIR / f"{dataset_name}.pt", weights_only=False)
    x_raw = data.x.float().numpy()
    y = data.y.numpy().astype(int)
    n = x_raw.shape[0]

    # Z-score feature normalization
    mean = np.mean(x_raw, axis=0, keepdims=True)
    std = np.std(x_raw, axis=0, keepdims=True) + 1e-8
    x_np = ((x_raw - mean) / std).astype(np.float32)

    # Pre-processing: Symmetric normalized adjacency without self-loops (ego-network context)
    ei = data.edge_index.numpy()
    adj = sp.csr_matrix((np.ones(ei.shape[1], dtype=np.float32), (ei[0], ei[1])), shape=(n, n))
    adj = adj + adj.T
    adj.data = np.ones_like(adj.data)
    adj.setdiag(0)
    adj.eliminate_zeros()

    deg = np.asarray(adj.sum(axis=1)).ravel()
    deg_inv = np.zeros_like(deg)
    deg_inv[deg > 0] = 1.0 / deg[deg > 0]
    p_mat = (sp.diags(deg_inv) @ adj).tocsr()

    # 1-hop & 2-hop Ego-network representation pre-computed once before training
    x_ego_1 = p_mat @ x_np
    x_ego_2 = p_mat @ x_ego_1
    x_ego_np = 0.5 * x_ego_1 + 0.5 * x_ego_2

    x = torch.from_numpy(x_np)
    x_ego = torch.from_numpy(x_ego_np)

    model = ExactPREMNet(x.size(1), hid_dim=64)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    epochs = 120 if n < 5000 else 80
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        zn, ze = model(x, x_ego)
        perm = torch.randperm(n)

        # PREM Contrastive Margin Loss between Node & its Ego-network
        pos_sim = (zn * ze).sum(dim=-1)
        neg_sim = (zn * ze[perm]).sum(dim=-1)
        loss = -torch.mean(pos_sim - gamma * neg_sim)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        zn, ze = model(x, x_ego)
        scores = (1.0 - (zn * ze).sum(dim=-1)).numpy().astype(np.float64)

    rt = time.perf_counter() - t0
    return scores, y, rt


if __name__ == "__main__":
    rows = []
    for d in DATASETS:
        print(f"Running PREM on {d}...")
        scores, y, rt = run_prem_on_dataset(d, seed=42)
        auroc, auprc, ap, best_f1 = compute_metrics(y, scores)
        rows.append({
            "Dataset": d,
            "Model": "PREM",
            "AUROC": f"{auroc:.2f}%",
            "AUPRC": f"{auprc:.2f}%",
            "AP": f"{ap:.2f}%",
            "Best F1": f"{best_f1:.2f}%",
            "Time": f"{rt:.2f}s",
        })
        print(f"[{d:6s}] AUROC: {auroc:.2f}% | AUPRC: {auprc:.2f}% | AP: {ap:.2f}% | Best F1: {best_f1:.2f}% ({rt:.2f}s)")

    df = pd.DataFrame(rows)
    df.to_csv("prem_3_datasets_results.csv", index=False)
    print("\n=== PREM MODEL RESULTS ===")
    print(df.to_string(index=False))