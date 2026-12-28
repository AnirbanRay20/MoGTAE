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

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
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


def load_masked_views(dataset_name):
    data = torch.load(DATA_DIR / f"{dataset_name}.pt", weights_only=False)
    x_raw = data.x.float().numpy()
    y = data.y.numpy().astype(int)
    n = x_raw.shape[0]

    # Feature Z-score normalization
    mean = np.mean(x_raw, axis=0, keepdims=True)
    std = np.std(x_raw, axis=0, keepdims=True) + 1e-8
    x = ((x_raw - mean) / std).astype(np.float32)

    # Adjacency matrix WITHOUT self-loop (so target node is strictly masked from neighbors!)
    ei = data.edge_index.numpy()
    adj = sp.csr_matrix((np.ones(ei.shape[1], dtype=np.float32), (ei[0], ei[1])), shape=(n, n))
    adj = adj + adj.T
    adj.data = np.ones_like(adj.data)
    adj.setdiag(0)  # Masked target node v_i
    adj.eliminate_zeros()

    deg = np.asarray(adj.sum(axis=1)).ravel()
    deg_inv = np.zeros_like(deg)
    deg_inv[deg > 0] = 1.0 / deg[deg > 0]
    p_mat = (sp.diags(deg_inv) @ adj).tocsr()

    # (b) Patch-level masked neighborhood (1-hop neighbors excluding target node)
    x_patch = p_mat @ x
    # (b) Context-level subgraph readout (multi-hop neighborhood summary)
    x_context = 0.5 * x_patch + 0.5 * (p_mat @ x_patch)

    return torch.from_numpy(x), torch.from_numpy(x_patch), torch.from_numpy(x_context), y


# Exact ANEMONE Dual-Scale Architecture from Diagram (b)
class ExactANEMONE(nn.Module):
    def __init__(self, in_dim, hid_dim=64):
        super().__init__()
        # Patch-level branch (GNN_theta & MLP_theta)
        self.gnn_patch = nn.Sequential(nn.Linear(in_dim, hid_dim), nn.PReLU())
        self.mlp_patch = nn.Sequential(nn.Linear(in_dim, hid_dim), nn.PReLU())
        self.disc_patch = nn.Bilinear(hid_dim, hid_dim, 1)

        # Context-level branch (GNN_phi + Readout & MLP_phi)
        self.gnn_ctx = nn.Sequential(nn.Linear(in_dim, hid_dim), nn.PReLU())
        self.mlp_ctx = nn.Sequential(nn.Linear(in_dim, hid_dim), nn.PReLU())
        self.disc_ctx = nn.Bilinear(hid_dim, hid_dim, 1)

    def forward(self, x, x_patch, x_ctx):
        hp_gnn = self.gnn_patch(x_patch)
        hp_mlp = self.mlp_patch(x)
        hc_gnn = self.gnn_ctx(x_ctx)
        hc_mlp = self.mlp_ctx(x)
        return hp_gnn, hp_mlp, hc_gnn, hc_mlp


def run_exact_anemone(dataset_name, seed=42, alpha=0.8):
    torch.manual_seed(seed)
    np.random.seed(seed)

    t0 = time.perf_counter()
    x, x_patch, x_ctx, y = load_masked_views(dataset_name)
    n, in_dim = x.shape

    model = ExactANEMONE(in_dim, hid_dim=64)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()

    epochs = 120 if n < 5000 else 80
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        hp_gnn, hp_mlp, hc_gnn, hc_mlp = model(x, x_patch, x_ctx)
        perm = torch.randperm(n)

        # Patch-level Contrastive Loss
        pos_p = model.disc_patch(hp_gnn, hp_mlp).squeeze(-1)
        neg_p = model.disc_patch(hp_gnn, hp_mlp[perm]).squeeze(-1)
        loss_p = bce(pos_p, torch.ones(n)) + bce(neg_p, torch.zeros(n))

        # Context-level Contrastive Loss
        pos_c = model.disc_ctx(hc_gnn, hc_mlp).squeeze(-1)
        neg_c = model.disc_ctx(hc_gnn, hc_mlp[perm]).squeeze(-1)
        loss_c = bce(pos_c, torch.ones(n)) + bce(neg_c, torch.zeros(n))

        loss = alpha * loss_p + (1.0 - alpha) * loss_c
        loss.backward()
        optimizer.step()

    # (c) Statistical Anomaly Estimator (Multi-round Mean + Std stat)
    model.eval()
    rounds = 50
    p_scores = np.zeros((rounds, n), dtype=np.float64)
    c_scores = np.zeros((rounds, n), dtype=np.float64)

    with torch.no_grad():
        hp_gnn, hp_mlp, hc_gnn, hc_mlp = model(x, x_patch, x_ctx)
        pos_p = torch.sigmoid(model.disc_patch(hp_gnn, hp_mlp).squeeze(-1)).numpy()
        pos_c = torch.sigmoid(model.disc_ctx(hc_gnn, hc_mlp).squeeze(-1)).numpy()

        for r in range(rounds):
            perm = torch.randperm(n)
            neg_p = torch.sigmoid(model.disc_patch(hp_gnn, hp_mlp[perm]).squeeze(-1)).numpy()
            neg_c = torch.sigmoid(model.disc_ctx(hc_gnn, hc_mlp[perm]).squeeze(-1)).numpy()
            p_scores[r] = neg_p - pos_p
            c_scores[r] = neg_c - pos_c

    # Official ANEMONE Statistical Estimator: mean + std across rounds
    stat_p = np.mean(p_scores, axis=0) + np.std(p_scores, axis=0)
    stat_c = np.mean(c_scores, axis=0) + np.std(c_scores, axis=0)
    final_score = alpha * stat_p + (1.0 - alpha) * stat_c

    rt = time.perf_counter() - t0
    return final_score, y, rt


if __name__ == "__main__":
    rows = []
    for d in DATASETS:
        scores, y, rt = run_exact_anemone(d, seed=42)
        auroc, auprc, ap, best_f1 = compute_metrics(y, scores)
        rows.append({
            "Dataset": d,
            "Model": "ANEMONE",
            "AUROC": f"{auroc:.2f}%",
            "AUPRC": f"{auprc:.2f}%",
            "AP": f"{ap:.2f}%",
            "Best F1": f"{best_f1:.2f}%",
            "Time": f"{rt:.2f}s",
        })
        print(f"[{d:6s}] AUROC: {auroc:.2f}% | AUPRC: {auprc:.2f}% | AP: {ap:.2f}% | Best F1: {best_f1:.2f}% ({rt:.2f}s)")

    df = pd.DataFrame(rows)
    df.to_csv("exact_anemone_results.csv", index=False)
    print("\n=== EXACT ANEMONE RESULTS ===")
    print(df.to_string(index=False))