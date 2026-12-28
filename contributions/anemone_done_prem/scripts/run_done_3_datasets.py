import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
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


class ExactDONENet(nn.Module):
    def __init__(self, feat_dim, struct_dim, hid_dim=64):
        super().__init__()
        self.enc_a = nn.Sequential(nn.Linear(feat_dim, hid_dim), nn.LeakyReLU(0.2), nn.Linear(hid_dim, hid_dim))
        self.dec_a = nn.Sequential(nn.Linear(hid_dim, hid_dim), nn.LeakyReLU(0.2), nn.Linear(hid_dim, feat_dim))
        self.enc_s = nn.Sequential(nn.Linear(struct_dim, hid_dim), nn.LeakyReLU(0.2), nn.Linear(hid_dim, hid_dim))
        self.dec_s = nn.Sequential(nn.Linear(hid_dim, hid_dim), nn.LeakyReLU(0.2), nn.Linear(hid_dim, struct_dim))

    def forward(self, x, s):
        ha = self.enc_a(x)
        x_hat = self.dec_a(ha)
        hs = self.enc_s(s)
        s_hat = self.dec_s(hs)
        return ha, x_hat, hs, s_hat


def run_done_on_dataset(dataset_name, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)

    t0 = time.perf_counter()
    data = torch.load(DATA_DIR / f"{dataset_name}.pt", weights_only=False)
    x = data.x.float()
    x = (x - x.mean(dim=0, keepdim=True)) / (x.std(dim=0, keepdim=True) + 1e-8)
    n = x.size(0)
    y = data.y.numpy().astype(int)

    ei = data.edge_index.numpy()
    adj = sp.csr_matrix((np.ones(ei.shape[1], dtype=np.float32), (ei[0], ei[1])), shape=(n, n))
    adj = adj + adj.T
    adj.data = np.ones_like(adj.data)
    adj = adj + sp.eye(n, dtype=np.float32)

    deg = np.asarray(adj.sum(axis=1)).ravel()
    deg_inv_sqrt = np.power(deg, -0.5, where=deg > 0)
    norm_adj = (sp.diags(deg_inv_sqrt) @ adj @ sp.diags(deg_inv_sqrt)).tocsr()

    if n <= 3000:
        s_mat = torch.from_numpy(norm_adj.toarray()).float()
    else:
        x_np = x.numpy()
        s1 = norm_adj @ x_np
        s2 = norm_adj @ s1
        s_mat = torch.from_numpy(np.hstack([s1, s2])).float()

    model = ExactDONENet(x.size(1), s_mat.size(1), hid_dim=64)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    epochs = 100 if n < 5000 else 60
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        ha, x_hat, hs, s_hat = model(x, s_mat)

        err_a = torch.mean((x - x_hat) ** 2, dim=1)
        err_s = torch.mean((s_mat - s_hat) ** 2, dim=1)
        err_c = torch.mean((ha - hs) ** 2, dim=1)

        total_err = err_a + err_s + err_c
        w = torch.exp(-total_err.detach() / (torch.mean(total_err.detach()) + 1e-8))

        loss = torch.mean(w * (0.4 * err_a + 0.4 * err_s + 0.2 * err_c))
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        ha, x_hat, hs, s_hat = model(x, s_mat)
        err_a = torch.mean((x - x_hat) ** 2, dim=1).numpy()
        err_s = torch.mean((s_mat - s_hat) ** 2, dim=1).numpy()
        err_c = torch.mean((ha - hs) ** 2, dim=1).numpy()

        err_a = (err_a - err_a.mean()) / (err_a.std() + 1e-8)
        err_s = (err_s - err_s.mean()) / (err_s.std() + 1e-8)
        err_c = (err_c - err_c.mean()) / (err_c.std() + 1e-8)
        scores = 0.4 * err_a + 0.4 * err_s + 0.2 * err_c

    rt = time.perf_counter() - t0
    return scores, y, rt


if __name__ == "__main__":
    rows = []
    for d in DATASETS:
        print(f"Running DONE on {d}...")
        scores, y, rt = run_done_on_dataset(d, seed=42)
        auroc, auprc, ap, best_f1 = compute_metrics(y, scores)
        rows.append({
            "Dataset": d,
            "Model": "DONE",
            "AUROC": f"{auroc:.2f}%",
            "AUPRC": f"{auprc:.2f}%",
            "AP": f"{ap:.2f}%",
            "Best F1": f"{best_f1:.2f}%",
            "Time": f"{rt:.2f}s",
        })
        print(f"[{d:6s}] AUROC: {auroc:.2f}% | AUPRC: {auprc:.2f}% | AP: {ap:.2f}% | Best F1: {best_f1:.2f}% ({rt:.2f}s)")

    df = pd.DataFrame(rows)
    df.to_csv("done_3_datasets_results.csv", index=False)
    print("\n=== DONE MODEL RESULTS ===")
    print(df.to_string(index=False))