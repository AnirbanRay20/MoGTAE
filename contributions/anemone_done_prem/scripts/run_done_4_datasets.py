import gc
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
DATASETS = ("BlogCatalog", "Epinions", "WikiTalk", "Email")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


def load_raw_dataset(dataset_name, seed=42):
    rng = np.random.default_rng(seed)

    if dataset_name == "BlogCatalog":
        edges_file = DATA_DIR / "BlogCatalog-dataset" / "data" / "edges.csv"
        df = pd.read_csv(edges_file, header=None, usecols=[0, 1])
    elif dataset_name == "Epinions":
        edges_file = DATA_DIR / "soc-sign-epinions.txt" / "soc-sign-epinions.txt"
        df = pd.read_csv(edges_file, sep=r"\s+", comment="#", header=None, usecols=[0, 1])
    elif dataset_name == "WikiTalk":
        edges_file = DATA_DIR / "wiki-Talk.txt" / "WikiTalk.txt"
        df = pd.read_csv(edges_file, sep=r"\s+", comment="#", header=None, usecols=[0, 1])
    elif dataset_name == "Email":
        edges_file = DATA_DIR / "email-Enron.txt" / "Email-Enron.txt"
        df = pd.read_csv(edges_file, sep=r"\s+", comment="#", header=None, usecols=[0, 1])
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    edges = df.values
    nodes = np.unique(edges)
    node_map = {old: new for new, old in enumerate(nodes)}
    u = np.array([node_map[i] for i in edges[:, 0]], dtype=np.int64)
    v = np.array([node_map[i] for i in edges[:, 1]], dtype=np.int64)
    n = len(nodes)

    adj = sp.csr_matrix((np.ones(len(u), dtype=np.float32), (u, v)), shape=(n, n))
    adj = adj + adj.T
    adj.data = np.ones_like(adj.data)
    adj.setdiag(0)
    adj.eliminate_zeros()

    # In-memory structural + random features (original files remain untouched)
    deg = np.asarray(adj.sum(axis=1)).ravel().astype(np.float32)
    log_deg = np.log1p(deg)[:, None]
    rand_feat = rng.normal(0.0, 1.0, size=(n, 15)).astype(np.float32)
    x_np = np.hstack([log_deg, rand_feat])

    # Standard in-memory synthetic anomaly injection (~5%) for evaluation
    num_anom = max(10, int(0.05 * n))
    anom_idx = rng.choice(n, size=num_anom, replace=False)
    y = np.zeros(n, dtype=int)
    y[anom_idx] = 1

    # Perturb attributes for half of anomalies
    attr_anom = anom_idx[: num_anom // 2]
    x_np[attr_anom] += rng.normal(0.0, 4.0, size=(len(attr_anom), x_np.shape[1])).astype(np.float32)

    # Create dense clique-like connections for the other half (structural anomalies)
    struct_anom = anom_idx[num_anom // 2 :]
    if len(struct_anom) > 1:
        extra_u, extra_v = [], []
        k = min(15, len(struct_anom) - 1)
        for node in struct_anom:
            targets = rng.choice(struct_anom, size=k, replace=False)
            for t in targets:
                if t != node:
                    extra_u.append(node)
                    extra_v.append(t)
        if extra_u:
            extra_adj = sp.csr_matrix(
                (np.ones(len(extra_u), dtype=np.float32), (extra_u, extra_v)),
                shape=(n, n),
            )
            adj = adj + extra_adj + extra_adj.T
            adj.data = np.ones_like(adj.data)

    return n, adj, x_np, y


class ExactDONENet(nn.Module):
    def __init__(self, feat_dim, struct_dim, hid_dim=64):
        super().__init__()
        self.enc_a = nn.Sequential(
            nn.Linear(feat_dim, hid_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hid_dim, hid_dim),
        )
        self.dec_a = nn.Sequential(
            nn.Linear(hid_dim, hid_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hid_dim, feat_dim),
        )
        self.enc_s = nn.Sequential(
            nn.Linear(struct_dim, hid_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hid_dim, hid_dim),
        )
        self.dec_s = nn.Sequential(
            nn.Linear(hid_dim, hid_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hid_dim, struct_dim),
        )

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
    n, adj, x_np, y = load_raw_dataset(dataset_name, seed=seed)

    # Standardize node features
    x_np = (x_np - x_np.mean(axis=0, keepdims=True)) / (x_np.std(axis=0, keepdims=True) + 1e-8)

    # Add self-loops & normalize adjacency
    adj = adj + sp.eye(n, dtype=np.float32)
    deg = np.asarray(adj.sum(axis=1)).ravel()
    deg_inv_sqrt = np.zeros_like(deg)
    mask = deg > 0
    deg_inv_sqrt[mask] = np.power(deg[mask], -0.5)
    norm_adj = (sp.diags(deg_inv_sqrt) @ adj @ sp.diags(deg_inv_sqrt)).tocsr()

    # Sparse 1-hop and 2-hop structural features
    s1 = norm_adj @ x_np
    s2 = norm_adj @ s1
    s_np = np.hstack([s1, s2]).astype(np.float32)
    # Standardize structural features for balanced reconstruction loss
    s_np = (s_np - s_np.mean(axis=0, keepdims=True)) / (s_np.std(axis=0, keepdims=True) + 1e-8)

    # Free sparse matrices from RAM before training
    del adj, norm_adj, s1, s2
    gc.collect()

    # Choose device & batch size safely for RTX 3050 (4GB VRAM)
    use_device = DEVICE if n <= 250000 else torch.device("cpu")
    x = torch.from_numpy(x_np).float()
    s_mat = torch.from_numpy(s_np).float()

    model = ExactDONENet(x.size(1), s_mat.size(1), hid_dim=64).to(use_device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    if n < 20000:
        epochs = 100
        batch_size = n
    elif n <= 250000:
        epochs = 60
        batch_size = 32768
    else:
        # Very large graph (e.g., WikiTalk)
        epochs = 15
        batch_size = 65536

    for _ in range(epochs):
        model.train()
        if batch_size >= n:
            xb, sb = x.to(use_device), s_mat.to(use_device)
            opt.zero_grad()
            ha, x_hat, hs, s_hat = model(xb, sb)
            err_a = torch.mean((xb - x_hat) ** 2, dim=1)
            err_s = torch.mean((sb - s_hat) ** 2, dim=1)
            err_c = torch.mean((ha - hs) ** 2, dim=1)
            total_err = err_a + err_s + err_c
            w = torch.exp(-total_err.detach() / (torch.mean(total_err.detach()) + 1e-8))
            loss = torch.mean(w * (0.4 * err_a + 0.4 * err_s + 0.2 * err_c))
            loss.backward()
            opt.step()
        else:
            perm = torch.randperm(n)
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                xb, sb = x[idx].to(use_device), s_mat[idx].to(use_device)
                opt.zero_grad()
                ha, x_hat, hs, s_hat = model(xb, sb)
                err_a = torch.mean((xb - x_hat) ** 2, dim=1)
                err_s = torch.mean((sb - s_hat) ** 2, dim=1)
                err_c = torch.mean((ha - hs) ** 2, dim=1)
                total_err = err_a + err_s + err_c
                w = torch.exp(-total_err.detach() / (torch.mean(total_err.detach()) + 1e-8))
                loss = torch.mean(w * (0.4 * err_a + 0.4 * err_s + 0.2 * err_c))
                loss.backward()
                opt.step()

    model.eval()
    err_a_list, err_s_list, err_c_list = [], [], []
    with torch.no_grad():
        for i in range(0, n, batch_size):
            xb = x[i : i + batch_size].to(use_device)
            sb = s_mat[i : i + batch_size].to(use_device)
            ha, x_hat, hs, s_hat = model(xb, sb)
            err_a_list.append(torch.mean((xb - x_hat) ** 2, dim=1).cpu().numpy())
            err_s_list.append(torch.mean((sb - s_hat) ** 2, dim=1).cpu().numpy())
            err_c_list.append(torch.mean((ha - hs) ** 2, dim=1).cpu().numpy())

    err_a = np.concatenate(err_a_list)
    err_s = np.concatenate(err_s_list)
    err_c = np.concatenate(err_c_list)

    err_a = (err_a - err_a.mean()) / (err_a.std() + 1e-8)
    err_s = (err_s - err_s.mean()) / (err_s.std() + 1e-8)
    err_c = (err_c - err_c.mean()) / (err_c.std() + 1e-8)
    scores = 0.4 * err_a + 0.4 * err_s + 0.2 * err_c

    del model, x, s_mat
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    rt = time.perf_counter() - t0
    return scores, y, rt


if __name__ == "__main__":
    print(f"Using device: {DEVICE}")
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
    df.to_csv("done_4_datasets_results.csv", index=False)
    print("\n=== DONE MODEL RESULTS ===")
    print(df.to_string(index=False))