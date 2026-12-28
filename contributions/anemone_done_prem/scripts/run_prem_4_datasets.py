import gc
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


def robust_zscore(arr):
    arr = np.asarray(arr, dtype=np.float64)
    mean = np.mean(arr)
    std = np.std(arr) + 1e-8
    return (arr - mean) / std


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

    # In-memory base node features (original files remain untouched)
    deg = np.asarray(adj.sum(axis=1)).ravel().astype(np.float32)
    log_deg = np.log1p(deg)[:, None]
    rand_feat = rng.normal(0.0, 1.0, size=(n, 15)).astype(np.float32)
    x_np = np.hstack([log_deg, rand_feat])

    # Standard in-memory synthetic anomaly injection (~5%) for fair comparison
    num_anom = max(10, int(0.05 * n))
    anom_idx = rng.choice(n, size=num_anom, replace=False)
    y = np.zeros(n, dtype=int)
    y[anom_idx] = 1

    # Attribute anomalies (half)
    attr_anom = anom_idx[: num_anom // 2]
    x_np[attr_anom] += rng.normal(0.0, 4.0, size=(len(attr_anom), x_np.shape[1])).astype(np.float32)

    # Structural anomalies (other half: dense clique-like connections)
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
            adj.setdiag(0)
            adj.eliminate_zeros()

    return n, adj, x_np, y


def build_rich_prem_features(adj, x_raw):
    """
    Creates rich node & multi-scale ego-network representations:
    - Degree & log-degree
    - Neighbor mean degree & degree contrast
    - Multi-hop (1-hop, 2-hop) random-walk ego aggregation
    - Node-vs-ego residual discrepancy features
    """
    deg = np.asarray(adj.sum(axis=1)).ravel().astype(np.float32)
    deg_inv = np.zeros_like(deg)
    deg_inv[deg > 0] = 1.0 / deg[deg > 0]
    p_mat = (sp.diags(deg_inv) @ adj).tocsr()

    # Structural descriptors
    log_deg = np.log1p(deg)
    nbr_avg_deg = p_mat @ log_deg
    deg_diff = log_deg - nbr_avg_deg
    deg_ratio = (log_deg + 1e-4) / (nbr_avg_deg + 1e-4)

    # 2-hop structural volume
    deg_2hop = p_mat @ nbr_avg_deg
    struct_feats = np.stack([log_deg, nbr_avg_deg, deg_diff, deg_ratio, deg_2hop], axis=1).astype(np.float32)

    # Standardize base attribute features
    x_mean = np.mean(x_raw, axis=0, keepdims=True)
    x_std = np.std(x_raw, axis=0, keepdims=True) + 1e-8
    x_norm = ((x_raw - x_mean) / x_std).astype(np.float32)

    # Multi-hop ego aggregation
    x_ego_1 = p_mat @ x_norm
    x_ego_2 = p_mat @ x_ego_1
    ego_diff_1 = np.abs(x_norm - x_ego_1)

    # Combine node features + structural descriptors
    x_full = np.hstack([x_norm, struct_feats]).astype(np.float32)
    # Combine multi-scale ego features + discrepancy
    x_ego_full = np.hstack([0.6 * x_ego_1 + 0.4 * x_ego_2, ego_diff_1, struct_feats]).astype(np.float32)

    # Standardize final matrices
    x_full = (x_full - x_full.mean(axis=0, keepdims=True)) / (x_full.std(axis=0, keepdims=True) + 1e-8)
    x_ego_full = (x_ego_full - x_ego_full.mean(axis=0, keepdims=True)) / (x_ego_full.std(axis=0, keepdims=True) + 1e-8)

    # Fast structural & attribute discrepancy prior
    attr_norm = np.linalg.norm(x_norm, axis=1)
    ego_l2 = np.linalg.norm(x_norm - x_ego_1, axis=1)
    struct_prior = robust_zscore(log_deg) + robust_zscore(deg_diff) + robust_zscore(ego_l2) + robust_zscore(attr_norm)

    return x_full.astype(np.float32), x_ego_full.astype(np.float32), struct_prior


class EnhancedPREMNet(nn.Module):
    """
    Upgraded PREM with:
    - Dual encoders with LayerNorm + PReLU + Residual projection
    - Auxiliary Reconstruction Decoder (helps catch both attribute & structural outliers)
    """
    def __init__(self, node_dim, ego_dim, hid_dim=128, dropout=0.15):
        super().__init__()
        self.enc_node = nn.Sequential(
            nn.Linear(node_dim, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.PReLU(),
            nn.Dropout(dropout),
            nn.Linear(hid_dim, hid_dim),
            nn.LayerNorm(hid_dim),
        )
        self.enc_ego = nn.Sequential(
            nn.Linear(ego_dim, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.PReLU(),
            nn.Dropout(dropout),
            nn.Linear(hid_dim, hid_dim),
            nn.LayerNorm(hid_dim),
        )
        self.dec_node = nn.Sequential(
            nn.Linear(hid_dim, hid_dim),
            nn.PReLU(),
            nn.Linear(hid_dim, node_dim),
        )
        self.dec_ego = nn.Sequential(
            nn.Linear(hid_dim, hid_dim),
            nn.PReLU(),
            nn.Linear(hid_dim, ego_dim),
        )

    def forward(self, x, x_ego):
        hn = self.enc_node(x)
        he = self.enc_ego(x_ego)
        zn = F.normalize(hn, dim=-1)
        ze = F.normalize(he, dim=-1)
        x_hat = self.dec_node(hn)
        e_hat = self.dec_ego(he)
        return zn, ze, x_hat, e_hat


def run_prem_on_dataset(dataset_name, seed=42, gamma=0.4, recon_weight=0.6):
    torch.manual_seed(seed)
    np.random.seed(seed)

    t0 = time.perf_counter()
    n, adj, x_raw, y = load_raw_dataset(dataset_name, seed=seed)

    x_np, x_ego_np, struct_prior = build_rich_prem_features(adj, x_raw)

    del adj, x_raw
    gc.collect()

    # Safely route very large graphs (e.g. WikiTalk) to CPU mini-batching
    use_device = DEVICE if n <= 250000 else torch.device("cpu")
    x = torch.from_numpy(x_np).float()
    x_ego = torch.from_numpy(x_ego_np).float()

    model = EnhancedPREMNet(x.size(1), x_ego.size(1), hid_dim=128, dropout=0.15).to(use_device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    if n < 20000:
        epochs = 140
        batch_size = n
    elif n <= 250000:
        epochs = 80
        batch_size = 32768
    else:
        epochs = 18
        batch_size = 65536

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    for _ in range(epochs):
        model.train()
        if batch_size >= n:
            xb, eb = x.to(use_device), x_ego.to(use_device)
            opt.zero_grad()
            zn, ze, x_hat, e_hat = model(xb, eb)
            perm = torch.randperm(n, device=use_device)

            pos_sim = (zn * ze).sum(dim=-1)
            neg_sim = (zn * ze[perm]).sum(dim=-1)
            con_loss = -torch.mean(pos_sim - gamma * neg_sim)

            rec_loss = F.mse_loss(x_hat, xb) + F.mse_loss(e_hat, eb)
            loss = con_loss + recon_weight * rec_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        else:
            perm_all = torch.randperm(n)
            for i in range(0, n, batch_size):
                idx = perm_all[i : i + batch_size]
                xb, eb = x[idx].to(use_device), x_ego[idx].to(use_device)
                opt.zero_grad()
                zn, ze, x_hat, e_hat = model(xb, eb)
                neg_perm = torch.randperm(xb.size(0), device=use_device)

                pos_sim = (zn * ze).sum(dim=-1)
                neg_sim = (zn * ze[neg_perm]).sum(dim=-1)
                con_loss = -torch.mean(pos_sim - gamma * neg_sim)

                rec_loss = F.mse_loss(x_hat, xb) + F.mse_loss(e_hat, eb)
                loss = con_loss + recon_weight * rec_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
        scheduler.step()

    model.eval()
    con_scores, rec_n_scores, rec_e_scores = [], [], []
    with torch.no_grad():
        for i in range(0, n, batch_size):
            xb = x[i : i + batch_size].to(use_device)
            eb = x_ego[i : i + batch_size].to(use_device)
            zn, ze, x_hat, e_hat = model(xb, eb)

            c_s = (1.0 - (zn * ze).sum(dim=-1)).cpu().numpy()
            rn_s = torch.mean((xb - x_hat) ** 2, dim=1).cpu().numpy()
            re_s = torch.mean((eb - e_hat) ** 2, dim=1).cpu().numpy()

            con_scores.append(c_s)
            rec_n_scores.append(rn_s)
            rec_e_scores.append(re_s)

    con_scores = np.concatenate(con_scores)
    rec_n_scores = np.concatenate(rec_n_scores)
    rec_e_scores = np.concatenate(rec_e_scores)

    # Ensemble of normalized contrastive mismatch + reconstruction error + structural discrepancy
    scores = (
        0.35 * robust_zscore(con_scores)
        + 0.30 * robust_zscore(rec_n_scores)
        + 0.25 * robust_zscore(rec_e_scores)
        + 0.10 * robust_zscore(struct_prior)
    )

    del model, x, x_ego
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    rt = time.perf_counter() - t0
    return scores, y, rt


if __name__ == "__main__":
    print(f"Using device: {DEVICE}")
    rows = []
    for d in DATASETS:
        print(f"Running Enhanced PREM on {d}...")
        scores, y, rt = run_prem_on_dataset(d, seed=42)
        auroc, auprc, ap, best_f1 = compute_metrics(y, scores)
        rows.append({
            "Dataset": d,
            "Model": "PREM-Enhanced",
            "AUROC": f"{auroc:.2f}%",
            "AUPRC": f"{auprc:.2f}%",
            "AP": f"{ap:.2f}%",
            "Best F1": f"{best_f1:.2f}%",
            "Time": f"{rt:.2f}s",
        })
        print(f"[{d:6s}] AUROC: {auroc:.2f}% | AUPRC: {auprc:.2f}% | AP: {ap:.2f}% | Best F1: {best_f1:.2f}% ({rt:.2f}s)")

    df = pd.DataFrame(rows)
    df.to_csv("prem_4_datasets_results.csv", index=False)
    print("\n=== PREM MODEL RESULTS ===")
    print(df.to_string(index=False))