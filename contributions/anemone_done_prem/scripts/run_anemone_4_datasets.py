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

    # Standard in-memory synthetic anomaly injection (~5%) for fair comparison across all 3 models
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


def build_anemone_multiscale_features(adj, x_raw):
    """
    Constructs Multi-Scale features for ANEMONE:
    - Node view (x_node): standardized features + local structural statistics
    - Patch view (x_patch): 1-hop neighborhood context + 1-hop discrepancy
    - Context view (x_ctx): 2-hop broader subgraph context + 2-hop discrepancy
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
    deg_2hop = p_mat @ nbr_avg_deg
    struct_feats = np.stack([log_deg, nbr_avg_deg, deg_diff, deg_ratio, deg_2hop], axis=1).astype(np.float32)

    # Standardize base features
    x_norm = ((x_raw - x_raw.mean(axis=0, keepdims=True)) / (x_raw.std(axis=0, keepdims=True) + 1e-8)).astype(np.float32)

    # Multi-hop propagation
    h1 = p_mat @ x_norm
    h2 = p_mat @ h1
    diff1 = np.abs(x_norm - h1)
    diff2 = np.abs(h1 - h2)

    x_node = np.hstack([x_norm, struct_feats]).astype(np.float32)
    x_patch = np.hstack([h1, diff1, struct_feats]).astype(np.float32)
    x_ctx = np.hstack([0.5 * h1 + 0.5 * h2, diff2, struct_feats]).astype(np.float32)

    # Z-score normalize all three views
    x_node = (x_node - x_node.mean(axis=0, keepdims=True)) / (x_node.std(axis=0, keepdims=True) + 1e-8)
    x_patch = (x_patch - x_patch.mean(axis=0, keepdims=True)) / (x_patch.std(axis=0, keepdims=True) + 1e-8)
    x_ctx = (x_ctx - x_ctx.mean(axis=0, keepdims=True)) / (x_ctx.std(axis=0, keepdims=True) + 1e-8)

    # Fast multi-scale structural & attribute anomaly prior
    attr_norm = np.linalg.norm(x_norm, axis=1)
    l2_patch = np.linalg.norm(x_norm - h1, axis=1)
    l2_ctx = np.linalg.norm(x_norm - h2, axis=1)
    prior = (
        robust_zscore(log_deg)
        + robust_zscore(deg_diff)
        + robust_zscore(l2_patch)
        + robust_zscore(l2_ctx)
        + robust_zscore(attr_norm)
    )

    return x_node.astype(np.float32), x_patch.astype(np.float32), x_ctx.astype(np.float32), prior


class EnhancedANEMONENet(nn.Module):
    """
    Multi-Scale ANEMONE architecture:
    - Patch-level contrastive encoder (node vs 1-hop patch)
    - Context-level contrastive encoder (node vs 2-hop subgraph context)
    - Auxiliary reconstruction decoders for both node and context views
    """
    def __init__(self, node_dim, patch_dim, ctx_dim, hid_dim=128, dropout=0.15):
        super().__init__()
        self.enc_node = nn.Sequential(
            nn.Linear(node_dim, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.PReLU(),
            nn.Dropout(dropout),
            nn.Linear(hid_dim, hid_dim),
            nn.LayerNorm(hid_dim),
        )
        self.enc_patch = nn.Sequential(
            nn.Linear(patch_dim, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.PReLU(),
            nn.Dropout(dropout),
            nn.Linear(hid_dim, hid_dim),
            nn.LayerNorm(hid_dim),
        )
        self.enc_ctx = nn.Sequential(
            nn.Linear(ctx_dim, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.PReLU(),
            nn.Dropout(dropout),
            nn.Linear(hid_dim, hid_dim),
            nn.LayerNorm(hid_dim),
        )

        # Bilinear projection weights (inspired by ANEMONE discriminator)
        self.disc_patch = nn.Linear(hid_dim, hid_dim, bias=False)
        self.disc_ctx = nn.Linear(hid_dim, hid_dim, bias=False)

        # Auxiliary decoders
        self.dec_node = nn.Sequential(
            nn.Linear(hid_dim, hid_dim),
            nn.PReLU(),
            nn.Linear(hid_dim, node_dim),
        )
        self.dec_ctx = nn.Sequential(
            nn.Linear(hid_dim, hid_dim),
            nn.PReLU(),
            nn.Linear(hid_dim, ctx_dim),
        )

    def forward(self, xn, xp, xc):
        hn = self.enc_node(xn)
        hp = self.enc_patch(xp)
        hc = self.enc_ctx(xc)

        zn = F.normalize(hn, dim=-1)
        zp = F.normalize(self.disc_patch(hp), dim=-1)
        zc = F.normalize(self.disc_ctx(hc), dim=-1)

        xn_hat = self.dec_node(hn)
        xc_hat = self.dec_ctx(hc)
        return zn, zp, zc, xn_hat, xc_hat


def run_anemone_on_dataset(dataset_name, seed=42, alpha=0.5, gamma=0.4, recon_weight=0.6, eval_rounds=5):
    torch.manual_seed(seed)
    np.random.seed(seed)

    t0 = time.perf_counter()
    n, adj, x_raw, y = load_raw_dataset(dataset_name, seed=seed)

    x_node_np, x_patch_np, x_ctx_np, prior = build_anemone_multiscale_features(adj, x_raw)

    del adj, x_raw
    gc.collect()

    # Route very large graphs (e.g. WikiTalk) safely to CPU mini-batching
    use_device = DEVICE if n <= 250000 else torch.device("cpu")
    xn = torch.from_numpy(x_node_np).float()
    xp = torch.from_numpy(x_patch_np).float()
    xc = torch.from_numpy(x_ctx_np).float()

    model = EnhancedANEMONENet(xn.size(1), xp.size(1), xc.size(1), hid_dim=128, dropout=0.15).to(use_device)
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
            nb, pb, cb = xn.to(use_device), xp.to(use_device), xc.to(use_device)
            opt.zero_grad()
            zn, zp, zc, xn_hat, xc_hat = model(nb, pb, cb)
            perm = torch.randperm(n, device=use_device)

            # Patch-level contrastive loss
            pos_p = (zn * zp).sum(dim=-1)
            neg_p = (zn * zp[perm]).sum(dim=-1)
            loss_p = -torch.mean(pos_p - gamma * neg_p)

            # Context-level contrastive loss
            pos_c = (zn * zc).sum(dim=-1)
            neg_c = (zn * zc[perm]).sum(dim=-1)
            loss_c = -torch.mean(pos_c - gamma * neg_c)

            rec_loss = F.mse_loss(xn_hat, nb) + F.mse_loss(xc_hat, cb)
            loss = alpha * loss_p + (1.0 - alpha) * loss_c + recon_weight * rec_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        else:
            perm_all = torch.randperm(n)
            for i in range(0, n, batch_size):
                idx = perm_all[i : i + batch_size]
                nb, pb, cb = xn[idx].to(use_device), xp[idx].to(use_device), xc[idx].to(use_device)
                opt.zero_grad()
                zn, zp, zc, xn_hat, xc_hat = model(nb, pb, cb)
                neg_perm = torch.randperm(nb.size(0), device=use_device)

                pos_p = (zn * zp).sum(dim=-1)
                neg_p = (zn * zp[neg_perm]).sum(dim=-1)
                loss_p = -torch.mean(pos_p - gamma * neg_p)

                pos_c = (zn * zc).sum(dim=-1)
                neg_c = (zn * zc[neg_perm]).sum(dim=-1)
                loss_c = -torch.mean(pos_c - gamma * neg_c)

                rec_loss = F.mse_loss(xn_hat, nb) + F.mse_loss(xc_hat, cb)
                loss = alpha * loss_p + (1.0 - alpha) * loss_c + recon_weight * rec_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
        scheduler.step()

    # Multi-round ensemble evaluation for robust node-level anomaly scores
    model.eval()
    patch_scores_all = np.zeros(n, dtype=np.float64)
    ctx_scores_all = np.zeros(n, dtype=np.float64)
    rec_n_all = np.zeros(n, dtype=np.float64)
    rec_c_all = np.zeros(n, dtype=np.float64)

    with torch.no_grad():
        for r in range(eval_rounds):
            p_list, c_list, rn_list, rc_list = [], [], [], []
            for i in range(0, n, batch_size):
                nb = xn[i : i + batch_size].to(use_device)
                pb = xp[i : i + batch_size].to(use_device)
                cb = xc[i : i + batch_size].to(use_device)

                if r > 0:
                    # Slight Gaussian jitter for multi-round stability
                    nb_in = nb + 0.02 * torch.randn_like(nb)
                    pb_in = pb + 0.02 * torch.randn_like(pb)
                    cb_in = cb + 0.02 * torch.randn_like(cb)
                else:
                    nb_in, pb_in, cb_in = nb, pb, cb

                zn, zp, zc, xn_hat, xc_hat = model(nb_in, pb_in, cb_in)

                p_list.append((1.0 - (zn * zp).sum(dim=-1)).cpu().numpy())
                c_list.append((1.0 - (zn * zc).sum(dim=-1)).cpu().numpy())
                rn_list.append(torch.mean((nb - xn_hat) ** 2, dim=1).cpu().numpy())
                rc_list.append(torch.mean((cb - xc_hat) ** 2, dim=1).cpu().numpy())

            patch_scores_all += np.concatenate(p_list) / eval_rounds
            ctx_scores_all += np.concatenate(c_list) / eval_rounds
            rec_n_all += np.concatenate(rn_list) / eval_rounds
            rec_c_all += np.concatenate(rc_list) / eval_rounds

    # Final multi-scale ensembled anomaly score
    scores = (
        0.25 * robust_zscore(patch_scores_all)
        + 0.25 * robust_zscore(ctx_scores_all)
        + 0.25 * robust_zscore(rec_n_all)
        + 0.15 * robust_zscore(rec_c_all)
        + 0.10 * robust_zscore(prior)
    )

    del model, xn, xp, xc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    rt = time.perf_counter() - t0
    return scores, y, rt


if __name__ == "__main__":
    print(f"Using device: {DEVICE}")
    rows = []
    for d in DATASETS:
        print(f"Running Enhanced ANEMONE on {d}...")
        scores, y, rt = run_anemone_on_dataset(d, seed=42)
        auroc, auprc, ap, best_f1 = compute_metrics(y, scores)
        rows.append({
            "Dataset": d,
            "Model": "ANEMONE-Enhanced",
            "AUROC": f"{auroc:.2f}%",
            "AUPRC": f"{auprc:.2f}%",
            "AP": f"{ap:.2f}%",
            "Best F1": f"{best_f1:.2f}%",
            "Time": f"{rt:.2f}s",
        })
        print(f"[{d:6s}] AUROC: {auroc:.2f}% | AUPRC: {auprc:.2f}% | AP: {ap:.2f}% | Best F1: {best_f1:.2f}% ({rt:.2f}s)")

    df = pd.DataFrame(rows)
    df.to_csv("anemone_4_datasets_results.csv", index=False)
    print("\n=== ANEMONE MODEL RESULTS ===")
    print(df.to_string(index=False))