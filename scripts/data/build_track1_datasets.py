"""
Build standardized Track 1 processed datasets from the 4 raw archives in Datasets/:
  1. BlogCatalog (88,784 nodes, 2,093,195 undirected edges)
  2. Email-Enron (36,692 nodes, 183,831 undirected edges)
  3. Epinions (131,828 nodes, 711,210 undirected edges; 840,799 directed non-self-loop signed edges)
  4. Wiki-Talk (2,394,385 nodes, 4,659,565 undirected edges; 5,021,410 directed edges)

Procedure (strictly documented & reproducible, NO semantic feature fabrication):
  1. Map raw node IDs deterministically (sorted ascending) to contiguous [0, N-1].
  2. Build both directed CSR (for directional structural features) and symmetric simple undirected CSR (no self-loops).
  3. Compute 14 documented topological node features (+5 signed features for Epinions = 19) on the CLEAN graph:
       deg_total, log_deg_total, in_deg, out_deg, in_out_ratio, log_in_deg, log_out_deg,
       mean_nbr_deg, max_nbr_deg, std_nbr_deg, pagerank, log_pagerank, recip_frac, deg_ratio_nbr
       [Epinions signed]: pos_in_frac, neg_in_frac, pos_out_frac, neg_out_frac, signed_net_balance
  4. Z-score standardize clean features (zero mean, unit variance per column; constant cols -> 0).
  5. Save clean graph arrays (`<name>_clean.npz`).
  6. Apply standard synthetic anomaly injection (DOMINANT / PyGOD / VGOD protocol, seed=42):
       - Structural clique anomalies: n_cliques disjoint cliques of size m=15 (edges added symmetrically, no self-loops).
       - Contextual attribute-swap anomalies: n_cliques * m disjoint nodes, each replaced by the farthest node
         (Euclidean distance in standardized feature space) among k=50 randomly sampled candidates.
     Target total anomaly ratio ≈ 5.0% for direct comparability with standard GAD benchmarks.
  7. Save injected graph arrays (`<name>_injected.npz`) and metadata JSON (`<name>_meta.json`),
     keeping anomaly labels strictly separated from model training inputs.
"""
import os
import json
import time
import random
import numpy as np
import scipy.sparse as sp
from scipy.spatial.distance import cdist

RAW_BASE = r"d:\JIS Group Note\7th SEM\Major Project 1\my working\Experimental_Results\processed_datasets"
OUT_BASE = os.path.join(RAW_BASE, "track1_adapted")
os.makedirs(OUT_BASE, exist_ok=True)

INJECTION_SEED = 42
CLIQUE_SIZE = 15
NUM_CANDIDATES = 50


def load_raw_edgelist(path, sep=None, nodes_path=None, has_sign=False):
    node_ids = set()
    if nodes_path and os.path.exists(nodes_path):
        with open(nodes_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if s:
                    node_ids.add(int(s))

    rows, cols, signs = [], [], []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split(sep) if sep else s.split()
            u, v = int(parts[0]), int(parts[1])
            sg = int(parts[2]) if has_sign else 1
            rows.append(u)
            cols.append(v)
            signs.append(sg)
            node_ids.add(u)
            node_ids.add(v)

    sorted_ids = sorted(node_ids)
    id2idx = {nid: i for i, nid in enumerate(sorted_ids)}
    n = len(sorted_ids)
    r_idx = np.fromiter((id2idx[u] for u in rows), dtype=np.int32, count=len(rows))
    c_idx = np.fromiter((id2idx[v] for v in cols), dtype=np.int32, count=len(cols))
    sg_arr = np.asarray(signs, dtype=np.int8)
    return n, r_idx, c_idx, sg_arr


def compute_pagerank_csr(adj_dir, alpha=0.85, max_iter=60, tol=1e-6):
    """Memory-efficient sparse power iteration PageRank."""
    n = adj_dir.shape[0]
    out_deg = np.asarray(adj_dir.sum(axis=1)).ravel().astype(np.float64)
    inv_out = np.zeros(n, dtype=np.float64)
    nz = out_deg > 0
    inv_out[nz] = 1.0 / out_deg[nz]
    # Build column-stochastic transpose P = (D^-1 A)^T
    d_inv = sp.diags(inv_out, format="csr")
    P_T = (d_inv @ adj_dir).T.tocsr()
    dangling = ~nz

    pr = np.full(n, 1.0 / n, dtype=np.float64)
    teleport = (1.0 - alpha) / n
    for it in range(max_iter):
        dangling_sum = pr[dangling].sum()
        pr_new = alpha * (P_T @ pr) + alpha * (dangling_sum / n) + teleport
        err = np.abs(pr_new - pr).sum()
        pr = pr_new
        if err < tol:
            break
    return pr.astype(np.float32), it + 1


def compute_structural_features(n, r_idx, c_idx, sg_arr, has_sign=False):
    # Remove self-loops for clean topology
    nosl = r_idx != c_idx
    r = r_idx[nosl]
    c = c_idx[nosl]
    sg = sg_arr[nosl]

    ones = np.ones(len(r), dtype=np.float32)
    adj_dir = sp.csr_matrix((ones, (r, c)), shape=(n, n))
    adj_dir.data[:] = 1.0  # binary

    # Symmetric simple undirected adjacency
    adj_undir = (adj_dir + adj_dir.T).tocsr()
    adj_undir.data[:] = 1.0
    adj_undir.setdiag(0)
    adj_undir.eliminate_zeros()

    in_deg = np.asarray(adj_dir.sum(axis=0)).ravel().astype(np.float32)
    out_deg = np.asarray(adj_dir.sum(axis=1)).ravel().astype(np.float32)
    deg = np.asarray(adj_undir.sum(axis=1)).ravel().astype(np.float32)

    in_out_ratio = in_deg / (in_deg + out_deg + 1e-8)

    # Reciprocal edges per node
    recip_mat = adj_dir.multiply(adj_dir.T)
    recip_out = np.asarray(recip_mat.sum(axis=1)).ravel().astype(np.float32)
    recip_frac = recip_out / (out_deg + 1e-8)

    # Neighbor degree stats (vectorized sparse mat-vec)
    deg_sum_nbr = adj_undir @ deg
    deg_sq_sum_nbr = adj_undir @ (deg ** 2)
    safe_deg = np.maximum(deg, 1.0)
    mean_nbr_deg = np.where(deg > 0, deg_sum_nbr / safe_deg, 0.0).astype(np.float32)
    var_nbr_deg = np.where(deg > 0, np.maximum(0.0, deg_sq_sum_nbr / safe_deg - mean_nbr_deg ** 2), 0.0)
    std_nbr_deg = np.sqrt(var_nbr_deg).astype(np.float32)
    deg_ratio_nbr = deg / (mean_nbr_deg + 1e-8)

    # Max neighbor degree via edge scatter (fast even for 5M edges)
    max_nbr_deg = np.zeros(n, dtype=np.float32)
    coo = adj_undir.tocoo()
    np.maximum.at(max_nbr_deg, coo.row, deg[coo.col])
    del coo

    # PageRank
    pr, pr_iters = compute_pagerank_csr(adj_dir)
    print(f"    PageRank converged/stopped in {pr_iters} iters")

    feat_names = [
        "deg_total", "log_deg_total", "in_deg", "out_deg", "in_out_ratio",
        "log_in_deg", "log_out_deg", "mean_nbr_deg", "max_nbr_deg", "std_nbr_deg",
        "pagerank", "log_pagerank", "recip_frac", "deg_ratio_nbr",
    ]
    feats = [
        deg, np.log1p(deg), in_deg, out_deg, in_out_ratio,
        np.log1p(in_deg), np.log1p(out_deg), mean_nbr_deg, max_nbr_deg, std_nbr_deg,
        pr, np.log(pr + 1e-12), recip_frac, deg_ratio_nbr,
    ]

    if has_sign:
        pos_mask = sg > 0
        neg_mask = sg < 0
        pos_out = np.bincount(r[pos_mask], minlength=n).astype(np.float32)
        neg_out = np.bincount(r[neg_mask], minlength=n).astype(np.float32)
        pos_in = np.bincount(c[pos_mask], minlength=n).astype(np.float32)
        neg_in = np.bincount(c[neg_mask], minlength=n).astype(np.float32)
        pos_in_frac = pos_in / (in_deg + 1e-8)
        neg_in_frac = neg_in / (in_deg + 1e-8)
        pos_out_frac = pos_out / (out_deg + 1e-8)
        neg_out_frac = neg_out / (out_deg + 1e-8)
        signed_balance = (pos_in + pos_out - neg_in - neg_out) / (in_deg + out_deg + 1e-8)
        feat_names += ["pos_in_frac", "neg_in_frac", "pos_out_frac", "neg_out_frac", "signed_net_balance"]
        feats += [pos_in_frac, neg_in_frac, pos_out_frac, neg_out_frac, signed_balance]

    X = np.column_stack(feats).astype(np.float32)
    # Z-score standardize
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd_safe = np.where(sd > 1e-12, sd, 1.0)
    X_std = ((X - mu) / sd_safe).astype(np.float32)
    X_std[:, sd <= 1e-12] = 0.0

    return adj_undir, X_std, feat_names, mu.tolist(), sd.tolist()


def inject_anomalies(adj_undir, X_std, n_cliques, m=CLIQUE_SIZE, k=NUM_CANDIDATES, seed=INJECTION_SEED):
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    n = adj_undir.shape[0]
    total_ano = 2 * n_cliques * m

    all_idx = list(range(n))
    rng.shuffle(all_idx)
    str_idx = all_idx[: n_cliques * m]
    attr_idx = all_idx[n_cliques * m : total_ano]

    y = np.zeros(n, dtype=np.int64)
    str_y = np.zeros(n, dtype=np.int64)
    attr_y = np.zeros(n, dtype=np.int64)
    y[str_idx] = 1
    y[attr_idx] = 1
    str_y[str_idx] = 1
    attr_y[attr_idx] = 1

    # 1. Structural clique injection (sparse COO append, no dense matrix!)
    add_r, add_c = [], []
    for cl in range(n_cliques):
        group = str_idx[cl * m : (cl + 1) * m]
        for i in range(m):
            for j in range(m):
                if i != j:
                    add_r.append(group[i])
                    add_c.append(group[j])
    add_r = np.asarray(add_r, dtype=np.int32)
    add_c = np.asarray(add_c, dtype=np.int32)
    add_mat = sp.csr_matrix((np.ones(len(add_r), dtype=np.float32), (add_r, add_c)), shape=(n, n))
    orig_nnz = adj_undir.nnz
    adj_inj = (adj_undir + add_mat).tocsr()
    adj_inj.data[:] = 1.0
    adj_inj.setdiag(0)
    adj_inj.eliminate_zeros()
    added_undir_edges = int((adj_inj.nnz - orig_nnz) // 2)

    # 2. Contextual attribute swap injection (farthest Euclidean among k random candidates)
    X_inj = X_std.copy()
    cand_matrix = np_rng.integers(0, n, size=(len(attr_idx), k))
    # Process in chunks for speed and low memory
    chunk = 1024
    for start in range(0, len(attr_idx), chunk):
        end = min(start + chunk, len(attr_idx))
        for local_i in range(start, end):
            u = attr_idx[local_i]
            cands = cand_matrix[local_i]
            diffs = X_std[cands] - X_std[u]
            dists = np.einsum("ij,ij->i", diffs, diffs)
            best_cand = cands[int(np.argmax(dists))]
            X_inj[u] = X_std[best_cand]

    meta = {
        "injection_protocol": "Standard structural clique + contextual attribute-swap (Ding et al. 2019 / DOMINANT / PyGOD / VGOD)",
        "is_synthetic_injection": True,
        "injection_seed": seed,
        "clique_size_m": m,
        "num_cliques_n": n_cliques,
        "num_candidates_k": k,
        "num_structural_anomalies": len(str_idx),
        "num_contextual_anomalies": len(attr_idx),
        "total_anomalies": total_ano,
        "anomaly_rate": round(total_ano / n, 6),
        "original_undirected_edges": int(orig_nnz // 2),
        "injected_undirected_edges": int(adj_inj.nnz // 2),
        "added_undirected_edges": added_undir_edges,
    }
    return adj_inj, X_inj, y, str_y, attr_y, meta


def process_one(name, path, sep, nodes_path, has_sign, target_ano_rate=0.05):
    t0 = time.time()
    print(f"\n=== Processing {name} ===")
    n, r, c, sg = load_raw_edgelist(path, sep=sep, nodes_path=nodes_path, has_sign=has_sign)
    print(f"  Loaded N={n:,}, raw_edges={len(r):,}")
    adj_undir, X_std, feat_names, mu, sd = compute_structural_features(n, r, c, sg, has_sign=has_sign)
    del r, c, sg
    print(f"  Computed {len(feat_names)} structural features; adj_undir undir_edges={adj_undir.nnz//2:,}")

    # Determine number of cliques so total_ano = 2*n_cliques*m ≈ 5% of N
    n_cliques = max(5, int(round((target_ano_rate * n) / (2 * CLIQUE_SIZE))))
    adj_inj, X_inj, y, str_y, attr_y, inj_meta = inject_anomalies(adj_undir, X_std, n_cliques=n_cliques)

    # Save canonical upper-triangle undirected edge list (compact) + full features + separated labels
    triu = sp.triu(adj_inj, k=1).tocoo()
    edge_u = triu.row.astype(np.int32)
    edge_v = triu.col.astype(np.int32)
    del triu, adj_undir, adj_inj

    out_npz = os.path.join(OUT_BASE, f"{name}_injected.npz")
    np.savez_compressed(
        out_npz,
        num_nodes=np.int32(n),
        edge_u=edge_u,
        edge_v=edge_v,
        features=X_inj,
        features_clean=X_std,
        y=y.astype(np.int8),
        str_y=str_y.astype(np.int8),
        attr_y=attr_y.astype(np.int8),
    )

    meta = {
        "dataset": name,
        "num_nodes": n,
        "num_features": len(feat_names),
        "feature_names": feat_names,
        "feature_clean_means": mu,
        "feature_clean_stds": sd,
        "feature_construction": "Computed on clean original graph prior to anomaly injection; z-score standardized.",
        "signed_features_included": has_sign,
        "graph_representation": "Simple undirected (no self-loops, deduplicated symmetric pairs) stored as upper-triangle (edge_u, edge_v).",
        "injection": inj_meta,
        "elapsed_sec": round(time.time() - t0, 2),
        "output_file": out_npz,
    }
    meta_path = os.path.join(OUT_BASE, f"{name}_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"  Saved {out_npz} ({os.path.getsize(out_npz)/1e6:.2f} MB) | ano={inj_meta['total_anomalies']:,} ({100*inj_meta['anomaly_rate']:.2f}%) | {meta['elapsed_sec']}s")


def main():
    process_one(
        "Email-Enron",
        os.path.join(RAW_BASE, "email-Enron", "email-Enron.txt"),
        sep=None, nodes_path=None, has_sign=False,
    )
    process_one(
        "BlogCatalog",
        os.path.join(RAW_BASE, "BlogCatalog", "BlogCatalog-dataset", "data", "edges.csv"),
        sep=",",
        nodes_path=os.path.join(RAW_BASE, "BlogCatalog", "BlogCatalog-dataset", "data", "nodes.csv"),
        has_sign=False,
    )
    process_one(
        "Epinions",
        os.path.join(RAW_BASE, "soc-sign-epinions", "soc-sign-epinions.txt"),
        sep=None, nodes_path=None, has_sign=True,
    )
    process_one(
        "Wiki-Talk",
        os.path.join(RAW_BASE, "wiki-Talk", "wiki-Talk.txt"),
        sep=None, nodes_path=None, has_sign=False,
    )


if __name__ == "__main__":
    main()
