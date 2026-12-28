import time
import numpy as np
import pandas as pd
import networkx as nx
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, auc

def load_raw_graph(dataset_name, data_dir="data"):
    """Loads BlogCatalog, Epinions, WikiTalk, and Email-Enron directly from original formats."""
    data_path = Path(data_dir)
    if dataset_name == "BlogCatalog":
        edges_file = data_path / "BlogCatalog-dataset" / "data" / "edges.csv"
        df = pd.read_csv(edges_file, header=None, usecols=[0, 1])
        edges = df.values
    elif dataset_name == "Epinions":
        edges_file = data_path / "soc-sign-epinions.txt" / "soc-sign-epinions.txt"
        df = pd.read_csv(edges_file, sep=r"\s+", comment="#", header=None, usecols=[0, 1])
        edges = df.values
    elif dataset_name == "WikiTalk":
        edges_file = data_path / "wiki-Talk.txt" / "WikiTalk.txt"
        df = pd.read_csv(edges_file, sep=r"\s+", comment="#", header=None, usecols=[0, 1])
        edges = df.values
    elif dataset_name == "Email":
        edges_file = data_path / "email-Enron.txt" / "Email-Enron.txt"
        df = pd.read_csv(edges_file, sep=r"\s+", comment="#", header=None, usecols=[0, 1])
        edges = df.values
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    # Remap node IDs to 0..N-1
    nodes = np.unique(edges)
    node_map = {old: new for new, old in enumerate(nodes)}
    u = np.array([node_map[i] for i in edges[:, 0]], dtype=np.int64)
    v = np.array([node_map[i] for i in edges[:, 1]], dtype=np.int64)
    edge_index = np.vstack([u, v])
    num_nodes = len(nodes)

    return num_nodes, edge_index

def compute_and_print_metrics(d, y_true, scores, rt):
    auroc = roc_auc_score(y_true, scores) * 100.0
    p, r, _ = precision_recall_curve(y_true, scores)
    auprc = auc(r, p) * 100.0
    ap = average_precision_score(y_true, scores) * 100.0
    denom = p[:-1] + r[:-1]
    f1s = np.divide(2 * p[:-1] * r[:-1], denom, out=np.zeros_like(denom), where=denom > 0)
    best_f1 = float(np.max(f1s) * 100.0) if len(f1s) > 0 else 0.0

    print(f"[{d:6s}] AUROC: {auroc:.2f}% | AUPRC: {auprc:.2f}% | AP: {ap:.2f}% | Best F1: {best_f1:.2f}% ({rt:.2f}s)")
    return auroc, auprc, ap, best_f1, rt