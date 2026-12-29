"""Canonical Track 1 & Track 2 dataset loader with strict SHA-256 verification and label isolation."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[3]

DATASET_SPECS = {
    "blogcatalog-88k": {
        "track": "Track 1", "name": "BlogCatalog (88K)", "path": "datasets/processed/track1_adapted/BlogCatalog_injected.npz",
        "sha256": "AA0E3C11495B9E40461AB35E3DB38BFD39C49291E43F780615CD1FC6B933BC2F",
        "nodes": 88784, "raw_edges": 4186390, "features": 14, "anomalies": 4440, "edge_keys": ("edge_u", "edge_v"),
    },
    "email-enron": {
        "track": "Track 1", "name": "Email-Enron", "path": "datasets/processed/track1_adapted/Email-Enron_injected.npz",
        "sha256": "67903A385513FA7AEC00AC7F162585CDADF74C1F29930371C635EFC7B3C742AA",
        "nodes": 36692, "raw_edges": 367662, "features": 14, "anomalies": 1830, "edge_keys": ("edge_u", "edge_v"),
    },
    "epinions": {
        "track": "Track 1", "name": "Epinions", "path": "datasets/processed/track1_adapted/Epinions_injected.npz",
        "sha256": "A17822EF0699C6D1E2D5B698BDA30E7ED1F31D0B8301B757B5417A05381F0D04",
        "nodes": 131828, "raw_edges": 841372, "features": 19, "anomalies": 6600, "edge_keys": ("edge_u", "edge_v"),
    },
    "wiki-talk": {
        "track": "Track 1", "name": "Wiki-Talk", "path": "datasets/processed/track1_adapted/Wiki-Talk_injected.npz",
        "sha256": "E924549064F0A505F0F87E64F8DC144A3D3D2471C88076BF3D402624637FDC0D",
        "nodes": 2394385, "raw_edges": 5021410, "features": 14, "anomalies": 119730, "edge_keys": ("edge_u", "edge_v"),
    },
    "blogcatalog-5k": {
        "track": "Track 2", "name": "BlogCatalog_5K", "path": "datasets/processed/track2_adapted/BlogCatalog.npz",
        "sha256": None, "nodes": 5196, "raw_edges": 345556, "features": 8189, "anomalies": 300, "edge_keys": ("edge_src", "edge_dst"),
    },
    "books": {
        "track": "Track 2", "name": "Books", "path": "datasets/processed/track2_adapted/books.npz",
        "sha256": None, "nodes": 1418, "raw_edges": 3695, "features": 21, "anomalies": 28, "edge_keys": ("edge_src", "edge_dst"),
    },
    "disney": {
        "track": "Track 2", "name": "Disney", "path": "datasets/processed/track2_adapted/disney.npz",
        "sha256": None, "nodes": 124, "raw_edges": 335, "features": 28, "anomalies": 6, "edge_keys": ("edge_src", "edge_dst"),
    },
    "reddit": {
        "track": "Track 2", "name": "Reddit", "path": "datasets/processed/track2_adapted/reddit.npz",
        "sha256": None, "nodes": 10984, "raw_edges": 168016, "features": 64, "anomalies": 366, "edge_keys": ("edge_src", "edge_dst"),
    },
}


@dataclass
class GraphInputs:
    """Unsupervised-only model input container — contains ZERO labels."""
    dataset_id: str
    track: str
    num_nodes: int
    edge_u: np.ndarray
    edge_v: np.ndarray
    features: np.ndarray
    dataset_sha256: str


@dataclass
class EvaluationLabels:
    """Strictly isolated post-hoc labels — NEVER passed into model fit/score."""
    y: np.ndarray
    str_y: Optional[np.ndarray] = None
    attr_y: Optional[np.ndarray] = None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest().upper()


def load_canonical_dataset(dataset_id: str, verify_hash: bool = True) -> tuple[GraphInputs, EvaluationLabels]:
    did = dataset_id.lower()
    if did not in DATASET_SPECS:
        raise ValueError(f"Unknown dataset '{dataset_id}'. Choices: {list(DATASET_SPECS)}")
    spec = DATASET_SPECS[did]
    path = ROOT / spec["path"]
    if not path.exists():
        raise FileNotFoundError(f"Canonical dataset not found: {path}")
    file_hash = sha256_file(path)
    if verify_hash and spec["sha256"] and file_hash != spec["sha256"]:
        raise RuntimeError(f"SHA-256 mismatch for {did}: got {file_hash}, expected {spec['sha256']}")

    z = np.load(path, allow_pickle=True)
    n = int(z["num_nodes"])
    ek_u, ek_v = spec["edge_keys"]
    edge_u = np.asarray(z[ek_u], dtype=np.int64)
    edge_v = np.asarray(z[ek_v], dtype=np.int64)
    feats = np.asarray(z["features"], dtype=np.float32)

    assert n == spec["nodes"], f"Node count mismatch for {did}: {n} != {spec['nodes']}"
    assert feats.shape == (n, spec["features"]), f"Feature shape mismatch for {did}: {feats.shape}"
    assert np.isfinite(feats).all(), f"Non-finite features in {did}"

    y = np.asarray(z["y"], dtype=np.int64).reshape(-1)
    str_y = np.asarray(z["str_y"], dtype=np.int64).reshape(-1) if "str_y" in z.files else None
    attr_y = np.asarray(z["attr_y"], dtype=np.int64).reshape(-1) if "attr_y" in z.files else None
    assert len(y) == n, f"Label length mismatch for {did}"

    return (
        GraphInputs(did, spec["track"], n, edge_u, edge_v, feats, file_hash),
        EvaluationLabels(y, str_y, attr_y),
    )


def build_simple_undirected_csr(num_nodes: int, edge_u: np.ndarray, edge_v: np.ndarray) -> sp.csr_matrix:
    """Simple symmetric binary CSR with zero diagonal (matches Track 1 & baseline convention)."""
    mask = edge_u != edge_v
    u, v = edge_u[mask], edge_v[mask]
    rows = np.concatenate([u, v])
    cols = np.concatenate([v, u])
    adj = sp.coo_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(num_nodes, num_nodes), dtype=np.float32).tocsr()
    adj.sum_duplicates()
    adj.data[:] = 1.0
    adj.setdiag(0)
    adj.eliminate_zeros()
    adj.sort_indices()
    return adj
