"""
Export GADAM/PyGOD official .bin graphs (from GADAM/data/data.rar extracted copy)
to portable .npz files so VGOD, GRADATE, and NLGAD can evaluate the EXACT SAME
Track 2 benchmark graphs (BlogCatalog-5K, books, disney, reddit, Cora, etc.).
"""
import os
import json
import numpy as np
import torch
from dgl.data.utils import load_graphs

BIN_DIR = r"d:\JIS Group Note\7th SEM\Major Project 1\my working\Experimental_Results\processed_datasets\gadam_bins\data"
OUT_DIR = r"d:\JIS Group Note\7th SEM\Major Project 1\my working\Experimental_Results\processed_datasets\track2_adapted"
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    summary = []
    for fn in sorted(os.listdir(BIN_DIR)):
        if not fn.endswith(".bin"):
            continue
        name = fn[:-4]
        path = os.path.join(BIN_DIR, fn)
        g = load_graphs(path)[0][0]
        n = int(g.num_nodes())
        e = int(g.num_edges())
        src, dst = g.edges()
        src = src.cpu().numpy().astype(np.int32)
        dst = dst.cpu().numpy().astype(np.int32)
        feat = g.ndata["feat"].cpu().numpy().astype(np.float32)
        y = g.ndata["label"].cpu().numpy().astype(np.int8).reshape(-1)
        f_dim = int(feat.shape[1]) if feat.ndim == 2 else 1
        n_ano = int(y.sum())

        out_npz = os.path.join(OUT_DIR, f"{name}.npz")
        np.savez_compressed(
            out_npz,
            num_nodes=np.int32(n),
            edge_src=src,
            edge_dst=dst,
            features=feat,
            y=y,
        )
        info = {
            "dataset": name,
            "num_nodes": n,
            "num_directed_edges": e,
            "num_features": f_dim,
            "num_anomalies": n_ano,
            "anomaly_rate": round(n_ano / n, 6) if n else 0.0,
            "bin_source": path,
            "npz_path": out_npz,
            "is_organic_realworld": name in ("books", "disney", "reddit"),
            "label_type": "Organic real-world anomaly" if name in ("books", "disney", "reddit") else "PyGOD synthetic injected anomaly",
        }
        summary.append(info)
        print(f"  {name:12s} | N={n:6,d} E={e:8,d} F={f_dim:5,d} ano={n_ano:5,d} ({100*n_ano/n:5.2f}%) | {info['label_type']}")

    meta_path = os.path.join(OUT_DIR, "track2_summary.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary -> {meta_path}")


if __name__ == "__main__":
    main()
