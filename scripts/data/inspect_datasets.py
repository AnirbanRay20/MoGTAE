import os
import json
import math
from collections import Counter

BASE = r"d:\JIS Group Note\7th SEM\Major Project 1\my working\Experimental_Results\processed_datasets"
OUT_JSON = r"d:\JIS Group Note\7th SEM\Major Project 1\my working\Experimental_Results\configurations\dataset_inspection.json"
OUT_MD = r"d:\JIS Group Note\7th SEM\Major Project 1\my working\Experimental_Results\reports\Dataset_Inspection_Report.md"


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1] * n
        self.num_comp = n

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        self.num_comp -= 1


def inspect_edge_file(name, path, sep=None, nodes_path=None, has_sign=False, directed_declared=True, desc=""):
    print(f"\nInspecting {name} ...")
    node_map = {}
    if nodes_path and os.path.exists(nodes_path):
        with open(nodes_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                nid = int(s)
                if nid not in node_map:
                    node_map[nid] = len(node_map)
    declared_nodes_file = len(node_map) if nodes_path else None

    raw_lines = 0
    comments = []
    missing_values = 0
    self_loops = 0
    dup_directed = 0
    signs = Counter()
    seen_dir = set()
    reciprocal = 0
    undir_edges = set()

    # Keep track of whether reverse appears (only exact for graphs up to 5.5M edges with enough RAM)
    # Use compact 64-bit integer keys: (u << 24) | v  (max node id < 2^24 = 16.7M)
    SHIFT = 24

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                comments.append(s)
                continue
            parts = s.split(sep) if sep else s.split()
            raw_lines += 1
            if len(parts) < (3 if has_sign else 2):
                missing_values += 1
                continue
            try:
                u_raw = int(parts[0])
                v_raw = int(parts[1])
                sg = int(parts[2]) if has_sign else None
            except ValueError:
                missing_values += 1
                continue

            if u_raw not in node_map:
                node_map[u_raw] = len(node_map)
            if v_raw not in node_map:
                node_map[v_raw] = len(node_map)
            u = node_map[u_raw]
            v = node_map[v_raw]

            if has_sign:
                signs[sg] += 1

            if u == v:
                self_loops += 1

            key = (u << SHIFT) | v
            if key in seen_dir:
                dup_directed += 1
            else:
                seen_dir.add(key)
                if u != v:
                    rev_key = (v << SHIFT) | u
                    if rev_key in seen_dir:
                        reciprocal += 1
                    a, b = (u, v) if u < v else (v, u)
                    undir_edges.add((a << SHIFT) | b)

    n = len(node_map)
    del node_map
    del seen_dir

    # Compute degrees and connected components on unique undirected non-self-loop edges
    deg = [0] * n
    uf = UnionFind(n)
    mask = (1 << SHIFT) - 1
    for ek in undir_edges:
        u = ek >> SHIFT
        v = ek & mask
        deg[u] += 1
        deg[v] += 1
        uf.union(u, v)

    num_undir = len(undir_edges)
    del undir_edges

    # Component sizes
    comp_sizes = Counter()
    for i in range(n):
        comp_sizes[uf.find(i)] += 1
    sizes_sorted = sorted(comp_sizes.values(), reverse=True)
    num_comp = len(sizes_sorted)
    lcc_size = sizes_sorted[0] if sizes_sorted else 0
    isolated = sum(1 for d in deg if d == 0)

    # Stats
    deg_mean = sum(deg) / n if n else 0.0
    deg_var = sum((d - deg_mean) ** 2 for d in deg) / n if n else 0.0
    deg_std = math.sqrt(deg_var)
    deg_sorted = sorted(deg)
    deg_median = deg_sorted[n // 2] if n else 0
    deg_min = deg_sorted[0] if n else 0
    deg_max = deg_sorted[-1] if n else 0
    deg_p95 = deg_sorted[int(0.95 * (n - 1))] if n else 0
    deg_p99 = deg_sorted[int(0.99 * (n - 1))] if n else 0

    unique_dir_edges = raw_lines - missing_values - dup_directed
    density_undir = (2.0 * num_undir) / (n * (n - 1)) if n > 1 else 0.0
    density_dir = (unique_dir_edges - self_loops) / (n * (n - 1)) if n > 1 else 0.0
    reciprocity_ratio = (2.0 * reciprocal) / (unique_dir_edges - self_loops) if (unique_dir_edges - self_loops) > 0 else 0.0

    # Symmetry check
    is_symmetric = (reciprocal * 2 == (unique_dir_edges - self_loops))

    res = {
        "name": name,
        "description": desc,
        "source_file": os.path.basename(path),
        "header_comments": comments,
        "num_nodes": n,
        "declared_nodes_file": declared_nodes_file,
        "raw_edge_lines": raw_lines,
        "unique_directed_edges": unique_dir_edges,
        "unique_undirected_edges_no_selfloop": num_undir,
        "duplicate_directed_edges": dup_directed,
        "self_loops": self_loops,
        "missing_or_malformed_values": missing_values,
        "reciprocal_pairs": reciprocal,
        "reciprocity_ratio": round(reciprocity_ratio, 6),
        "is_symmetric_directed": is_symmetric,
        "directed_declared": directed_declared,
        "weighted": False,
        "signed": has_sign,
        "edge_sign_counts": dict(signs) if has_sign else None,
        "num_features": 0,
        "has_node_attributes": False,
        "has_ground_truth_anomaly_labels": False,
        "label_notes": "No node attributes or ground-truth anomaly labels exist in this raw dataset archive.",
        "num_weakly_connected_components": num_comp,
        "largest_connected_component_nodes": lcc_size,
        "lcc_fraction": round(lcc_size / n, 6) if n else 0.0,
        "isolated_nodes": isolated,
        "density_undirected": density_undir,
        "density_directed": density_dir,
        "degree_undirected_min": deg_min,
        "degree_undirected_median": deg_median,
        "degree_undirected_mean": round(deg_mean, 4),
        "degree_undirected_std": round(deg_std, 4),
        "degree_undirected_p95": deg_p95,
        "degree_undirected_p99": deg_p99,
        "degree_undirected_max": deg_max,
    }
    print(f"  N={n:,}, raw_edges={raw_lines:,}, unique_dir={unique_dir_edges:,}, unique_undir={num_undir:,}, "
          f"self_loops={self_loops:,}, dups={dup_directed:,}, sym={is_symmetric}, WCC={num_comp:,}, LCC={lcc_size:,}")
    return res


def main():
    results = []
    results.append(inspect_edge_file(
        name="BlogCatalog",
        path=os.path.join(BASE, "BlogCatalog", "BlogCatalog-dataset", "data", "edges.csv"),
        sep=",",
        nodes_path=os.path.join(BASE, "BlogCatalog", "BlogCatalog-dataset", "data", "nodes.csv"),
        has_sign=False,
        directed_declared=False,
        desc="ASU Social Computing Data Repository BlogCatalog friendship network (crawled July 2009). Note: distinct from the smaller attributed BlogCatalog.mat/.bin (5,196 nodes, 8,189 features) distributed in GADAM/PyGOD.",
    ))
    results.append(inspect_edge_file(
        name="Email-Enron",
        path=os.path.join(BASE, "email-Enron", "email-Enron.txt"),
        sep=None,
        has_sign=False,
        directed_declared=False,
        desc="SNAP Email-Enron communication network (undirected; each unordered pair saved in both directions in the raw file).",
    ))
    results.append(inspect_edge_file(
        name="Epinions",
        path=os.path.join(BASE, "soc-sign-epinions", "soc-sign-epinions.txt"),
        sep=None,
        has_sign=True,
        directed_declared=True,
        desc="SNAP soc-sign-epinions signed directed trust/distrust social network (+1 trust, -1 distrust).",
    ))
    results.append(inspect_edge_file(
        name="Wiki-Talk",
        path=os.path.join(BASE, "wiki-Talk", "wiki-Talk.txt"),
        sep=None,
        has_sign=False,
        directed_declared=True,
        desc="SNAP wiki-Talk directed communication network of Wikipedia user talk page edits (till January 2008).",
    ))

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved JSON -> {OUT_JSON}")

    # Generate markdown report
    md = [
        "# Dataset Inspection Report",
        "",
        "Generated directly from the extracted raw archives in `Datasets/` without fabrication or modification.",
        "",
        "## Summary Table",
        "",
        "| Dataset | Nodes | Raw Edge Lines | Unique Directed | Unique Undirected (no SL) | Self-Loops | Duplicate Dir. Edges | Symmetric | Signed | Node Attrs | Anomaly Labels | WCCs | LCC Nodes (%) | Isolated | Undir. Density | Mean Deg (Std) | Max Deg |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        md.append(
            f"| {r['name']} | {r['num_nodes']:,} | {r['raw_edge_lines']:,} | {r['unique_directed_edges']:,} | "
            f"{r['unique_undirected_edges_no_selfloop']:,} | {r['self_loops']:,} | {r['duplicate_directed_edges']:,} | "
            f"{'Yes' if r['is_symmetric_directed'] else 'No'} | {'Yes' if r['signed'] else 'No'} | "
            f"None (0) | None | {r['num_weakly_connected_components']:,} | "
            f"{r['largest_connected_component_nodes']:,} ({100*r['lcc_fraction']:.2f}%) | {r['isolated_nodes']:,} | "
            f"{r['density_undirected']:.3e} | {r['degree_undirected_mean']:.2f} ({r['degree_undirected_std']:.2f}) | "
            f"{r['degree_undirected_max']:,} |"
        )
    md += [
        "",
        "## Critical Findings on Attributes and Ground-Truth Labels",
        "",
        "1. **BlogCatalog (`BlogCatalog-dataset.zip`)**: This archive is the ASU Social Computing July 2009 friendship graph (**88,784 nodes, 4,186,390 edge lines**), containing only `nodes.csv`, `edges.csv`, and `readme.txt`. It has **no node attributes** and **no ground-truth anomaly or group labels**. It must NOT be confused with the widely used attributed `BlogCatalog.mat` / `BlogCatalog.bin` benchmark (5,196 nodes, 8,189 features, PyGOD-injected anomalies) included in `GADAM/data/data.rar`.",
        "2. **Email-Enron (`email-Enron.txt.gz`)**: Undirected communication graph with no node attributes and no anomaly labels.",
        "3. **Epinions (`soc-sign-epinions.txt.gz`)**: Directed signed trust/distrust network (+1/-1) with no node attributes and no node-level anomaly labels. Note: distrust (-1) edges express negative social trust opinions and must NOT be naively conflated with verified anomaly ground truth.",
        "4. **Wiki-Talk (`wiki-Talk.txt.gz`)**: Massive directed communication network (~2.39M nodes, ~5.02M edges) with no node attributes and no anomaly labels.",
        "",
        "## Signed Edge Distribution (Epinions)",
        "",
    ]
    for r in results:
        if r["edge_sign_counts"]:
            total = sum(r["edge_sign_counts"].values())
            for k, v in sorted(r["edge_sign_counts"].items()):
                md.append(f"- Sign `{k}`: {v:,} edges ({100*v/total:.2f}%)")
    md += [
        "",
        "## Scientifically Defensible Evaluation Strategy",
        "",
        "Because **none of the four raw datasets in `Datasets/` provide verified real-world anomaly labels or node attributes**:",
        "- We construct **documented, deterministic structural node features** (degree, log-degree, in/out degree ratio, clustering coefficient where tractable, PageRank, core number, neighbor-degree statistics, signed-edge ratios for Epinions) strictly without inventing semantic attributes.",
        "- To evaluate unsupervised anomaly detection metrics (AUROC, AUPRC, AP, Best F1, top-5% operational budget P/R/F1) *without* falsely claiming real-world ground-truth anomalies, we apply the **standard literature synthetic anomaly injection protocol** (Ding et al., 2019 / DOMINANT & PyGOD `pygod.generator` / VGOD `inject_anomaly.py`): **structural clique anomalies** + **contextual attribute-swap anomalies** on documented random seeds, strictly separated from real-world labels and clearly labeled as **Synthetic Injection**.",
        "- In addition, because `GADAM/data/data.rar` provides the **official PyGOD-preprocessed `BlogCatalog.bin`** (5,196 nodes, 8,189 features, injected anomalies) and real-world organic anomaly benchmarks (`books.bin`, `disney.bin`, `reddit.bin`), we can ALSO run **cross-benchmark verification** (clearly labeled as separate protocol / supplementary benchmark) so our results are maximally rigorous and directly comparable to the GAD literature!",
        "",
    ]
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"Saved report -> {OUT_MD}")


if __name__ == "__main__":
    main()
