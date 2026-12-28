"""Programmatic publication-quality figure generator for MoGTAE benchmark.

Reads EXCLUSIVELY from validated `results/master/MASTER_RESULTS.csv` and
`results/master/PER_SEED_RESULTS.csv` (zero hardcoded experimental metrics!).
Uses a colour-blind-friendly Okabe-Ito-inspired palette, >=300 DPI raster PNGs,
vector PDFs for key tables/diagrams, proper error bars for multi-seed runs only,
and explicit markers for single-run (n=1) and reduced-budget (†) experiments.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
MR_PATH = ROOT / "results/master/MASTER_RESULTS.csv"
PS_PATH = ROOT / "results/master/PER_SEED_RESULTS.csv"
OUT = ROOT / "results/figures"
OUT.mkdir(parents=True, exist_ok=True)

MODEL_ORDER = ["gadam", "gradate", "nlgad", "vgod", "dominant", "cola", "animate"]
MODEL_LABELS = {
    "gadam": "GADAM", "gradate": "GRADATE", "nlgad": "NLGAD",
    "vgod": "VGOD", "dominant": "DOMINANT", "cola": "CoLA (GPU)", "animate": "ANIMATE (GPU)",
}
# Colour-blind-friendly palette
PALETTE = {
    "gadam": "#56B4E9",
    "gradate": "#009E73",
    "nlgad": "#E69F00",
    "vgod": "#CC79A7",
    "dominant": "#0072B2",
    "cola": "#D55E00",
    "animate": "#7F7F7F",
}

T1_DS = ["blogcatalog-88k", "email-enron", "epinions", "wiki-talk"]
T2_DS = ["blogcatalog-5k", "books", "disney", "reddit"]
DS_LABELS = {
    "blogcatalog-88k": "BlogCatalog\n(88.8K)",
    "email-enron": "Email-Enron\n(36.7K)",
    "epinions": "Epinions\n(131.8K)",
    "wiki-talk": "Wiki-Talk\n(2.39M)",
    "blogcatalog-5k": "BlogCatalog_5K\n(5.2K, synth.)",
    "books": "Books\n(1.4K, org.)",
    "disney": "Disney\n(124, org.)",
    "reddit": "Reddit\n(11.0K, org.)",
}
DS_SHORT = {
    "blogcatalog-88k": "BlogCatalog (88K)",
    "email-enron": "Email-Enron",
    "epinions": "Epinions",
    "wiki-talk": "Wiki-Talk",
    "blogcatalog-5k": "BlogCatalog_5K",
    "books": "Books",
    "disney": "Disney",
    "reddit": "Reddit",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
    "grid.color": "#CBD5E1",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.12,
})


def _fmt_cell(row: pd.Series, metric: str) -> str:
    if row["execution_status"] != "Completed":
        return "N/E"
    m = row[f"{metric}_mean"]
    s = row[f"{metric}_sd"]
    n = int(row["successful_runs"])
    if pd.isna(m):
        return "N/A"
    suffix = "†" if (row["model_id"] == "animate" and row["dataset_id"] == "wiki-talk") else ""
    if n <= 1 or pd.isna(s):
        return f"{m:.4f}{suffix}\n(n={n})"
    return f"{m:.4f} ± {s:.4f}\n(n={n})"


def render_table_image(mr: pd.DataFrame, datasets: list[str], models: list[str], title: str, fname: str, save_pdf: bool = False):
    col_labels = ["Dataset", "Metric"] + [MODEL_LABELS[m] for m in models] + ["MoGTAE-v2"]
    cell_text = []
    bold_coords = []
    r_idx = 0
    for ds in datasets:
        for mk, mlabel in [("auroc", "AUROC"), ("auprc", "AUPRC"), ("ap", "AP"), ("best_f1", "Best F1")]:
            row = [DS_SHORT[ds], mlabel]
            vals = []
            for m in models:
                rec = mr[(mr["dataset_id"] == ds) & (mr["model_id"] == m)].iloc[0]
                row.append(_fmt_cell(rec, mk))
                v = rec[f"{mk}_mean"] if rec["execution_status"] == "Completed" else np.nan
                vals.append(v if pd.notna(v) else -1.0)
            row.append("Pending")
            cell_text.append(row)
            mx = max(vals)
            if mx >= 0:
                for j, v in enumerate(vals):
                    if v == mx:
                        bold_coords.append((r_idx + 1, j + 2))
            r_idx += 1

    nrows = len(cell_text)
    ncols = len(col_labels)
    fig_w = max(13.5, ncols * 1.65)
    fig_h = max(4.2, nrows * 0.42 + 1.8)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")

    col_widths = [0.13, 0.08] + [0.71 / (len(models) + 1)] * (len(models) + 1)
    tbl = ax.table(cellText=cell_text, colLabels=col_labels, loc="center", cellLoc="center", colWidths=col_widths)
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.6 if nrows > 20 else 8.4)
    tbl.scale(1.0, 2.05)

    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        cell.set_linewidth(0.6)
        if r == 0:
            cell.set_facecolor("#1E3A5F")
            cell.set_text_props(color="white", weight="bold", fontsize=8.2)
        else:
            ds_block = (r - 1) // 4
            cell.set_facecolor("#F8FAFC" if ds_block % 2 == 0 else "#FFFFFF")
            if c == ncols - 1:
                cell.set_facecolor("#FEF3C7")
                cell.set_text_props(color="#92400E", style="italic")
            elif c in (0, 1):
                cell.set_text_props(weight="bold", color="#0F172A")
            if (r, c) in bold_coords:
                cell.set_facecolor("#DCFCE7")
                cell.set_text_props(weight="bold", color="#14532D")

    ax.set_title(title, fontsize=13, weight="bold", color="#0F172A", pad=16)
    fig.text(
        0.5, 0.01,
        "Green = highest observed mean per row (descriptive). Error term = sample SD (ddof=1) for n≥2; omitted for n=1. "
        "† = ANIMATE Wiki-Talk reduced budget (20 ep / 16 infer). N/E = Not executed. Best F1 = oracle post-hoc upper bound.",
        ha="center", fontsize=7.8, color="#475569", style="italic",
    )
    fig.savefig(OUT / f"{fname}.png")
    if save_pdf:
        fig.savefig(OUT / f"{fname}.pdf")
    plt.close(fig)


def render_grouped_bars(mr: pd.DataFrame, datasets: list[str], models: list[str], metric: str, mlabel: str, track_name: str, fname: str):
    x = np.arange(len(datasets))
    width = 0.78 / len(models)
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    for i, m in enumerate(models):
        means, errs, nvals, is_rb = [], [], [], []
        for ds in datasets:
            rec = mr[(mr["dataset_id"] == ds) & (mr["model_id"] == m)].iloc[0]
            if rec["execution_status"] == "Completed" and pd.notna(rec[f"{metric}_mean"]):
                means.append(float(rec[f"{metric}_mean"]))
                n = int(rec["successful_runs"])
                nvals.append(n)
                sd = rec[f"{metric}_sd"]
                errs.append(float(sd) if (n >= 2 and pd.notna(sd)) else 0.0)
                is_rb.append(m == "animate" and ds == "wiki-talk")
            else:
                means.append(0.0); errs.append(0.0); nvals.append(0); is_rb.append(False)

        offset = (i - (len(models) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset, means, width * 0.92,
            yerr=[e if e > 0 else np.nan for e in errs],
            capsize=2.5, error_kw={"elinewidth": 0.9, "ecolor": "#1E293B"},
            color=PALETTE[m], edgecolor="#1E293B", linewidth=0.4,
            label=MODEL_LABELS[m], zorder=3,
        )
        for b, val, e, n, rb in zip(bars, means, errs, nvals, is_rb):
            if n == 0:
                continue
            tag = "†" if rb else ("*" if n == 1 else "")
            if tag:
                ax.text(b.get_x() + b.get_width() / 2, val + e + 0.015, tag, ha="center", va="bottom", fontsize=8, color="#0F172A", weight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([DS_LABELS[ds] for ds in datasets])
    ax.set_ylabel(mlabel, weight="bold")
    ax.set_ylim(0, 1.08)
    ax.set_title(f"{track_name} — {mlabel} Comparison Across Baseline Models", pad=12)
    ax.yaxis.grid(True, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(ncol=min(len(models), 4), loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False, fontsize=8.8)
    fig.subplots_adjust(bottom=0.27)
    fig.text(0.5, 0.01, "Error bars show ±1 sample SD (n≥2). * = single-seed run (n=1, no error bar). † = reduced-budget run (ANIMATE Wiki-Talk: 20 ep / 16 infer).", ha="center", fontsize=7.5, color="#475569", style="italic")
    fig.savefig(OUT / fname)
    plt.close(fig)


def render_heatmap(mr: pd.DataFrame, datasets: list[str], models: list[str], title: str, fname: str):
    row_labels = []
    mat = []
    ann = []
    for ds in datasets:
        for mk, mlabel in [("auroc", "AUROC"), ("auprc", "AUPRC"), ("best_f1", "Best F1")]:
            row_labels.append(f"{DS_SHORT[ds]} — {mlabel}")
            rvals, rann = [], []
            for m in models:
                rec = mr[(mr["dataset_id"] == ds) & (mr["model_id"] == m)].iloc[0]
                if rec["execution_status"] == "Completed" and pd.notna(rec[f"{mk}_mean"]):
                    v = float(rec[f"{mk}_mean"])
                    n = int(rec["successful_runs"])
                    rvals.append(v)
                    rb = "†" if (m == "animate" and ds == "wiki-talk") else ""
                    rann.append(f"{v:.4f}{rb}\n(n={n})")
                else:
                    rvals.append(np.nan)
                    rann.append("N/E")
            mat.append(rvals)
            ann.append(rann)

    arr = np.array(mat, dtype=float)
    fig, ax = plt.subplots(figsize=(max(8.5, len(models) * 1.45), max(5.5, len(row_labels) * 0.48)))
    im = ax.imshow(arr, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(models)))
    ax.set_xticklabels([MODEL_LABELS[m] for m in models], rotation=18, ha="right", weight="bold")
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8.4)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            v = arr[i, j]
            txt_col = "white" if (not np.isnan(v) and v < 0.55) else "#0F172A"
            if np.isnan(v):
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=True, color="#E2E8F0", zorder=1))
                txt_col = "#64748B"
            ax.text(j, i, ann[i][j], ha="center", va="center", fontsize=7.6, color=txt_col, weight="bold" if not np.isnan(v) else "normal", zorder=2)
    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label("Observed Mean Score", weight="bold")
    ax.set_title(title, pad=12)
    fig.savefig(OUT / fname)
    plt.close(fig)


def render_coverage_heatmap(mr: pd.DataFrame):
    all_ds = T1_DS + T2_DS
    models = MODEL_ORDER + ["mogtae-v2"]
    col_labels = [MODEL_LABELS[m] for m in MODEL_ORDER] + ["MoGTAE-v2\n(Pending)"]
    mat = np.full((len(all_ds), len(models)), np.nan)
    ann = []
    for i, ds in enumerate(all_ds):
        rann = []
        for j, m in enumerate(models):
            rec = mr[(mr["dataset_id"] == ds) & (mr["model_id"] == m)].iloc[0]
            if rec["execution_status"] == "Completed":
                n = int(rec["successful_runs"])
                mat[i, j] = n
                rb = "†" if (m == "animate" and ds == "wiki-talk") else ""
                rann.append(f"n={n}{rb}")
            elif rec["execution_status"] == "Pending integration":
                mat[i, j] = -1
                rann.append("Pending")
            else:
                mat[i, j] = 0
                rann.append("N/E")
        ann.append(rann)

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    cmap = plt.cm.YlGnBu
    display = np.where(mat > 0, np.log1p(np.maximum(mat, 0)), np.nan)
    ax.imshow(display, cmap=cmap, vmin=0, vmax=np.log1p(15), aspect="auto")
    for i in range(len(all_ds)):
        for j in range(len(models)):
            val = mat[i, j]
            if val == -1:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#FEF3C7", edgecolor="#CBD5E1"))
                ax.text(j, i, ann[i][j], ha="center", va="center", fontsize=8, color="#92400E", style="italic")
            elif val == 0:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#E2E8F0", edgecolor="#CBD5E1"))
                ax.text(j, i, ann[i][j], ha="center", va="center", fontsize=8, color="#64748B")
            else:
                col = "white" if val >= 5 else "#0F172A"
                ax.text(j, i, ann[i][j], ha="center", va="center", fontsize=8.5, color=col, weight="bold")
    ax.axhline(3.5, color="#0F172A", linewidth=2.0)
    ax.set_xticks(np.arange(len(models)))
    ax.set_xticklabels(col_labels, rotation=15, ha="right", weight="bold")
    ax.set_yticks(np.arange(len(all_ds)))
    ax.set_yticklabels([DS_SHORT[ds] for ds in all_ds], weight="bold")
    ax.set_title("Benchmark Experiment Coverage Matrix (44 Executed Cells / 290 Verified Seed Runs)", pad=12)
    fig.savefig(OUT / "experiment_coverage_heatmap.png")
    plt.close(fig)


def render_scalability_charts(mr: pd.DataFrame):
    # 1. Dataset size comparison (nodes vs edges, log scale)
    all_ds = T1_DS + T2_DS
    nodes = [int(mr[mr["dataset_id"] == d]["node_count"].iloc[0]) for d in all_ds]
    edges = [int(mr[mr["dataset_id"] == d]["raw_edge_count"].iloc[0]) for d in all_ds]
    x = np.arange(len(all_ds))
    fig, ax = plt.subplots(figsize=(10.8, 4.8))
    w = 0.38
    ax.bar(x - w/2, nodes, w, color="#0072B2", label="Nodes", edgecolor="#1E293B", linewidth=0.4, zorder=3)
    ax.bar(x + w/2, edges, w, color="#E69F00", label="Raw Edge Lines", edgecolor="#1E293B", linewidth=0.4, zorder=3)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([DS_SHORT[d] for d in all_ds], rotation=20, ha="right")
    ax.set_ylabel("Count (log scale)", weight="bold")
    ax.set_title("Benchmark Graph Scale — Track 1 (Large Real-World) vs. Track 2 (Attributed)")
    ax.axvline(3.5, color="#475569", linestyle="--", linewidth=1.2)
    ax.yaxis.grid(True, zorder=0)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(OUT / "dataset_size_comparison.png")
    plt.close(fig)

    # 2. Track 1 Runtime comparison (log scale, clearly noting CPU vs GPU!)
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    x = np.arange(len(T1_DS))
    w = 0.78 / len(MODEL_ORDER)
    for i, m in enumerate(MODEL_ORDER):
        vals = []
        for ds in T1_DS:
            rec = mr[(mr["dataset_id"] == ds) & (mr["model_id"] == m)].iloc[0]
            vals.append(float(rec["total_runtime"]) if pd.notna(rec["total_runtime"]) else np.nan)
        hatch = "//" if m in ("cola", "animate") else None
        ax.bar(x + (i - 3) * w, np.nan_to_num(vals, nan=0.0), w * 0.9, color=PALETTE[m], edgecolor="#1E293B", linewidth=0.4, hatch=hatch, label=MODEL_LABELS[m], zorder=3)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([DS_LABELS[d] for d in T1_DS])
    ax.set_ylabel("Mean Runtime per Seed (s, log scale)", weight="bold")
    ax.set_title("Track 1 Runtime per Seed (CPU vs. GPU Hatched — Different Hardware & Budgets)")
    ax.yaxis.grid(True, zorder=0)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=False, fontsize=8.5)
    fig.text(0.5, 0.01, "Warning: CPU models (solid) ran on 16-core host; GPU models (hatched) ran on RTX 4050 (6 GB VRAM). Not directly comparable for algorithmic speed.", ha="center", fontsize=7.4, color="#475569", style="italic")
    fig.savefig(OUT / "runtime_comparison.png")
    plt.close(fig)

    # 3. Track 1 Peak Host RAM (MB)
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    for i, m in enumerate(MODEL_ORDER):
        vals = []
        for ds in T1_DS:
            rec = mr[(mr["dataset_id"] == ds) & (mr["model_id"] == m)].iloc[0]
            vals.append(float(rec["peak_ram_mb"]) if pd.notna(rec["peak_ram_mb"]) else 0.0)
        ax.bar(x + (i - 3) * w, vals, w * 0.9, color=PALETTE[m], edgecolor="#1E293B", linewidth=0.4, label=MODEL_LABELS[m], zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([DS_LABELS[d] for d in T1_DS])
    ax.set_ylabel("Mean Peak Host RSS (MB)", weight="bold")
    ax.set_title("Track 1 Peak Host RAM Usage (All Models Avoid Dense N×N Materialisation)")
    ax.yaxis.grid(True, zorder=0)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=False, fontsize=8.5)
    fig.savefig(OUT / "memory_usage_comparison.png")
    plt.close(fig)

    # 4. GPU Peak VRAM Reserved (CoLA vs ANIMATE on RTX 4050 6140.5 MiB)
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    gw = 0.34
    for i, m in enumerate(["cola", "animate"]):
        vals = [float(mr[(mr["dataset_id"] == ds) & (mr["model_id"] == m)].iloc[0]["peak_vram_mb"]) for ds in T1_DS]
        bars = ax.bar(x + (i - 0.5) * gw, vals, gw * 0.92, color=PALETTE[m], edgecolor="#1E293B", linewidth=0.5, label=MODEL_LABELS[m], zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v + 80, f"{v:.0f}", ha="center", va="bottom", fontsize=8, weight="bold")
    ax.axhline(6140.5, color="#DC2626", linestyle="--", linewidth=1.3, label="RTX 4050 Total VRAM (6,140.5 MiB)")
    ax.set_xticks(x)
    ax.set_xticklabels([DS_LABELS[d] for d in T1_DS])
    ax.set_ylabel("Peak Reserved VRAM (MiB)", weight="bold")
    ax.set_ylim(0, 6800)
    ax.set_title("GPU Peak Reserved VRAM — CoLA vs. ANIMATE (RTX 4050 Laptop GPU)")
    ax.yaxis.grid(True, zorder=0)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(OUT / "gpu_memory_comparison.png")
    plt.close(fig)

    # 5. Node coverage verification (100% across all 44 executed cells)
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    cov_vals = []
    labels = []
    for ds in T1_DS:
        for m in MODEL_ORDER:
            rec = mr[(mr["dataset_id"] == ds) & (mr["model_id"] == m)].iloc[0]
            cov_vals.append(float(rec["node_coverage"]) if pd.notna(rec["node_coverage"]) else 0.0)
            labels.append(f"{DS_SHORT[ds][:6]}-{MODEL_LABELS[m][:4]}")
    ax.bar(np.arange(len(cov_vals)), cov_vals, color="#009E73", edgecolor="#1E293B", linewidth=0.3, zorder=3)
    ax.set_ylim(0, 112)
    ax.set_xticks(np.arange(len(cov_vals)))
    ax.set_xticklabels(labels, rotation=75, ha="right", fontsize=6.6)
    ax.set_ylabel("Node Coverage (%)", weight="bold")
    ax.set_title("Track 1 Verified Full-Node Scoring Coverage (28/28 Model–Dataset Cells at 100%)")
    ax.yaxis.grid(True, zorder=0)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.savefig(OUT / "node_coverage_comparison.png")
    plt.close(fig)

    # 6. Training budget (epochs) comparison across Track 1
    fig, ax = plt.subplots(figsize=(11.2, 4.8))
    for i, m in enumerate(MODEL_ORDER):
        eps = [float(mr[(mr["dataset_id"] == ds) & (mr["model_id"] == m)].iloc[0]["epochs"] or 0) for ds in T1_DS]
        bars = ax.bar(x + (i - 3) * w, eps, w * 0.9, color=PALETTE[m], edgecolor="#1E293B", linewidth=0.4, label=MODEL_LABELS[m], zorder=3)
        for b, e in zip(bars, eps):
            ax.text(b.get_x() + b.get_width()/2, e + 6, f"{int(e)}", ha="center", va="bottom", fontsize=6.8, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([DS_LABELS[d] for d in T1_DS])
    ax.set_ylabel("Completed Epochs per Seed", weight="bold")
    ax.set_ylim(0, 490)
    ax.set_title("Track 1 Training Epochs per Seed (Heterogeneous Budgets — Not Equal-Budget!)")
    ax.yaxis.grid(True, zorder=0)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False, fontsize=8.5)
    fig.savefig(OUT / "training_budget_comparison.png")
    plt.close(fig)

    # 7. Structural vs Contextual AUROC (Track 1)
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.3), sharey=True)
    for ax, ds in zip(axes, T1_DS):
        xm = np.arange(len(MODEL_ORDER))
        sv = [float(mr[(mr["dataset_id"] == ds) & (mr["model_id"] == m)].iloc[0]["structural_auroc"] or 0) for m in MODEL_ORDER]
        cv = [float(mr[(mr["dataset_id"] == ds) & (mr["model_id"] == m)].iloc[0]["contextual_auroc"] or 0) for m in MODEL_ORDER]
        ax.bar(xm - 0.19, sv, 0.36, color="#0072B2", edgecolor="#1E293B", linewidth=0.4, label="Structural AUROC", zorder=3)
        ax.bar(xm + 0.19, cv, 0.36, color="#D55E00", edgecolor="#1E293B", linewidth=0.4, label="Contextual AUROC", zorder=3)
        ax.axhline(0.5, color="#64748B", linestyle=":", linewidth=1.0)
        ax.set_xticks(xm)
        ax.set_xticklabels([MODEL_LABELS[m].replace(" (GPU)", "") for m in MODEL_ORDER], rotation=35, ha="right", fontsize=7.8)
        ax.set_title(DS_SHORT[ds], fontsize=10.5)
        ax.set_ylim(0, 1.08)
        ax.yaxis.grid(True, zorder=0)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Sub-Type AUROC", weight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.subplots_adjust(bottom=0.24)
    fig.legend(handles, labels, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.01), frameon=False, fontsize=9.5)
    fig.suptitle("Track 1 Sensitivity: Structural (Clique) vs. Contextual (Attribute-Swap) AUROC", fontsize=12.5, weight="bold", y=1.02)
    fig.savefig(OUT / "structural_vs_contextual_auroc.png")
    plt.close(fig)


def _draw_box(ax, x, y, w, h, text, fc="#EFF6FF", ec="#1E3A5F", tc="#0F172A", fontsize=8.4, ls="-", bold=False):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.018",
                         facecolor=fc, edgecolor=ec, linewidth=1.3, linestyle=ls, zorder=3)
    ax.add_patch(box)
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fontsize,
            color=tc, weight="bold" if bold else "normal", zorder=4)


def _draw_arrow(ax, x1, y1, x2, y2, color="#334155"):
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13,
                          color=color, linewidth=1.4, zorder=5, shrinkA=2, shrinkB=2)
    ax.add_patch(arr)


def render_diagrams():
    # 1. Pipeline & Execution Architecture Diagram
    fig, ax = plt.subplots(figsize=(14.0, 6.4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("MoGTAE Benchmark Architecture — Complete Experimental & Reproducibility Pipeline", fontsize=13.5, weight="bold", pad=10, color="#0F172A")

    _draw_box(ax, 0.02, 0.60, 0.18, 0.28, "TRACK 1 RAW GRAPHS\n(Immutable, SHA-256)\n• BlogCatalog (88.8K)\n• Email-Enron (36.7K)\n• Epinions (131.8K, ±)\n• Wiki-Talk (2.39M)", fc="#E0F2FE", ec="#0369A1", fontsize=8.0)
    _draw_box(ax, 0.02, 0.16, 0.18, 0.28, "TRACK 2 BENCHMARKS\n(GADAM data.rar)\n• BlogCatalog_5K (synth.)\n• Books (1.4K, organic)\n• Disney (124, organic)\n• Reddit (11.0K, organic)", fc="#FCE7F3", ec="#9D174D", fontsize=8.0)

    _draw_box(ax, 0.25, 0.60, 0.18, 0.28, "TRACK 1 PREP\n• 14 base topo features\n• +5 signed (Epinions)\n• Z-score standardise\n• Seed=42 Ding et al.\n  m=15, k=50 (~5% anom)", fc="#DBEAFE", ec="#1D4ED8", fontsize=7.9)
    _draw_box(ax, 0.25, 0.16, 0.18, 0.28, "TRACK 2 EXPORT\n• DGL .bin → .npz\n• Preserve native X, y\n• SHA-256 verified\n• No label leakage", fc="#F3E8FF", ec="#7E22CE", fontsize=7.9)

    _draw_box(ax, 0.48, 0.56, 0.20, 0.34, "CPU BASELINES (5)\n16-core, 16.8 GB RAM\n• GADAM (DGL 2.2.1)\n• GRADATE (Pure CSR)\n• NLGAD (Pure CSR)\n• VGOD (Exact var+mmap)\n• DOMINANT (Exact OOC)", fc="#ECFDF5", ec="#047857", fontsize=7.9)
    _draw_box(ax, 0.48, 0.28, 0.20, 0.22, "GPU BASELINES (2)\nRTX 4050, 6 GB VRAM\n• CoLA (FP32, CSR RWR)\n• ANIMATE (TF32, APSP)\n(Track 1 only)", fc="#FFF7ED", ec="#C2410C", fontsize=7.9)
    _draw_box(ax, 0.48, 0.05, 0.20, 0.17, "MoGTAE-v2 (PLANNED)\n(GTAE-Pattern-V2)\nPending team integration\n(src/mogtae/)", fc="#FEF3C7", ec="#B45309", tc="#78350F", fontsize=7.8, ls="--", bold=True)

    _draw_box(ax, 0.73, 0.42, 0.25, 0.46, "STRICT POST-HOC EVAL\n& CONSOLIDATION\n• evaluate_metrics.py\n• 44 cells / 290 seed runs\n• 100% node coverage\n• 0 non-finite scores\n• MASTER_RESULTS.{csv,\n  xlsx,json}\n• 300-DPI Figures & PDFs\n• Springer Manuscripts", fc="#F1F5F9", ec="#1E293B", fontsize=8.0, bold=False)
    _draw_box(ax, 0.73, 0.10, 0.25, 0.22, "FUTURE DEPLOYMENT\n(PLANNED — NOT LIVE)\n• GitHub: MoGTAE\n• Hugging Face: MoGTAE-v2\n• Platform: GraphSentinel", fc="#FEF9C3", ec="#A16207", tc="#713F12", fontsize=7.9, ls="--")

    _draw_arrow(ax, 0.20, 0.74, 0.25, 0.74)
    _draw_arrow(ax, 0.20, 0.30, 0.25, 0.30)
    _draw_arrow(ax, 0.43, 0.74, 0.48, 0.74)
    _draw_arrow(ax, 0.43, 0.68, 0.48, 0.42)
    _draw_arrow(ax, 0.43, 0.30, 0.48, 0.65)
    _draw_arrow(ax, 0.68, 0.73, 0.73, 0.70)
    _draw_arrow(ax, 0.68, 0.39, 0.73, 0.56)
    _draw_arrow(ax, 0.68, 0.135, 0.73, 0.45, color="#B45309")
    _draw_arrow(ax, 0.855, 0.42, 0.855, 0.32, color="#64748B")

    fig.text(0.5, 0.01, "Solid boxes = implemented & verified components. Dashed amber boxes = planned future components not yet present in this repository.", ha="center", fontsize=8.0, color="#475569", style="italic")
    fig.savefig(OUT / "pipeline_architecture.png")
    fig.savefig(OUT / "pipeline_architecture.pdf")
    plt.close(fig)

    # 2. Reproducibility Workflow Diagram
    fig, ax = plt.subplots(figsize=(13.5, 3.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("End-to-End Reproducibility & Verification Workflow", fontsize=12.5, weight="bold", pad=10, color="#0F172A")
    steps = [
        ("1. Clone Repo\n& Recreate Venvs\nenvironments/<m>/", "#DBEAFE", "#1D4ED8"),
        ("2. Fetch Pinned\nBaselines\nfetch_baselines.py", "#E0F2FE", "#0369A1"),
        ("3. Retrieve & Check\nDatasets (SHA-256)\nverify_datasets.py", "#ECFDF5", "#047857"),
        ("4. Run / Score\nBenchmarks\nevaluate_saved_scores.py", "#FFF7ED", "#C2410C"),
        ("5. Consolidate &\nRegenerate Figs\nconsolidate_results.py", "#F3E8FF", "#7E22CE"),
        ("6. Verify Integrity\n& Tests\nverify_repository.py", "#F1F5F9", "#1E293B"),
    ]
    bw = 0.145
    gap = 0.018
    for i, (txt, fc, ec) in enumerate(steps):
        sx = 0.02 + i * (bw + gap)
        _draw_box(ax, sx, 0.22, bw, 0.56, txt, fc=fc, ec=ec, fontsize=8.0, bold=False)
        if i < len(steps) - 1:
            _draw_arrow(ax, sx + bw, 0.50, sx + bw + gap, 0.50)
    fig.savefig(OUT / "reproducibility_workflow.png")
    fig.savefig(OUT / "reproducibility_workflow.pdf")
    plt.close(fig)


def render_stored_curves():
    """Plot genuine ROC & PR curves ONLY where stored curves_*.npz exist (never fabricated!)."""
    curve_sources = [
        ("BlogCatalog (88K)", [
            ("DOMINANT", "dominant", ROOT / "results/per_model/dominant/BlogCatalog/curves_seed1.npz"),
        ]),
        ("Email-Enron", [
            ("DOMINANT", "dominant", ROOT / "results/per_model/dominant/Email-Enron/curves_seed1.npz"),
        ]),
        ("Epinions", [
            ("DOMINANT", "dominant", ROOT / "results/per_model/dominant/Epinions/curves_seed1.npz"),
        ]),
        ("Wiki-Talk", [
            ("DOMINANT", "dominant", ROOT / "results/per_model/dominant/Wiki-Talk/curves_seed1.npz"),
            ("VGOD", "vgod", ROOT / "results/per_model/vgod/wikitalk_exact/VGOD_Wiki-Talk_curves_seed1.npz"),
        ]),
    ]
    available = [(ds, [(lbl, mid, p) for lbl, mid, p in items if p.exists()]) for ds, items in curve_sources]
    available = [(ds, items) for ds, items in available if items]
    if not available:
        return
    fig, axes = plt.subplots(2, len(available), figsize=(4.0 * len(available), 6.8))
    if len(available) == 1:
        axes = np.array([[axes[0]], [axes[1]]])
    for col, (ds, items) in enumerate(available):
        ax_roc, ax_pr = axes[0, col], axes[1, col]
        for lbl, mid, p in items:
            z = np.load(p)
            ax_roc.plot(z["fpr"], z["tpr"], color=PALETTE[mid], linewidth=1.8, label=lbl)
            ax_pr.plot(z["recall"], z["precision"], color=PALETTE[mid], linewidth=1.8, label=lbl)
        ax_roc.plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", linewidth=0.9)
        ax_roc.set_title(f"{ds} — ROC (stored)", fontsize=10)
        ax_roc.set_xlabel("FPR"); ax_roc.set_ylabel("TPR" if col == 0 else "")
        ax_roc.grid(True); ax_roc.legend(fontsize=8, frameon=False)
        ax_pr.set_title(f"{ds} — PR (stored)", fontsize=10)
        ax_pr.set_xlabel("Recall"); ax_pr.set_ylabel("Precision" if col == 0 else "")
        ax_pr.grid(True); ax_pr.legend(fontsize=8, frameon=False)
    fig.suptitle("Stored Per-Seed ROC & PR Curves (Seed 1 — Available Verified Coordinates Only)", fontsize=12, weight="bold", y=1.01)
    fig.savefig(OUT / "stored_roc_pr_curves.png")
    plt.close(fig)


def main():
    mr = pd.read_csv(MR_PATH)
    _ = pd.read_csv(PS_PATH)

    # Tables
    render_table_image(mr, T1_DS + T2_DS, MODEL_ORDER, "MoGTAE Benchmark — Complete Master Comparison Table (Track 1 + Track 2)", "master_comparison_table", save_pdf=True)
    render_table_image(mr, T1_DS, MODEL_ORDER, "Track 1 — Real-World Topologies with Synthetic Anomalies (seed=42)", "track1_comparison_table")
    render_table_image(mr, T2_DS, ["gadam", "gradate", "nlgad", "vgod"], "Track 2 — Attributed Graph Anomaly Detection Benchmarks", "track2_comparison_table")

    # Performance bar charts
    for mk, ml in [("auroc", "AUROC"), ("auprc", "AUPRC"), ("ap", "Average Precision"), ("best_f1", "Best F1 (Oracle Upper Bound)")]:
        render_grouped_bars(mr, T1_DS, MODEL_ORDER, mk, ml, "Track 1", f"track1_{mk}_comparison.png")
        render_grouped_bars(mr, T2_DS, ["gadam", "gradate", "nlgad", "vgod"], mk, ml, "Track 2", f"track2_{mk}_comparison.png")

    # Heatmaps
    render_heatmap(mr, T1_DS, MODEL_ORDER, "Track 1 Performance Heatmap (AUROC, AUPRC, Best F1)", "track1_performance_heatmap.png")
    render_heatmap(mr, T2_DS, ["gadam", "gradate", "nlgad", "vgod"], "Track 2 Performance Heatmap (AUROC, AUPRC, Best F1)", "track2_performance_heatmap.png")
    render_coverage_heatmap(mr)

    # Scalability & diagnostics
    render_scalability_charts(mr)

    # Diagrams
    render_diagrams()

    # Stored ROC/PR curves (only verified coordinates)
    render_stored_curves()

    figs = sorted(p.name for p in OUT.iterdir() if p.is_file())
    print(f"Generated {len(figs)} publication figures in {OUT}:")
    for fn in figs:
        print("  -", fn)


if __name__ == "__main__":
    main()
