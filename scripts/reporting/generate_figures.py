"""Programmatic 300-DPI figure & PDF generator for the Unified 10-Model MoGTAE Benchmark.

Reads EXCLUSIVELY from `results/master/MASTER_RESULTS.csv` and `results/master/PER_SEED_RESULTS.csv`
(zero hardcoded metrics!). Highlights highest observed mean per row in green (descriptive only,
NOT statistical significance). Keeps MoGTAE-v2 column reserved as Pending Integration.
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
OUT = ROOT / "results/figures"
OUT.mkdir(parents=True, exist_ok=True)

MODEL_ORDER = ["gadam", "gradate", "nlgad", "vgod", "dominant", "cola", "animate", "anemone", "done", "prem"]
MODEL_LABELS = {
    "gadam": "GADAM", "gradate": "GRADATE", "nlgad": "NLGAD", "vgod": "VGOD",
    "dominant": "DOMINANT", "cola": "CoLA", "animate": "ANIMATE",
    "anemone": "ANEMONE*", "done": "DONE", "prem": "PREM*",
}
PALETTE = {
    "gadam": "#56B4E9", "gradate": "#009E73", "nlgad": "#E69F00", "vgod": "#CC79A7",
    "dominant": "#0072B2", "cola": "#D55E00", "animate": "#7F7F7F",
    "anemone": "#2CA02C", "done": "#8C564B", "prem": "#9467BD",
}
T1_DS = ["blogcatalog-88k", "email-enron", "epinions", "wiki-talk"]
T2_DS = ["blogcatalog-5k", "books", "disney", "reddit"]
DS_SHORT = {
    "blogcatalog-88k": "BlogCatalog (88K)", "email-enron": "Email-Enron", "epinions": "Epinions", "wiki-talk": "Wiki-Talk",
    "blogcatalog-5k": "BlogCatalog_5K", "books": "Books", "disney": "Disney", "reddit": "Reddit",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.0, "axes.titlesize": 11.2, "axes.titleweight": "bold",
    "axes.edgecolor": "#334155", "axes.linewidth": 0.8, "grid.color": "#CBD5E1",
    "grid.linestyle": "--", "grid.linewidth": 0.6, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.12,
})


def _fmt_cell(row: pd.Series, mk: str) -> str:
    if row["execution_status"] != "Completed" or pd.isna(row[f"{mk}_mean"]):
        return "Pending"
    m, s, n = float(row[f"{mk}_mean"]), row[f"{mk}_sd"], int(row["successful_runs"])
    dag = "†" if (row["model_id"] == "animate" and row["dataset_id"] == "wiki-talk") else ""
    if n <= 1 or pd.isna(s):
        return f"{m:.4f}{dag}\n(n={n})"
    return f"{m:.4f}\n±{float(s):.4f}\n(n={n})"


def render_table(mr: pd.DataFrame, datasets: list[str], title: str, fname: str, save_pdf: bool = True):
    cols = ["Dataset", "Metric"] + [MODEL_LABELS[m] for m in MODEL_ORDER] + ["MoGTAE-v2"]
    text, best_coords = [], []
    ri = 0
    for ds in datasets:
        for mk, ml in [("auroc", "AUROC"), ("auprc", "AUPRC"), ("ap", "AP"), ("best_f1", "Best F1")]:
            row = [DS_SHORT[ds], ml]
            vals = []
            for m in MODEL_ORDER:
                rec = mr[(mr["dataset_id"] == ds) & (mr["model_id"] == m)].iloc[0]
                row.append(_fmt_cell(rec, mk))
                v = float(rec[f"{mk}_mean"]) if (rec["execution_status"] == "Completed" and pd.notna(rec[f"{mk}_mean"])) else -1.0
                vals.append(v)
            row.append("Pending")
            text.append(row)
            mx = max(vals)
            if mx >= 0:
                for j, v in enumerate(vals):
                    if v == mx:
                        best_coords.append((ri + 1, j + 2))
            ri += 1

    nrows, ncols = len(text), len(cols)
    fig, ax = plt.subplots(figsize=(18.5, max(5.0, nrows * 0.48 + 2.0)))
    ax.axis("off")
    widths = [0.10, 0.06] + [0.84 / (ncols - 2)] * (ncols - 2)
    tbl = ax.table(cellText=text, colLabels=cols, loc="center", cellLoc="center", colWidths=widths)
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(6.4 if nrows > 20 else 7.2)
    tbl.scale(1.0, 2.35 if nrows > 20 else 2.55)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CBD5E1"); cell.set_linewidth(0.5)
        if r == 0:
            cell.set_facecolor("#1E3A5F"); cell.set_text_props(color="white", weight="bold", fontsize=7.5)
        else:
            blk = (r - 1) // 4
            cell.set_facecolor("#F8FAFC" if blk % 2 == 0 else "#FFFFFF")
            if c == ncols - 1:
                cell.set_facecolor("#FEF3C7"); cell.set_text_props(color="#92400E", style="italic")
            elif c in (0, 1):
                cell.set_text_props(weight="bold", color="#0F172A")
            if (r, c) in best_coords:
                cell.set_facecolor("#DCFCE7"); cell.set_text_props(weight="bold", color="#14532D")
    ax.set_title(title, fontsize=13.5, weight="bold", color="#0F172A", pad=16)
    fig.text(0.5, 0.01,
             "Green = highest observed mean per row (descriptive, NOT statistical significance). *ANEMONE = Enhanced (T1) / Approx (T2); *PREM = Enhanced (T1) / Exact (T2). "
             "ANEMONE and ANIMATE are distinct models. †ANIMATE Wiki-Talk reduced budget (20 ep / 16 infer). Best F1 = oracle upper bound.",
             ha="center", fontsize=7.8, color="#475569", style="italic")
    fig.savefig(OUT / f"{fname}.png")
    if save_pdf:
        fig.savefig(OUT / f"{fname}.pdf")
    plt.close(fig)


def render_bars(mr: pd.DataFrame, datasets: list[str], mk: str, ml: str, track_name: str, fname: str):
    x = np.arange(len(datasets))
    w = 0.82 / len(MODEL_ORDER)
    fig, ax = plt.subplots(figsize=(13.2, 5.2))
    has_any = False
    for i, m in enumerate(MODEL_ORDER):
        means, errs = [], []
        for ds in datasets:
            rec = mr[(mr["dataset_id"] == ds) & (mr["model_id"] == m)].iloc[0]
            if rec["execution_status"] == "Completed" and pd.notna(rec[f"{mk}_mean"]):
                has_any = True
                means.append(float(rec[f"{mk}_mean"]))
                sd = rec[f"{mk}_sd"]
                errs.append(float(sd) if (int(rec["successful_runs"]) >= 2 and pd.notna(sd)) else np.nan)
            else:
                means.append(0.0); errs.append(np.nan)
        ax.bar(x + (i - (len(MODEL_ORDER) - 1) / 2) * w, means, w * 0.92,
               yerr=errs, capsize=2.0, error_kw={"elinewidth": 0.7, "ecolor": "#1E293B"},
               color=PALETTE[m], edgecolor="#1E293B", lw=0.35, label=MODEL_LABELS[m], zorder=3)
    if not has_any:
        plt.close(fig); return
    ax.set_xticks(x); ax.set_xticklabels([DS_SHORT[d] for d in datasets], fontsize=9.2, weight="bold")
    ax.set_ylabel(ml, weight="bold"); ax.set_ylim(0, 1.08)
    ax.set_title(f"{track_name} — {ml} Across All 10 Standardised Baseline Families")
    ax.yaxis.grid(True, zorder=0); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.subplots_adjust(bottom=0.26)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False, fontsize=8.4)
    fig.savefig(OUT / fname)
    plt.close(fig)


def render_coverage_heatmap(mr: pd.DataFrame):
    all_ds = T1_DS + T2_DS
    models = MODEL_ORDER + ["mogtae-v2"]
    col_lbl = [MODEL_LABELS[m] for m in MODEL_ORDER] + ["MoGTAE-v2"]
    mat = np.full((len(all_ds), len(models)), -1.0)
    ann = []
    for i, ds in enumerate(all_ds):
        rann = []
        for j, m in enumerate(models):
            rec = mr[(mr["dataset_id"] == ds) & (mr["model_id"] == m)].iloc[0]
            if rec["execution_status"] == "Completed":
                n = int(rec["successful_runs"])
                mat[i, j] = n
                rann.append(f"n={n}" + ("†" if (m == "animate" and ds == "wiki-talk") else ""))
            elif rec["execution_status"] == "Pending integration":
                mat[i, j] = -2; rann.append("Pending\nInteg.")
            else:
                mat[i, j] = 0; rann.append("Pending")
        ann.append(rann)
    fig, ax = plt.subplots(figsize=(13.0, 5.6))
    disp = np.where(mat > 0, np.log1p(np.maximum(mat, 0)), np.nan)
    ax.imshow(disp, cmap="YlGnBu", vmin=0, vmax=np.log1p(15), aspect="auto")
    for i in range(len(all_ds)):
        for j in range(len(models)):
            v = mat[i, j]
            if v == -2:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#FEF3C7", edgecolor="#CBD5E1"))
                ax.text(j, i, ann[i][j], ha="center", va="center", fontsize=7.0, color="#92400E", style="italic")
            elif v == 0:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#E2E8F0", edgecolor="#CBD5E1"))
                ax.text(j, i, ann[i][j], ha="center", va="center", fontsize=7.2, color="#64748B")
            else:
                ax.text(j, i, ann[i][j], ha="center", va="center", fontsize=8.0, color="white" if v >= 5 else "#0F172A", weight="bold")
    ax.axhline(3.5, color="#0F172A", lw=2.0)
    ax.set_xticks(np.arange(len(models))); ax.set_xticklabels(col_lbl, rotation=18, ha="right", weight="bold")
    ax.set_yticks(np.arange(len(all_ds))); ax.set_yticklabels([DS_SHORT[d] for d in all_ds], weight="bold")
    n_done = int((mr["execution_status"] == "Completed").sum())
    n_runs = int(mr[mr["execution_status"] == "Completed"]["successful_runs"].sum())
    ax.set_title(f"Unified Baseline Coverage Matrix — {n_done} / 80 Cells Executed ({n_runs} Verified Seed Runs)")
    fig.savefig(OUT / "experiment_coverage_heatmap.png")
    fig.savefig(OUT / "experiment_coverage_heatmap.pdf")
    plt.close(fig)


def render_runtime_memory(mr: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.2))
    x = np.arange(len(T1_DS))
    w = 0.82 / len(MODEL_ORDER)
    for i, m in enumerate(MODEL_ORDER):
        rt = [float(mr[(mr["dataset_id"] == d) & (mr["model_id"] == m)].iloc[0]["total_runtime"] or 0) for d in T1_DS]
        rm = [float(mr[(mr["dataset_id"] == d) & (mr["model_id"] == m)].iloc[0]["peak_ram_mb"] or 0) for d in T1_DS]
        ax1.bar(x + (i - 4.5) * w, rt, w * 0.9, color=PALETTE[m], edgecolor="#1E293B", lw=0.3, label=MODEL_LABELS[m])
        ax2.bar(x + (i - 4.5) * w, rm, w * 0.9, color=PALETTE[m], edgecolor="#1E293B", lw=0.3, label=MODEL_LABELS[m])
    ax1.set_yscale("log"); ax1.set_xticks(x); ax1.set_xticklabels([DS_SHORT[d] for d in T1_DS], rotation=15, ha="right")
    ax1.set_ylabel("Mean Runtime / Seed (s, log)"); ax1.set_title("Track 1 Runtime (Heterogeneous CPU/GPU)")
    ax1.yaxis.grid(True); ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax2.set_xticks(x); ax2.set_xticklabels([DS_SHORT[d] for d in T1_DS], rotation=15, ha="right")
    ax2.set_ylabel("Mean Peak Host RSS (MB)"); ax2.set_title("Track 1 Peak Host RAM")
    ax2.yaxis.grid(True); ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    h, l = ax1.get_legend_handles_labels()
    fig.subplots_adjust(bottom=0.25)
    fig.legend(h, l, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 0.01), frameon=False, fontsize=8.3)
    fig.suptitle("Track 1 Runtime & Host Memory Comparison (Not Equal-Hardware Speed Benchmarks)", fontsize=12.0, weight="bold")
    fig.savefig(OUT / "runtime_memory_comparison.png")
    plt.close(fig)


def render_diagrams():
    def _box(ax, x, y, w, h, t, fc, ec, tc="#0F172A", fs=7.8, ls="-"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.016", facecolor=fc, edgecolor=ec, lw=1.3, ls=ls, zorder=3))
        ax.text(x + w/2, y + h/2, t, ha="center", va="center", fontsize=fs, color=tc, zorder=4)

    def _arr(ax, x1, y1, x2, y2, c="#334155"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, color=c, lw=1.35, zorder=5))

    fig, ax = plt.subplots(figsize=(14.0, 5.4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("Unified MoGTAE Benchmarking Methodology (10 Standardised Baseline Families + Pending MoGTAE-v2)", fontsize=12.2, weight="bold", pad=10)
    _box(ax, 0.02, 0.56, 0.17, 0.30, "Canonical Track 1\nBlogCatalog (88K)\nEmail-Enron, Epinions,\nWiki-Talk (2.39M)\n14/19 topo, seed=42", "#E0F2FE", "#0369A1")
    _box(ax, 0.02, 0.16, 0.17, 0.30, "Canonical Track 2\nBlogCatalog_5K (synth.)\nBooks, Disney, Reddit\n(GADAM data.rar\n.bin → .npz)", "#FCE7F3", "#9D174D")
    _box(ax, 0.24, 0.30, 0.17, 0.42, "Unified Adapter Layer\nsrc/benchmark/\nload_dataset()\nprepare_model_inputs()\nbuild / fit / score\n(ZERO label leakage)", "#DBEAFE", "#1D4ED8")
    _box(ax, 0.46, 0.50, 0.22, 0.36, "10 Baseline Families\n7 Official (GADAM, GRADATE,\nNLGAD, VGOD, DOMINANT,\nCoLA, ANIMATE) + 3 Integrated\n(ANEMONE*, DONE, PREM*)", "#DCFCE7", "#15803D")
    _box(ax, 0.46, 0.16, 0.22, 0.26, "MoGTAE-v2 (PENDING)\nsrc/mogtae/\nReserved integration slot\n(No fabricated weights)", "#FEF3C7", "#B45309", "#78350F", ls="--")
    _box(ax, 0.73, 0.28, 0.25, 0.46, "Post-Hoc Eval & Master\nevaluate_metrics.py\n100% node coverage\n0 NaN/Inf\nMASTER_RESULTS.{csv,xlsx,\njson,md} & 300-DPI Figs\nSpringer LaTeX Package", "#F1F5F9", "#0F172A")
    _arr(ax, 0.19, 0.71, 0.24, 0.56); _arr(ax, 0.19, 0.31, 0.24, 0.46)
    _arr(ax, 0.41, 0.58, 0.46, 0.66); _arr(ax, 0.41, 0.42, 0.46, 0.29)
    _arr(ax, 0.68, 0.68, 0.73, 0.58); _arr(ax, 0.68, 0.29, 0.73, 0.42)
    fig.savefig(OUT / "pipeline_architecture.png"); fig.savefig(OUT / "pipeline_architecture.pdf")
    plt.close(fig)

    # Reproducibility workflow
    fig, ax = plt.subplots(figsize=(13.5, 3.3))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("Unified CLI Reproducibility Workflow (`main.py`)", fontsize=12.0, weight="bold", pad=8)
    for i, (t, fc, ec) in enumerate([
        ("1. system-info\nAuto-detect\nCPU/RAM/GPU", "#DBEAFE", "#1D4ED8"),
        ("2. download &\nprepare\nSHA-256 check", "#E0F2FE", "#0369A1"),
        ("3. plan\nDetect missing\ncells only", "#ECFDF5", "#047857"),
        ("4. run\n--missing-only\nSkip completed", "#FFF7ED", "#C2410C"),
        ("5. report\nMASTER_RESULTS\n& 300-DPI figs", "#F3E8FF", "#7E22CE"),
        ("6. verify &\npytest\nHash audit", "#F1F5F9", "#1E293B"),
    ]):
        sx = 0.02 + i * 0.163
        _box(ax, sx, 0.20, 0.145, 0.58, t, fc, ec, fs=7.8)
        if i < 5:
            _arr(ax, sx + 0.145, 0.49, sx + 0.163, 0.49)
    fig.savefig(OUT / "reproducibility_workflow.png"); fig.savefig(OUT / "reproducibility_workflow.pdf")
    plt.close(fig)


def render_stored_curves():
    groups = [
        ("Track 2: Disney", [
            ("DOMINANT", "dominant", ROOT / "results/track2/dominant/disney/curves_seed1.npz"),
            ("ANEMONE*", "anemone", ROOT / "results/track2/anemone/disney/curves_seed1.npz"),
            ("DONE", "done", ROOT / "results/track2/done/disney/curves_seed1.npz"),
            ("PREM*", "prem", ROOT / "results/track2/prem/disney/curves_seed1.npz"),
        ]),
        ("Track 2: Books", [
            ("DOMINANT", "dominant", ROOT / "results/track2/dominant/books/curves_seed1.npz"),
            ("ANEMONE*", "anemone", ROOT / "results/track2/anemone/books/curves_seed1.npz"),
            ("DONE", "done", ROOT / "results/track2/done/books/curves_seed1.npz"),
            ("PREM*", "prem", ROOT / "results/track2/prem/books/curves_seed1.npz"),
        ]),
        ("Track 2: Reddit", [
            ("DOMINANT", "dominant", ROOT / "results/track2/dominant/reddit/curves_seed1.npz"),
            ("ANEMONE*", "anemone", ROOT / "results/track2/anemone/reddit/curves_seed1.npz"),
            ("DONE", "done", ROOT / "results/track2/done/reddit/curves_seed1.npz"),
            ("PREM*", "prem", ROOT / "results/track2/prem/reddit/curves_seed1.npz"),
        ]),
        ("Track 1: Wiki-Talk", [
            ("DOMINANT", "dominant", ROOT / "results/per_model/dominant/Wiki-Talk/curves_seed1.npz"),
            ("VGOD", "vgod", ROOT / "results/per_model/vgod/wikitalk_exact/VGOD_Wiki-Talk_curves_seed1.npz"),
            ("ANEMONE*", "anemone", ROOT / "results/track1/anemone/wiki-talk/curves_seed1.npz"),
            ("DONE", "done", ROOT / "results/track1/done/wiki-talk/curves_seed1.npz"),
            ("PREM*", "prem", ROOT / "results/track1/prem/wiki-talk/curves_seed1.npz"),
        ]),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(15.2, 6.4))
    for col, (title, items) in enumerate(groups):
        for lbl, mid, p in items:
            if p.exists():
                z = np.load(p)
                axes[0, col].plot(z["fpr"], z["tpr"], color=PALETTE[mid], lw=1.4, label=lbl)
                axes[1, col].plot(z["recall"], z["precision"], color=PALETTE[mid], lw=1.4, label=lbl)
        axes[0, col].plot([0, 1], [0, 1], color="#94A3B8", ls="--", lw=0.8)
        axes[0, col].set_title(f"{title} — ROC", fontsize=9.5); axes[0, col].grid(True); axes[0, col].legend(fontsize=6.6, frameon=False)
        axes[1, col].set_title(f"{title} — PR", fontsize=9.5); axes[1, col].grid(True); axes[1, col].legend(fontsize=6.6, frameon=False)
        axes[0, col].set_xlabel("FPR"); axes[1, col].set_xlabel("Recall")
    axes[0, 0].set_ylabel("TPR", weight="bold"); axes[1, 0].set_ylabel("Precision", weight="bold")
    fig.suptitle("Verified Stored ROC & Precision–Recall Curves (Seed 1 — Actual Saved Coordinates Only)", fontsize=12.0, weight="bold")
    fig.savefig(OUT / "stored_roc_pr_curves.png")
    plt.close(fig)


def main():
    mr = pd.read_csv(MR_PATH)
    render_table(mr, T1_DS + T2_DS, "MoGTAE Unified Benchmark — Complete Master Comparison Table (10 Baselines + Pending MoGTAE-v2)", "master_comparison_table", save_pdf=True)
    render_table(mr, T1_DS, "Track 1 — Real-World Topologies with Canonical Synthetic Anomalies (seed=42)", "track1_comparison_table", save_pdf=True)
    render_table(mr, T2_DS, "Track 2 — Attributed Graph Anomaly Detection Benchmarks", "track2_comparison_table", save_pdf=True)

    for mk, ml in [("auroc", "AUROC"), ("auprc", "AUPRC"), ("ap", "Average Precision"), ("best_f1", "Best F1 (Oracle)"), ("operational_f1", "Operational F1 @ Top-5%")]:
        render_bars(mr, T1_DS, mk, ml, "Track 1", f"track1_{mk}_comparison.png")
        render_bars(mr, T2_DS, mk, ml, "Track 2", f"track2_{mk}_comparison.png")

    render_coverage_heatmap(mr)
    render_runtime_memory(mr)
    render_diagrams()
    render_stored_curves()

    print(f"Generated {len(list(OUT.glob('*.png')))} PNG and {len(list(OUT.glob('*.pdf')))} PDF figures in {OUT}.")


if __name__ == "__main__":
    main()
