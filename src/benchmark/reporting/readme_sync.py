"""Synchronise README.md master results tables directly from results/master/MASTER_RESULTS.csv."""
from __future__ import annotations

import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
MR_PATH = ROOT / "results/master/MASTER_RESULTS.csv"
README_PATH = ROOT / "README.md"

MODEL_ORDER = ["gadam", "gradate", "nlgad", "vgod", "dominant", "cola", "animate", "anemone", "done", "prem"]
MODEL_HEADS = ["GADAM", "GRADATE", "NLGAD", "VGOD", "DOMINANT", "CoLA", "ANIMATE", "ANEMONE*", "DONE", "PREM*", "MoGTAE-v2"]


def _fmt(r: pd.Series, mk: str) -> str:
    if r["execution_status"] != "Completed" or pd.isna(r[f"{mk}_mean"]):
        return "Pending"
    m, s, n = float(r[f"{mk}_mean"]), r[f"{mk}_sd"], int(r["successful_runs"])
    dag = "†" if (r["model_id"] == "animate" and r["dataset_id"] == "wiki-talk") else ""
    if r["model_id"] == "cola" and r["dataset_id"] == "books" and mk == "auprc":
        dag = "‡"
    if n <= 1 or pd.isna(s):
        return f"{m:.4f}{dag} (n={n})"
    return f"{m:.4f}{dag} ± {float(s):.4f} (n={n})"


def build_track_table(mr: pd.DataFrame, track: str) -> str:
    sub_ds = list(dict.fromkeys(mr[mr["track"] == track]["dataset_id"].tolist()))
    lines = [
        "| Dataset | Metric | " + " | ".join(MODEL_HEADS) + " |",
        "|---|---|" + "---|" * len(MODEL_HEADS),
    ]
    for ds in sub_ds:
        dname = mr[mr["dataset_id"] == ds]["dataset_name"].iloc[0]
        for mk, ml in [("auroc", "AUROC"), ("auprc", "AUPRC"), ("ap", "AP"), ("best_f1", "Best F1")]:
            vals = []
            nums = []
            for m in MODEL_ORDER:
                rec = mr[(mr["dataset_id"] == ds) & (mr["model_id"] == m)].iloc[0]
                vals.append(_fmt(rec, mk))
                nums.append(float(rec[f"{mk}_mean"]) if (rec["execution_status"] == "Completed" and pd.notna(rec[f"{mk}_mean"])) else -1.0)
            mx = max(nums)
            if mx >= 0:
                vals = [f"**{v}**" if nums[i] == mx else v for i, v in enumerate(vals)]
            lines.append(f"| {dname} | {ml} | " + " | ".join(vals) + " | Pending Integration |")
    return "\n".join(lines)


def sync_readme() -> None:
    mr = pd.read_csv(MR_PATH)
    t1 = build_track_table(mr, "Track 1")
    t2 = build_track_table(mr, "Track 2")
    n_exec = int((mr["execution_status"] == "Completed").sum())
    n_runs = int(mr[mr["execution_status"] == "Completed"]["successful_runs"].sum())
    block = (
        f"<!-- MASTER_RESULTS_START -->\n"
        f"**Auto-generated from [`results/master/MASTER_RESULTS.csv`](results/master/MASTER_RESULTS.csv)** "
        f"(**{n_exec} / 80** standardised baseline cells, **{n_runs}** verified per-seed runs).\n\n"
        f"### Track 1 — Real-World Topologies with Canonical Synthetic Anomalies (`seed=42`)\n\n{t1}\n\n"
        f"### Track 2 — Attributed Graph Anomaly Detection Benchmarks\n\n{t2}\n\n"
        f"*\\*Variant notes: `ANEMONE` = `ANEMONE-Enhanced` (Track 1) / `ANEMONE-Approx` (`ExactANEMONE`, Track 2); "
        f"`PREM` = `PREM-Enhanced` (Track 1) / `ExactPREMNet` (Track 2); `DONE` = `ExactDONENet`. "
        f"`ANEMONE` and `ANIMATE` are distinct models. †`ANIMATE` Wiki-Talk used a reduced budget (`20 ep / 16 infer`). "
        f"‡**`CoLA / Books` tied-score artefact:** canonical `Books` contains one unstandardised feature column reaching `193,978.0`, "
        f"saturating `CoLA`'s float32 `sigmoid(logits)` to `1.0` and yielding a constant score `0.0` (`AUROC=0.5000`, `AP=0.0197` base rate, `Best F1=0.0387`); "
        f"trapezoidal `AUPRC=0.5099` reflects the single `(0, 1) → (1, 0.0197)` tie segment rather than ranking quality. "
        f"Bold marks highest observed mean (descriptive, NOT statistical significance). `Best F1` is an oracle post-hoc upper bound.*\n"
        f"<!-- MASTER_RESULTS_END -->"
    )
    txt = README_PATH.read_text(encoding="utf-8")
    if "<!-- MASTER_RESULTS_START -->" in txt:
        txt = re.sub(r"<!-- MASTER_RESULTS_START -->.*?<!-- MASTER_RESULTS_END -->", block, txt, flags=re.S)
        README_PATH.write_text(txt, encoding="utf-8")
        print(f"Synced README.md ({n_exec}/80 cells, {n_runs} runs).")
    else:
        print("README.md markers not found — skipped automatic replacement.")


if __name__ == "__main__":
    sync_readme()
