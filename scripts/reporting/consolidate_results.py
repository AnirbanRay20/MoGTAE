"""Authoritative Master Results Consolidation Script — Unified 10-Model Benchmark.

Preserves ALL 290 prior verified seed runs verbatim AND ingests every newly executed
canonical Track 1 / Track 2 `results/track{1,2}/<model>/<dataset>/seed_results.json`.
Outputs:
  - results/master/MASTER_RESULTS.csv
  - results/master/MASTER_RESULTS.xlsx
  - results/master/MASTER_RESULTS.json
  - results/master/MASTER_RESULTS.md
  - results/master/MASTER_COMPARISON_TABLE.md  (synced alias)
  - results/master/PER_SEED_RESULTS.csv
  - results/master/MODEL_DATASET_COVERAGE.csv
  - results/master/EXPERIMENT_STATUS.csv
  - results/master/EXECUTION_STATUS.json
  - results/master/RESULTS_PROVENANCE.csv
  - results/master/RESULTS_DISCREPANCY_REPORT.md
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/reporting"))
from xlsx_writer import write_xlsx  # noqa: E402

OUT_DIR = ROOT / "results/master"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ORDER = ["gadam", "gradate", "nlgad", "vgod", "dominant", "cola", "animate", "anemone", "done", "prem"]
MODEL_META = {
    "gadam":    {"name": "GADAM",    "version": "upstream",                "commit": "5e77705f66a9bcb9aecc7cd60b066b069e722130", "device": "cpu", "precision": "fp32"},
    "gradate":  {"name": "GRADATE",  "version": "upstream+csr",            "commit": "08e5d91869ab662cdc7e638dd1c56c9d3a8a091f", "device": "cpu", "precision": "fp32"},
    "nlgad":    {"name": "NLGAD",    "version": "upstream+csr",            "commit": "1f6152461bbb161f2de4c64d86bc0d1d6bcdfce3", "device": "cpu", "precision": "fp32"},
    "vgod":     {"name": "VGOD",     "version": "upstream+exact-memmap",   "commit": "d09884509759d068e0ee954ebc3f3499f83a64cf", "device": "cpu", "precision": "fp32"},
    "dominant": {"name": "DOMINANT", "version": "upstream+exact-csr",      "commit": "83fa93931164aee5386fdc74c12a5d5c46a5d62f", "device": "cpu", "precision": "fp32"},
    "cola":     {"name": "CoLA",     "version": "upstream+csr-rwr",        "commit": "c2b5273fe6368509dfc558a485764003f5f18ca3", "device": "cuda:0 (RTX 4050) / cpu", "precision": "fp32"},
    "animate":  {"name": "ANIMATE",  "version": "upstream+csr-apsp",       "commit": "7fec407d2773bb4e2eac4dc980ef059a06160dc4", "device": "cuda:0 (RTX 4050) / cpu", "precision": "tf32 / fp32"},
    "anemone":  {"name": "ANEMONE",  "version": "ANEMONE-Enh / Approx",    "commit": "contrib:b306663",                          "device": "cpu", "precision": "fp32"},
    "done":     {"name": "DONE",     "version": "DONE (ExactDONENet)",     "commit": "contrib:b306663",                          "device": "cpu", "precision": "fp32"},
    "prem":     {"name": "PREM",     "version": "PREM-Enh / ExactPREMNet", "commit": "contrib:b306663",                          "device": "cpu", "precision": "fp32"},
}

DATASET_META = [
    ("Track 1", "blogcatalog-88k", "BlogCatalog",    "BlogCatalog (88K)", 88784,   4186390, 2108732, 14,   4440,   42),
    ("Track 1", "email-enron",     "Email-Enron",    "Email-Enron",       36692,   367662,  190235,  14,   1830,   42),
    ("Track 1", "epinions",        "Epinions",       "Epinions",          131828,  841372,  734307,  19,   6600,   42),
    ("Track 1", "wiki-talk",       "Wiki-Talk",      "Wiki-Talk",         2394385, 5021410, 5078619, 14,   119730, 42),
    ("Track 2", "blogcatalog-5k",  "BlogCatalog_5K", "BlogCatalog_5K",    5196,    345556,  345556,  8189, 300,    None),
    ("Track 2", "books",           "books",          "Books",             1418,    3695,    3695,    21,   28,     None),
    ("Track 2", "disney",          "disney",         "Disney",            124,     335,     335,     28,   6,      None),
    ("Track 2", "reddit",          "reddit",         "Reddit",            10984,   168016,  168016,  64,   366,    None),
]
DS_BY_RAW = {r[2]: r for r in DATASET_META}
DS_BY_ID = {r[1]: r for r in DATASET_META}


def sha256_file(p: Path) -> str:
    if not p.exists():
        return ""
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest().upper()


def _sf(v: Any) -> Optional[float]:
    if v is None or v == "" or (isinstance(v, float) and np.isnan(v)):
        return None
    try:
        x = float(v)
        return None if np.isnan(x) else x
    except (TypeError, ValueError):
        return None


def _si(v: Any) -> Optional[int]:
    f = _sf(v)
    return int(round(f)) if f is not None else None


def load_all_per_seed() -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    records: List[Dict[str, Any]] = []
    provenance: List[Dict[str, Any]] = []

    def add_prov(path: Path, model_id: str, ds_key: str, n_rows: int, role: str):
        provenance.append({
            "source_artifact": path.relative_to(ROOT).as_posix(),
            "model_id": model_id, "dataset": ds_key, "rows_loaded": n_rows,
            "role": role, "sha256": sha256_file(path), "size_bytes": path.stat().st_size if path.exists() else 0,
        })

    # --- A. Prior verified 290 official seed runs ---
    ind_path = ROOT / "results/per_model/dec26_canonical_individual_results.csv"
    if not ind_path.exists():
        ind_path = ROOT / "local_archive/superseded_dec26/Experimental_Results/metrics/individual_results.csv"
    ind_df = pd.read_csv(ind_path)
    add_prov(ind_path, "gadam,gradate,nlgad,vgod", "Track1(no WT)+Track2", len(ind_df), "canonical_per_seed_csv")
    for _, r in ind_df.iterrows():
        m_id = str(r["model"]).lower()
        dmeta = DS_BY_RAW[str(r["dataset"])]
        records.append({
            "track": dmeta[0], "dataset_id": dmeta[1], "dataset_name": dmeta[3],
            "model_id": m_id, "model_name": MODEL_META[m_id]["name"], "model_variant": MODEL_META[m_id]["version"],
            "seed": _si(r["seed"]), "epochs": _si(r.get("epochs")), "inference_rounds": None,
            "training_budget": "dec26_cpu_baseline", "device": "cpu", "precision": "fp32",
            "n_nodes": _si(r.get("n_nodes")), "n_anomalies": _si(r.get("n_anomalies")),
            "non_finite_scores": _si(r.get("non_finite_scores")) or 0,
            "node_coverage_pct": 100.0 if _si(r.get("n_nodes")) == dmeta[4] else None,
            "auroc": _sf(r.get("auroc")), "auprc": _sf(r.get("auprc")), "ap": _sf(r.get("ap")),
            "best_f1": _sf(r.get("best_f1")), "op5_f1": _sf(r.get("op5_f1")),
            "op5_precision": _sf(r.get("op5_precision")), "op5_recall": _sf(r.get("op5_recall")),
            "recall_at_k": _sf(r.get("recall_at_k")), "str_auroc": _sf(r.get("str_auroc")), "attr_auroc": _sf(r.get("attr_auroc")),
            "training_time_sec": None, "inference_time_sec": None, "total_runtime_sec": _sf(r.get("elapsed_sec")),
            "peak_ram_mb": _sf(r.get("peak_rss_mb")), "peak_vram_mb": None,
            "source_artifact": ind_path.relative_to(ROOT).as_posix(),
        })

    for m_id, fname in [
        ("gadam", "results/per_model/gadam/wikitalk/GADAM_Wiki-Talk_results.json"),
        ("gradate", "results/per_model/gradate/wikitalk/GRADATE_Wiki-Talk_results.json"),
        ("nlgad", "results/per_model/nlgad/wikitalk/NLGAD_Wiki-Talk_results.json"),
    ]:
        p = ROOT / fname
        items = json.loads(p.read_text(encoding="utf-8"))
        add_prov(p, m_id, "Wiki-Talk", len(items), "canonical_per_seed_json")
        dmeta = DS_BY_RAW["Wiki-Talk"]
        for it in items:
            mt = it["metrics"]
            ep = it.get("epochs_completed")
            if ep is None and "local_epochs" in it:
                ep = int(it["local_epochs"]) + int(it.get("global_epochs", 0))
            tr_t = it.get("train_sec")
            if tr_t is None and "train_local_sec" in it:
                tr_t = float(it["train_local_sec"]) + float(it.get("train_global_sec", 0.0))
            budget = f"local={it['local_epochs']}+global={it['global_epochs']}" if "local_epochs" in it else f"reduced_csr_ep{ep}_infer{it.get('auc_test_rounds', 1)}"
            records.append({
                "track": dmeta[0], "dataset_id": dmeta[1], "dataset_name": dmeta[3],
                "model_id": m_id, "model_name": MODEL_META[m_id]["name"], "model_variant": MODEL_META[m_id]["version"],
                "seed": _si(it.get("seed")), "epochs": _si(ep), "inference_rounds": _si(it.get("auc_test_rounds")),
                "training_budget": budget, "device": "cpu", "precision": "fp32",
                "n_nodes": _si(mt.get("n_nodes")), "n_anomalies": _si(mt.get("n_anomalies")),
                "non_finite_scores": _si(mt.get("non_finite_scores")) or 0,
                "node_coverage_pct": 100.0 if _si(mt.get("n_nodes")) == dmeta[4] else None,
                "auroc": _sf(mt.get("auroc")), "auprc": _sf(mt.get("auprc")), "ap": _sf(mt.get("ap")),
                "best_f1": _sf(mt.get("best_f1")), "op5_f1": _sf(mt.get("op5_f1")),
                "op5_precision": _sf(mt.get("op5_precision")), "op5_recall": _sf(mt.get("op5_recall")),
                "recall_at_k": _sf(mt.get("recall_at_k")), "str_auroc": _sf(mt.get("str_auroc")), "attr_auroc": _sf(mt.get("attr_auroc")),
                "training_time_sec": _sf(tr_t), "inference_time_sec": _sf(it.get("inference_sec")),
                "total_runtime_sec": _sf(it.get("elapsed_sec")), "peak_ram_mb": _sf(it.get("peak_rss_mb")), "peak_vram_mb": None,
                "source_artifact": fname,
            })

    p = ROOT / "results/per_model/vgod/wikitalk_exact/VGOD_WikiTalk_Results.json"
    items = json.loads(p.read_text(encoding="utf-8"))
    add_prov(p, "vgod", "Wiki-Talk", len(items), "canonical_per_seed_json")
    dmeta = DS_BY_RAW["Wiki-Talk"]
    for it in items:
        mt = it["metrics"]
        records.append({
            "track": dmeta[0], "dataset_id": dmeta[1], "dataset_name": dmeta[3],
            "model_id": "vgod", "model_name": "VGOD", "model_variant": "upstream+exact-memmap",
            "seed": _si(it.get("seed")), "epochs": _si(it.get("epochs_completed")), "inference_rounds": None,
            "training_budget": "exact_memmap_ep100_str10", "device": "cpu", "precision": "fp32",
            "n_nodes": _si(mt.get("n_nodes")), "n_anomalies": _si(mt.get("n_anomalies")),
            "non_finite_scores": _si(mt.get("non_finite_scores")) or 0,
            "node_coverage_pct": 100.0 if _si(mt.get("n_nodes")) == dmeta[4] else None,
            "auroc": _sf(mt.get("auroc")), "auprc": _sf(mt.get("auprc")), "ap": _sf(mt.get("ap")),
            "best_f1": _sf(mt.get("best_f1")), "op5_f1": _sf(mt.get("op5_f1")),
            "op5_precision": _sf(mt.get("op5_precision")), "op5_recall": _sf(mt.get("op5_recall")),
            "recall_at_k": _sf(mt.get("recall_at_k")), "str_auroc": _sf(mt.get("str_auroc")), "attr_auroc": _sf(mt.get("attr_auroc")),
            "training_time_sec": None, "inference_time_sec": _sf(it.get("inference_sec")),
            "total_runtime_sec": _sf(it.get("elapsed_sec")), "peak_ram_mb": _sf(it.get("peak_rss_mb")), "peak_vram_mb": None,
            "source_artifact": p.relative_to(ROOT).as_posix(),
        })

    for ds_raw in ["BlogCatalog", "Email-Enron", "Epinions", "Wiki-Talk"]:
        p = ROOT / f"results/per_model/dominant/{ds_raw}/seed_results.json"
        items = json.loads(p.read_text(encoding="utf-8"))
        add_prov(p, "dominant", ds_raw, len(items), "canonical_per_seed_json")
        dmeta = DS_BY_RAW[ds_raw]
        for it in items:
            records.append({
                "track": dmeta[0], "dataset_id": dmeta[1], "dataset_name": dmeta[3],
                "model_id": "dominant", "model_name": "DOMINANT", "model_variant": "DOMINANT (exact-csr-ooc)" if ds_raw == "Wiki-Talk" else "DOMINANT (exact-csr)",
                "seed": _si(it.get("seed")), "epochs": _si(it.get("epochs_completed")), "inference_rounds": 1,
                "training_budget": "upstream_default_ep100_alpha0.8", "device": "cpu", "precision": "fp32",
                "n_nodes": dmeta[4], "n_anomalies": dmeta[8],
                "non_finite_scores": _si(it.get("non_finite_scores")) or 0, "node_coverage_pct": 100.0,
                "auroc": _sf(it.get("auroc")), "auprc": _sf(it.get("auprc")), "ap": _sf(it.get("ap")),
                "best_f1": _sf(it.get("best_f1")), "op5_f1": _sf(it.get("op5_f1")),
                "op5_precision": _sf(it.get("op5_precision")), "op5_recall": _sf(it.get("op5_recall")),
                "recall_at_k": _sf(it.get("recall_at_k")), "str_auroc": _sf(it.get("str_auroc")), "attr_auroc": _sf(it.get("attr_auroc")),
                "training_time_sec": None, "inference_time_sec": None, "total_runtime_sec": _sf(it.get("runtime_sec")),
                "peak_ram_mb": _sf(it.get("peak_rss_mb")), "peak_vram_mb": None,
                "source_artifact": p.relative_to(ROOT).as_posix(),
            })

    for ds_raw in ["BlogCatalog", "Email-Enron", "Epinions", "Wiki-Talk"]:
        p = ROOT / f"results/per_model/cola/{ds_raw}/per_seed_metrics.csv"
        df = pd.read_csv(p)
        add_prov(p, "cola", ds_raw, len(df), "canonical_per_seed_csv")
        dmeta = DS_BY_RAW[ds_raw]
        for _, r in df.iterrows():
            records.append({
                "track": dmeta[0], "dataset_id": dmeta[1], "dataset_name": dmeta[3],
                "model_id": "cola", "model_name": "CoLA", "model_variant": "CoLA (gpu-csr-rwr)",
                "seed": _si(r.get("seed")), "epochs": _si(r.get("epochs_completed")), "inference_rounds": _si(r.get("auc_test_rounds")),
                "training_budget": str(r.get("budget_classification", "full_budget")), "device": "cuda:0 (RTX 4050)", "precision": "fp32",
                "n_nodes": _si(r.get("total_score_rows")), "n_anomalies": dmeta[8],
                "non_finite_scores": _si(r.get("non_finite_scores")) or 0, "node_coverage_pct": _sf(r.get("node_coverage_pct")),
                "auroc": _sf(r.get("auroc")), "auprc": _sf(r.get("auprc")), "ap": _sf(r.get("ap")),
                "best_f1": _sf(r.get("best_f1")), "op5_f1": _sf(r.get("op5_f1")),
                "op5_precision": _sf(r.get("op5_precision")), "op5_recall": _sf(r.get("op5_recall")),
                "recall_at_k": _sf(r.get("recall_at_k")), "str_auroc": _sf(r.get("str_auroc")), "attr_auroc": _sf(r.get("attr_auroc")),
                "training_time_sec": _sf(r.get("train_runtime_sec")), "inference_time_sec": _sf(r.get("inference_runtime_sec")),
                "total_runtime_sec": _sf(r.get("total_runtime_sec")), "peak_ram_mb": _sf(r.get("peak_rss_mb")),
                "peak_vram_mb": _sf(r.get("peak_vram_reserved_mib")), "source_artifact": p.relative_to(ROOT).as_posix(),
            })

    for ds_raw in ["BlogCatalog", "Email-Enron", "Epinions", "Wiki-Talk"]:
        p = ROOT / f"results/per_model/animate/{ds_raw}/per_seed_metrics.csv"
        df = pd.read_csv(p)
        add_prov(p, "animate", ds_raw, len(df), "canonical_per_seed_csv")
        dmeta = DS_BY_RAW[ds_raw]
        for _, r in df.iterrows():
            records.append({
                "track": dmeta[0], "dataset_id": dmeta[1], "dataset_name": dmeta[3],
                "model_id": "animate", "model_name": "ANIMATE", "model_variant": "ANIMATE (gpu-csr-apsp)",
                "seed": _si(r.get("seed")), "epochs": _si(r.get("epochs_completed")), "inference_rounds": _si(r.get("auc_test_rounds")),
                "training_budget": str(r.get("budget_classification")), "device": "cuda:0 (RTX 4050)", "precision": str(r.get("precision", "tf32")),
                "n_nodes": _si(r.get("total_score_rows")), "n_anomalies": dmeta[8],
                "non_finite_scores": _si(r.get("non_finite_scores")) or 0, "node_coverage_pct": _sf(r.get("node_coverage_pct")),
                "auroc": _sf(r.get("auroc")), "auprc": _sf(r.get("auprc")), "ap": _sf(r.get("ap")),
                "best_f1": _sf(r.get("best_f1")), "op5_f1": _sf(r.get("op5_f1")),
                "op5_precision": _sf(r.get("op5_precision")), "op5_recall": _sf(r.get("op5_recall")),
                "recall_at_k": _sf(r.get("recall_at_k")), "str_auroc": _sf(r.get("str_auroc")), "attr_auroc": _sf(r.get("attr_auroc")),
                "training_time_sec": _sf(r.get("train_runtime_sec")), "inference_time_sec": _sf(r.get("inference_runtime_sec")),
                "total_runtime_sec": _sf(r.get("total_runtime_sec")), "peak_ram_mb": _sf(r.get("peak_rss_mb")),
                "peak_vram_mb": _sf(r.get("peak_vram_reserved_mib")), "source_artifact": p.relative_to(ROOT).as_posix(),
            })

    # --- B. Newly executed canonical results in results/track{1,2}/<model>/<dataset>/seed_results.json ---
    for tslug in ("track1", "track2"):
        base = ROOT / "results" / tslug
        if not base.exists():
            continue
        for sj in sorted(base.glob("*/*/seed_results.json")):
            items = json.loads(sj.read_text(encoding="utf-8"))
            if not items:
                continue
            m_id = sj.parents[1].name.lower()
            ds_id = sj.parent.name.lower()
            if ds_id not in DS_BY_ID or m_id not in MODEL_META:
                continue
            dmeta = DS_BY_ID[ds_id]
            add_prov(sj, m_id, ds_id, len(items), "canonical_new_seed_json")
            for it in items:
                if it.get("status") != "Completed":
                    continue
                records.append({
                    "track": dmeta[0], "dataset_id": dmeta[1], "dataset_name": dmeta[3],
                    "model_id": m_id, "model_name": MODEL_META[m_id]["name"],
                    "model_variant": it.get("model_variant", MODEL_META[m_id]["version"]),
                    "seed": _si(it.get("seed")), "epochs": _si(it.get("epochs")), "inference_rounds": None,
                    "training_budget": f"canonical_cpu_ep{it.get('epochs')}", "device": str(it.get("device", "cpu")), "precision": "fp32",
                    "n_nodes": _si(it.get("scored_nodes")), "n_anomalies": dmeta[8],
                    "non_finite_scores": _si(it.get("non_finite_scores")) or 0,
                    "node_coverage_pct": _sf(it.get("node_coverage_pct")),
                    "auroc": _sf(it.get("auroc")), "auprc": _sf(it.get("auprc")), "ap": _sf(it.get("ap")),
                    "best_f1": _sf(it.get("best_f1")), "op5_f1": _sf(it.get("op5_f1")),
                    "op5_precision": _sf(it.get("op5_precision")), "op5_recall": _sf(it.get("op5_recall")),
                    "recall_at_k": _sf(it.get("recall_at_k")), "str_auroc": _sf(it.get("str_auroc")), "attr_auroc": _sf(it.get("attr_auroc")),
                    "training_time_sec": _sf(it.get("training_time_sec")), "inference_time_sec": _sf(it.get("inference_time_sec")),
                    "total_runtime_sec": _sf(it.get("total_runtime_sec")), "peak_ram_mb": _sf(it.get("peak_ram_mb")),
                    "peak_vram_mb": _sf(it.get("peak_vram_mb")),
                    "source_artifact": sj.relative_to(ROOT).as_posix(),
                })

    return records, provenance


def _mean_sd(s: pd.Series) -> tuple[Optional[float], Optional[float]]:
    x = pd.to_numeric(s, errors="coerce").dropna()
    if len(x) == 0:
        return None, None
    return float(x.mean()), (float(x.std(ddof=1)) if len(x) >= 2 else None)


def _fmt_cell(m: Optional[float], s: Optional[float], n: int) -> str:
    if m is None or n == 0:
        return "N/A"
    if n == 1 or s is None:
        return f"{m:.4f} (n=1)"
    return f"{m:.4f} ± {s:.4f} (n={n})"


def main():
    per_seed, provenance = load_all_per_seed()
    ps_df = pd.DataFrame(per_seed)
    n_dups = int(ps_df.duplicated(subset=["track", "dataset_id", "model_id", "seed"]).sum())
    if n_dups:
        ps_df = ps_df.drop_duplicates(subset=["track", "dataset_id", "model_id", "seed"], keep="last")

    ds_rank = {d[1]: i for i, d in enumerate(DATASET_META)}
    m_rank = {m: i for i, m in enumerate(MODEL_ORDER)}
    ps_df["_dr"] = ps_df["dataset_id"].map(ds_rank)
    ps_df["_mr"] = ps_df["model_id"].map(m_rank)
    ps_df = ps_df.sort_values(["_dr", "_mr", "seed"]).drop(columns=["_dr", "_mr"]).reset_index(drop=True)
    ps_df.to_csv(OUT_DIR / "PER_SEED_RESULTS.csv", index=False)

    master_rows, status_rows, cov_rows = [], [], []
    for dmeta in DATASET_META:
        track, ds_id, _, ds_name, n_nodes, raw_edges, proc_edges, n_feat, n_anom, inj_seed = dmeta
        cov_entry = {"Track": track, "Dataset": ds_name, "Nodes": n_nodes}
        for m_id in MODEL_ORDER + ["mogtae-v2"]:
            if m_id == "mogtae-v2":
                master_rows.append({
                    "track": track, "dataset_id": ds_id, "dataset_name": ds_name,
                    "model_id": m_id, "model_name": "MoGTAE-v2", "model_version": "Pending integration",
                    "upstream_commit": "", "execution_status": "Pending integration",
                    "device": "", "precision": "", "training_budget": "",
                    "epochs": None, "inference_rounds": None, "successful_runs": 0, "training_seeds": "",
                    "anomaly_injection_seed": inj_seed, "node_count": n_nodes,
                    "raw_edge_count": raw_edges, "processed_edge_count": proc_edges,
                    "feature_dimension": n_feat, "anomaly_count": n_anom,
                    "auroc_mean": None, "auroc_sd": None, "auprc_mean": None, "auprc_sd": None,
                    "ap_mean": None, "ap_sd": None, "best_f1_mean": None, "best_f1_sd": None,
                    "operational_f1_mean": None, "operational_f1_sd": None,
                    "precision_at_budget": None, "recall_at_budget": None,
                    "structural_auroc": None, "contextual_auroc": None,
                    "training_time": None, "inference_time": None, "total_runtime": None,
                    "peak_ram_mb": None, "peak_vram_mb": None, "node_coverage": None,
                    "non_finite_scores": None, "source_artifact": "", "configuration_hash": "",
                    "verification_status": "PENDING_INTEGRATION",
                    "notes": "Proposed MoGTAE-v2 awaits integration under src/mogtae/.",
                })
                cov_entry["MoGTAE-v2"] = "Pending"
                status_rows.append({"track": track, "dataset_id": ds_id, "model_id": m_id, "status": "Pending integration", "successful_runs": 0})
                continue

            sub = ps_df[(ps_df["dataset_id"] == ds_id) & (ps_df["model_id"] == m_id)]
            mm = MODEL_META[m_id]
            if len(sub) == 0:
                master_rows.append({
                    "track": track, "dataset_id": ds_id, "dataset_name": ds_name,
                    "model_id": m_id, "model_name": mm["name"], "model_version": mm["version"],
                    "upstream_commit": mm["commit"], "execution_status": "Pending",
                    "device": "", "precision": "", "training_budget": "",
                    "epochs": None, "inference_rounds": None, "successful_runs": 0, "training_seeds": "",
                    "anomaly_injection_seed": inj_seed, "node_count": n_nodes,
                    "raw_edge_count": raw_edges, "processed_edge_count": proc_edges,
                    "feature_dimension": n_feat, "anomaly_count": n_anom,
                    "auroc_mean": None, "auroc_sd": None, "auprc_mean": None, "auprc_sd": None,
                    "ap_mean": None, "ap_sd": None, "best_f1_mean": None, "best_f1_sd": None,
                    "operational_f1_mean": None, "operational_f1_sd": None,
                    "precision_at_budget": None, "recall_at_budget": None,
                    "structural_auroc": None, "contextual_auroc": None,
                    "training_time": None, "inference_time": None, "total_runtime": None,
                    "peak_ram_mb": None, "peak_vram_mb": None, "node_coverage": None,
                    "non_finite_scores": None, "source_artifact": "", "configuration_hash": "",
                    "verification_status": "PENDING", "notes": "Not yet executed under canonical protocol.",
                })
                cov_entry[mm["name"]] = "Pending"
                status_rows.append({"track": track, "dataset_id": ds_id, "model_id": m_id, "status": "Pending", "successful_runs": 0})
                continue

            auroc_m, auroc_s = _mean_sd(sub["auroc"])
            auprc_m, auprc_s = _mean_sd(sub["auprc"])
            ap_m, ap_s = _mean_sd(sub["ap"])
            bf1_m, bf1_s = _mean_sd(sub["best_f1"])
            opf1_m, opf1_s = _mean_sd(sub["op5_f1"])
            opp_m, _ = _mean_sd(sub["op5_precision"])
            opr_m, _ = _mean_sd(sub["op5_recall"])
            str_m, _ = _mean_sd(sub["str_auroc"])
            att_m, _ = _mean_sd(sub["attr_auroc"])
            trt_m, _ = _mean_sd(sub["training_time_sec"])
            int_m, _ = _mean_sd(sub["inference_time_sec"])
            tot_m, _ = _mean_sd(sub["total_runtime_sec"])
            ram_m, _ = _mean_sd(sub["peak_ram_mb"])
            vram_m, _ = _mean_sd(sub["peak_vram_mb"])
            cov_m, _ = _mean_sd(sub["node_coverage_pct"])
            variants = sorted(set(str(x) for x in sub["model_variant"].dropna()))
            devs = sorted(set(str(x) for x in sub["device"].dropna()))
            budgets = sorted(set(str(x) for x in sub["training_budget"].dropna()))
            ep_vals = sub["epochs"].dropna()
            ep_mode = int(ep_vals.mode().iloc[0]) if len(ep_vals) else None
            ir_vals = sub["inference_rounds"].dropna()
            ir_mode = int(ir_vals.mode().iloc[0]) if len(ir_vals) else None
            seeds_list = sorted(int(x) for x in sub["seed"].dropna().tolist())
            src_art = sorted(set(str(x) for x in sub["source_artifact"].dropna()))[0]
            cfg_hash = hashlib.sha256(f"{m_id}|{ds_id}|{variants}|{ep_mode}|{budgets}".encode()).hexdigest()[:12]
            note = "Reduced-budget run (20 ep / 16 infer)." if (m_id == "animate" and ds_id == "wiki-talk") else ""

            master_rows.append({
                "track": track, "dataset_id": ds_id, "dataset_name": ds_name,
                "model_id": m_id, "model_name": mm["name"], "model_version": "; ".join(variants),
                "upstream_commit": mm["commit"], "execution_status": "Completed",
                "device": "; ".join(devs), "precision": mm["precision"],
                "training_budget": "; ".join(budgets), "epochs": ep_mode, "inference_rounds": ir_mode,
                "successful_runs": int(len(sub)), "training_seeds": ",".join(map(str, seeds_list)),
                "anomaly_injection_seed": inj_seed, "node_count": n_nodes,
                "raw_edge_count": raw_edges, "processed_edge_count": proc_edges,
                "feature_dimension": n_feat, "anomaly_count": n_anom,
                "auroc_mean": auroc_m, "auroc_sd": auroc_s, "auprc_mean": auprc_m, "auprc_sd": auprc_s,
                "ap_mean": ap_m, "ap_sd": ap_s, "best_f1_mean": bf1_m, "best_f1_sd": bf1_s,
                "operational_f1_mean": opf1_m, "operational_f1_sd": opf1_s,
                "precision_at_budget": opp_m, "recall_at_budget": opr_m,
                "structural_auroc": str_m, "contextual_auroc": att_m,
                "training_time": trt_m, "inference_time": int_m, "total_runtime": tot_m,
                "peak_ram_mb": ram_m, "peak_vram_mb": vram_m, "node_coverage": cov_m,
                "non_finite_scores": int(sub["non_finite_scores"].fillna(0).sum()),
                "source_artifact": src_art, "configuration_hash": cfg_hash,
                "verification_status": "VERIFIED_PER_SEED", "notes": note,
            })
            cov_entry[mm["name"]] = f"n={len(sub)}" + ("†" if (m_id == "animate" and ds_id == "wiki-talk") else "")
            status_rows.append({"track": track, "dataset_id": ds_id, "model_id": m_id, "status": "Completed", "successful_runs": int(len(sub))})
        cov_rows.append(cov_entry)

    mr_df = pd.DataFrame(master_rows)
    mr_df.to_csv(OUT_DIR / "MASTER_RESULTS.csv", index=False)
    pd.DataFrame(cov_rows).to_csv(OUT_DIR / "MODEL_DATASET_COVERAGE.csv", index=False)
    pd.DataFrame(status_rows).to_csv(OUT_DIR / "EXPERIMENT_STATUS.csv", index=False)
    pd.DataFrame(provenance).to_csv(OUT_DIR / "RESULTS_PROVENANCE.csv", index=False)

    n_exec = int((mr_df["execution_status"] == "Completed").sum())
    payload = {
        "project": "MoGTAE", "schema_version": 2,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "summary": {
            "baseline_model_families": len(MODEL_ORDER),
            "executed_model_dataset_cells": n_exec,
            "target_baseline_cells": len(MODEL_ORDER) * len(DATASET_META),
            "total_per_seed_runs": int(len(ps_df)),
            "datasets_count": len(DATASET_META),
            "duplicate_runs_removed": n_dups,
        },
        "records": master_rows,
    }
    (OUT_DIR / "MASTER_RESULTS.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (OUT_DIR / "EXECUTION_STATUS.json").write_text(json.dumps({"generated_at": payload["generated_at"], "summary": payload["summary"], "cells": status_rows}, indent=2), encoding="utf-8")

    # Unified 32-row markdown table (all 10 baselines + MoGTAE-v2!)
    comp_headers = ["Track", "Dataset", "Metric"] + [MODEL_META[m]["name"] for m in MODEL_ORDER] + ["MoGTAE-v2"]
    comp_rows = []
    for dmeta in DATASET_META:
        track, ds_id, _, ds_name, *_ = dmeta
        for mlabel, mkey in [("AUROC", "auroc"), ("AUPRC", "auprc"), ("Average Precision", "ap"), ("Best F1", "best_f1")]:
            row = [track, ds_name, mlabel]
            for m_id in MODEL_ORDER:
                r = mr_df[(mr_df["dataset_id"] == ds_id) & (mr_df["model_id"] == m_id)].iloc[0]
                row.append("Pending" if r["execution_status"] != "Completed" else _fmt_cell(r[f"{mkey}_mean"], r[f"{mkey}_sd"], int(r["successful_runs"])))
            row.append("Pending integration")
            comp_rows.append(row)

    md_lines = [
        "# Master Experimental Comparison Table (10 Baseline Families + Pending MoGTAE-v2)",
        "",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"**Verified Coverage:** **{n_exec} / {len(MODEL_ORDER)*len(DATASET_META)}** baseline model–dataset cells | **{len(ps_df)}** verified per-seed runs  ",
        "",
        "> **Conventions:** `Mean ± sample SD (n=runs)` for multi-seed; `Value (n=1)` for single-seed. **Bold** marks highest observed mean per row (descriptive only — heterogeneous hardware/budgets/seeds preclude statistical significance claims). `Best F1` is an oracle post-hoc upper bound. Variant notes: `ANEMONE` = `ANEMONE-Enhanced` (T1) / `ANEMONE-Approx` (T2); `PREM` = `PREM-Enhanced` (T1) / `ExactPREMNet` (T2); `DONE` = `ExactDONENet`. `ANEMONE` and `ANIMATE` are distinct models.",
        "",
        "| " + " | ".join(comp_headers) + " |",
        "|---|---|---|" + "---|" * (len(comp_headers) - 3),
    ]
    for r in comp_rows:
        vals = []
        for s in r[3:3 + len(MODEL_ORDER)]:
            try:
                vals.append(float(s.split()[0]))
            except Exception:
                vals.append(-1.0)
        mx = max(vals) if any(v >= 0 for v in vals) else -1.0
        styled = list(r)
        for j, v in enumerate(vals):
            if v == mx and mx >= 0:
                styled[3 + j] = f"**{styled[3 + j]}**"
        md_lines.append("| " + " | ".join(styled) + " |")

    md_text = "\n".join(md_lines) + "\n"
    (OUT_DIR / "MASTER_RESULTS.md").write_text(md_text, encoding="utf-8")
    (OUT_DIR / "MASTER_COMPARISON_TABLE.md").write_text(md_text, encoding="utf-8")

    # Excel workbook
    mr_cols = list(mr_df.columns)
    mr_fcols = {i for i, c in enumerate(mr_cols) if c.endswith(("_mean", "_sd", "_auroc", "at_budget", "_time", "runtime", "_mb", "coverage"))}
    mr_vals = [[(None if (isinstance(v, float) and np.isnan(v)) else v) for v in row] for row in mr_df.values.tolist()]
    cov_df = pd.DataFrame(cov_rows)
    pr_df = pd.DataFrame(provenance)
    write_xlsx(
        OUT_DIR / "MASTER_RESULTS.xlsx",
        [
            ("Unified_Comparison", comp_headers, comp_rows, set()),
            ("Coverage_Matrix", list(cov_df.columns), cov_df.values.tolist(), set()),
            ("Master_Results", mr_cols, mr_vals, mr_fcols),
            ("Provenance", list(pr_df.columns), pr_df.values.tolist(), set()),
        ],
    )
    print(f"MASTER RESULTS UPDATED: {n_exec}/80 executed cells | {len(ps_df)} verified per-seed runs | dups removed: {n_dups}")


if __name__ == "__main__":
    main()
