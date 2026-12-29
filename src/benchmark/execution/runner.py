"""Sequential, resumable, skip-existing experiment execution engine for MoGTAE."""
from __future__ import annotations

import gc
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import psutil
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from benchmark.adapters.registry import MODEL_REGISTRY
from benchmark.datasets.loader import DATASET_SPECS, load_canonical_dataset
from benchmark.evaluation.metrics import evaluate_post_hoc
from benchmark.execution.system_info import detect_system_info, resolve_device


def load_adapter(model_family: str):
    if model_family == "anemone":
        from baselines.anemone.adapter import ANEMONEAdapter
        return ANEMONEAdapter()
    if model_family == "done":
        from baselines.done.adapter import DONEAdapter
        return DONEAdapter()
    if model_family == "prem":
        from baselines.prem.adapter import PREMAdapter
        return PREMAdapter()
    if model_family == "dominant":
        from baselines.dominant.track2_adapter import DOMINANTTrack2Adapter
        return DOMINANTTrack2Adapter()
    if model_family == "cola":
        from baselines.cola.track2_adapter import CoLATrack2Adapter
        return CoLATrack2Adapter()
    if model_family == "animate":
        from baselines.animate.track2_adapter import ANIMATETrack2Adapter
        return ANIMATETrack2Adapter()
    raise ValueError(f"No in-process adapter for '{model_family}'. Use its dedicated runner under baselines/{model_family}/.")


def run_cell(
    model_family: str,
    dataset_id: str,
    seeds: List[int],
    device: str = "auto",
    config_override: Dict[str, Any] | None = None,
    skip_existing: bool = True,
    out_root: Path | None = None,
    save_seed1_curves: bool = True,
) -> Dict[str, Any]:
    dev = resolve_device(device)
    ds_spec = DATASET_SPECS[dataset_id]
    track_slug = "track1" if ds_spec["track"] == "Track 1" else "track2"
    out_dir = (out_root or (ROOT / "results" / track_slug)) / model_family / dataset_id
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_json = out_dir / "seed_results.json"

    existing: List[Dict[str, Any]] = []
    done_seeds: set[int] = set()
    if seed_json.exists() and skip_existing:
        existing = json.loads(seed_json.read_text(encoding="utf-8"))
        done_seeds = {int(r["seed"]) for r in existing if r.get("status") == "Completed"}

    pending_seeds = [int(s) for s in seeds if int(s) not in done_seeds]
    if not pending_seeds:
        print(f"[SKIP] {model_family}/{dataset_id}: all {len(seeds)} seeds already completed.")
        return {"model": model_family, "dataset": dataset_id, "skipped": len(seeds), "ran": 0}

    # Load model config
    cfg_path = ROOT / MODEL_REGISTRY[model_family]["config"]
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    if config_override:
        cfg.update(config_override)
    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]

    # Load canonical dataset ONCE (labels strictly separated!)
    graph, labels = load_canonical_dataset(dataset_id, verify_hash=True)
    adapter = load_adapter(model_family)
    inputs = adapter.prepare_model_inputs(graph, cfg)
    proc = psutil.Process()

    new_records = []
    for seed in pending_seeds:
        t_start = time.perf_counter()
        model = adapter.build_model(inputs, cfg, dev)
        fit_info = adapter.fit(model, inputs, cfg, seed, dev)
        t_inf0 = time.perf_counter()
        scores = adapter.score_nodes(model, inputs, cfg, dev)
        inf_sec = time.perf_counter() - t_inf0
        total_sec = time.perf_counter() - t_start
        peak_rss_mb = round(proc.memory_info().rss / (1024 ** 2), 2)

        metrics = evaluate_post_hoc(scores, labels, graph.num_nodes)

        if save_seed1_curves and seed == 1:
            sys.path.insert(0, str(ROOT / "scripts/evaluation"))
            from evaluate_metrics import save_curve_data
            save_curve_data(labels.y, scores, out_dir / "curves_seed1.npz")

        rec = {
            "track": graph.track,
            "dataset_id": dataset_id,
            "dataset_name": ds_spec["name"],
            "model_family": model_family,
            "model_variant": adapter.model_variant,
            "dataset_sha256": graph.dataset_sha256,
            "config_hash": cfg_hash,
            "seed": seed,
            "device": dev,
            "epochs": fit_info.get("epochs"),
            "batch_size": fit_info.get("batch_size"),
            "final_loss": fit_info.get("final_loss"),
            "training_time_sec": round(float(fit_info.get("train_sec", 0.0)), 4),
            "inference_time_sec": round(float(inf_sec), 4),
            "total_runtime_sec": round(float(total_sec), 4),
            "peak_ram_mb": peak_rss_mb,
            "peak_vram_mb": None,
            "expected_nodes": graph.num_nodes,
            "scored_nodes": metrics["scored_nodes"],
            "node_coverage_pct": metrics["node_coverage_pct"],
            "non_finite_scores": metrics["non_finite_scores"],
            "auroc": metrics["auroc"],
            "auprc": metrics["auprc"],
            "ap": metrics["ap"],
            "best_f1": metrics["best_f1"],
            "op5_f1": metrics["op5_f1"],
            "op5_precision": metrics["op5_precision"],
            "op5_recall": metrics["op5_recall"],
            "recall_at_k": metrics["recall_at_k"],
            "str_auroc": metrics["str_auroc"],
            "attr_auroc": metrics["attr_auroc"],
            "status": "Completed",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        new_records.append(rec)
        existing.append(rec)
        # Incremental persist after every seed for safe resume!
        seed_json.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        print(
            f"[DONE] {model_family:9s} | {dataset_id:16s} | seed={seed:2d} | "
            f"AUROC={metrics['auroc']:.4f} | AUPRC={metrics['auprc']:.4f} | F1={metrics['best_f1']:.4f} | "
            f"t={total_sec:.2f}s | RSS={peak_rss_mb:.0f}MB"
        )
        del model
        gc.collect()

    del inputs
    gc.collect()
    return {"model": model_family, "dataset": dataset_id, "skipped": len(done_seeds), "ran": len(new_records)}
