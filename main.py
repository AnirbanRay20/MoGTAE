"""Unified CLI entry point for the MoGTAE Benchmark & Reproducibility Suite.

Orchestrates canonical dataset loading, hardware detection, missing-only experiment
execution, post-hoc evaluation, master result consolidation, and figure/report generation
without modifying any underlying model mathematics.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from benchmark.adapters.registry import MODEL_REGISTRY
from benchmark.datasets.loader import DATASET_SPECS


def _track_datasets(track: str) -> List[str]:
    t = track.lower()
    if t in ("1", "track1"):
        return [k for k, v in DATASET_SPECS.items() if v["track"] == "Track 1"]
    if t in ("2", "track2"):
        return [k for k, v in DATASET_SPECS.items() if v["track"] == "Track 2"]
    return list(DATASET_SPECS.keys())


def _canonical_seeds(ds_id: str) -> List[int]:
    cfg_p = ROOT / "configs/experiments/canonical.yaml"
    if cfg_p.exists():
        cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
        return list(cfg.get("default_seeds", {}).get(ds_id, [1]))
    return [1]


def cmd_list_models(_args) -> int:
    print(f"{'Model':12s} {'Track 1 Variant':28s} {'Track 2 Variant':30s} Config")
    print("-" * 98)
    for k, v in MODEL_REGISTRY.items():
        print(f"{k:12s} {v['variant_t1']:28s} {v['variant_t2']:30s} {v['config']}")
    print(f"{'mogtae-v2':12s} {'Pending integration':28s} {'Pending integration':30s} src/mogtae/README.md")
    return 0


def cmd_list_datasets(_args) -> int:
    print(f"{'Dataset ID':18s} {'Track':8s} {'Nodes':>10s} {'Raw Edges':>11s} {'Feat':>6s} {'Anoms':>8s}")
    print("-" * 68)
    for k, v in DATASET_SPECS.items():
        print(f"{k:18s} {v['track']:8s} {v['nodes']:>10,d} {v['raw_edges']:>11,d} {v['features']:>6d} {v['anomalies']:>8,d}")
    return 0


def cmd_system_info(_args) -> int:
    from benchmark.execution.system_info import detect_system_info
    print(json.dumps(detect_system_info(), indent=2))
    return 0


def cmd_download(args) -> int:
    cmd = [sys.executable, str(ROOT / "scripts/data/download_datasets.py")]
    if args.dataset == "all":
        cmd.append("--all")
    else:
        cmd.extend(["--dataset", args.dataset])
    return subprocess.call(cmd)


def cmd_prepare(args) -> int:
    rc = 0
    if args.track in ("all", "1", "track1"):
        rc |= subprocess.call([sys.executable, str(ROOT / "scripts/data/prepare_track1.py"), "--all"])
    if args.track in ("all", "2", "track2"):
        rc |= subprocess.call([sys.executable, str(ROOT / "scripts/data/prepare_track2.py"), "--all"])
    return rc


def cmd_verify(_args) -> int:
    rc1 = subprocess.call([sys.executable, str(ROOT / "scripts/verification/verify_repository.py")])
    rc2 = subprocess.call([sys.executable, str(ROOT / "scripts/data/verify_datasets.py"), "--all"])
    return 0 if (rc1 == 0 and rc2 == 0) else 1


def _completed_cells() -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    mr_p = ROOT / "results/master/MASTER_RESULTS.csv"
    if mr_p.exists():
        df = pd.read_csv(mr_p)
        for _, r in df[df["execution_status"] == "Completed"].iterrows():
            done.add((str(r["model_id"]).lower(), str(r["dataset_id"]).lower()))
    # Also detect incremental new track1/track2 seed_results.json
    for track_slug in ("track1", "track2"):
        base = ROOT / "results" / track_slug
        if base.exists():
            for sj in base.glob("*/*/seed_results.json"):
                try:
                    recs = json.loads(sj.read_text(encoding="utf-8"))
                    if any(r.get("status") == "Completed" for r in recs):
                        done.add((sj.parents[1].name.lower(), sj.parent.name.lower()))
                except Exception:
                    pass
    return done


def cmd_plan(args) -> int:
    done = _completed_cells()
    ds_list = _track_datasets(args.track)
    models = list(MODEL_REGISTRY.keys()) if args.model == "all" else [args.model.lower()]
    missing = []
    for m in models:
        for d in ds_list:
            if (m, d) not in done:
                missing.append((m, d, len(_canonical_seeds(d))))
    print(f"Completed cells detected: {len(done)} / {len(MODEL_REGISTRY) * len(DATASET_SPECS)}")
    print(f"Planned missing jobs ({len(missing)}):")
    for m, d, ns in missing:
        print(f"  - {m:10s} | {d:16s} | planned seeds={ns}")
    return 0


def cmd_run(args) -> int:
    from benchmark.execution.runner import run_cell
    done = _completed_cells()
    ds_list = [args.dataset.lower()] if args.dataset else _track_datasets(args.track)
    models = list(MODEL_REGISTRY.keys()) if args.model == "all" else [args.model.lower()]
    in_proc = {"anemone", "done", "prem", "dominant", "cola", "animate"}
    ran_any = 0
    for m in models:
        if m == "mogtae-v2":
            print("[PENDING] mogtae-v2 is not yet implemented (see src/mogtae/README.md).")
            continue
        if m not in MODEL_REGISTRY:
            print(f"ERROR: Unknown model '{m}'", file=sys.stderr)
            return 2
        for d in ds_list:
            if args.missing_only and (m, d) in done:
                print(f"[SKIP] {m}/{d} (already completed).")
                continue
            seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else _canonical_seeds(d)
            if args.dry_run:
                print(f"[DRY] run {m}/{d} device={args.device} seeds={seeds}")
                continue
            if m not in in_proc:
                print(f"[EXTERNAL] {m}/{d} uses its dedicated runner under baselines/{m}/ (already completed in official benchmark).")
                continue
            out_root = Path(args.output_dir) if args.output_dir else None
            run_cell(m, d, seeds, device=args.device, skip_existing=not args.force, out_root=out_root)
            ran_any += 1
    print(f"Execution pass complete (cells dispatched: {ran_any}).")
    return 0


def cmd_results(args) -> int:
    mr_p = ROOT / "results/master/MASTER_RESULTS.csv"
    if not mr_p.exists():
        print("MASTER_RESULTS.csv not found. Run `python main.py report --format all`.")
        return 1
    df = pd.read_csv(mr_p)
    if args.track in ("1", "track1"):
        df = df[df["track"] == "Track 1"]
    elif args.track in ("2", "track2"):
        df = df[df["track"] == "Track 2"]
    cols = ["track", "dataset_name", "model_name", "execution_status", "successful_runs", "auroc_mean", "auprc_mean", "best_f1_mean"]
    print(df[cols].to_string(index=False))
    return 0


def cmd_report(_args) -> int:
    rc1 = subprocess.call([sys.executable, str(ROOT / "scripts/reporting/consolidate_results.py")])
    rc2 = subprocess.call([sys.executable, str(ROOT / "scripts/reporting/generate_figures.py")])
    return 0 if (rc1 == 0 and rc2 == 0) else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="main.py", description="MoGTAE Unified Benchmark & Reproducibility CLI")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("list-models", help="List supported models and exact variants").set_defaults(func=cmd_list_models)
    sub.add_parser("list-datasets", help="List canonical Track 1 and Track 2 datasets").set_defaults(func=cmd_list_datasets)
    sub.add_parser("system-info", help="Detect hardware, CUDA, PyTorch, and Git info").set_defaults(func=cmd_system_info)

    pd_dl = sub.add_parser("download", help="Download raw Track 1 archives")
    pd_dl.add_argument("--dataset", default="all")
    pd_dl.set_defaults(func=cmd_download)

    pd_pr = sub.add_parser("prepare", help="Verify/prepare canonical datasets")
    pd_pr.add_argument("--track", default="all")
    pd_pr.set_defaults(func=cmd_prepare)

    pd_vf = sub.add_parser("verify", help="Verify repository structure and dataset checksums")
    pd_vf.add_argument("--track", default="all")
    pd_vf.set_defaults(func=cmd_verify)

    pd_pl = sub.add_parser("plan", help="Preview missing canonical experimental jobs")
    pd_pl.add_argument("--model", default="all")
    pd_pl.add_argument("--track", default="all")
    pd_pl.set_defaults(func=cmd_plan)

    pd_rn = sub.add_parser("run", help="Execute missing or selected canonical experiments")
    pd_rn.add_argument("--model", default="all")
    pd_rn.add_argument("--dataset", default=None)
    pd_rn.add_argument("--track", default="all")
    pd_rn.add_argument("--seeds", default=None)
    pd_rn.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    pd_rn.add_argument("--missing-only", action="store_true", default=False)
    pd_rn.add_argument("--dry-run", action="store_true", default=False)
    pd_rn.add_argument("--force", action="store_true", default=False)
    pd_rn.add_argument("--output-dir", default=None)
    pd_rn.set_defaults(func=cmd_run)

    pd_rep = sub.add_parser("reproduce", help="Run a predefined reproduction configuration")
    pd_rep.add_argument("--config", default="configs/experiments/canonical.yaml")
    pd_rep.add_argument("--device", default="auto")
    pd_rep.add_argument("--dry-run", action="store_true")
    pd_rep.set_defaults(func=lambda a: cmd_run(argparse.Namespace(
        model="all", dataset=None, track="all", seeds=None, device=a.device,
        missing_only=True, dry_run=a.dry_run, force=False, output_dir=None,
    )))

    pd_res = sub.add_parser("resume", help="Resume unfinished canonical experiments")
    pd_res.add_argument("--device", default="auto")
    pd_res.set_defaults(func=lambda a: cmd_run(argparse.Namespace(
        model="all", dataset=None, track="all", seeds=None, device=a.device,
        missing_only=True, dry_run=False, force=False, output_dir=None,
    )))

    pd_rs = sub.add_parser("results", help="Display authoritative stored results")
    pd_rs.add_argument("--track", default="all")
    pd_rs.set_defaults(func=cmd_results)

    pd_rp = sub.add_parser("report", help="Regenerate master results tables and figures")
    pd_rp.add_argument("--format", default="all")
    pd_rp.set_defaults(func=cmd_report)

    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
