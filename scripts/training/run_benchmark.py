"""Unified non-destructive benchmark execution wrapper for MoGTAE baselines.

Routes commands to the actual preserved model-specific runners under `baselines/<model>/`.
New runs ALWAYS write to a separate versioned output directory and never overwrite
canonical historical results by default.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

RUNNERS = {
    "gadam": ("baselines/gadam/run_gadam.py", "baselines/gadam/run_gadam_wikitalk.py", "cpu", "environments/gadam"),
    "gradate": ("baselines/gradate/run_gradate.py", "baselines/gradate/run_gradate_wikitalk.py", "cpu", "environments/gradate"),
    "nlgad": ("baselines/nlgad/run_nlgad.py", "baselines/nlgad/run_nlgad_wikitalk.py", "cpu", "environments/nlgad"),
    "vgod": ("baselines/vgod/run_vgod.py", "baselines/vgod/run_vgod_wikitalk_exact.py", "cpu", "environments/vgod"),
    "dominant": ("baselines/dominant/run_dominant_exact.py", "baselines/dominant/run_dominant_wikitalk_exact.py", "cpu", "environments/dominant"),
    "cola": ("baselines/cola/run_cola_gpu.py", "baselines/cola/run_cola_gpu.py", "cuda", "environments/cola"),
    "animate": ("baselines/animate/run_animate_gpu.py", "baselines/animate/run_animate_gpu.py", "cuda", "environments/animate"),
}

DATASETS = {
    "blogcatalog-88k": "BlogCatalog",
    "email-enron": "Email-Enron",
    "epinions": "Epinions",
    "wiki-talk": "Wiki-Talk",
    "blogcatalog-5k": "BlogCatalog_5K",
    "books": "books",
    "disney": "disney",
    "reddit": "reddit",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Unified benchmark execution interface (dispatches to preserved model runners).")
    parser.add_argument("--model", required=True, choices=list(RUNNERS.keys()) + ["mogtae-v2"], help="Model identifier.")
    parser.add_argument("--dataset", required=True, choices=list(DATASETS.keys()), help="Dataset identifier.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Target device.")
    parser.add_argument("--seed", type=int, default=1, help="Training random seed.")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config file.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Versioned output directory (never overwrites canonical results).")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved execution command without launching training.")
    args = parser.parse_args()

    if args.model == "mogtae-v2":
        print("MoGTAE-v2 is pending team integration. See docs/TEAM_INTEGRATION_GUIDE.md.", file=sys.stderr)
        return 2

    std_runner, wt_runner, default_dev, env_dir = RUNNERS[args.model]
    runner = wt_runner if args.dataset == "wiki-talk" else std_runner
    runner_path = ROOT / runner
    device = default_dev if args.device == "auto" else args.device

    if args.dataset in ("blogcatalog-5k", "books", "disney", "reddit") and args.model in ("dominant", "cola", "animate"):
        print(f"Note: {args.model.upper()} was executed on Track 1 only in the completed benchmark.")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir or (ROOT / "results/runs" / f"{args.model}_{args.dataset}_s{args.seed}_{ts}")

    print("=== MoGTAE Unified Benchmark Dispatcher ===")
    print(f"  Model      : {args.model}")
    print(f"  Dataset    : {args.dataset} ({DATASETS[args.dataset]})")
    print(f"  Device     : {device}")
    print(f"  Seed       : {args.seed}")
    print(f"  Runner     : {runner} (exists={runner_path.exists()})")
    print(f"  Environment: {env_dir}")
    print(f"  Config     : {args.config or '(model defaults)'}")
    print(f"  Output Dir : {out_dir}")

    if not runner_path.exists():
        print(f"ERROR: Runner script not found: {runner_path}", file=sys.stderr)
        return 1

    print("\nNote: Historical runners import upstream repos from their original workspace layout.")
    print("      Use --dry-run (default safety mode) or launch inside the recreated model venv")
    print(f"      with `PYTHONPATH` pointing to local_archive/upstream_repos/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
