"""Fetch pinned upstream baseline repositories listed in baselines/registry.yaml.

Clones unmodified upstream repositories into `local_archive/upstream_repos/<local_dir>`
(outside the tracked Git tree) and checks out the exact verified commit SHA used
in the MoGTAE baseline benchmark.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
REGISTRY_PATH = ROOT / "baselines/registry.yaml"


def run(cmd: list[str], cwd: Path | None = None) -> int:
    print("+", " ".join(cmd))
    return subprocess.call(cmd, cwd=str(cwd) if cwd else None)


def main() -> int:
    parser = argparse.ArgumentParser(description="Retrieve pinned upstream baseline repositories.")
    parser.add_argument("--all", action="store_true", help="Fetch all registered baseline repositories.")
    parser.add_argument("--model", action="append", help="Specific model id(s) to fetch (repeatable).")
    parser.add_argument("--dest", type=Path, default=None, help="Destination directory (default: local_archive/upstream_repos).")
    parser.add_argument("--dry-run", action="store_true", help="Print actions without cloning.")
    parser.add_argument("--list", action="store_true", help="List registered models and commits.")
    args = parser.parse_args()

    reg = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))
    baselines = reg["baselines"]
    dest_root = args.dest if args.dest else (ROOT / reg["upstream_local_root"])

    if args.list:
        for mid, info in baselines.items():
            print(f"{mid:10s} {info['commit'][:12]}  [{info['license']}]  {info['repo_url']}")
        return 0

    if not args.all and not args.model:
        parser.error("Specify --all, --model <id>, or --list.")

    targets = list(baselines.keys()) if args.all else [m.lower() for m in args.model]
    for m in targets:
        if m not in baselines:
            print(f"ERROR: Unknown model '{m}'. Available: {', '.join(baselines.keys())}", file=sys.stderr)
            return 2

    dest_root.mkdir(parents=True, exist_ok=True)
    failures = 0
    for m in targets:
        info = baselines[m]
        target = dest_root / info["local_dir"]
        commit = info["commit"]
        url = info["repo_url"]
        print(f"\n=== {info['display_name']} ({commit[:12]}) ===")
        if target.exists():
            print(f"  Already exists locally at: {target}")
            if (target / ".git").exists() and not args.dry_run:
                res = subprocess.run(["git", "-C", str(target), "rev-parse", "HEAD"], capture_output=True, text=True)
                head = res.stdout.strip()
                print(f"  HEAD: {head} ({'MATCH' if head == commit else 'MISMATCH'})")
            continue
        if args.dry_run:
            print(f"  [DRY RUN] git clone {url} {target} && git -C {target} checkout {commit}")
            continue
        rc = run(["git", "clone", url, str(target)])
        if rc != 0:
            print(f"  ERROR: Failed to clone {url}", file=sys.stderr)
            failures += 1
            continue
        rc = run(["git", "-C", str(target), "checkout", commit])
        if rc != 0:
            print(f"  ERROR: Failed to checkout {commit}", file=sys.stderr)
            failures += 1

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
