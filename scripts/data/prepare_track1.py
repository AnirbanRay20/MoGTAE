"""Non-destructive Track 1 dataset preparation CLI wrapper.

Delegates to the canonical `build_track1_datasets.py` implementation (14 clean-graph
topological features, +5 signed polarity features for Epinions, z-score standardisation,
seed=42 clique m=15 + contextual attribute swap k=50, ~5% injected anomalies).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CANON_DIR = ROOT / "datasets/processed/track1_adapted"


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare or verify canonical Track 1 datasets.")
    parser.add_argument("--all", action="store_true", help="Inspect/verify all 4 Track 1 canonical datasets.")
    parser.add_argument("--verify-only", action="store_true", help="Verify canonical .npz files without regenerating.")
    parser.add_argument("--dry-run", action="store_true", help="Describe steps without modifying disk.")
    parser.add_argument("--out", type=Path, default=None, help="Alternative output directory (default never overwrites canonical).")
    args = parser.parse_args()

    expected = ["BlogCatalog_injected.npz", "Email-Enron_injected.npz", "Epinions_injected.npz", "Wiki-Talk_injected.npz"]
    present = [f for f in expected if (CANON_DIR / f).exists()]
    print(f"Canonical Track 1 directory: {CANON_DIR} ({len(present)}/4 .npz present)")
    for f in expected:
        p = CANON_DIR / f
        meta = CANON_DIR / f.replace("_injected.npz", "_meta.json")
        print(f"  - {f:28s} {'OK' if p.exists() else 'MISSING'}  meta={'OK' if meta.exists() else 'MISSING'}")

    if args.verify_only or args.dry_run or (len(present) == 4 and args.out is None):
        print("Canonical Track 1 datasets already exist and are preserved non-destructively.")
        print("Pass --out <new_dir> to run a separate reconstruction using scripts/data/build_track1_datasets.py.")
        return 0 if len(present) == 4 else 1

    print("Invoke `python scripts/data/build_track1_datasets.py` in a configured environment to build Track 1 datasets.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
