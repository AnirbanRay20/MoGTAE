"""Non-destructive Track 2 dataset preparation CLI wrapper.

Track 2 datasets (`BlogCatalog_5K`, `books`, `disney`, `reddit`) originate from
`local_archive/upstream_repos/GADAM/data/data.rar` (DGL .bin files) and are converted
to .npz via `scripts/data/export_track2_bins.py`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CANON_DIR = ROOT / "datasets/processed/track2_adapted"


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare or verify canonical Track 2 datasets.")
    parser.add_argument("--all", action="store_true", help="Verify all canonical Track 2 datasets.")
    parser.add_argument("--verify-only", action="store_true", help="Verify presence without regenerating.")
    args = parser.parse_args()

    expected = ["BlogCatalog.npz", "books.npz", "disney.npz", "reddit.npz"]
    present = [f for f in expected if (CANON_DIR / f).exists()]
    print(f"Canonical Track 2 directory: {CANON_DIR} ({len(present)}/4 benchmark .npz present)")
    summary_p = CANON_DIR / "track2_summary.json"
    if summary_p.exists():
        info = {d["dataset"]: d for d in json.loads(summary_p.read_text(encoding="utf-8"))}
        for f in expected:
            key = f[:-4]
            d = info.get(key, {})
            print(f"  - {f:18s} {'OK' if (CANON_DIR/f).exists() else 'MISSING'}  nodes={d.get('num_nodes')}  anoms={d.get('num_anomalies')}  type={d.get('label_type')}")
    print("Note: BlogCatalog_5K is PyGOD synthetic injected; books, disney, and reddit are organic real-world anomalies.")
    return 0 if len(present) == 4 else 1


if __name__ == "__main__":
    raise SystemExit(main())
