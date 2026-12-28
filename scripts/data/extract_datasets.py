"""Extract raw Track 1 archives (.zip / .gz) safely into a target directory."""
from __future__ import annotations

import argparse
import gzip
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract raw Track 1 dataset archives.")
    parser.add_argument("--all", action="store_true", help="Extract all raw archives in datasets/raw/.")
    parser.add_argument("--out", type=Path, default=ROOT / "local_archive/extracted_raw_and_bins", help="Output directory.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing extracted files.")
    parser.add_argument("--dry-run", action="store_true", help="Print actions without extracting.")
    args = parser.parse_args()

    raw_dir = ROOT / "datasets/raw"
    archives = sorted(p for p in raw_dir.iterdir() if p.suffix in (".zip", ".gz"))
    if not archives:
        print(f"No archives found in {raw_dir}")
        return 1

    for arc in archives:
        stem = arc.name.replace(".txt.gz", "").replace("-dataset.zip", "")
        dest_dir = args.out / stem
        if args.dry_run:
            print(f"[DRY] Extract {arc.name} -> {dest_dir}")
            continue
        dest_dir.mkdir(parents=True, exist_ok=True)
        if arc.suffix == ".zip":
            with zipfile.ZipFile(arc) as zf:
                for member in zf.namelist():
                    out_f = dest_dir / Path(member).name
                    if not member.endswith("/") and (args.overwrite or not out_f.exists()):
                        with zf.open(member) as src, open(out_f, "wb") as dst:
                            shutil.copyfileobj(src, dst)
            print(f"[OK] Extracted zip {arc.name} -> {dest_dir}")
        elif arc.suffix == ".gz":
            out_f = dest_dir / arc.name[:-3]
            if out_f.exists() and not args.overwrite:
                print(f"[SKIP] Already extracted: {out_f}")
                continue
            with gzip.open(arc, "rb") as src, open(out_f, "wb") as dst:
                shutil.copyfileobj(src, dst)
            print(f"[OK] Extracted gz {arc.name} -> {out_f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
