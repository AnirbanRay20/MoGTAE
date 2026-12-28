"""Download raw MoGTAE benchmark datasets listed in datasets/registry.yaml.

Features:
- Select individual datasets via --dataset or all via --all
- Skips already-verified local archives
- Validates SHA-256 checksums and detects corrupt/incomplete downloads
- Never overwrites canonical processed datasets
- Prints clear manual fallback instructions when automatic download fails
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
REG_PATH = ROOT / "datasets/registry.yaml"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest().upper()


def main() -> int:
    parser = argparse.ArgumentParser(description="Download MoGTAE Track 1 raw dataset archives.")
    parser.add_argument("--all", action="store_true", help="Download all downloadable Track 1 archives.")
    parser.add_argument("--dataset", action="append", help="Specific dataset id(s) (e.g. email-enron).")
    parser.add_argument("--dry-run", action="store_true", help="Show actions without downloading.")
    parser.add_argument("--list", action="store_true", help="List registered datasets and URLs.")
    args = parser.parse_args()

    reg = yaml.safe_load(REG_PATH.read_text(encoding="utf-8"))
    datasets = reg["datasets"]

    if args.list:
        for did, info in datasets.items():
            dl = info.get("download_url", "(via pinned GADAM data.rar)")
            print(f"{did:18s} [{info['track']}]  {dl}")
        return 0

    if not args.all and not args.dataset:
        parser.error("Specify --all, --dataset <id>, or --list.")

    targets = list(datasets.keys()) if args.all else [d.lower() for d in args.dataset]
    raw_dir = ROOT / "datasets/raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    failures = 0

    for did in targets:
        if did not in datasets:
            print(f"ERROR: Unknown dataset '{did}'. Available: {', '.join(datasets.keys())}", file=sys.stderr)
            return 2
        info = datasets[did]
        if info["track"] == "track2":
            print(f"[SKIP] {did}: Track 2 dataset originates from GADAM/data/data.rar (run scripts/setup/fetch_baselines.py --model gadam).")
            continue

        dest = ROOT / info["archive"]
        expected = info["archive_sha256"].upper()
        url = info["download_url"]
        if dest.exists():
            got = sha256_file(dest)
            if got == expected:
                print(f"[OK]   {did}: already present and SHA-256 verified ({dest.name}).")
                continue
            print(f"[WARN] {did}: existing file checksum mismatch! Got {got}, expected {expected}.", file=sys.stderr)
            failures += 1
            continue

        if args.dry_run:
            print(f"[DRY]  {did}: download {url} -> {dest}")
            continue

        print(f"[GET]  {did}: {url}")
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            urllib.request.urlretrieve(url, tmp)
            got = sha256_file(tmp)
            if got != expected:
                tmp.unlink(missing_ok=True)
                print(f"ERROR: SHA-256 mismatch for {did}! Got {got}, expected {expected}.", file=sys.stderr)
                failures += 1
                continue
            tmp.rename(dest)
            print(f"[OK]   {did}: downloaded and verified ({dest.name}).")
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            print(f"ERROR: Automatic download failed for {did}: {exc}", file=sys.stderr)
            print(f"       Manual fallback: download from {info['source_url']} -> {dest}", file=sys.stderr)
            failures += 1

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
