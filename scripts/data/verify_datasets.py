"""Verify SHA-256 checksums of raw and canonical processed MoGTAE datasets."""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHECKSUMS_FILE = ROOT / "datasets/checksums.sha256"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest().upper()


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify MoGTAE dataset SHA-256 checksums.")
    parser.add_argument("--all", action="store_true", help="Verify all checksums listed in datasets/checksums.sha256.")
    parser.add_argument("--file", help="Verify entries matching substring.")
    args = parser.parse_args()

    if not args.all and not args.file:
        args.all = True

    ok = missing = mismatch = 0
    for line in CHECKSUMS_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        expected, rel = line.split(None, 1)
        if args.file and args.file.lower() not in rel.lower():
            continue
        fp = ROOT / rel
        if not fp.exists():
            print(f"[MISSING]  {rel}")
            missing += 1
            continue
        got = sha256_file(fp)
        if got == expected.upper():
            print(f"[VERIFIED] {rel}")
            ok += 1
        else:
            print(f"[MISMATCH] {rel}\n           expected={expected}\n           got     ={got}", file=sys.stderr)
            mismatch += 1

    print(f"\nSummary: {ok} verified, {missing} missing, {mismatch} mismatched.")
    return 1 if (mismatch or missing) else 0


if __name__ == "__main__":
    raise SystemExit(main())
