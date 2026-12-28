"""Repository integrity verification CLI for MoGTAE."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


def check_required_files() -> list[str]:
    required = [
        "README.md", "CHANGELOG.md", "CONTRIBUTING.md", "CITATION.cff",
        "THIRD_PARTY_NOTICES.md", ".gitignore", ".gitattributes", "pyproject.toml",
        "baselines/README.md", "baselines/registry.yaml", "baselines/UPSTREAM_PROVENANCE.csv",
        "baselines/THIRD_PARTY_LICENSES.md",
        "datasets/README.md", "datasets/registry.yaml", "datasets/checksums.sha256",
        "environments/README.md",
        "results/master/MASTER_RESULTS.csv", "results/master/MASTER_RESULTS.xlsx",
        "results/master/MASTER_RESULTS.json", "results/master/PER_SEED_RESULTS.csv",
        "results/master/MASTER_COMPARISON_TABLE.md", "results/master/EXPERIMENT_STATUS.csv",
        "results/master/RESULTS_PROVENANCE.csv", "results/master/RESULTS_DISCREPANCY_REPORT.md",
        "results/artifact_manifest.json",
        "docs/TEAM_INTEGRATION_GUIDE.md", "src/mogtae/README.md",
        "deployment/huggingface/README.md", "deployment/huggingface/MODEL_CARD_TEMPLATE.md",
        "deployment/huggingface/INTEGRATION_CHECKLIST.md",
    ]
    return [f for f in required if not (ROOT / f).exists()]


def check_master_results() -> tuple[bool, str]:
    mr = pd.read_csv(ROOT / "results/master/MASTER_RESULTS.csv")
    ps = pd.read_csv(ROOT / "results/master/PER_SEED_RESULTS.csv")
    n_exec = int((mr["execution_status"] == "Completed").sum())
    n_runs = len(ps)
    ok = (n_exec == 44 and n_runs == 290)
    return ok, f"executed_cells={n_exec}/44, per_seed_runs={n_runs}/290"


def check_readme_links() -> list[str]:
    broken = []
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for m in re.finditer(r'!?\[[^\]]*\]\(([^)#]+)(?:#[^)]*)?\)', readme):
        target = m.group(1).strip()
        if target.startswith(("http://", "https://", "mailto:", "file://")):
            continue
        if not (ROOT / target).exists():
            broken.append(target)
    return sorted(set(broken))


def main() -> int:
    errors = 0
    missing = check_required_files()
    print(f"[{'OK' if not missing else 'FAIL'}] Required files missing: {len(missing)}")
    for m in missing:
        print("   -", m)
        errors += 1

    ok_res, msg = check_master_results()
    print(f"[{'OK' if ok_res else 'FAIL'}] Master results check: {msg}")
    if not ok_res:
        errors += 1

    if (ROOT / "baselines/registry.yaml").exists():
        reg = yaml.safe_load((ROOT / "baselines/registry.yaml").read_text(encoding="utf-8"))
        n_b = len(reg.get("baselines", {}))
        print(f"[{'OK' if n_b == 7 else 'FAIL'}] Baseline registry entries: {n_b}/7")
        if n_b != 7:
            errors += 1

    if (ROOT / "README.md").exists():
        broken = check_readme_links()
        print(f"[{'OK' if not broken else 'FAIL'}] README broken relative links: {len(broken)}")
        for b in broken:
            print("   -", b)
            errors += 1

    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
