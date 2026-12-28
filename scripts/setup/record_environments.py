"""
Record exact installed versions via importlib.metadata and system configuration for all four environments.
"""
import os
import json
import subprocess
import platform

ENV_ROOT = r"d:\JIS Group Note\7th SEM\Major Project 1\my working\Experimental_Results\environments"
OUT_JSON = r"d:\JIS Group Note\7th SEM\Major Project 1\my working\Experimental_Results\configurations\environments_inventory.json"
OUT_MD = r"d:\JIS Group Note\7th SEM\Major Project 1\my working\Experimental_Results\configurations\Environments_Documentation.md"

KEY_LIST = [
    "torch", "dgl", "torchdata", "torch-geometric", "numpy", "scipy",
    "scikit-learn", "networkx", "pygod", "pandas", "matplotlib",
    "seaborn", "openpyxl", "python-docx", "psutil", "tqdm",
]


def get_env_info(env_name):
    py = os.path.join(ENV_ROOT, env_name, "Scripts", "python.exe")
    if not os.path.exists(py):
        return {"env": env_name, "exists": False}
    ver = subprocess.check_output([py, "--version"], text=True, stderr=subprocess.STDOUT).strip()
    code = (
        "import importlib.metadata as md, json\n"
        "pkgs = {d.metadata['Name']: d.version for d in md.distributions() if d.metadata.get('Name')}\n"
        "print(json.dumps(pkgs))\n"
    )
    raw = subprocess.check_output([py, "-c", code], text=True)
    pkgs = json.loads(raw)
    low = {k.lower().replace("_", "-"): (k, v) for k, v in pkgs.items()}
    key_pkgs = {}
    for k in KEY_LIST:
        if k in low:
            key_pkgs[k] = low[k][1]
    return {
        "env": env_name,
        "exists": True,
        "python_version": ver,
        "key_packages": key_pkgs,
        "total_packages": len(pkgs),
        "all_packages": dict(sorted(pkgs.items())),
    }


def main():
    data = {
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "cuda_available": False,
        "environments": [get_env_info(e) for e in ["gadam_env", "gradate_env", "nlgad_env", "vgod_env"]],
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    md = [
        "# Experimental Environments Documentation",
        "",
        f"- **OS**: {data['platform']}",
        f"- **Logical CPUs**: {data['cpu_count']}",
        "- **GPU / CUDA**: None detected (`nvidia-smi` unavailable; all experiments executed on CPU)",
        "",
        "## Isolated Virtual Environments",
        "",
        "| Environment | Python | torch | dgl | torchdata | torch-geometric | numpy | scipy | scikit-learn | networkx | pygod |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for e in data["environments"]:
        if not e["exists"]:
            md.append(f"| `{e['env']}` | Missing | - | - | - | - | - | - | - | - | - |")
            continue
        kp = e["key_packages"]
        md.append(
            f"| `{e['env']}` | {e['python_version'].replace('Python ', '')} | "
            f"{kp.get('torch', '-')} | {kp.get('dgl', '-')} | {kp.get('torchdata', '-')} | "
            f"{kp.get('torch-geometric', '-')} | {kp.get('numpy', '-')} | {kp.get('scipy', '-')} | "
            f"{kp.get('scikit-learn', '-')} | {kp.get('networkx', '-')} | {kp.get('pygod', '-')} |"
        )
    md += [
        "",
        "## Legacy Dependency Conflict Note (GRADATE & NLGAD)",
        "",
        "Both `GRADATE/requirements.txt` and `NLGAD/requirements.txt` pin `torch==1.10.2`, `dgl==0.4.1`, and `numpy==1.19.2` (originally developed on Python 3.7 with CUDA).",
        "Verification via `pip install --dry-run` on Windows Python 3.10.11 confirmed (see `logs/legacy_dgl_compat_check.log`):",
        "- `torch==1.10.2`: No Python 3.10 Windows distribution (PyPI wheels start at `1.11.0`).",
        "- `dgl==0.4.1`: No Python 3.10 Windows distribution (PyPI jumps from `0.1.3` to `0.9.0`).",
        "- `numpy==1.19.2`: No Python 3.10 Windows wheel; source build fails under Cython (`_generator.pyx: undeclared name not builtin: long`).",
        "",
        "Therefore, `gradate_env` and `nlgad_env` were isolated with PyTorch `2.1.2+cpu`, NumPy `1.26.4`, SciPy, scikit-learn, and NetworkX (no legacy DGL required), while preserving the exact untouched `model.py` architectures and replacing only the removed `dgl.contrib.sampling.random_walk_with_restart` call with a mathematically equivalent CSR RWR sampler.",
        "",
    ]
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"Updated {OUT_JSON} and {OUT_MD}")


if __name__ == "__main__":
    main()
