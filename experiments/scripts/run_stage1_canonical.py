"""Stage 1 canonical execution: DONE (8), PREM (8), ANEMONE (8), DOMINANT Track 2 (4) = 28 cells."""
import sys
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from benchmark.execution.runner import run_cell

SEED_PLAN = {
    "disney": list(range(1, 16)),
    "books": list(range(1, 16)),
    "reddit": list(range(1, 16)),
    "blogcatalog-5k": [1, 2, 3],
    "email-enron": list(range(1, 16)),
    "blogcatalog-88k": [1, 2, 3, 4, 5],
    "epinions": [1, 2, 3, 4, 5],
    "wiki-talk": [1],
}

# Small -> Medium -> Large order (sequential, one job at a time, RAM-safe!)
T2_ORDER = ["disney", "books", "reddit", "blogcatalog-5k"]
T1_ORDER = ["email-enron", "blogcatalog-88k", "epinions", "wiki-talk"]

JOBS = []
# DOMINANT Track 2 (4 cells)
for d in T2_ORDER:
    JOBS.append(("dominant", d, SEED_PLAN[d]))
# DONE Track 2 + Track 1 (8 cells)
for d in T2_ORDER + T1_ORDER:
    JOBS.append(("done", d, SEED_PLAN[d]))
# PREM Track 2 + Track 1 (8 cells)
for d in T2_ORDER + T1_ORDER:
    JOBS.append(("prem", d, SEED_PLAN[d]))
# ANEMONE Track 2 + Track 1 (8 cells)
for d in T2_ORDER + T1_ORDER:
    JOBS.append(("anemone", d, SEED_PLAN[d]))

print(f"=== STAGE 1: Executing {len(JOBS)} canonical cells (strict skip-existing) ===", flush=True)
failures = []
for idx, (m, d, seeds) in enumerate(JOBS, 1):
    print(f"\n--- [{idx}/{len(JOBS)}] {m} / {d} (target n={len(seeds)}) ---", flush=True)
    try:
        run_cell(m, d, seeds, device="cpu", skip_existing=True, save_seed1_curves=True)
    except Exception as exc:
        print(f"[ERROR] {m}/{d}: {type(exc).__name__}: {exc}", flush=True)
        failures.append((m, d, str(exc)))

print(f"\n=== STAGE 1 COMPLETE | failures={len(failures)} ===", flush=True)
for f in failures:
    print("  FAIL:", f, flush=True)
