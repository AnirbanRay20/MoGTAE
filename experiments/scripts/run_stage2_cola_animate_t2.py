"""Stage 2 canonical execution: CoLA Track 2 (4 cells) + ANIMATE Track 2 (4 cells) = 8 cells.

Executes strictly sequentially (one job at a time) on CPU with transparent budget documentation.
"""
import sys
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from benchmark.execution.runner import run_cell

# Seed plan chosen for honest multi-seed variance while respecting 16-core CPU runtime
COLA_PLAN = [
    ("cola", "disney", list(range(1, 16)), {"t2_epochs": 100, "t2_eval_rounds": 32, "t2_batch_size": 124}),
    ("cola", "books", list(range(1, 16)), {"t2_epochs": 100, "t2_eval_rounds": 32, "t2_batch_size": 300}),
    ("cola", "blogcatalog-5k", [1, 2, 3], {"t2_epochs": 80, "t2_eval_rounds": 16, "t2_batch_size": 512}),
    ("cola", "reddit", [1, 2, 3], {"t2_epochs": 80, "t2_eval_rounds": 16, "t2_batch_size": 512}),
]

ANIMATE_PLAN = [
    ("animate", "disney", [1, 2, 3, 4, 5], {"t2_epochs": 25, "t2_eval_rounds": 16, "t2_batch_size": 124, "t2_emb_dim": 128, "t2_enc_layers": 2, "t2_dec_layers": 1}),
    ("animate", "books", [1, 2, 3], {"t2_epochs": 20, "t2_eval_rounds": 8, "t2_batch_size": 256, "t2_emb_dim": 128, "t2_enc_layers": 2, "t2_dec_layers": 1}),
    ("animate", "blogcatalog-5k", [1], {"t2_epochs": 10, "t2_eval_rounds": 4, "t2_batch_size": 256, "t2_emb_dim": 64, "t2_enc_layers": 2, "t2_dec_layers": 1}),
    ("animate", "reddit", [1], {"t2_epochs": 10, "t2_eval_rounds": 4, "t2_batch_size": 256, "t2_emb_dim": 64, "t2_enc_layers": 2, "t2_dec_layers": 1}),
]

print("=== STAGE 2: Executing CoLA Track 2 (4 cells) + ANIMATE Track 2 (4 cells) ===", flush=True)
failures = []
for idx, (m, d, seeds, override) in enumerate(COLA_PLAN + ANIMATE_PLAN, 1):
    print(f"\n--- [{idx}/8] {m} / {d} (target n={len(seeds)}, cfg={override}) ---", flush=True)
    try:
        run_cell(m, d, seeds, device="cpu", config_override=override, skip_existing=True, save_seed1_curves=True)
    except Exception as exc:
        print(f"[ERROR] {m}/{d}: {type(exc).__name__}: {exc}", flush=True)
        failures.append((m, d, str(exc)))

print(f"\n=== STAGE 2 COMPLETE | failures={len(failures)} ===", flush=True)
for f in failures:
    print("  FAIL:", f, flush=True)
