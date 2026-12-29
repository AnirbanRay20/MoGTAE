# Reproducibility Guide (Unified 10-Model MoGTAE Benchmark)

## Quick Start

```powershell
git clone https://github.com/AnirbanRay20/MoGTAE.git
cd MoGTAE

python -m venv .venv
.venv\Scripts\activate      # Windows (Linux/macOS: source .venv/bin/activate)
pip install -e .

# 1. Inspect detected hardware & environment
python main.py system-info

# 2. Retrieve raw archives & verify canonical datasets (SHA-256)
python main.py download --dataset all
python main.py prepare --track all
python main.py verify --track all

# 3. Preview missing experiments (strict skip-existing!)
python main.py plan --track all

# 4. Run only missing canonical experiments
python main.py run --model all --track all --missing-only --device auto

# 5. View stored results without retraining
python main.py results --track all

# 6. Regenerate master tables and 300-DPI figures
python main.py report --format all
```

## Two Levels of Reproducibility

- **Metric & figure regeneration:** Runs in seconds from `results/master/PER_SEED_RESULTS.csv` and `results/track{1,2}/`.
- **Full training reproduction:** Uses separate pinned environments (`environments/<model>/`) for legacy DGL/PyG compatibility when reproducing the original 7 upstream baselines.
- **Reproducibility tolerances:** Exact bit-for-bit equality across different CPUs/GPUs, PyTorch versions (e.g. `2.1.2` vs `2.14.0`), and CUDA drivers is **not** guaranteed. Expected numerical variation across seeds/hosts is reported via sample SD (`ddof=1`).

## Protecting Verified Results

`main.py` defaults to `--missing-only` / skip-existing semantics. Any forced rerun requires `--force` and should pass `--output-dir <separate_path>` so official canonical results are never overwritten.
