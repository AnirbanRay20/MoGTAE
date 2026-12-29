# Phase 1 & Phase 4 — Missing Experiment Execution Plan

**Target Baseline Matrix:** `10 model families × 8 datasets = 80 standardised cells` (plus 8 reserved `MoGTAE-v2` pending slots = `88` future cells).

- **Preserve & Skip (already verified):** **`44` cells (`290` seed runs)** — zero retraining!
- **New Canonical Executions Required:** **`36` cells**:
  1. `DOMINANT` (Track 2): `BlogCatalog_5K`, `Books`, `Disney`, `Reddit` (**4 cells**)
  2. `CoLA` (Track 2): `BlogCatalog_5K`, `Books`, `Disney`, `Reddit` (**4 cells**)
  3. `ANIMATE` (Track 2): `BlogCatalog_5K`, `Books`, `Disney`, `Reddit` (**4 cells**)
  4. `ANEMONE` (`ANEMONE-Enhanced` T1 / `ANEMONE-Approx` T2): all 8 datasets (**8 cells**)
  5. `DONE` (`ExactDONENet`): all 8 datasets (**8 cells**)
  6. `PREM` (`PREM-Enhanced` T1 / `PREM` T2): all 8 datasets (**8 cells**)

## Execution Host Detected

- **OS:** Windows 11 (`10.0.26300-SP0`), **16 logical CPUs**, **15.65 GB RAM**, **205.9 GB free on `D:`**
- **Python:** `3.14.3` with `torch 2.14.0+cpu`, `torch_geometric 2.8.1`, `scipy 1.18.1`, `scikit-learn 1.9.1`, `numpy 2.4.2`, `pandas 2.3.3`
- **GPU:** None detected (`cuda=False`); all 36 new runs execute **sequentially on CPU** with explicit low-memory/budget provenance recorded.

## Planned Seed Counts (Respecting CPU Feasibility)

- **Small attributed Track 2 (`Disney`, `Books`, `BlogCatalog_5K`, `Reddit`):** target `15` seeds for fast models (`DONE`, `PREM`, `ANEMONE-Approx`, `DOMINANT`); compute-aware seeds for `CoLA`/`ANIMATE` based on measured per-seed CPU timing (transparently documented).
- **Track 1 (`Email-Enron`, `BlogCatalog 88K`, `Epinions`, `Wiki-Talk`):** `Email-Enron` (`n=15`), `BlogCatalog 88K` (`n=5`), `Epinions` (`n=5`), `Wiki-Talk` (`n=1`, full **2,394,385** nodes!).
