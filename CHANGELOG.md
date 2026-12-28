# Changelog

All notable changes to the **MoGTAE** research repository are recorded here using British/Indian English spelling.

## [0.1.0-baseline] — 2026-12-28

### Added
- Restructured the workspace into the clean, GitHub-ready `MoGTAE/` repository layout.
- Consolidated all **7 executed baseline models** (`GADAM`, `GRADATE`, `NLGAD`, `VGOD`, `DOMINANT`, `CoLA`, `ANIMATE`), **44 executed model–dataset cells**, and **290 verified per-seed runs** into a single authoritative data source under `results/master/` (`MASTER_RESULTS.{csv,xlsx,json}`, `PER_SEED_RESULTS.csv`, `MASTER_COMPARISON_TABLE.md`, `EXPERIMENT_STATUS.csv`, `RESULTS_PROVENANCE.csv`, `RESULTS_DISCREPANCY_REPORT.md`).
- Verified **0 numerical discrepancies** across all 224 executed dataset×model×metric cells vs. the Dec 28 reference summary.
- Generated 27 publication-quality 300-DPI figures and vector PDFs programmatically from validated master results via `scripts/reporting/generate_figures.py`.
- Preserved all 4 custom `animate_gpu/` scripts intact inside `baselines/animate/` before relocating all 6 Python virtual environments (~12.0 GB) to gitignored `local_archive/environments/`.
- Quarantined the verified partial duplicate directory `my working/` (245 files, 122.22 MB, 0 unique files) to `local_archive/quarantined_duplicate_my_working/`.
- Added pinned upstream baseline retrieval (`baselines/registry.yaml`, `scripts/setup/fetch_baselines.py`) and dataset verification/retrieval CLIs (`datasets/registry.yaml`, `scripts/data/`).
- Added exact reproducible environment specifications for all 7 models under `environments/`.
- Added Springer-format LaTeX manuscript packages for both the completed baseline benchmark and the pending MoGTAE-v2 manuscript draft (`paper/`).
- Added MoGTAE-v2 integration guide (`docs/TEAM_INTEGRATION_GUIDE.md`) and future Hugging Face deployment templates (`deployment/huggingface/`).
- Added automated repository, metric, and integrity tests under `tests/`.

### Historical Milestones Preserved
- **2026-12-25:** Acquired raw Track 1 archives and initial 4 upstream repositories (`GADAM`, `GRADATE`, `NLGAD`, `vgod-github`).
- **2026-12-26:** Built Track 1 (`seed=42`) and Track 2 canonical datasets; completed 32 baseline cells (212 seed runs, CPU), including exact algebraic variance VGOD Wiki-Talk execution.
- **2026-12-27 (Morning):** Completed original `DOMINANT` (`GCN_AnomalyDetection_pytorch`) Track 1 CPU suite (26 runs; archived cancelled PyGOD variant).
- **2026-12-27 (Afternoon):** Completed original `CoLA` Track 1 GPU full-budget suite on RTX 4050 (26 runs).
- **2026-12-27 (Evening):** Completed original `ANIMATE` Track 1 GPU suite on RTX 4050 (26 runs; Wiki-Talk at reduced `20 ep / 16 infer` budget).
