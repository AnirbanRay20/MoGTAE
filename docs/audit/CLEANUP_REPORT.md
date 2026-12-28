# Workspace Cleanup & Relocation Report

**Generated:** 2026-12-28 11:09:06  

- **Total reversible moves logged (`PATH_MIGRATION_MAP.csv`):** `686`
- **Cache / empty-dir removals logged (`CLEANUP_MANIFEST.csv`):** `15` (`0.05 MB` of regenerable `__pycache__/` and empty scaffold dirs)
- **Unique research artefacts permanently deleted:** **`0`**

## Major Quarantines & Relocations

- `my working/` (245 files, 122.22 MB, 0 unique files) → `local_archive/quarantined_duplicate_my_working/my working/`
- `animate_gpu/` custom scripts (4 `.py` files) → **rescued intact** into `baselines/animate/` prior to venv relocation
- 6 Python virtual environments (~12.0 GB) → `local_archive/environments/`
- 7 unmodified upstream baseline clones → `local_archive/upstream_repos/`
- Track 1 raw archives (32.81 MB) & canonical processed `.npz` datasets (~100 MB) → `datasets/raw/` & `datasets/processed/` (gitignored, SHA-256 verified)
- Cancelled PyGOD DOMINANT partial run → `local_archive/superseded_dec26/dominant_prior_pygod_partial/`
- Untouched original external backup preserved at `d:\JIS Group Note\7th SEM\Major Project 1\my working (1)`.
