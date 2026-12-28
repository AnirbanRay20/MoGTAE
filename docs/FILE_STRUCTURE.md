# Final Repository File Structure

**Generated from live disk state:** 2026-12-28 11:09:06  

## Before vs. After Summary

| Metric | Before (Raw Workspace) | After (Consolidated Workspace) |
|---|---:|---:|
| Total on-disk files (excl. `.git/`) | 67,293 | 67,464 |
| Total on-disk size (excl. `.git/`) | 14,843.40 MB (14.50 GB) | 14852.55 MB (14.50 GB) |
| **GitHub-ready public source tree** | N/A (unstructured) | **543 files / 15.06 MB** |
| Virtual environments inside public tree | 6 (~12.0 GB) | **0** (all relocated to `local_archive/environments/`) |
| Duplicate `my working/` inside public tree | 245 files (122.22 MB) | **0** (quarantined in `local_archive/`) |
| Authoritative master result sources | Multiple conflicting Dec 26/27/28 files | **1** (`results/master/`) |

## Annotated Public Directory Breakdown

| Directory | Public Files | Public Size (MB) | Purpose |
|---|---:|---:|---|
| `.github` | 4 | 0.00 | CI integrity workflow, issue templates, PR template |
| `<ROOT>` | 9 | 0.04 | README, CHANGELOG, CONTRIBUTING, CITATION.cff, LICENSE, THIRD_PARTY_NOTICES, pyproject.toml, .gitignore, .gitattributes |
| `baselines` | 41 | 0.42 | 7 baseline adapter directories (custom runners, configs, READMEs), registry.yaml, provenance, licences |
| `configs` | 30 | 0.02 | YAML configs for datasets, models, track1, track2, canonical seeds, MoGTAE_PENDING.md |
| `datasets` | 7 | 0.01 | Dataset docs, registry.yaml, checksums.sha256 (.gitkeep in raw/ and processed/; real data gitignored) |
| `deployment` | 3 | 0.00 | Planned Hugging Face model card template & integration checklist |
| `docs` | 27 | 0.29 | Overview, work done, methodology, reproducibility, hardware, limitations, integration guide, audits, reports |
| `environments` | 22 | 0.01 | Pinned requirements/lock/conda specs for all 7 models |
| `paper` | 22 | 1.58 | Springer-format LaTeX manuscript packages (baseline benchmark + pending MoGTAE draft) & Word/PDF review previews |
| `results` | 358 | 12.52 | Single authoritative master/ tables, 27 publication figures, compact per_model/ provenance, artifact_manifest.json |
| `scripts` | 18 | 0.15 | Setup, data, training, evaluation, reporting, and verification CLI scripts |
| `src` | 2 | 0.00 | Reserved placeholder for proposed MoGTAE-v2 Python package (`src/mogtae/`) |

## Recovery Instructions

- **Full original backup (untouched):** `d:\JIS Group Note\7th SEM\Major Project 1\my working (1)`
- **Local gitignored archive:** `local_archive/` (contains `environments/`, `upstream_repos/`, `quarantined_duplicate_my_working/`, `extracted_raw_and_bins/`, `large_model_artifacts/`, and `superseded_dec26/`).
- **Path migration map:** [`audit/PATH_MIGRATION_MAP.csv`](audit/PATH_MIGRATION_MAP.csv)
