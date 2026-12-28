# Experimental Results Discrepancy Report

**Generated:** 2026-12-28 11:10:29  

Cross-checks freshly aggregated `results/master/MASTER_RESULTS.csv` (computed directly from all 290 per-seed records) against:
1. `local_archive/superseded_dec26/WORKSPACE_ANALYSIS/MODEL_RESULTS_SUMMARY.csv` (Dec 28 reference summary across all 7 models)
2. `local_archive/superseded_dec26/CONSOLIDATED_RESULTS.csv` (Dec 26 4-model summary)

**Total cell discrepancies vs. Dec 28 reference summary:** `0`

All **224** executed metric cells (`32 × 7` matrix) match the per-seed recomputation identically to 4 decimal places (`0` discrepancies).

## Historical Note on Superseded Dec 26 Summary

`CONSOLIDATED_RESULTS.csv` (Dec 26) predated the Dec 27 executions of **DOMINANT** (26 runs), **CoLA GPU** (26 runs), and **ANIMATE GPU** (26 runs), and therefore omitted DOMINANT/CoLA and listed ANIMATE as `N/A`. Those 78 verified runs are now incorporated in full without modifying any of the original 212 runs.

## Key Claim Verification (Section 15)

- **CoLA Track 1 highest observed mean:** `16 / 16` dataset×metric comparisons (AUROC, AUPRC, AP, Best F1).
- **GADAM Track 2 highest observed mean:** `11 / 12` dataset×metric comparisons (AUROC, AUPRC, Best F1).
- **Reddit Best F1 highest observed mean:** `GRADATE`.
