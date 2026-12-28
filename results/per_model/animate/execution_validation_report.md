# ANIMATE Execution & Preservation Validation Report

**Generated:** 2026-12-27 22:18:42  
**Upstream `ANIMATE/` Files Unmodified:** **YES (PASS)**  
**Prior Baseline & Dataset Files Preserved:** **YES (PASS)**  

## 1. Dataset Node Coverage Validation

| Dataset | Expected Nodes | Completed Runs | Score Rows Valid | Non-Finite | Coverage | Dataset SHA-256 |
|---|---:|---:|:---:|---:|---:|---|
| Email-Enron | 36,692 | 15/15 | PASS | 0 | 100.00% | `67903A385513FA7A...` |
| BlogCatalog | 88,784 | 5/5 | PASS | 0 | 100.00% | `AA0E3C11495B9E40...` |
| Epinions | 131,828 | 5/5 | PASS | 0 | 100.00% | `A17822EF0699C6D1...` |
| Wiki-Talk | 2,394,385 | 1/1 | PASS | 0 | 100.00% | `E924549064F0A505...` |

## 2. Preservation Hash Verification (Before vs After)

| File | Pre-Exec SHA-256 | Post-Exec SHA-256 | Status |
|---|---|---|---|
| `CONSOLIDATED_RESULTS.csv` | `F5FCC9BE0512533D...` | `F5FCC9BE0512533D...` | PASS |
| `DOMINANT_Results/consolidated_results.csv` | `39A4F251DE9F5B04...` | `39A4F251DE9F5B04...` | PASS |
| `results/CoLA/consolidated_results.csv` | `EC05963F4AB3585C...` | `EC05963F4AB3585C...` | PASS |
| `results/CoLA/consolidated_results.json` | `AF795E2C67229408...` | `AF795E2C67229408...` | PASS |
| `results/combined_results.csv` | `ED081F6A824596EA...` | `ED081F6A824596EA...` | PASS |
| `Experimental_Results/tables/master_comparison_track1.csv` | `53515351468C4CFE...` | `53515351468C4CFE...` | PASS |
| `Experimental_Results/processed_datasets/track1_adapted/Email-Enron_injected.npz` | `67903A385513FA7A...` | `67903A385513FA7A...` | PASS |
| `Experimental_Results/processed_datasets/track1_adapted/BlogCatalog_injected.npz` | `AA0E3C11495B9E40...` | `AA0E3C11495B9E40...` | PASS |
| `Experimental_Results/processed_datasets/track1_adapted/Epinions_injected.npz` | `A17822EF0699C6D1...` | `A17822EF0699C6D1...` | PASS |
| `Experimental_Results/processed_datasets/track1_adapted/Wiki-Talk_injected.npz` | `E924549064F0A505...` | `E924549064F0A505...` | PASS |

## 3. Upstream `ANIMATE/` Integrity Verification

| File | Expected SHA-256 | Actual SHA-256 | Status |
|---|---|---|---|
| `algos.c` | `032937FF7FE38137...` | `032937FF7FE38137...` | PASS |
| `algos.pyx` | `2F70D1B9EEBDE541...` | `2F70D1B9EEBDE541...` | PASS |
| `cal_emb_similarity.py` | `A8D13A90F0A82AB6...` | `A8D13A90F0A82AB6...` | PASS |
| `collator.py` | `2D61A91D25B3B699...` | `2D61A91D25B3B699...` | PASS |
| `load_data.py` | `48D171AAF7DFCE4C...` | `48D171AAF7DFCE4C...` | PASS |
| `load_pygData.py` | `9ECAB0D4CDF87735...` | `9ECAB0D4CDF87735...` | PASS |
| `loss_func.py` | `2103380F33DECBF1...` | `2103380F33DECBF1...` | PASS |
| `README.md` | `EAF736866B9FEFCC...` | `EAF736866B9FEFCC...` | PASS |
| `train.py` | `459CC82B1B509297...` | `459CC82B1B509297...` | PASS |
| `utils.py` | `1D24E62C6A853292...` | `1D24E62C6A853292...` | PASS |
| `wrapper.py` | `A725008226AF1DC7...` | `A725008226AF1DC7...` | PASS |
| `model/GraphMAE_Transformer.py` | `CF83346EAEFD5E02...` | `CF83346EAEFD5E02...` | PASS |
