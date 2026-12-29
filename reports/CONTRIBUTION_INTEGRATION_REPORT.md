# Contribution Integration Report (`contributions/anemone_done_prem/`)

- **Source:** Collaborator contribution from `Model Run/` (Git commits `5f6d721`, `b306663` by Abir Pramanick).
- **Historical Preservation:** All original scripts and 6 verified result CSVs remain **unmodified** inside `contributions/anemone_done_prem/`.
- **Why Historical Numbers Were NOT Merged Directly:**
  1. Different Track 1 feature set (`log1p(deg) + 15D N(0,1)` vs. official `14/19` deterministic topological features; Epinions edge signs dropped).
  2. Different anomaly injection (`N(0,4.0)` additive noise + random `k=15` cross-edges vs. canonical Ding et al. 2019 `seed=42` disjoint clique `m=15` + farthest Euclidean swap `k=50`).
  3. Track 2 loaded `.pt` files (`n=1`, `seed=42`), omitted `BlogCatalog_5K`, and used a separate `compute_metrics()` (`prec+rec+1e-12`).
- **How They Were Integrated Canonically:**
  - `baselines/anemone/adapter.py` — preserves `EnhancedANEMONENet` (`ANEMONE-Enhanced`, Track 1) and `ExactANEMONE` (`ANEMONE-Approx`, Track 2).
  - `baselines/done/adapter.py` — preserves `ExactDONENet` (with clean `setdiag(0); eliminate_zeros()` prior to `sp.eye(n)`).
  - `baselines/prem/adapter.py` — preserves `EnhancedPREMNet` (`PREM-Enhanced`, Track 1) and `ExactPREMNet` (`PREM`, Track 2).
  - Every canonical run loads SHA-256 verified `datasets/processed/track{1,2}_adapted/*.npz` and evaluates strictly post-hoc using `scripts/evaluation/evaluate_metrics.py`.
- **Excluded Unverified Files:** `MS-CGAD (Ours)` and `SC-GAD (Ours)` CSVs had no source code in `Model Run/` and remain excluded.
