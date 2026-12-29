# DONE Adapter (`baselines/done/`)

Integrates `ExactDONENet` from `contributions/anemone_done_prem/` into the canonical Track 1 and Track 2 benchmark protocol.

## Adaptations Documented

- Reads canonical `.npz` inputs with SHA-256 verification and strict post-hoc label isolation.
- Applies `setdiag(0)` and `eliminate_zeros()` cleanly via `build_simple_undirected_csr()` prior to adding `sp.eye(n)` (resolving the minor omission in historical `run_done_4_datasets.py`).
- Preserves exact dual attribute/structure autoencoders, exponential error weighting `w = exp(-e_tot / (mean(e_tot) + 1e-8))`, and `0.4/0.4/0.2` anomaly score weights.
- Evaluates via `scripts/evaluation/evaluate_metrics.py`.
