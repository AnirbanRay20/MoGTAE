# Known Limitations & Threats to Validity

1. **Proposed Model Pending:** `MoGTAE-v2` (historical ID: `GTAE-Pattern-V2`) and its referenced 105 regression tests are **absent** from this workspace. No MoGTAE-v2 metrics exist yet.
2. **Synthetic Track 1 Anomalies:** The 4 Track 1 graphs lack native node attributes and real-world anomaly labels. Synthetic Ding et al. (2019) clique + contextual-swap anomalies computed over z-scored topological features explain very high observed `CoLA` and `Attr-AUROC` scores, and **do not establish** real-world intrusion-detection performance.
3. **Mixed Track 2 Provenance:** Only `Books`, `Disney`, and `Reddit` contain organic real-world anomaly labels; `BlogCatalog_5K` uses PyGOD synthetic injected anomalies.
4. **Unequal Training Budgets & Hardware:** This benchmark is **not** a strictly controlled equal-budget comparison. `CoLA` ran full budget (`400 ep / 256 infer`, RTX 4050 GPU), `GRADATE`/`NLGAD` ran CPU-constrained reduced budgets, and `ANIMATE` Wiki-Talk ran a reduced budget (`20 ep / 16 infer` vs `50 / 64`).
5. **Unequal & Single-Seed Runs:** Several Track 1 cells (notably Wiki-Talk for 6 of 7 models and `GRADATE`/`NLGAD` across Track 1) have `n=1`. Single-run metrics carry unquantified variance and preclude formal statistical significance tests.
6. **DOMINANT Final `F.relu` & Dead-ReLU Behaviour:** Preserving upstream `Attribute_Decoder`'s final `F.relu` imposes a reconstruction floor on negative z-scored features (57.6%–81.7% negative entries). Under `alpha=0.8`, the single-layer `Structure_Decoder` also exhibits dead-ReLU collapse on several seeds.
7. **Incomplete Track 2 Coverage:** `DOMINANT`, `CoLA`, and `ANIMATE` were executed on Track 1 only (`12` Track 2 cells marked `N/E — Not executed`).
8. **External Artefact Hosting Pending:** Large datasets, checkpoints, and score files remain local (`local_archive/` and `datasets/`, gitignored) and are not yet uploaded to a public artefact archive.
9. **OS Scope:** Only Windows 10/11 (Python 3.10.11) was tested. Linux instructions are untested equivalents.
10. **GraphSentinel Platform:** Future cybersecurity application features (flow ingestion, threat classification, risk scoring, dashboards, alerting) are not implemented.
