# Springer-Format Research Manuscripts

Two clearly separated manuscript packages are maintained here using a generic Springer Nature journal LaTeX layout (**intended publication venue is not yet finalised**; replace `article` with official `sn-jnl.cls` when targeting a specific Springer Nature journal or `llncs.cls` for LNCS proceedings):

1. **[`baseline_benchmark/`](baseline_benchmark/)** — Complete baseline benchmark manuscript (*"A Reproducible Evaluation of Unsupervised Graph Anomaly Detection Methods on Large-Scale Attributed Networks"*) based strictly on verified experiments (**7 models, 44 cells, 290 seed runs**).
2. **[`mogtae_manuscript/`](mogtae_manuscript/)** — Draft manuscript for the proposed model (*"MoGTAE: A Motif-Guided Graph Transformer Autoencoder for Unsupervised Anomaly Detection in Attributed Networks"*), with proposed methodology, novelty claims, and results **explicitly marked `[PENDING]`**.

## Compilation Notice

No LaTeX compiler (`pdflatex`, `xelatex`, `lualatex`, or `bibtex`) is installed on this Windows host. Both packages are complete, Overleaf-ready source bundles with verified BibTeX (`references.bib`), LaTeX tables generated directly from `results/master/MASTER_RESULTS.csv`, and embedded figures.

Editable Word (`.docx`) and ReportLab PDF **review previews** are provided alongside the LaTeX sources (`baseline_benchmark_review.{docx,pdf}`, `mogtae_manuscript_draft_review.{docx,pdf}`).
