# Final Unified Repository Structure

```text
MoGTAE/
├── README.md, CONTRIBUTING.md, CONTRIBUTORS.md, CITATION.cff, LICENSE, CHANGELOG.md
├── THIRD_PARTY_NOTICES.md, pyproject.toml, requirements.txt, main.py, .gitignore
├── configs/
│   ├── datasets/        # track1.yaml, track2.yaml + per-dataset specs
│   ├── models/          # gadam..prem (10 YAML configs) + MoGTAE_PENDING.md
│   ├── experiments/     # canonical.yaml (immutable benchmark spec)
│   └── system/          # auto.yaml, cpu.yaml, cuda.yaml, low_memory.yaml
├── src/
│   ├── mogtae/          # Reserved for proposed MoGTAE-v2 (PENDING integration)
│   └── benchmark/       # datasets/, adapters/, evaluation/, execution/, reporting/
├── baselines/           # 10 model families: gadam..animate + anemone, done, prem
├── contributions/
│   └── anemone_done_prem/   # Preserved historical independent Model Run/ contribution
├── datasets/            # README, manifest.json, registry.yaml, checksums.sha256 (data gitignored)
├── experiments/scripts/ # Stage 1 & Stage 2 canonical batch runners
├── results/
│   ├── track1/          # Newly executed canonical Track 1 runs (ANEMONE*, DONE, PREM*)
│   ├── track2/          # Newly executed canonical Track 2 runs (DOMINANT, CoLA, ANIMATE, ANEMONE*, DONE, PREM*)
│   ├── per_model/       # Preserved original 290 official seed records
│   ├── master/          # Single authoritative results source (CSV, XLSX, JSON, MD)
│   └── figures/         # 300-DPI PNG + vector PDF publication figures
├── reports/             # Audit, execution plan, integration, technical, reproducibility & springer/
├── environments/        # Pinned specs for legacy DGL/PyG baseline environments
├── docs/                # Historical audits, methodology, integration guide, reports
├── paper/               # Overleaf-ready Springer LaTeX packages
├── deployment/huggingface/  # Planned model-card template & checklist
├── tests/               # unit/, regression/, integration/, reproducibility/
└── .github/workflows/   # Lightweight CI integrity workflow
```

All large binary datasets, virtual environments, unmodified upstream clones, quarantined duplicates, and checkpoints remain safely inside gitignored `local_archive/` and `datasets/{raw,processed}/`.
