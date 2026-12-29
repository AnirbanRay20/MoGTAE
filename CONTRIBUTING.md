# Contributing to MoGTAE

Thank you for contributing to **MoGTAE** (*Motif-Guided Graph Transformer Autoencoder*). See [`CONTRIBUTORS.md`](CONTRIBUTORS.md) for the research team and CRediT table.

## Core Rules

1. **Create a separate development branch** before making changes — never commit directly to `main`.
2. **Never modify canonical datasets** (`datasets/raw/`, `datasets/processed/`) or overwrite verified results (`results/master/`, `results/per_model/`).
3. **Integrate new models using adapters** implementing `BaseGADAdapter` (`src/benchmark/adapters/registry.py`).
4. **Use external YAML configs** under `configs/models/` and `configs/experiments/` (do not hardcode hyperparameters inside core loops).
5. **Preserve upstream licences** and document every architectural modification or variant name.
6. **Add tests** under `tests/` and verify before opening a pull request:
   ```powershell
   python main.py verify --track all
   python -m pytest tests/
   ```
7. **Keep large binaries, venvs, and secrets out of Git** (see `.gitignore`).
8. **Future `MoGTAE-v2` integration:** Follow [`src/mogtae/README.md`](src/mogtae/README.md) and [`docs/TEAM_INTEGRATION_GUIDE.md`](docs/TEAM_INTEGRATION_GUIDE.md).
