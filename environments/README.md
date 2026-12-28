# Experimental Environments

All six original Python `3.10.11` virtual environments (~12.0 GB combined) have been relocated outside the tracked Git tree to `local_archive/environments/`. Exact reproducible specifications are provided here for all seven baseline models.

## Environment Matrix

| Model | Original Venv | Python | PyTorch | Graph Library | Device | Tested OS |
|---|---|---|---|---|---|---|
| **GADAM** | `gadam_env` | 3.10.11 | `2.1.2+cpu` | `dgl==2.2.1`, `torchdata==0.7.1`, `pygod==1.1.0` | CPU | Windows 10 (build 26300) |
| **GRADATE** | `gradate_env` | 3.10.11 | `2.1.2+cpu` | Pure-CSR NumPy/SciPy (replaces legacy DGL 0.4.1) | CPU | Windows 10 (build 26300) |
| **NLGAD** | `nlgad_env` | 3.10.11 | `2.1.2+cpu` | Pure-CSR NumPy/SciPy (replaces legacy DGL 0.4.1) | CPU | Windows 10 (build 26300) |
| **VGOD** | `vgod_env` | 3.10.11 | `2.1.2+cpu` | `torch-geometric==2.4.0` | CPU | Windows 10 (build 26300) |
| **DOMINANT** | `gadam_env` (shared CPU env) | 3.10.11 | `2.1.2+cpu` | Pure-CSR SciPy/Torch | CPU | Windows 10 (build 26300) |
| **CoLA** | `cola_gpu_env` | 3.10.11 | `2.1.2+cu121` | Pure-CSR RWR (replaces legacy DGL 0.4.0) | CUDA 12.1 (RTX 4050) | Windows 10 (build 26300) |
| **ANIMATE** | `animate_gpu` *(venv only)* | 3.10.11 | `2.1.2+cu121` | `torch-geometric==2.4.0` + CSR APSP | CUDA 12.1 (RTX 4050) | Windows 10 (build 26300) |

> **Compatibility Warning:** Upstream `GRADATE`, `NLGAD`, and `CoLA` originally pinned Python 3.7-era `torch==1.10.2`, `dgl==0.4.x`, and `numpy==1.19.2`, which have **no cp310 Windows wheels**. See `docs/experiments/logs_historical/failed/legacy_dgl_compat_check.log`.  
> **Linux Compatibility Note:** Linux setup commands below are provided as standard equivalents; **only Windows 10/11 (Python 3.10.11) was tested in this study**.  
> **Machine Relocation Note:** The original `cola_gpu_env` and `animate_gpu` venvs recorded `home = C:\Users\ASUS\AppData\Local\Programs\Python\Python310`, whereas the CPU venvs recorded `C:\Users\ANIRABN RAY\AppData\Local\Programs\Python\Python310`. Recreate fresh venvs on any new host instead of copying virtual environment directories.

## Recreation Instructions

### Windows PowerShell (Tested Pattern)

```powershell
# Example: CPU environment (GADAM / DOMINANT)
py -3.10 -m venv .venv_gadam
.\.venv_gadam\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r environments/gadam/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Example: GPU environment (CoLA / ANIMATE, requires CUDA 12.1 compatible driver)
py -3.10 -m venv .venv_cola
.\.venv_cola\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r environments/cola/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

### Linux Shell *(Untested Equivalent)*

```bash
python3.10 -m venv .venv_cola
source .venv_cola/bin/activate
python -m pip install --upgrade pip
pip install -r environments/cola/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

## Required Custom Wheelhouse Notes

Two Windows cp310 wheels were originally cached locally in `local_archive/environments/cpu_environments/_wheelhouse/`:
- `torch-2.1.2+cpu-cp310-cp310-win_amd64.whl` (194.4 MB) — retrievable from `https://download.pytorch.org/whl/cpu`
- `dgl-2.2.1-cp310-cp310-win_amd64.whl` (5.3 MB) — retrievable from DGL wheel index (`https://data.dgl.ai/wheels/repo.html`)

## Environment Variables (GADAM / DGL)

- `DGLBACKEND=pytorch`
- `OMP_NUM_THREADS=12` (optional; matches CPU benchmark setting)
- `CUDA_VISIBLE_DEVICES=0` (GPU experiments: targets discrete RTX 4050, bypassing integrated AMD Radeon 740M)
