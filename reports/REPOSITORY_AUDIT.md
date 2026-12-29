# Phase 1 Repository Audit

**Generated:** 2026-12-29 00:08:48  
**Git Branch:** `main` | **HEAD:** `b3066637410c55344f9b38b799ba9071f971283f`  
**Working Tree Clean Before Integration:** `YES`

## Verified Repository Counts (Recalculated from Live Files)

- **Official executed baseline models:** `7` (`GADAM`, `GRADATE`, `NLGAD`, `VGOD`, `DOMINANT`, `CoLA`, `ANIMATE`)
- **Official verified model–dataset cells:** **`44`** (32 Track 1/2 Dec 26 + 12 Track 1 Dec 27)
- **Official verified per-seed runs:** **`290`**
- **Historical independent collaborator runs (`contributions/anemone_done_prem/`):** **`21`** single-seed CSV entries (`seed=42`, `n=1`) — **NOT** protocol-compatible with official Track 1 / Track 2 canonical inputs
- **Benchmark datasets:** **`8`** (4 Track 1 + 4 Track 2)
- **Protected files hashed:** **`64`** (see `reports/PROTECTED_RESULTS_MANIFEST.json`)
- **Proposed `MoGTAE-v2` source code:** **Pending integration** (`src/mogtae/` contains only `README.md`)

## Recent Git History

```text
b306663 Abir task
5f6d721 Abir Configuration
57603fe Update README.md
344ba5a Update README.md
42445f8 Complete baseline benchmarking and restructure MoGTAE repository
a9ccfd3 Initial commit
```

## Protocol Incompatibilities Detected in `contributions/anemone_done_prem/`

1. **4-Graph Suite (`BlogCatalog`, `Epinions`, `WikiTalk`, `Email`):** Uses `log1p(deg) + 15D N(0,1)` features and random `5%` anomaly injection (`N(0,4.0)` noise + `k=15` random cross-edges), dropping Epinions signed polarity (`usecols=[0,1]`). Incompatible with canonical Track 1 `.npz` files.
2. **3-Graph Suite (`Disney`, `Books`, `Reddit`):** Loads PyG `.pt` files (`n=1`, `seed=42`), omits `BlogCatalog_5K`, and uses a separate `compute_metrics()` (`prec+rec+1e-12`).
3. **Excluded unverified CSVs:** `MS-CGAD (Ours)` and `SC-GAD (Ours)` had no source scripts in `Model Run/` and remain excluded.
4. **Variant distinction:** `ANEMONE-Enhanced` and `PREM-Enhanced` add auxiliary reconstruction decoders + structural priors and are **not** unmodified upstream models; `ANIMATE` (`GraphMAE` Transformer) is completely distinct from `ANEMONE`.
