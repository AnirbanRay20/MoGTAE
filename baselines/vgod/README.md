# VGOD Baseline

Original `VGOD` (`my_model.py`: NeiVar + GIN Recon) on CPU (`torch-geometric==2.4.0`).

- **Upstream Repository:** https://github.com/goldenNormal/vgod-github.git
- **Pinned Commit:** `d09884509759d068e0ee954ebc3f3499f83a64cf` (2025-03-17)
- **Licence:** `Apache-2.0`
- **Environment Spec:** [`../../environments/vgod/`](../../environments/vgod/)
- **Verified Results:** [`../../results/per_model/vgod/`](../../results/per_model/vgod/)

## Engineering & Fidelity Notes

- Initial Wiki-Talk probe hit OOM (`6,128.7 MB` message tensor / `>13.5 GB` full fwd+bwd).
- Solved **exactly** via algebraic variance identity `var_i = 1 - ||mu_i||^2`, column-sliced sparse mm, float32 disk memmaps, and `torch.index_add_` negative-edge streaming (`6,210.5s`, `7,851.7 MB` peak RSS).
- Equivalence test (`verify_equivalence.py`): forward loss agrees to `1.677e-07` (`NeiVar`) and `2.384e-07` (`Recon GIN`); max score diff `9.537e-06`.

## Files in This Directory

- `configuration.yaml`
- `run_vgod.py`
- `run_vgod_wikitalk.py`
- `run_vgod_wikitalk_exact.py`
- `verify_equivalence.py`
