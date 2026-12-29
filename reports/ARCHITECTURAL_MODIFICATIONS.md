# Architectural Modifications & Fidelity Notes

All existing upstream model definitions remain **unmodified**. Documented execution/integration adaptations:

| Model Family | Variant Label | Adaptation | Mathematical Impact |
|---|---|---|---|
| GADAM | `GADAM (upstream)` | `torch.randint(..., size=(1,))` shim for PyTorch 2.1.2 | Exact |
| GRADATE | `GRADATE (pure-CSR)` | Pure-CSR RWR replacing removed DGL 0.4.1 | Exact (reduced CPU Wiki-Talk budget) |
| NLGAD | `NLGAD (pure-CSR)` | Pure-CSR RWR replacing removed DGL 0.4.1 | Exact (reduced CPU Wiki-Talk budget) |
| VGOD | `VGOD (exact-memmap)` | Algebraic identity `var_i = 1 - ||mu_i||^2` + disk memmaps | Exact (`1.677e-07` fwd loss diff) |
| DOMINANT | `DOMINANT (exact-csr)` | Exact `O(ND^2)` inner-product loss; final `F.relu` preserved | Exact (`4.47e-08` / `2.98e-08` grad diff) |
| CoLA | `CoLA (csr-rwr)` | Vectorised CSR RWR + singleton final-batch guard + streaming `float64` | Exact |
| ANIMATE | `ANIMATE (csr-apsp)` | `[3,3]` CSR sampler + exact APSP + `zero_grad()` & SP clamp fixes | Bug fixes + exact APSP (`0` diff) |
| ANEMONE | `ANEMONE-Enhanced` (T1) / `ANEMONE-Approx` (T2) | Canonical adapter; original model classes verbatim | Variant labelled explicitly |
| DONE | `DONE (ExactDONENet)` | Canonical adapter + clean `setdiag(0); eliminate_zeros()` | Fixes omitted self-loop cleanup |
| PREM | `PREM-Enhanced` (T1) / `ExactPREMNet` (T2) | Canonical adapter; original model classes verbatim | Variant labelled explicitly |
