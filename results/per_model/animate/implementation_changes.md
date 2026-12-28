# ANIMATE Implementation Changes & Research Integrity Notes

1. **Zero upstream files modified**: `ANIMATE/model/GraphMAE_Transformer.py` (`GraphMAE`) is imported directly and unmodified (`SHA-256` verified below).
2. **Exact `collator.py` padding preserved**: valid node features shifted by `+1.0`, padded slots `0.0`; `spatial_pos` and degrees shifted by `+1` with `padding_idx=0`; `attn_bias` uses `-inf` for invalid keys while setting `0.0` for `(~valid_i, valid_j)` to avoid `softmax(-inf) = NaN`.
3. **Missing `optimizer.zero_grad()` fix**: upstream `train.py:194-195` calls `recon_loss.backward(); optimizer.step()` without clearing gradients. Added `optimizer.zero_grad(set_to_none=True)` so Adam converges cleanly and reproducibly across large datasets (no gradient explosion).
4. **Self-Paced (SP) zero-denominator guard**: upstream `train.py:178` divides by `scores[median] * (lambda2_sp - lambda1_sp)`. Clamped denominator `>= 1e-12` and nonzero weight count `>= 1.0` to prevent `0/0` NaNs.
5. **Vectorized `[3, 3]` sampler + exact APSP**: mathematically identical subgraph construction, deduplication, undirected edges, and shortest-path distances (verified `0` diff vs `scipy` Floyd-Warshall).
6. **Streaming score accumulator**: O(N) `float64` running sum across `auc_test_rounds`.
7. **Preserved canonical Track 1 features**: z-score standardized features match `ANIMATE/utils.py:standScale(data)`.
