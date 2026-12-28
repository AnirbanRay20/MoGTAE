---
tags:
  - graph-anomaly-detection
  - graph-transformer
  - unsupervised-learning
  - pytorch
library_name: pytorch
---

# MoGTAE-v2 — Model Card (Template — Pending Weights)

> **Placeholder Notice:** Fill every `[TBD]` field only after the actual **MoGTAE-v2** model (historical ID: `GTAE-Pattern-V2`) is trained, verified, and approved for release.

- **Model name:** MoGTAE (*Motif-Guided Graph Transformer Autoencoder*)
- **Model version:** MoGTAE-v2 `[confirm release tag]`
- **Repository:** https://github.com/AnirbanRay20/MoGTAE
- **Licence:** `[Pending team licensing confirmation]`
- **Research team:** Department of Computer Science and Engineering, JIS College of Engineering, Kalyani, West Bengal, India (Session 2026–2027)

## Intended Use

Unsupervised node-level anomaly detection in attributed networks. **Not** verified for automated production blocking, law-enforcement decisions, or safety-critical cybersecurity deployment without human-in-the-loop review.

## Architecture Summary

`[Verify implemented components: motif mining, positional encoding, masked reconstruction, self-paced learning, multi-channel anomaly scoring]`

## Training & Evaluation Datasets

`[List exact Track 1 and/or Track 2 datasets, canonical injection seed, feature dimensions, and SHA-256 checksums]`

## Verified Performance

`[Copy strictly from results/master/MASTER_RESULTS.csv after evaluation — include Mean ± SD (n=runs) and training budget]`

## Input / Output Format

- **Input:** Node feature matrix `X` (`[N, F]`, float32) and graph edge list (`[2, E]`, int64).
- **Output:** Per-node finite anomaly scores (`[N,]`, float64), higher = more anomalous.

## Hardware Requirements & Inference

`[Document tested CPU/GPU, RAM, VRAM, and exact inference command]`

## Limitations & Ethical Considerations

- Synthetic Track 1 benchmarks do not automatically generalise to real-world network intrusion traffic.
- Unsupervised anomaly scores represent statistical deviations, not confirmed malicious intent.
- Human triage is required before acting on flagged nodes/accounts.

## Citation

See repository `CITATION.cff`.
