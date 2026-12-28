# GitHub Repository Configuration Guide

## Recommended Metadata

- **Repository Name:** `MoGTAE`
- **Description *(intended complete model — note pending MoGTAE-v2 integration)*:**
  > A motif-guided graph transformer autoencoder for unsupervised anomaly detection using structural motif mining, positional encoding, masked reconstruction, self-paced learning and multi-channel anomaly scoring.
- **Recommended Topics:**
  `graph-anomaly-detection`, `graph-transformer`, `graph-neural-networks`, `autoencoder`, `motif-mining`, `cybersecurity`, `unsupervised-learning`, `pytorch`, `pytorch-geometric`, `anomaly-detection`, `self-paced-learning`, `reproducible-research`

## Recommended Branch Protection (`main`)

- Require pull request reviews (at least 1 team member) before merging.
- Require CI workflow (`Repository Integrity Check`) to pass.
- Disallow force pushes and branch deletions.

## Release Strategy

- `v0.1.0-baseline` — Completed 7-baseline benchmark, reproducibility suite, and benchmark manuscript.
- `v0.2.0-mogtae-v2` — Integration of proposed `MoGTAE-v2`, evaluation across Track 1/2, updated manuscript.
- `v1.0.0` — Final thesis / peer-reviewed publication release + verified Hugging Face weights.
