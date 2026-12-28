# Project Overview

- **Model Name:** MoGTAE (*Motif-Guided Graph Transformer Autoencoder*)
- **Current Model Version:** `MoGTAE-v2` *(pending integration)*
- **Historical Identifier:** `GTAE-Pattern-V2`
- **Repository Name:** `MoGTAE`
- **Python Package:** `mogtae`
- **Official Academic Project Title:** *Intelligent Network Anomaly Detection Using Motif-Guided Graph Transformer Autoencoder*
- **Institution:** Department of Computer Science and Engineering, JIS College of Engineering, Kalyani, West Bengal, India (Session 2026–2027)
- **Research Paper Title (Proposed):** *MoGTAE: A Motif-Guided Graph Transformer Autoencoder for Unsupervised Anomaly Detection in Attributed Networks*
- **Working Title (Completed Baseline Benchmark):** *A Reproducible Evaluation of Unsupervised Graph Anomaly Detection Methods on Large-Scale Attributed Networks*
- **Future Cybersecurity Platform:** `GraphSentinel` *(planned — network-flow processing, threat classification, risk scoring, dashboard, and alerting modules are NOT implemented in this repository)*

## Naming Mapping

| Historical Term | Official Term | Notes |
|---|---|---|
| `GTAE-Pattern-V2` | `MoGTAE-v2` | Preserved verbatim in historical Dec 26–28 logs and archived manifests |
| `CoLA_GPU` | `CoLA` (`baselines/cola/`) | Original `TrustAGI-Lab/CoLA` executed on RTX 4050 GPU |
| `ANIMATE_GPU_Track1` | `ANIMATE` (`baselines/animate/`) | Original `hujingtao/ANIMATE` executed on RTX 4050 GPU |
| `GCN_AnomalyDetection_pytorch` | `DOMINANT` (`baselines/dominant/`) | Original Ding et al. (SDM 2019) implementation |
| `my working (1)` | `MoGTAE` | Consolidated GitHub-ready research repository |

## Current Release Status

- **Completed:** 7 baseline models (`GADAM`, `GRADATE`, `NLGAD`, `VGOD`, `DOMINANT`, `CoLA`, `ANIMATE`), 2 tracks, 8 datasets, **44 executed model–dataset cells**, **290 verified per-seed runs**, full SHA-256 provenance, 27 publication figures, and Springer LaTeX manuscript packages.
- **Pending:** Proposed `MoGTAE-v2` model implementation, verified evaluation runs, and Hugging Face model weight release.
