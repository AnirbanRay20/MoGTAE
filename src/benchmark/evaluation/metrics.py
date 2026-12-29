"""Unified post-hoc evaluation wrapper delegating strictly to scripts/evaluation/evaluate_metrics.py."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/evaluation"))
from evaluate_metrics import compute_all_metrics  # noqa: E402
from benchmark.datasets.loader import EvaluationLabels  # noqa: E402


def validate_scores(scores: np.ndarray, expected_nodes: int) -> dict[str, Any]:
    arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    n_nan = int(np.isnan(arr).sum())
    n_inf = int(np.isinf(arr).sum())
    return {
        "expected_nodes": int(expected_nodes),
        "scored_nodes": int(arr.shape[0]),
        "node_coverage_pct": 100.0 * (arr.shape[0] / expected_nodes) if expected_nodes else 0.0,
        "nan_count": n_nan,
        "inf_count": n_inf,
        "non_finite_scores": n_nan + n_inf,
        "valid": bool(arr.shape[0] == expected_nodes and (n_nan + n_inf) == 0),
    }


def evaluate_post_hoc(scores: np.ndarray, labels: EvaluationLabels, expected_nodes: int) -> dict[str, Any]:
    chk = validate_scores(scores, expected_nodes)
    if not chk["valid"]:
        raise ValueError(f"Invalid anomaly score vector: {chk}")
    m = compute_all_metrics(labels.y, scores, str_y=labels.str_y, attr_y=labels.attr_y, budget_frac=0.05)
    m["node_coverage_pct"] = chk["node_coverage_pct"]
    m["scored_nodes"] = chk["scored_nodes"]
    m["expected_nodes"] = chk["expected_nodes"]
    return m
