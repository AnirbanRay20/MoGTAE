"""Unit tests for shared post-hoc evaluation metrics."""
import math
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/evaluation"))
from evaluate_metrics import compute_all_metrics  # noqa: E402


def test_perfect_ranking():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.4, 0.7, 0.8, 0.9, 1.0])
    m = compute_all_metrics(y, s)
    assert math.isclose(m["auroc"], 1.0, abs_tol=1e-6)
    assert math.isclose(m["auprc"], 1.0, abs_tol=1e-6)
    assert math.isclose(m["ap"], 1.0, abs_tol=1e-6)
    assert math.isclose(m["best_f1"], 1.0, abs_tol=1e-6)


def test_inverse_ranking():
    y = np.array([1, 1, 0, 0])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    m = compute_all_metrics(y, s)
    assert math.isclose(m["auroc"], 0.0, abs_tol=1e-6)


def test_operational_top5_tiebreak():
    y = np.zeros(100, dtype=np.int64)
    y[:5] = 1
    s = np.ones(100, dtype=np.float64)
    m = compute_all_metrics(y, s, budget_frac=0.05)
    assert m["op5_alert_count"] == 5
    assert math.isclose(m["op5_precision"], 1.0, abs_tol=1e-6)
    assert math.isclose(m["op5_recall"], 1.0, abs_tol=1e-6)
    assert math.isclose(m["op5_f1"], 1.0, abs_tol=1e-6)


def test_non_finite_score_flagging():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, np.nan, 0.8, np.inf])
    m = compute_all_metrics(y, s)
    assert m["non_finite_scores"] == 2
    assert math.isfinite(m["auroc"])
