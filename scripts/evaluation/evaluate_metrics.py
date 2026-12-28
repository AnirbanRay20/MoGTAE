"""
Shared, deterministic evaluation metrics module for all Graph Anomaly Detection models.

Metrics computed (strictly post-hoc against ground-truth labels; labels NEVER used during
training or threshold selection):
  1. AUROC (Area Under the ROC Curve)
  2. AUPRC (Area Under the Precision-Recall Curve via trapezoidal rule on precision_recall_curve)
  3. Average Precision (AP, sklearn.metrics.average_precision_score)
  4. Best F1-score (max F1 over PR-curve thresholds; reported with its P, R, threshold as an oracle upper bound)
  5. Operational Top-5% Alert Budget (label-free budget):
     - Rank nodes descending by anomaly score with deterministic tie-breaking (stable sort by (-score, node_id))
     - Flag top k = max(1, int(round(0.05 * N))) nodes as alerts
     - Compute Precision@5%, Recall@5%, F1@5% against ground-truth labels post-hoc
     - Record actual alert count k
  6. Sub-type AUROCs (when structural / contextual labels are separately available):
     - str_auroc (structural anomaly vs normal)
     - attr_auroc (contextual/attribute anomaly vs normal)
  7. Recall@K (where K = number of true anomalies, matching GADAM's reporting convention)
"""
import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    auc,
    roc_curve,
)


def compute_all_metrics(y_true, scores, str_y=None, attr_y=None, budget_frac=0.05):
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    assert y_true.shape == scores.shape, f"Shape mismatch: {y_true.shape} vs {scores.shape}"

    n = len(y_true)
    n_pos = int(np.sum(y_true))

    # Handle NaN/Inf cleanly and flag them if present
    non_finite = int(np.sum(~np.isfinite(scores)))
    if non_finite > 0:
        finite_mask = np.isfinite(scores)
        fill_val = np.nanmedian(scores[finite_mask]) if np.any(finite_mask) else 0.0
        scores = np.where(finite_mask, scores, fill_val)

    if n_pos == 0 or n_pos == n:
        return {
            "n_nodes": n,
            "n_anomalies": n_pos,
            "anomaly_rate": float(n_pos / n) if n else 0.0,
            "non_finite_scores": non_finite,
            "auroc": None,
            "auprc": None,
            "ap": None,
            "best_f1": None,
            "best_f1_precision": None,
            "best_f1_recall": None,
            "best_f1_threshold": None,
            "op5_alert_count": None,
            "op5_precision": None,
            "op5_recall": None,
            "op5_f1": None,
            "recall_at_k": None,
            "str_auroc": None,
            "attr_auroc": None,
        }

    # 1. AUROC
    auroc = float(roc_auc_score(y_true, scores))

    # 2. AP (sklearn step-wise average precision)
    ap = float(average_precision_score(y_true, scores))

    # 3. AUPRC (trapezoidal area under P-R curve)
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    auprc = float(auc(recall, precision))

    # 4. Best F1 across PR curve thresholds
    denom = precision + recall
    f1s = np.divide(2.0 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)
    best_idx = int(np.argmax(f1s))
    best_f1 = float(f1s[best_idx])
    best_p = float(precision[best_idx])
    best_r = float(recall[best_idx])
    best_thr = float(thresholds[min(best_idx, len(thresholds) - 1)]) if len(thresholds) > 0 else float(scores.max())

    # 5. Label-free operational top-5% alert budget (deterministic tie-breaking: (-score, node_id))
    k_budget = max(1, int(round(budget_frac * n)))
    node_ids = np.arange(n, dtype=np.int64)
    order = np.lexsort((node_ids, -scores))  # ascending node_id breaks ties for descending score
    alert_idx = order[:k_budget]
    tp_op = int(np.sum(y_true[alert_idx]))
    op_p = float(tp_op / k_budget)
    op_r = float(tp_op / n_pos)
    op_f1 = float((2.0 * op_p * op_r) / (op_p + op_r)) if (op_p + op_r) > 0 else 0.0

    # 6. Recall@K (K = true anomaly count)
    k_true = max(1, n_pos)
    topk_true_idx = order[:k_true]
    recall_at_k = float(np.sum(y_true[topk_true_idx]) / n_pos)

    # 7. Sub-type AUROCs
    str_auroc = None
    attr_auroc = None
    if str_y is not None:
        str_y = np.asarray(str_y, dtype=np.int64).reshape(-1)
        if np.sum(str_y) > 0 and np.sum(str_y) < n:
            str_auroc = float(roc_auc_score(str_y, scores))
    if attr_y is not None:
        attr_y = np.asarray(attr_y, dtype=np.int64).reshape(-1)
        if np.sum(attr_y) > 0 and np.sum(attr_y) < n:
            attr_auroc = float(roc_auc_score(attr_y, scores))

    return {
        "n_nodes": n,
        "n_anomalies": n_pos,
        "anomaly_rate": round(float(n_pos / n), 6),
        "non_finite_scores": non_finite,
        "auroc": auroc,
        "auprc": auprc,
        "ap": ap,
        "best_f1": best_f1,
        "best_f1_precision": best_p,
        "best_f1_recall": best_r,
        "best_f1_threshold": best_thr,
        "op5_alert_count": k_budget,
        "op5_precision": op_p,
        "op5_recall": op_r,
        "op5_f1": op_f1,
        "recall_at_k": recall_at_k,
        "str_auroc": str_auroc,
        "attr_auroc": attr_auroc,
    }


def save_curve_data(y_true, scores, out_npz_path):
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    finite_mask = np.isfinite(scores)
    if not np.all(finite_mask):
        fill_val = np.nanmedian(scores[finite_mask]) if np.any(finite_mask) else 0.0
        scores = np.where(finite_mask, scores, fill_val)
    fpr, tpr, _ = roc_curve(y_true, scores)
    precision, recall, _ = precision_recall_curve(y_true, scores)
    # Downsample curves slightly if huge (>10k points) for compact plotting storage
    def downsample(a, b, max_pts=2000):
        if len(a) <= max_pts:
            return a, b
        idx = np.linspace(0, len(a) - 1, max_pts, dtype=np.int64)
        return a[idx], b[idx]
    fpr, tpr = downsample(fpr, tpr)
    recall, precision = downsample(recall, precision)
    np.savez_compressed(out_npz_path, fpr=fpr, tpr=tpr, recall=recall, precision=precision)
