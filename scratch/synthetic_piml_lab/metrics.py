"""Small dependency-free metrics for regression and binary detection."""
from __future__ import annotations
import numpy as np


def regression_metrics(y_true, y_pred) -> dict:
    truth = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if truth.shape != pred.shape:
        raise ValueError("y_true and y_pred must have identical shapes")
    valid = np.isfinite(truth) & np.isfinite(pred)
    if not valid.any():
        raise ValueError("no finite paired observations")
    truth, pred = truth[valid], pred[valid]
    error = pred - truth
    ss_tot = np.sum((truth - truth.mean()) ** 2)
    r2 = None if ss_tot <= 1e-15 else float(1.0 - np.sum(error ** 2) / ss_tot)
    return {
        "n": int(truth.size),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mae": float(np.mean(np.abs(error))),
        "bias": float(np.mean(error)),
        "r2": r2,
    }


def average_precision(y_true, scores):
    """Threshold-grouped average precision; returns None when positives are absent."""
    y = np.asarray(y_true).astype(bool).ravel()
    s = np.asarray(scores, dtype=float).ravel()
    if y.shape != s.shape:
        raise ValueError("y_true and scores must have identical shapes")
    valid = np.isfinite(s)
    y, s = y[valid], s[valid]
    positives = int(y.sum())
    if positives == 0:
        return None
    thresholds = np.unique(s)[::-1]
    recalls, precisions = [], []
    for threshold in thresholds:
        predicted = s >= threshold
        tp = int(np.sum(predicted & y))
        fp = int(np.sum(predicted & ~y))
        recalls.append(tp / positives)
        precisions.append(tp / max(tp + fp, 1))
    recall = np.asarray(recalls)
    precision = np.asarray(precisions)
    increments = np.diff(np.concatenate(([0.0], recall)))
    return float(np.sum(increments * precision))


def binary_metrics(y_true, scores, threshold: float = 0.5) -> dict:
    y = np.asarray(y_true).astype(bool).ravel()
    s = np.asarray(scores, dtype=float).ravel()
    if y.shape != s.shape:
        raise ValueError("y_true and scores must have identical shapes")
    valid = np.isfinite(s)
    y, s = y[valid], s[valid]
    pred = s >= threshold
    tp = int(np.sum(pred & y)); fp = int(np.sum(pred & ~y))
    fn = int(np.sum(~pred & y)); tn = int(np.sum(~pred & ~y))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-15)
    fpr = fp / max(fp + tn, 1)
    return {"n": int(y.size), "precision": precision, "recall": recall,
            "f1": f1, "fpr": fpr, "auprc": average_precision(y, s)}
