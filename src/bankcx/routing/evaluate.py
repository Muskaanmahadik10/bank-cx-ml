"""Metrics shared by every router: macro-F1, confusion pairs, and the human hand-off threshold."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from bankcx.routing.queues import queue_for


def classification_summary(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    q_true = np.array([queue_for(i) for i in y_true])
    q_pred = np.array([queue_for(i) for i in y_pred])
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "queue_accuracy": float(accuracy_score(q_true, q_pred)),
    }


def coverage_curve(confidence, correct, thresholds=None) -> pd.DataFrame:
    """For each threshold t: share of queries handled automatically (conf >= t) and their accuracy."""
    confidence, correct = np.asarray(confidence, float), np.asarray(correct, bool)
    if thresholds is None:
        thresholds = np.round(np.arange(0.0, 1.0001, 0.01), 2)
    rows = []
    for t in thresholds:
        keep = confidence >= t
        cov = keep.mean()
        acc = correct[keep].mean() if keep.any() else np.nan
        rows.append({"threshold": float(t), "coverage": float(cov), "accuracy": float(acc)})
    return pd.DataFrame(rows)


def pick_threshold(confidence, correct, target_accuracy: float) -> float:
    """Lowest threshold whose automated slice reaches the target accuracy (= highest coverage).

    Choose this on held-out-from-test data (out-of-fold or validation predictions), never on test.
    """
    curve = coverage_curve(confidence, correct, np.round(np.arange(0.0, 1.0001, 0.005), 3))
    ok = curve[(curve.accuracy >= target_accuracy) & (curve.coverage > 0)]
    if ok.empty:
        return 1.0
    return float(ok.threshold.min())


def at_threshold(confidence, correct, threshold: float) -> dict:
    confidence, correct = np.asarray(confidence, float), np.asarray(correct, bool)
    keep = confidence >= threshold
    return {
        "threshold": float(threshold),
        "coverage": float(keep.mean()),
        "automated_accuracy": float(correct[keep].mean()) if keep.any() else float("nan"),
        "handoff_share": float(1 - keep.mean()),
        "accuracy_of_handed_off": float(correct[~keep].mean()) if (~keep).any() else float("nan"),
    }


def top_confusions(y_true, y_pred, k: int = 15) -> pd.DataFrame:
    """Most frequent (true -> predicted) error pairs."""
    pairs = Counter((t, p) for t, p in zip(y_true, y_pred, strict=True) if t != p)
    support = Counter(y_true)
    rows = [
        {"true_intent": t, "predicted_intent": p, "count": c, "share_of_true_class": c / support[t]}
        for (t, p), c in pairs.most_common(k)
    ]
    return pd.DataFrame(rows)


def per_class_f1(y_true, y_pred) -> pd.DataFrame:
    labels = sorted(set(y_true))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return (
        pd.DataFrame({"intent": labels, "precision": p, "recall": r, "f1": f, "support": s})
        .sort_values("f1")
        .reset_index(drop=True)
    )
