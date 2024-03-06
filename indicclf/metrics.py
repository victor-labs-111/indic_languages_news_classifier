"""Macro-F1 computed from class counts.

Missing-class policy:
  * macro-F1 averages over every class that has support in the evaluation set
  * a class with test support that the model never predicts gets precision 0,
    hence F1 0 (this includes classes absent from a small training sample)
  * a predicted label with no test support counts as a false positive for the
    true class's row but is not averaged in as its own class
"""
import numpy as np


def class_counts(y_true, y_pred, labels):
    """per-class tp, fp, fn, support for each label in `labels`"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    out = {}
    for l in labels:
        t = y_true == l
        p = y_pred == l
        out[l] = {
            "tp": int(np.sum(t & p)),
            "fp": int(np.sum(~t & p)),
            "fn": int(np.sum(t & ~p)),
            "support": int(np.sum(t)),
        }
    return out


def f1_from_counts(c):
    denom = 2 * c["tp"] + c["fp"] + c["fn"]
    return 0.0 if denom == 0 else 2 * c["tp"] / denom


def macro_f1(y_true, y_pred):
    labels = sorted(set(y_true))
    counts = class_counts(y_true, y_pred, labels)
    return float(np.mean([f1_from_counts(counts[l]) for l in labels])), counts
