"""Probe metrics of Appendix E, computed from saved logits.

Scores are probe logits. AUROC uses midranks and AP the precision at each distinct threshold,
so both equal their scikit-learn definitions, ties included.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def auroc(y: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Column-wise AUROC; NaN for a column without both classes."""
    y = y.astype(bool)
    pos = y.sum(0).astype(np.float64)
    pairs = pos * (len(y) - pos)
    u = (rankdata(s, axis=0) * y).sum(0) - pos * (pos + 1) / 2
    return np.where(pairs > 0, u / np.maximum(pairs, 1), np.nan)


def average_precision(y: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Column-wise average precision; NaN for a column without positives."""
    order = np.argsort(-s, axis=0, kind="mergesort")
    ss, ys = np.take_along_axis(s, order, 0), np.take_along_axis(y.astype(np.float64), order, 0)
    end = np.where(
        np.append(ss[:-1] != ss[1:], np.ones((1, ss.shape[1]), bool), 0),
        np.arange(len(ss))[:, None],
        len(ss),
    )
    end = np.flip(np.minimum.accumulate(np.flip(end, 0), 0), 0)  # last row of each tied block
    precision = np.take_along_axis(np.cumsum(ys, 0), end, 0) / (end + 1)
    pos = ys.sum(0)
    return np.where(pos > 0, (precision * ys).sum(0) / np.maximum(pos, 1), np.nan)


def f1(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Column-wise F1, zero for a column without true or predicted positives."""
    y, pred = y.astype(bool), pred.astype(bool)
    tp, wrong = (y & pred).sum(0), (y != pred).sum(0)
    return np.where(2 * tp + wrong > 0, 2 * tp / np.maximum(2 * tp + wrong, 1), 0.0)


def macro_recall(y: np.ndarray, hit: np.ndarray) -> float:
    """Recall averaged over the classes present in ``y``."""
    return float(np.mean([hit[y == c].mean() for c in np.unique(y)]))


def score(form: str, y: np.ndarray, s: np.ndarray) -> dict[str, float]:
    """Test metrics of one probe; ``s`` holds logits, or predictions for regression."""
    if form == "multi_label_cls":
        p, yb = sigmoid(s), y.astype(bool)
        pred, ev = p >= 0.5, yb.any(0) & ~yb.all(0)  # evaluable: both classes among the rows
        out = {
            "macro_auroc": np.mean(auroc(y[:, ev], p[:, ev])),
            "macro_ap": np.mean(average_precision(y[:, ev], p[:, ev])),
            "f1_macro_at_0.5_all_labels": np.mean(f1(y, pred)),
            "exact_match": np.mean((pred == yb).all(1)),
            "hamming_acc": np.mean(pred == yb),
        }
    elif form == "binary_cls":
        p, yb = sigmoid(s.reshape(-1, 1)), y.reshape(-1, 1) > 0.5
        out = {
            "auroc": auroc(yb, p)[0],
            "ap": average_precision(yb, p)[0],
            "acc": np.mean((p >= 0.5) == yb),
            "f1_at_0.5": f1(yb, p >= 0.5)[0],
        }
    elif form == "multi_cls":
        y, p = y.astype(int), softmax(s)
        pred, eye = p.argmax(1), np.eye(p.shape[1])
        top3 = (np.argsort(-p, 1, kind="stable")[:, :3] == y[:, None]).any(1)
        seen = (eye[y] + eye[pred]).sum(0) > 0
        out = {
            "top1": np.mean(pred == y),
            "macro_recall": macro_recall(y, pred == y),
            "macro_recall_top3": macro_recall(y, top3),
            "macro_f1": np.mean(f1(eye[y], eye[pred])[seen]),
            "macro_ovr_auroc": np.nanmean(auroc(eye[y], p)),
        }
    else:
        y, s = y.reshape(len(y), -1), s.reshape(len(s), -1)
        r2 = 1 - ((y - s) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
        out = {"r2": np.mean(r2), "mse": np.mean((y - s) ** 2), "mae": np.mean(np.abs(y - s))}
    return {k: float(v) for k, v in out.items()}
