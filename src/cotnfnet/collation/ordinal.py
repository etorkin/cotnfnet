"""Ordinal severity metrics.

Ref: Sec. 4.3 (macro-AUC one-versus-rest, quadratic weighted kappa, macro-F1)
and Table 6 (per-class sensitivity S0-S3).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cotnfnet.collation.binary import roc_auc


def macro_auc(probs: NDArray[np.float64], labels: NDArray[np.int64], num_classes: int) -> float:
    values = []
    for c in range(num_classes):
        target = (labels == c).astype(np.float64)
        if target.sum() == 0 or target.sum() == len(target):
            continue
        values.append(roc_auc(probs[:, c], target))
    return float(np.mean(values)) if values else float("nan")


def quadratic_weighted_kappa(
    pred: NDArray[np.int64], labels: NDArray[np.int64], num_classes: int
) -> float:
    observed = np.zeros((num_classes, num_classes), dtype=np.float64)
    for p, t in zip(pred, labels, strict=True):
        observed[t, p] += 1.0
    weights = np.zeros((num_classes, num_classes), dtype=np.float64)
    for i in range(num_classes):
        for j in range(num_classes):
            weights[i, j] = ((i - j) ** 2) / ((num_classes - 1) ** 2)
    actual = observed.sum(axis=1)
    predicted = observed.sum(axis=0)
    expected = np.outer(actual, predicted) / observed.sum()
    denom = float((weights * expected).sum())
    if denom == 0.0:
        return 0.0
    return float(1.0 - (weights * observed).sum() / denom)


def macro_f1(pred: NDArray[np.int64], labels: NDArray[np.int64], num_classes: int) -> float:
    scores = []
    for c in range(num_classes):
        tp = float(((pred == c) & (labels == c)).sum())
        fp = float(((pred == c) & (labels != c)).sum())
        fn = float(((pred != c) & (labels == c)).sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        scores.append(f1)
    return float(np.mean(scores))


def per_class_sensitivity(
    pred: NDArray[np.int64], labels: NDArray[np.int64], num_classes: int
) -> list[float]:
    out = []
    for c in range(num_classes):
        positive = labels == c
        if positive.sum() == 0:
            out.append(float("nan"))
            continue
        out.append(float(((pred == c) & positive).sum() / positive.sum()))
    return out


@dataclass
class OrdinalReport:
    macro_auc: float
    kappa_w: float
    macro_f1: float
    per_class_sensitivity: list[float]


def ordinal_report(
    probs: NDArray[np.float64], labels: NDArray[np.int64], num_classes: int = 4
) -> OrdinalReport:
    pred = probs.argmax(axis=1).astype(np.int64)
    return OrdinalReport(
        macro_auc=macro_auc(probs, labels, num_classes),
        kappa_w=quadratic_weighted_kappa(pred, labels, num_classes),
        macro_f1=macro_f1(pred, labels, num_classes),
        per_class_sensitivity=per_class_sensitivity(pred, labels, num_classes),
    )
