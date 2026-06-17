"""Binary onset metrics.

Ref: Sec. 4.3 (sensitivity, specificity, F1, AUC).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


def roc_auc(scores: NDArray[np.float64], labels: NDArray[np.float64]) -> float:
    pos = labels > 0.5
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = scores.argsort()
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    _resolve_ties(scores, ranks)
    rank_sum = ranks[pos].sum()
    return float((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _resolve_ties(scores: NDArray[np.float64], ranks: NDArray[np.float64]) -> None:
    order = scores.argsort()
    sorted_scores = scores[order]
    start = 0
    for i in range(1, len(sorted_scores) + 1):
        if i == len(sorted_scores) or sorted_scores[i] != sorted_scores[start]:
            if i - start > 1:
                avg = ranks[order[start:i]].mean()
                ranks[order[start:i]] = avg
            start = i


@dataclass
class BinaryReport:
    auc: float
    sensitivity: float
    specificity: float
    f1: float


def binary_report(
    scores: NDArray[np.float64], labels: NDArray[np.float64], threshold: float = 0.5
) -> BinaryReport:
    predicted = scores >= threshold
    positive = labels > 0.5
    tp = float((predicted & positive).sum())
    tn = float((~predicted & ~positive).sum())
    fp = float((predicted & ~positive).sum())
    fn = float((~predicted & positive).sum())
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (
        2 * precision * sensitivity / (precision + sensitivity)
        if (precision + sensitivity) > 0
        else 0.0
    )
    return BinaryReport(roc_auc(scores, labels), sensitivity, specificity, f1)
