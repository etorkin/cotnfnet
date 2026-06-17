"""Paired bootstrap significance.

Ref: Sec. 4.3 (paired bootstrapping with 10,000 samples, alpha 0.05; Efron & Tibshirani 1993).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

MetricFn = Callable[[NDArray[np.float64], NDArray[np.float64]], float]


def paired_bootstrap_pvalue(
    score_a: NDArray[np.float64],
    score_b: NDArray[np.float64],
    labels: NDArray[np.float64],
    metric: MetricFn,
    samples: int = 10000,
    seed: int = 0,
) -> float:
    rng = np.random.default_rng(seed)
    n = len(labels)
    observed = metric(score_a, labels) - metric(score_b, labels)
    diffs = np.empty(samples, dtype=np.float64)
    for i in range(samples):
        idx = rng.integers(0, n, n)
        diffs[i] = metric(score_a[idx], labels[idx]) - metric(score_b[idx], labels[idx])
    centered = diffs - diffs.mean()
    extreme = float((np.abs(centered) >= abs(observed)).mean())
    return min(1.0, extreme)
