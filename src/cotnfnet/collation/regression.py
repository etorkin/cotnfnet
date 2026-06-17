"""Continuous decline metrics.

Ref: Sec. 4.3 (RMSE, MAE, Pearson correlation rho).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


def rmse(pred: NDArray[np.float64], target: NDArray[np.float64]) -> float:
    return float(np.sqrt(np.mean((pred - target) ** 2)))


def mae(pred: NDArray[np.float64], target: NDArray[np.float64]) -> float:
    return float(np.mean(np.abs(pred - target)))


def pearson(pred: NDArray[np.float64], target: NDArray[np.float64]) -> float:
    p = pred - pred.mean()
    t = target - target.mean()
    denom = float(np.sqrt((p**2).sum() * (t**2).sum()))
    if denom == 0.0:
        return 0.0
    return float((p * t).sum() / denom)


@dataclass
class RegressionReport:
    rmse: float
    mae: float
    rho: float


def regression_report(pred: NDArray[np.float64], target: NDArray[np.float64]) -> RegressionReport:
    return RegressionReport(rmse(pred, target), mae(pred, target), pearson(pred, target))
