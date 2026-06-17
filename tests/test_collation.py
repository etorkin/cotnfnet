from __future__ import annotations

import numpy as np

from cotnfnet.collation import (
    binary_report,
    ordinal_report,
    paired_bootstrap_pvalue,
    regression_report,
    roc_auc,
)
from cotnfnet.collation.binary import roc_auc as auc


def test_auc_perfect_ranking() -> None:
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0.0, 0.0, 1.0, 1.0])
    assert abs(roc_auc(scores, labels) - 1.0) < 1e-9


def test_auc_reversed_ranking() -> None:
    scores = np.array([0.9, 0.8, 0.2, 0.1])
    labels = np.array([0.0, 0.0, 1.0, 1.0])
    assert abs(auc(scores, labels) - 0.0) < 1e-9


def test_binary_report_thresholding() -> None:
    scores = np.array([0.2, 0.4, 0.6, 0.8])
    labels = np.array([0.0, 0.0, 1.0, 1.0])
    report = binary_report(scores, labels, threshold=0.5)
    assert report.sensitivity == 1.0
    assert report.specificity == 1.0
    assert report.f1 == 1.0


def test_kappa_bounds_and_perfect() -> None:
    probs = np.eye(4)[np.array([0, 1, 2, 3, 0, 1, 2, 3])]
    labels = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    report = ordinal_report(probs, labels, num_classes=4)
    assert abs(report.kappa_w - 1.0) < 1e-9
    assert -1.0 <= report.kappa_w <= 1.0


def test_regression_perfect_correlation() -> None:
    target = np.array([-10.0, -20.0, -30.0, -40.0])
    report = regression_report(target.copy(), target)
    assert report.rmse == 0.0
    assert report.mae == 0.0
    assert abs(report.rho - 1.0) < 1e-9


def test_bootstrap_identical_models_not_significant() -> None:
    rng = np.random.default_rng(0)
    scores = rng.random(64)
    labels = (rng.random(64) > 0.5).astype(float)
    p = paired_bootstrap_pvalue(scores, scores, labels, auc, samples=200, seed=0)
    assert p > 0.5
