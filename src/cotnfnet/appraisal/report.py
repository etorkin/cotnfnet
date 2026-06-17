"""Evaluation report across the three endpoints.

Ref: Sec. 4.5, Table 2 (onset / severity / decline metrics).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader

from cotnfnet.appraisal.infer import collect
from cotnfnet.collation.binary import BinaryReport, binary_report
from cotnfnet.collation.ordinal import OrdinalReport, ordinal_report
from cotnfnet.collation.regression import RegressionReport, regression_report
from cotnfnet.folios.collate import Sample
from cotnfnet.network import CotNfnet


@dataclass
class EvaluationReport:
    onset: BinaryReport
    severity: OrdinalReport
    decline: RegressionReport

    def as_dict(self) -> dict[str, float | list[float]]:
        return {
            "onset_auc": self.onset.auc,
            "onset_sensitivity": self.onset.sensitivity,
            "onset_specificity": self.onset.specificity,
            "onset_f1": self.onset.f1,
            "severity_macro_auc": self.severity.macro_auc,
            "severity_kappa_w": self.severity.kappa_w,
            "severity_macro_f1": self.severity.macro_f1,
            "severity_per_class": self.severity.per_class_sensitivity,
            "decline_rmse": self.decline.rmse,
            "decline_mae": self.decline.mae,
            "decline_rho": self.decline.rho,
        }


def evaluate(
    model: CotNfnet, loader: DataLoader[Sample], device: torch.device, severity_classes: int = 4
) -> EvaluationReport:
    data = collect(model, loader, device)
    return EvaluationReport(
        onset=binary_report(data.onset_prob, data.onset_label),
        severity=ordinal_report(data.severity_prob, data.severity_label, severity_classes),
        decline=regression_report(data.decline_pred, data.decline_label),
    )
