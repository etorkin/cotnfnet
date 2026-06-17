"""Composite training objective.

Ref: Sec. 3.6, Eq. (14): L = BCE(onset) + lambda_1 * ordinalCE(severity)
+ lambda_2 * Huber(decline) + L_sparse. Severity uses ordinal label smoothing.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from cotnfnet.folios.batch import Batch
from cotnfnet.gilding.sparsity import firing_l1
from cotnfnet.quires.configtypes import TrainConfig
from cotnfnet.tooling.heads import Prediction


@dataclass
class LossOutput:
    total: torch.Tensor
    onset: torch.Tensor
    severity: torch.Tensor
    decline: torch.Tensor
    sparsity: torch.Tensor


def ordinal_soft_targets(targets: torch.Tensor, num_classes: int, smoothing: float) -> torch.Tensor:
    classes = torch.arange(num_classes, device=targets.device).float()
    distance = (classes.unsqueeze(0) - targets.unsqueeze(1).float()).abs()
    kernel = torch.exp(-distance)
    kernel = kernel / kernel.sum(dim=1, keepdim=True)
    onehot = F.one_hot(targets, num_classes).float()
    return (1.0 - smoothing) * onehot + smoothing * kernel


class CotNfnetLoss(nn.Module):
    def __init__(self, cfg: TrainConfig, severity_classes: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.severity_classes = severity_classes

    def forward(
        self, prediction: Prediction, batch: Batch, firings: list[torch.Tensor]
    ) -> LossOutput:
        onset = F.binary_cross_entropy_with_logits(prediction.onset_logit, batch.onset)

        targets = ordinal_soft_targets(
            batch.severity, self.severity_classes, self.cfg.label_smoothing
        )
        log_probs = F.log_softmax(prediction.severity_logits, dim=-1)
        severity = -(targets * log_probs).sum(dim=-1).mean()

        decline = F.huber_loss(prediction.decline, batch.decline, delta=self.cfg.huber_delta)

        sparsity = self.cfg.lambda_sparsity * firing_l1(firings)

        total = (
            onset
            + self.cfg.lambda_severity * severity
            + self.cfg.lambda_decline * decline
            + sparsity
        )
        return LossOutput(
            total=total, onset=onset, severity=severity, decline=decline, sparsity=sparsity
        )
