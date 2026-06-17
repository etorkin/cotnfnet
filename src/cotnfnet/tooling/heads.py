"""Multi-endpoint prediction head.

Ref: Sec. 3.5, Eq. (11)-(13): onset sigmoid, severity softmax over 4 ordinal classes,
decline linear, all over the concatenated stage outputs [r1 || r2 || r3].
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from cotnfnet.quires.configtypes import HeadSpec


@dataclass
class Prediction:
    onset_logit: torch.Tensor
    severity_logits: torch.Tensor
    decline: torch.Tensor

    def onset_prob(self) -> torch.Tensor:
        return torch.sigmoid(self.onset_logit)

    def severity_prob(self) -> torch.Tensor:
        return torch.softmax(self.severity_logits, dim=-1)


def _branch(in_dim: int, out_dim: int, multitask: bool) -> nn.Module:
    if multitask:
        return nn.Linear(in_dim, out_dim)
    return nn.Sequential(nn.Linear(in_dim, in_dim), nn.GELU(), nn.Linear(in_dim, out_dim))


class MultiEndpointHead(nn.Module):
    def __init__(self, in_dim: int, spec: HeadSpec) -> None:
        super().__init__()
        self.onset = _branch(in_dim, 1, spec.multitask)
        self.severity = _branch(in_dim, spec.severity_classes, spec.multitask)
        self.decline = _branch(in_dim, 1, spec.multitask)

    def forward(self, features: torch.Tensor) -> Prediction:
        return Prediction(
            onset_logit=self.onset(features).squeeze(-1),
            severity_logits=self.severity(features),
            decline=self.decline(features).squeeze(-1),
        )
