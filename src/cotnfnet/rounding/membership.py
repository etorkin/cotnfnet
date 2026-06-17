"""Gaussian fuzzification.

Ref: Sec. 3.4, Eq. (6): mu_{m,k}(h_m) = exp(-(h_m - c_{m,k})^2 / (2 sigma_{m,k}^2)),
with learnable centers c and widths sigma.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class GaussianMembership(nn.Module):
    def __init__(self, input_groups: int, fuzzy_sets: int) -> None:
        super().__init__()
        spread = torch.linspace(-1.0, 1.0, fuzzy_sets)
        self.centers = nn.Parameter(spread.unsqueeze(0).repeat(input_groups, 1).clone())
        self.raw_sigma = nn.Parameter(torch.zeros(input_groups, fuzzy_sets))

    def widths(self) -> torch.Tensor:
        return F.softplus(self.raw_sigma) + 1e-3

    def forward(self, group_values: torch.Tensor) -> torch.Tensor:
        h = group_values.unsqueeze(-1)
        sigma = self.widths().unsqueeze(0)
        centers = self.centers.unsqueeze(0)
        return torch.exp(-((h - centers) ** 2) / (2.0 * sigma**2))
