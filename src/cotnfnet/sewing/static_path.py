"""Static feature pathway.

Ref: Sec. 3.3, Eq. (2).
"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn

from cotnfnet.quires.configtypes import ModelConfig


class StaticEncoder(nn.Module):
    def __init__(self, in_dim: int, cfg: ModelConfig) -> None:
        super().__init__()
        hidden = cfg.static.hidden_dim
        latent = cfg.latent_dim
        self.fc1 = nn.Linear(in_dim, hidden)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.fc3 = nn.Linear(hidden, latent)
        self.bn3 = nn.BatchNorm1d(latent)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.fc1(x)))
        h = self.act(self.bn2(self.fc2(h)))
        return cast(torch.Tensor, self.act(self.bn3(self.fc3(h))))
