"""Static/sequence fusion.

Ref: Sec. 3.3, Eq. (5).
"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn

from cotnfnet.quires.configtypes import ModelConfig
from cotnfnet.sewing.sequence_path import SequencePath
from cotnfnet.sewing.static_path import StaticEncoder


class Encoder(nn.Module):
    def __init__(self, in_dim: int, cfg: ModelConfig, sequence_dim: int = 1) -> None:
        super().__init__()
        self.use_sequence = cfg.use_sequence
        self.static_path = StaticEncoder(in_dim, cfg)
        latent = cfg.latent_dim
        if self.use_sequence:
            self.sequence_path: SequencePath | None = SequencePath(cfg, sequence_dim)
            self.project = nn.Linear(2 * latent, latent)
        else:
            self.sequence_path = None
            self.project = nn.Linear(latent, latent)

    def forward(
        self, static: torch.Tensor, sequence: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        h_static = self.static_path(static)
        if self.sequence_path is not None:
            h_seq = self.sequence_path(sequence, mask)
            fused = torch.cat([h_static, h_seq], dim=-1)
        else:
            fused = h_static
        return cast(torch.Tensor, self.project(fused))
