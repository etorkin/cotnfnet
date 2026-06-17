"""Assembled CoT-NFNet.

Ref: Sec. 3.2, Eq. (1): h = E(x, s); (r1, r2, r3) = C(h); (y_ons, y_sev, y_dec) = P(r1, r2, r3).
"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn

from cotnfnet.folios.batch import Batch
from cotnfnet.quires.configtypes import ModelConfig
from cotnfnet.rounding.cascade import ChainOfThought
from cotnfnet.rounding.stage import StageOutput
from cotnfnet.sewing.fuse import Encoder
from cotnfnet.tooling.heads import MultiEndpointHead, Prediction


def _kaiming_init(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.kaiming_uniform_(module.weight, a=5**0.5)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class CotNfnet(nn.Module):
    def __init__(self, in_dim: int, cfg: ModelConfig, seed: int = 0, sequence_dim: int = 1) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = Encoder(in_dim, cfg, sequence_dim)
        self.cascade = ChainOfThought(cfg, seed)
        self.head = MultiEndpointHead(self.cascade.output_dim, cfg.heads)
        self.apply(_kaiming_init)

    def encode(self, batch: Batch) -> torch.Tensor:
        return cast(torch.Tensor, self.encoder(batch.static, batch.sequence, batch.mask))

    def forward(self, batch: Batch) -> tuple[Prediction, list[StageOutput]]:
        latent = self.encode(batch)
        stages, concat = self.cascade(latent)
        return self.head(concat), stages

    def firing_strengths(self, stages: list[StageOutput]) -> list[torch.Tensor]:
        return [stage.firing for stage in stages]
