"""Spirometric sequence pathway.

Ref: Sec. 3.3, Eq. (3)-(4): BiGRU with additive temporal attention pooling.
"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn

from cotnfnet.quires.configtypes import ModelConfig
from cotnfnet.quires.tensorutil import masked_softmax


class TemporalAttention(nn.Module):
    def __init__(self, feature_dim: int, attention_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(feature_dim, attention_dim)
        self.context = nn.Linear(attention_dim, 1, bias=False)

    def forward(self, sequence: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = self.context(torch.tanh(self.proj(sequence))).squeeze(-1)
        weights = masked_softmax(scores, mask, dim=1).unsqueeze(-1)
        return (weights * sequence).sum(dim=1)


class SequencePath(nn.Module):
    def __init__(self, cfg: ModelConfig, input_dim: int = 1) -> None:
        super().__init__()
        hidden = cfg.sequence.gru_hidden
        self.gru = nn.GRU(input_dim, hidden, batch_first=True, bidirectional=True)
        self.attention = TemporalAttention(2 * hidden, cfg.sequence.attention_dim)

    def forward(self, sequence: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        encoded, _ = self.gru(sequence)
        return cast(torch.Tensor, self.attention(encoded, mask))
