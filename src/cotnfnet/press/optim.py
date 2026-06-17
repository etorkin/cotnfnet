"""Optimizer factory.

Ref: Sec. 4.4, Alg. 1 L8 (AdamW, learning rate 3e-4, weight decay 1e-4).
"""

from __future__ import annotations

import torch
from torch import nn

from cotnfnet.quires.configtypes import TrainConfig


def build_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    if cfg.optimizer != "adamw":
        raise ValueError(f"unsupported optimizer {cfg.optimizer}")
    return torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
