"""A single TSK inference stage.

Ref: Sec. 3.4, Eq. (9): r_k = sum_r w_r z_r / sum_r w_r over the active rule set,
with a learnable fuzzy grouping of the carried input into M_k group values.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from cotnfnet.quires.configtypes import StageSpec
from cotnfnet.rounding.membership import GaussianMembership
from cotnfnet.rounding.rules import TskConsequent, rule_strength


@dataclass
class StageOutput:
    vector: torch.Tensor
    firing: torch.Tensor
    score: torch.Tensor


def _sample_antecedents(spec: StageSpec, seed: int) -> torch.Tensor:
    grid = spec.fuzzy_sets**spec.input_groups
    count = min(spec.max_rules, grid)
    rng = np.random.default_rng(seed)
    codes = rng.choice(grid, size=count, replace=False)
    table = np.zeros((count, spec.input_groups), dtype=np.int64)
    for r, code in enumerate(codes):
        value = int(code)
        for m in range(spec.input_groups):
            table[r, m] = value % spec.fuzzy_sets
            value //= spec.fuzzy_sets
    return torch.from_numpy(table)


class FuzzyStage(nn.Module):
    antecedents: torch.Tensor
    rule_mask: torch.Tensor

    def __init__(self, in_dim: int, out_dim: int, spec: StageSpec, seed: int) -> None:
        super().__init__()
        self.spec = spec
        self.grouping = nn.Linear(in_dim, spec.input_groups)
        self.membership = GaussianMembership(spec.input_groups, spec.fuzzy_sets)
        antecedents = _sample_antecedents(spec, seed)
        self.register_buffer("antecedents", antecedents)
        self.register_buffer("rule_mask", torch.ones(antecedents.shape[0]))
        self.consequent = TskConsequent(antecedents.shape[0], out_dim, in_dim)
        self.readout = nn.Linear(out_dim, 1)

    @property
    def num_rules(self) -> int:
        return int(self.antecedents.shape[0])

    def forward(self, x: torch.Tensor) -> StageOutput:
        groups = torch.tanh(self.grouping(x))
        memberships = self.membership(groups)
        firing = rule_strength(memberships, self.antecedents) * self.rule_mask.unsqueeze(0)
        consequents = self.consequent(x)
        weights = firing.unsqueeze(-1)
        denom = firing.sum(dim=1, keepdim=True).clamp_min(1e-9).unsqueeze(-1)
        vector = (weights * consequents).sum(dim=1, keepdim=False) / denom.squeeze(1)
        score = torch.sigmoid(self.readout(vector)).squeeze(-1)
        return StageOutput(vector=vector, firing=firing, score=score)

    @torch.no_grad()
    def prune(self, mean_firing: torch.Tensor, threshold: float) -> int:
        keep = (mean_firing >= threshold).to(self.rule_mask.dtype)
        self.rule_mask.mul_(keep)
        return int(self.rule_mask.sum().item())
