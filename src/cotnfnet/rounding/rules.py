"""Rule firing strengths and first-order TSK consequents.

Ref: Sec. 3.4, Eq. (7) firing strength w_r = prod_m mu_{m,pi_r(m)},
Eq. (8) consequent z_r = p_r^T h0 + q_r.
"""

from __future__ import annotations

import torch
from torch import nn


def rule_strength(memberships: torch.Tensor, antecedents: torch.Tensor) -> torch.Tensor:
    groups = antecedents.shape[1]
    per_group = []
    for m in range(groups):
        selected = memberships[:, m, :].index_select(1, antecedents[:, m])
        per_group.append(selected)
    stacked = torch.stack(per_group, dim=1)
    return stacked.prod(dim=1)


class TskConsequent(nn.Module):
    def __init__(self, num_rules: int, out_dim: int, in_dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_rules, out_dim, in_dim))
        self.bias = nn.Parameter(torch.zeros(num_rules, out_dim))
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.einsum("rdi,bi->brd", self.weight, x) + self.bias
