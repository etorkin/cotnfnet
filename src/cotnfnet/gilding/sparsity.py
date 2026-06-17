"""L1 firing-strength penalty.

Ref: Sec. 3.4, Eq. (10): L_sparse = lambda_s * sum_k sum_r ||w_r^{(k)}||_1.
"""

from __future__ import annotations

import torch


def firing_l1(firings: list[torch.Tensor]) -> torch.Tensor:
    if not firings:
        return torch.zeros((), device="cpu")
    total = firings[0].new_zeros(())
    for firing in firings:
        total = total + firing.abs().mean(dim=0).sum()
    return total
