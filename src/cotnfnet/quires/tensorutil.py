from __future__ import annotations

import torch


def masked_softmax(scores: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    neg = torch.finfo(scores.dtype).min
    filled = scores.masked_fill(~mask, neg)
    weights = torch.softmax(filled, dim=dim)
    return weights * mask.to(weights.dtype)


def safe_normalize(values: torch.Tensor, weights: torch.Tensor, dim: int) -> torch.Tensor:
    denom = weights.sum(dim=dim, keepdim=True).clamp_min(1e-9)
    return (values * weights).sum(dim=dim, keepdim=True) / denom
