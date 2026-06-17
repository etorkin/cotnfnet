"""Simulated missingness with mean imputation.

Ref: Sec. 4.13, Table 11 (MCAR at 10/20/30% with mean imputation).
"""

from __future__ import annotations

import numpy as np
import torch

from cotnfnet.folios.collate import Sample


def apply_mcar(samples: list[Sample], rate: float, seed: int) -> list[Sample]:
    if rate <= 0.0:
        return samples
    rng = np.random.default_rng(seed)
    stacked = torch.stack([s["static"] for s in samples]).numpy()
    feat_mean = stacked.mean(axis=0)

    out: list[Sample] = []
    for sample in samples:
        static = sample["static"].clone().numpy()
        drop = rng.random(static.shape[0]) < rate
        static[drop] = feat_mean[drop]
        out.append(
            Sample(
                static=torch.from_numpy(static),
                sequence=sample["sequence"],
                length=sample["length"],
                onset=sample["onset"],
                severity=sample["severity"],
                decline=sample["decline"],
            )
        )
    return out
