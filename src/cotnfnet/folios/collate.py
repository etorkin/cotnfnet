"""Variable-length spirometry collation.

Ref: Sec. 3.1 (s_i is a variable-length longitudinal series).
"""

from __future__ import annotations

from typing import TypedDict

import torch

from cotnfnet.folios.batch import Batch


class Sample(TypedDict):
    static: torch.Tensor
    sequence: torch.Tensor
    length: int
    onset: float
    severity: int
    decline: float


def collate_workers(samples: list[Sample]) -> Batch:
    batch_size = len(samples)
    feat_dim = int(samples[0]["static"].shape[0])
    seq_dim = int(samples[0]["sequence"].shape[1])
    max_len = max(int(s["length"]) for s in samples)

    static = torch.zeros(batch_size, feat_dim)
    sequence = torch.zeros(batch_size, max_len, seq_dim)
    mask = torch.zeros(batch_size, max_len, dtype=torch.bool)
    onset = torch.zeros(batch_size)
    severity = torch.zeros(batch_size, dtype=torch.long)
    decline = torch.zeros(batch_size)

    for i, sample in enumerate(samples):
        length = int(sample["length"])
        static[i] = sample["static"]
        sequence[i, :length] = sample["sequence"][:length]
        mask[i, :length] = True
        onset[i] = sample["onset"]
        severity[i] = sample["severity"]
        decline[i] = sample["decline"]

    return Batch(static, sequence, mask, onset, severity, decline)
