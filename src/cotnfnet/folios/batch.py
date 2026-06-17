from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Batch:
    static: torch.Tensor
    sequence: torch.Tensor
    mask: torch.Tensor
    onset: torch.Tensor
    severity: torch.Tensor
    decline: torch.Tensor

    def to(self, device: torch.device) -> Batch:
        return Batch(
            static=self.static.to(device),
            sequence=self.sequence.to(device),
            mask=self.mask.to(device),
            onset=self.onset.to(device),
            severity=self.severity.to(device),
            decline=self.decline.to(device),
        )

    def __len__(self) -> int:
        return int(self.static.shape[0])
