"""Computational-cost probe.

Ref: Sec. 3.7 and Table 7 (parameter count, fuzzy-module share, inference time per sample).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from cotnfnet.folios.batch import Batch
from cotnfnet.network import CotNfnet


@dataclass
class ComplexityReport:
    total_params: int
    fuzzy_params: int
    encoder_params: int
    inference_ms_per_sample: float


@torch.no_grad()
def measure(model: CotNfnet, batch: Batch, repeats: int = 50) -> ComplexityReport:
    model.eval()
    total = sum(p.numel() for p in model.parameters())
    fuzzy = sum(p.numel() for p in model.cascade.parameters())
    encoder = sum(p.numel() for p in model.encoder.parameters())
    for _ in range(3):
        model(batch)
    start = time.perf_counter()
    for _ in range(repeats):
        model(batch)
    elapsed = time.perf_counter() - start
    per_sample = 1000.0 * elapsed / (repeats * max(len(batch), 1))
    return ComplexityReport(total, fuzzy, encoder, per_sample)
