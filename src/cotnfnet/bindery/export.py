"""Tensor-in/tensor-out wrapper for ONNX export."""

from __future__ import annotations

import torch
from torch import nn

from cotnfnet.folios.batch import Batch
from cotnfnet.network import CotNfnet


class ExportWrapper(nn.Module):
    def __init__(self, model: CotNfnet) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, static: torch.Tensor, sequence: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zeros = static.new_zeros(static.shape[0])
        batch = Batch(
            static=static,
            sequence=sequence,
            mask=mask.bool(),
            onset=zeros,
            severity=zeros.long(),
            decline=zeros,
        )
        prediction, _ = self.model(batch)
        return prediction.onset_prob(), prediction.severity_prob(), prediction.decline


def export_model(model: CotNfnet, path: str, feat_dim: int, max_timepoints: int) -> None:
    wrapper = ExportWrapper(model).eval()
    static = torch.randn(2, feat_dim)
    sequence = torch.randn(2, max_timepoints, 1)
    mask = torch.ones(2, max_timepoints)
    torch.onnx.export(
        wrapper,
        (static, sequence, mask),
        path,
        input_names=["static", "sequence", "mask"],
        output_names=["onset_prob", "severity_prob", "decline"],
        dynamic_axes={
            "static": {0: "batch"},
            "sequence": {0: "batch", 1: "time"},
            "mask": {0: "batch", 1: "time"},
        },
        opset_version=17,
        dynamo=False,
    )
