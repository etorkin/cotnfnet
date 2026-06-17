from __future__ import annotations

import torch

from cotnfnet.folios.batch import Batch
from cotnfnet.network import CotNfnet
from cotnfnet.quires.configtypes import RunConfig
from cotnfnet.quires.tensorutil import masked_softmax


def test_forward_shapes(model: CotNfnet, batch: Batch, cfg: RunConfig) -> None:
    prediction, stages = model(batch)
    n = len(batch)
    assert prediction.onset_logit.shape == (n,)
    assert prediction.severity_logits.shape == (n, cfg.model.heads.severity_classes)
    assert prediction.decline.shape == (n,)
    assert len(stages) == len(cfg.model.fuzzy_stages)


def test_head_ranges(model: CotNfnet, batch: Batch) -> None:
    prediction, _ = model(batch)
    prob = prediction.onset_prob()
    assert torch.all(prob > 0.0) and torch.all(prob < 1.0)
    severity = prediction.severity_prob()
    assert torch.allclose(severity.sum(dim=-1), torch.ones(len(batch)), atol=1e-5)


def test_masked_softmax_normalizes_over_valid() -> None:
    scores = torch.randn(4, 6)
    mask = torch.zeros(4, 6, dtype=torch.bool)
    mask[:, :3] = True
    weights = masked_softmax(scores, mask, dim=1)
    assert torch.allclose(weights.sum(dim=1), torch.ones(4), atol=1e-5)
    assert torch.all(weights[~mask] == 0.0)


def test_sequence_path_can_be_disabled(cfg: RunConfig, batch: Batch) -> None:
    from dataclasses import replace

    no_seq = replace(cfg.model, use_sequence=False)
    net = CotNfnet(cfg.data.static_features, no_seq, seed=cfg.seed)
    prediction, _ = net(batch)
    assert prediction.onset_logit.shape == (len(batch),)
