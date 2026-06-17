from __future__ import annotations

import torch

from cotnfnet.folios.batch import Batch
from cotnfnet.gilding import CotNfnetLoss, firing_l1, ordinal_soft_targets
from cotnfnet.network import CotNfnet
from cotnfnet.quires.configtypes import RunConfig


def test_ordinal_targets_sum_to_one() -> None:
    targets = torch.tensor([0, 1, 2, 3])
    soft = ordinal_soft_targets(targets, num_classes=4, smoothing=0.1)
    assert torch.allclose(soft.sum(dim=-1), torch.ones(4), atol=1e-6)
    assert torch.all(soft.argmax(dim=-1) == targets)


def test_sparsity_monotone_in_magnitude() -> None:
    weak = [torch.full((4, 5), 0.1)]
    strong = [torch.full((4, 5), 0.9)]
    assert firing_l1(strong) > firing_l1(weak)


def test_loss_components_nonnegative(model: CotNfnet, batch: Batch, cfg: RunConfig) -> None:
    loss_fn = CotNfnetLoss(cfg.train, cfg.model.heads.severity_classes)
    prediction, stages = model(batch)
    out = loss_fn(prediction, batch, model.firing_strengths(stages))
    assert out.onset >= 0.0
    assert out.severity >= 0.0
    assert out.decline >= 0.0
    assert out.sparsity >= 0.0
    assert torch.isfinite(out.total)


def test_perfect_onset_lowers_bce(cfg: RunConfig) -> None:
    loss_fn = CotNfnetLoss(cfg.train, cfg.model.heads.severity_classes)
    n = 8
    labels = Batch(
        static=torch.zeros(n, 1),
        sequence=torch.zeros(n, 1, 1),
        mask=torch.ones(n, 1, dtype=torch.bool),
        onset=torch.ones(n),
        severity=torch.zeros(n, dtype=torch.long),
        decline=torch.zeros(n),
    )
    from cotnfnet.tooling.heads import Prediction

    good = Prediction(torch.full((n,), 8.0), torch.zeros(n, 4), torch.zeros(n))
    bad = Prediction(torch.full((n,), -8.0), torch.zeros(n, 4), torch.zeros(n))
    assert loss_fn(good, labels, []).onset < loss_fn(bad, labels, []).onset
