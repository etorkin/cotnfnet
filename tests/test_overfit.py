from __future__ import annotations

import torch

from cotnfnet.folios.batch import Batch
from cotnfnet.gilding import CotNfnetLoss
from cotnfnet.network import CotNfnet
from cotnfnet.quires.configtypes import RunConfig


def test_single_batch_overfit_drives_loss_down(
    model: CotNfnet, batch: Batch, cfg: RunConfig
) -> None:
    loss_fn = CotNfnetLoss(cfg.train, cfg.model.heads.severity_classes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)
    model.train()

    prediction, stages = model(batch)
    first = float(loss_fn(prediction, batch, model.firing_strengths(stages)).total.detach())

    for _ in range(60):
        optimizer.zero_grad(set_to_none=True)
        prediction, stages = model(batch)
        out = loss_fn(prediction, batch, model.firing_strengths(stages))
        out.total.backward()
        optimizer.step()

    prediction, stages = model(batch)
    last = float(loss_fn(prediction, batch, model.firing_strengths(stages)).total.detach())
    assert last < first * 0.7
