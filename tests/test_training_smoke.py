from __future__ import annotations

from pathlib import Path

import torch

from cotnfnet.folios.collate import collate_workers
from cotnfnet.folios.synthetic import build_cohort
from cotnfnet.gilding import CotNfnetLoss
from cotnfnet.network import CotNfnet
from cotnfnet.press.optim import build_optimizer
from cotnfnet.quires import load_config, set_seed


def test_two_step_training_decreases_loss() -> None:
    set_seed(0)
    cfg = load_config("_smoke")
    model = CotNfnet(cfg.data.static_features, cfg.model, seed=cfg.seed)
    loss_fn = CotNfnetLoss(cfg.train, cfg.model.heads.severity_classes)
    optimizer = build_optimizer(model, cfg.train)
    samples = build_cohort(cfg.data, seed=cfg.seed)
    batch = collate_workers(samples[: cfg.train.batch_size])

    model.train()
    losses = []
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        prediction, stages = model(batch)
        out = loss_fn(prediction, batch, model.firing_strengths(stages))
        out.total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        optimizer.step()
        losses.append(float(out.total.detach()))

    assert losses[-1] < losses[0]


def test_checkpoint_roundtrip(tmp_path: Path) -> None:
    set_seed(0)
    cfg = load_config("_smoke")
    model = CotNfnet(cfg.data.static_features, cfg.model, seed=cfg.seed)
    optimizer = build_optimizer(model, cfg.train)
    from cotnfnet.press.checkpoint import load_checkpoint, save_checkpoint

    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, model, optimizer, seed=cfg.seed, epoch=1, metric=0.5)
    state = load_checkpoint(path)
    assert state["seed"] == cfg.seed
    assert state["epoch"] == 1
    model.load_state_dict(state["model"])
