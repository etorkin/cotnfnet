"""Command surface.

Ref: R4 (train / eval / infer / export entry points).
"""

from __future__ import annotations

import json

import torch
from clize import run

from cotnfnet.appraisal.report import evaluate
from cotnfnet.appraisal.verbalize import chain_for_sample
from cotnfnet.bindery.export import export_model
from cotnfnet.network import CotNfnet
from cotnfnet.press.checkpoint import load_checkpoint
from cotnfnet.press.dataio import build_loaders
from cotnfnet.press.loop import Trainer
from cotnfnet.quires.compose import load_config
from cotnfnet.quires.configtypes import RunConfig
from cotnfnet.quires.logconf import configure_logging, get_logger
from cotnfnet.quires.seed import resolve_device, set_seed

_LOG = get_logger("cotnfnet.bindery")


def _prepare(experiment: str, root: str) -> tuple[CotNfnet, torch.device, RunConfig]:
    cfg = load_config(experiment, root=root)
    configure_logging("INFO")
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    model = CotNfnet(cfg.data.static_features, cfg.model, seed=cfg.seed)
    return model, device, cfg


def train(experiment: str = "main", *, root: str = ".") -> None:
    """Train CoT-NFNet on a configured experiment.

    :param experiment: experiment config name under configs/experiment
    :param root: project root holding settings.yaml and configs
    """
    model, device, cfg = _prepare(experiment, root)
    train_loader, val_loader, test_loader = build_loaders(cfg)
    trainer = Trainer(model, cfg, device)
    history = trainer.fit(train_loader, val_loader)
    report = evaluate(model, test_loader, device, cfg.model.heads.severity_classes)
    _LOG.info("best epoch %d val_auc %.4f", history.best_epoch, history.best_auc)
    print(json.dumps(report.as_dict(), indent=2))


def evaluate_run(experiment: str = "main", *, root: str = ".", checkpoint: str = "") -> None:
    """Evaluate a checkpoint on the test split.

    :param experiment: experiment config name
    :param root: project root
    :param checkpoint: path to a saved checkpoint; random init if empty
    """
    model, device, cfg = _prepare(experiment, root)
    if checkpoint:
        state = load_checkpoint(checkpoint)
        model.load_state_dict(state["model"])
    _, _, test_loader = build_loaders(cfg)
    report = evaluate(model.to(device), test_loader, device, cfg.model.heads.severity_classes)
    print(json.dumps(report.as_dict(), indent=2))


def infer(
    experiment: str = "main", *, root: str = ".", checkpoint: str = "", count: int = 3
) -> None:
    """Print chain-of-thought rule chains for a few workers.

    :param experiment: experiment config name
    :param root: project root
    :param checkpoint: path to a saved checkpoint; random init if empty
    :param count: number of workers to explain
    """
    model, device, cfg = _prepare(experiment, root)
    if checkpoint:
        state = load_checkpoint(checkpoint)
        model.load_state_dict(state["model"])
    model = model.to(device)
    _, _, test_loader = build_loaders(cfg)
    batch = next(iter(test_loader)).to(device)
    prediction, _ = model(batch)
    limit = min(count, len(batch))
    for i in range(limit):
        chain = chain_for_sample(model, batch, i)
        print(f"worker {i}: onset_prob={float(prediction.onset_prob()[i]):.3f}")
        for sentence in chain:
            print(f"  {sentence}")


def export_onnx(
    experiment: str = "main", *, root: str = ".", checkpoint: str = "", out: str = "cotnfnet.onnx"
) -> None:
    """Export the network to ONNX.

    :param experiment: experiment config name
    :param root: project root
    :param checkpoint: path to a saved checkpoint; random init if empty
    :param out: output ONNX path
    """
    model, _, cfg = _prepare(experiment, root)
    if checkpoint:
        state = load_checkpoint(checkpoint)
        model.load_state_dict(state["model"])
    export_model(model, out, cfg.data.static_features, cfg.data.max_timepoints)
    _LOG.info("wrote %s", out)


def dispatch() -> None:
    run(train, evaluate_run, infer, export_onnx)


if __name__ == "__main__":
    dispatch()
