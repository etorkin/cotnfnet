"""Training loop.

Ref: Alg. 1 (Kaiming init via the model, AdamW update, per-epoch rule pruning at
mean firing < tau, checkpoint when validation AUC improves; early stopping).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from cotnfnet.collation.binary import roc_auc
from cotnfnet.folios.collate import Sample
from cotnfnet.gilding.objective import CotNfnetLoss
from cotnfnet.network import CotNfnet
from cotnfnet.press.checkpoint import save_checkpoint
from cotnfnet.press.optim import build_optimizer
from cotnfnet.quires.configtypes import RunConfig
from cotnfnet.quires.logconf import get_logger

_LOG = get_logger("cotnfnet.press")


@dataclass
class History:
    train_loss: list[float] = field(default_factory=list)
    val_auc: list[float] = field(default_factory=list)
    active_rules: list[int] = field(default_factory=list)
    best_epoch: int = -1
    best_auc: float = float("-inf")


class Trainer:
    def __init__(self, model: CotNfnet, cfg: RunConfig, device: torch.device) -> None:
        self.model = model.to(device)
        self.cfg = cfg
        self.device = device
        self.loss_fn = CotNfnetLoss(cfg.train, cfg.model.heads.severity_classes)
        self.optimizer = build_optimizer(model, cfg.train)
        self.scaler = torch.amp.grad_scaler.GradScaler(enabled=cfg.amp)

    def fit(self, train_loader: DataLoader[Sample], val_loader: DataLoader[Sample]) -> History:
        history = History()
        ckpt_path = Path(self.cfg.out_dir) / self.cfg.name / "best.ckpt"
        stale = 0
        for epoch in range(self.cfg.train.epochs):
            loss_value = self._train_epoch(train_loader)
            self._prune(train_loader)
            auc = self._val_auc(val_loader)
            active = self._active_rules()
            history.train_loss.append(loss_value)
            history.val_auc.append(auc)
            history.active_rules.append(active)
            _LOG.info("epoch %d loss %.4f val_auc %.4f rules %d", epoch, loss_value, auc, active)
            if auc > history.best_auc:
                history.best_auc = auc
                history.best_epoch = epoch
                stale = 0
                save_checkpoint(ckpt_path, self.model, self.optimizer, self.cfg.seed, epoch, auc)
            else:
                stale += 1
                if stale >= self.cfg.train.early_stop_patience:
                    _LOG.info("early stop at epoch %d", epoch)
                    break
        return history

    def _train_epoch(self, loader: DataLoader[Sample]) -> float:
        self.model.train()
        accum = self.cfg.train.grad_accum
        running = 0.0
        seen = 0
        self.optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader):
            batch = batch.to(self.device)
            with torch.autocast(self.device.type, enabled=self.cfg.amp):
                prediction, stages = self.model(batch)
                out = self.loss_fn(prediction, batch, self.model.firing_strengths(stages))
            self.scaler.scale(out.total / accum).backward()
            if (step + 1) % accum == 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.train.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
            running += float(out.total.detach()) * len(batch)
            seen += len(batch)
        return running / max(seen, 1)

    @torch.no_grad()
    def _val_auc(self, loader: DataLoader[Sample]) -> float:
        self.model.eval()
        scores: list[np.ndarray] = []
        labels: list[np.ndarray] = []
        for batch in loader:
            batch = batch.to(self.device)
            prediction, _ = self.model(batch)
            scores.append(prediction.onset_prob().cpu().numpy())
            labels.append(batch.onset.cpu().numpy())
        return roc_auc(np.concatenate(scores), np.concatenate(labels))

    @torch.no_grad()
    def _prune(self, loader: DataLoader[Sample]) -> None:
        if self.model.cfg.flat_tsk:
            return
        self.model.eval()
        totals: list[torch.Tensor] = []
        count = 0
        for batch in loader:
            batch = batch.to(self.device)
            _, stages = self.model(batch)
            for i, stage in enumerate(stages):
                summed = stage.firing.sum(dim=0)
                if i >= len(totals):
                    totals.append(summed)
                else:
                    totals[i] = totals[i] + summed
            count += len(batch)
        for stage, total in zip(self.model.cascade.ordered(), totals, strict=True):
            stage.prune(total / max(count, 1), self.model.cfg.prune_threshold)

    def _active_rules(self) -> int:
        stages = self.model.cascade.ordered()
        if self.model.cfg.flat_tsk:
            return stages[0].num_rules
        return int(sum(int(stage.rule_mask.sum().item()) for stage in stages))
