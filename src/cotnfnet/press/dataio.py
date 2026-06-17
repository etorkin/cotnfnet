"""Data loader construction.

Ref: Sec. 4.1 (70/15/15 stratified split for Round 4; Round 1 used wholly for external test).
"""

from __future__ import annotations

from torch.utils.data import DataLoader

from cotnfnet.folios.collate import Sample, collate_workers
from cotnfnet.folios.missingness import apply_mcar
from cotnfnet.folios.synthetic import WorkerDataset, build_cohort, stratified_split
from cotnfnet.quires.configtypes import RunConfig


def _loader(samples: list[Sample], batch_size: int, shuffle: bool) -> DataLoader[Sample]:
    return DataLoader(
        WorkerDataset(samples),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_workers,
        drop_last=False,
    )


def build_loaders(
    cfg: RunConfig,
) -> tuple[DataLoader[Sample], DataLoader[Sample], DataLoader[Sample]]:
    samples = build_cohort(cfg.data, seed=cfg.seed)
    if cfg.data.missing_rate > 0.0:
        samples = apply_mcar(samples, cfg.data.missing_rate, seed=cfg.seed)
    train, val, test = stratified_split(samples, cfg.data.split, seed=cfg.seed)
    if not train:
        train = test
    if not val:
        val = test
    batch = cfg.train.batch_size
    return (
        _loader(train, batch, shuffle=True),
        _loader(val, batch, shuffle=False),
        _loader(test, batch, shuffle=False),
    )
