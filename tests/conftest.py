from __future__ import annotations

import pytest
import torch

from cotnfnet.folios import build_cohort, collate_workers
from cotnfnet.folios.batch import Batch
from cotnfnet.network import CotNfnet
from cotnfnet.quires import load_config, set_seed
from cotnfnet.quires.configtypes import RunConfig


@pytest.fixture(autouse=True)
def _seeded() -> None:
    set_seed(0)


@pytest.fixture
def cfg() -> RunConfig:
    return load_config("_smoke")


@pytest.fixture
def batch(cfg: RunConfig) -> Batch:
    samples = build_cohort(cfg.data, seed=cfg.seed)[:16]
    return collate_workers(samples)


@pytest.fixture
def model(cfg: RunConfig) -> CotNfnet:
    torch.manual_seed(0)
    return CotNfnet(cfg.data.static_features, cfg.model, seed=cfg.seed)
