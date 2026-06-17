from __future__ import annotations

import numpy as np

from cotnfnet.folios import FeatureSchema, apply_mcar, build_cohort, collate_workers
from cotnfnet.folios.missingness import apply_mcar as mcar
from cotnfnet.quires import load_config


def test_schema_lengths() -> None:
    schema = FeatureSchema(static_features=18)
    assert len(schema.names()) == 18
    assert len(set(schema.names())) == 18


def test_synthetic_marginals_match_table1() -> None:
    cfg = load_config("main")
    samples = build_cohort(cfg.data, seed=42)
    onset = np.array([s["onset"] for s in samples])
    severity = np.array([s["severity"] for s in samples])
    assert abs(onset.mean() - cfg.data.onset_prevalence) < 0.02
    for c, expected in enumerate(cfg.data.severity_fractions):
        assert abs((severity == c).mean() - expected) < 0.02


def test_collate_masks_variable_length() -> None:
    cfg = load_config("_smoke")
    samples = build_cohort(cfg.data, seed=0)[:8]
    batch = collate_workers(samples)
    lengths = [s["length"] for s in samples]
    assert batch.mask.shape[1] == max(lengths)
    for i, length in enumerate(lengths):
        assert int(batch.mask[i].sum()) == length


def test_missingness_changes_only_static() -> None:
    cfg = load_config("_smoke")
    samples = build_cohort(cfg.data, seed=0)[:64]
    corrupted = mcar(samples, rate=0.3, seed=1)
    before = np.stack([s["static"].numpy() for s in samples])
    after = np.stack([s["static"].numpy() for s in corrupted])
    changed = (before != after).mean()
    assert 0.2 < changed < 0.4
    assert apply_mcar(samples, 0.0, seed=1) is samples
