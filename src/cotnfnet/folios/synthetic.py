"""Deterministic NSCWP-aligned synthetic cohort.

Ref: Sec. 4.1, Table 1 (cohort marginals: onset prevalence, severity fractions,
age and cumulative-dust distributions).
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from cotnfnet.folios.collate import Sample
from cotnfnet.folios.schema import FeatureSchema
from cotnfnet.quires.configtypes import DataConfig

_SURVEY_INTERVAL_YEARS = 3.0


def _severity_from_quantile(
    rank: np.ndarray, fractions: tuple[float, float, float, float]
) -> np.ndarray:
    edges = np.cumsum(np.asarray(fractions))
    severity = np.zeros_like(rank, dtype=np.int64)
    severity[rank >= edges[0]] = 1
    severity[rank >= edges[1]] = 2
    severity[rank >= edges[2]] = 3
    return severity


def build_cohort(cfg: DataConfig, seed: int) -> list[Sample]:
    rng = np.random.default_rng(seed)
    n = cfg.n_samples
    schema = FeatureSchema(static_features=cfg.static_features)

    age = rng.normal(cfg.mean_age, cfg.sd_age, n)
    dust = np.clip(rng.normal(cfg.mean_dust_index, cfg.sd_dust_index, n), 1.0, None)
    years = np.clip(age - 20.0 + rng.normal(0.0, 3.0, n), 1.0, None)
    pack_years = np.clip(rng.gamma(2.0, 9.0, n), 0.0, None)
    baseline_fvc = np.clip(rng.normal(4.2, 0.6, n) - 0.004 * dust, 1.5, None)

    dust_z = (dust - cfg.mean_dust_index) / cfg.sd_dust_index
    age_z = (age - cfg.mean_age) / cfg.sd_age
    smoke_z = (pack_years - pack_years.mean()) / (pack_years.std() + 1e-9)
    latent = 1.05 * dust_z + 0.45 * age_z + 0.30 * smoke_z + rng.normal(0.0, 0.6, n)

    rank = latent.argsort().argsort() / float(n)
    severity = _severity_from_quantile(rank, cfg.severity_fractions)
    onset = (severity >= 1).astype(np.float32)

    decline = -(
        14.0
        + 18.0 * severity
        + 9.0 * np.clip(dust_z, 0.0, None)
        + 6.0 * np.clip(smoke_z, 0.0, None)
        + rng.normal(0.0, 4.0, n)
    ).astype(np.float32)

    static = np.zeros((n, schema.static_features), dtype=np.float32)
    names = schema.names()
    pool = {
        "cumulative_dust_index": dust,
        "years_underground": years,
        "dust_concentration": dust / np.clip(years, 1.0, None),
        "job_category": rng.integers(0, 4, n).astype(np.float64),
        "coal_rank": rng.normal(75.0, 8.0, n),
        "age": age,
        "bmi": rng.normal(26.0, 3.5, n),
        "sex": np.ones(n),
        "smoking_status": (pack_years > 0.5).astype(np.float64),
        "pack_years": pack_years,
        "baseline_fvc": baseline_fvc,
        "baseline_fev1": baseline_fvc * rng.normal(0.78, 0.04, n),
        "baseline_fev1_fvc": rng.normal(0.76, 0.05, n),
        "respirator_use": rng.integers(0, 2, n).astype(np.float64),
    }
    for j, name in enumerate(names):
        column = pool.get(name)
        static[:, j] = (column if column is not None else rng.normal(0.0, 1.0, n)).astype(
            np.float32
        )

    mean = static.mean(axis=0, keepdims=True)
    std = static.std(axis=0, keepdims=True) + 1e-6
    static = (static - mean) / std

    samples: list[Sample] = []
    for i in range(n):
        length = int(rng.integers(2, cfg.max_timepoints + 1))
        start = float(baseline_fvc[i])
        per_year = float(decline[i]) / 1000.0
        series = np.array(
            [start + per_year * _SURVEY_INTERVAL_YEARS * t for t in range(length)],
            dtype=np.float32,
        )
        series = series + rng.normal(0.0, 0.03, length).astype(np.float32)
        samples.append(
            Sample(
                static=torch.from_numpy(static[i]),
                sequence=torch.from_numpy(series).unsqueeze(-1),
                length=length,
                onset=float(onset[i]),
                severity=int(severity[i]),
                decline=float(decline[i]),
            )
        )
    return samples


def stratified_split(
    samples: list[Sample], fractions: tuple[float, float, float], seed: int
) -> tuple[list[Sample], list[Sample], list[Sample]]:
    rng = np.random.default_rng(seed)
    by_class: dict[int, list[int]] = {}
    for idx, sample in enumerate(samples):
        by_class.setdefault(sample["severity"], []).append(idx)

    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []
    for indices in by_class.values():
        order = rng.permutation(indices)
        n_train = int(round(fractions[0] * len(order)))
        n_val = int(round(fractions[1] * len(order)))
        train_idx.extend(order[:n_train].tolist())
        val_idx.extend(order[n_train : n_train + n_val].tolist())
        test_idx.extend(order[n_train + n_val :].tolist())

    def pick(ids: list[int]) -> list[Sample]:
        return [samples[i] for i in ids]

    return pick(train_idx), pick(val_idx), pick(test_idx)


class WorkerDataset(Dataset[Sample]):
    def __init__(self, samples: list[Sample]) -> None:
        self._samples = samples

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> Sample:
        return self._samples[index]
