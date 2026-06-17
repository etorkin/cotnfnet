"""Adapter for the public NIOSH NSCWP files.

Ref: Sec. 4.1; NIOSH Datasets 1002 (Round 1) and 1003 (Round 4).

The public CDC files are released as fixed-width records whose columns do not match the
extracted modelling view one-to-one. This adapter documents the mapping and converts a parsed
record table into the in-memory sample format. It is inert without the downloaded files; the
synthetic cohort is the default offline source.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from cotnfnet.folios.collate import Sample
from cotnfnet.folios.schema import BASE_FEATURES, FeatureSchema

COLUMN_MAP: dict[str, str] = {
    "cumulative_dust_index": "CUMDUST",
    "years_underground": "TENURE",
    "dust_concentration": "MEANCONC",
    "job_category": "OCCGRP",
    "coal_rank": "RANK",
    "age": "AGE",
    "bmi": "BMI",
    "sex": "SEX",
    "smoking_status": "SMKSTAT",
    "pack_years": "PACKYRS",
    "baseline_fvc": "FVC",
    "baseline_fev1": "FEV1",
    "baseline_fev1_fvc": "FEV1FVC",
    "respirator_use": "RESPUSE",
}
ONSET_COLUMN = "CATEGORY"
SEVERITY_COLUMN = "ILOPROF"
DECLINE_COLUMN = "FVCSLOPE"
SUBJECT_COLUMN = "SUBJID"
SERIES_COLUMN = "FVCSERIES"


def available(root: str | Path) -> bool:
    return Path(root).exists()


def _scalar(value: float | list[float]) -> float:
    if isinstance(value, list):
        return float(value[0]) if value else 0.0
    return float(value)


def from_records(
    records: list[dict[str, float | list[float]]], static_features: int
) -> list[Sample]:
    schema = FeatureSchema(static_features=static_features)
    names = schema.names()
    samples: list[Sample] = []
    for record in records:
        static = np.zeros(static_features, dtype=np.float32)
        for j, name in enumerate(names):
            source = COLUMN_MAP.get(name)
            static[j] = _scalar(record.get(source, 0.0)) if source is not None else 0.0
        series = record.get(SERIES_COLUMN, [_scalar(record.get(COLUMN_MAP["baseline_fvc"], 0.0))])
        series_list = series if isinstance(series, list) else [series]
        series_arr = np.asarray(series_list, dtype=np.float32).reshape(-1, 1)
        samples.append(
            Sample(
                static=torch.from_numpy(static),
                sequence=torch.from_numpy(series_arr),
                length=int(series_arr.shape[0]),
                onset=_scalar(record.get(ONSET_COLUMN, 0.0)),
                severity=int(_scalar(record.get(SEVERITY_COLUMN, 0.0))),
                decline=_scalar(record.get(DECLINE_COLUMN, 0.0)),
            )
        )
    return samples


def documented_columns() -> tuple[str, ...]:
    return tuple(COLUMN_MAP[name] for name in BASE_FEATURES if name in COLUMN_MAP)
