"""Worker feature schema.

Ref: Sec. 4.1, Table 1 (NSCWP record contents).
"""

from __future__ import annotations

from dataclasses import dataclass

EXPOSURE_FEATURES: tuple[str, ...] = (
    "cumulative_dust_index",
    "years_underground",
    "dust_concentration",
    "job_category",
    "coal_rank",
)
DEMOGRAPHIC_FEATURES: tuple[str, ...] = (
    "age",
    "bmi",
    "sex",
)
SMOKING_FEATURES: tuple[str, ...] = (
    "smoking_status",
    "pack_years",
)
LUNG_FEATURES: tuple[str, ...] = (
    "baseline_fvc",
    "baseline_fev1",
    "baseline_fev1_fvc",
    "respirator_use",
)

BASE_FEATURES: tuple[str, ...] = (
    EXPOSURE_FEATURES + DEMOGRAPHIC_FEATURES + SMOKING_FEATURES + LUNG_FEATURES
)

SEQUENCE_DIM = 1
SEVERITY_CLASSES = 4


@dataclass(frozen=True)
class FeatureSchema:
    static_features: int
    sequence_dim: int = SEQUENCE_DIM

    def names(self) -> tuple[str, ...]:
        if self.static_features <= len(BASE_FEATURES):
            return BASE_FEATURES[: self.static_features]
        extra = tuple(f"aux_{i}" for i in range(self.static_features - len(BASE_FEATURES)))
        return BASE_FEATURES + extra

    def index_of(self, name: str) -> int:
        return self.names().index(name)
