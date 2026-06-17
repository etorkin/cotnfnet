from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class StaticSpec:
    hidden_dim: int = 128


@dataclass(frozen=True)
class SequenceSpec:
    gru_hidden: int = 32
    attention_dim: int = 64


@dataclass(frozen=True)
class StageSpec:
    name: str
    input_groups: int
    fuzzy_sets: int
    max_rules: int


@dataclass(frozen=True)
class HeadSpec:
    severity_classes: int = 4
    multitask: bool = True


@dataclass(frozen=True)
class ModelConfig:
    latent_dim: int = 64
    static: StaticSpec = field(default_factory=StaticSpec)
    sequence: SequenceSpec = field(default_factory=SequenceSpec)
    fuzzy_stages: tuple[StageSpec, ...] = ()
    stage_dim: int = 27
    heads: HeadSpec = field(default_factory=HeadSpec)
    flat_tsk: bool = False
    use_sequence: bool = True
    prune_threshold: float = 1e-3


@dataclass(frozen=True)
class DataConfig:
    cohort: str
    n_samples: int
    static_features: int
    max_timepoints: int
    onset_prevalence: float
    severity_fractions: tuple[float, float, float, float]
    mean_age: float
    sd_age: float
    mean_dust_index: float
    sd_dust_index: float
    split: tuple[float, float, float]
    missing_rate: float
    source_url: str


@dataclass(frozen=True)
class TrainConfig:
    optimizer: str = "adamw"
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 128
    epochs: int = 200
    early_stop_patience: int = 20
    grad_accum: int = 1
    world_size: int = 1
    grad_clip: float = 1.0
    label_smoothing: float = 0.1
    lambda_severity: float = 0.8
    lambda_decline: float = 1.2
    lambda_sparsity: float = 5e-4
    huber_delta: float = 1.0
    bootstrap_samples: int = 10000


@dataclass(frozen=True)
class RunConfig:
    name: str
    seed: int
    device: str
    amp: bool
    out_dir: str
    model: ModelConfig
    data: DataConfig
    train: TrainConfig

    @property
    def effective_batch(self) -> int:
        return self.train.batch_size * self.train.grad_accum * self.train.world_size
