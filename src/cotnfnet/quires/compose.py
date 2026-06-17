from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from dynaconf import Dynaconf

from cotnfnet.quires.configtypes import (
    DataConfig,
    HeadSpec,
    ModelConfig,
    RunConfig,
    SequenceSpec,
    StageSpec,
    StaticSpec,
    TrainConfig,
)


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"expected a mapping at {path}")
    return loaded


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in patch.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = _deep_merge(current, value)
        else:
            merged[key] = value
    return merged


def _build_model(raw: dict[str, Any]) -> ModelConfig:
    stages = tuple(
        StageSpec(
            name=str(stage["name"]),
            input_groups=int(stage["input_groups"]),
            fuzzy_sets=int(stage["fuzzy_sets"]),
            max_rules=int(stage["max_rules"]),
        )
        for stage in raw["fuzzy"]["stages"]
    )
    return ModelConfig(
        latent_dim=int(raw["latent_dim"]),
        static=StaticSpec(hidden_dim=int(raw["static"]["hidden_dim"])),
        sequence=SequenceSpec(
            gru_hidden=int(raw["sequence"]["gru_hidden"]),
            attention_dim=int(raw["sequence"]["attention_dim"]),
        ),
        fuzzy_stages=stages,
        stage_dim=int(raw["fuzzy"].get("stage_dim", 16)),
        heads=HeadSpec(
            severity_classes=int(raw["heads"]["severity_classes"]),
            multitask=bool(raw["heads"]["multitask"]),
        ),
        flat_tsk=bool(raw["flat_tsk"]),
        use_sequence=bool(raw["use_sequence"]),
        prune_threshold=float(raw["prune_threshold"]),
    )


def _build_data(raw: dict[str, Any]) -> DataConfig:
    fractions = [float(x) for x in raw["severity_fractions"]]
    split = [float(x) for x in raw["split"]]
    return DataConfig(
        cohort=str(raw["cohort"]),
        n_samples=int(raw["n_samples"]),
        static_features=int(raw["static_features"]),
        max_timepoints=int(raw["max_timepoints"]),
        onset_prevalence=float(raw["onset_prevalence"]),
        severity_fractions=(fractions[0], fractions[1], fractions[2], fractions[3]),
        mean_age=float(raw["mean_age"]),
        sd_age=float(raw["sd_age"]),
        mean_dust_index=float(raw["mean_dust_index"]),
        sd_dust_index=float(raw["sd_dust_index"]),
        split=(split[0], split[1], split[2]),
        missing_rate=float(raw["missing_rate"]),
        source_url=str(raw["source_url"]),
    )


def _build_train(raw: dict[str, Any]) -> TrainConfig:
    return TrainConfig(
        optimizer=str(raw["optimizer"]),
        lr=float(raw["lr"]),
        weight_decay=float(raw["weight_decay"]),
        batch_size=int(raw["batch_size"]),
        epochs=int(raw["epochs"]),
        early_stop_patience=int(raw["early_stop_patience"]),
        grad_accum=int(raw["grad_accum"]),
        world_size=int(raw["world_size"]),
        grad_clip=float(raw["grad_clip"]),
        label_smoothing=float(raw["label_smoothing"]),
        lambda_severity=float(raw["lambda_severity"]),
        lambda_decline=float(raw["lambda_decline"]),
        lambda_sparsity=float(raw["lambda_sparsity"]),
        huber_delta=float(raw["huber_delta"]),
        bootstrap_samples=int(raw["bootstrap_samples"]),
    )


def load_config(experiment: str, root: str | Path = ".") -> RunConfig:
    root_path = Path(root)
    settings = Dynaconf(
        settings_files=[str(root_path / "settings.yaml")],
        environments=True,
        env="default",
    )
    component_roots = {str(k): str(v) for k, v in dict(settings.component_roots).items()}

    exp_path = root_path / str(settings.experiment_root) / f"{experiment}.yaml"
    exp = _read_yaml(exp_path)
    overrides = exp.get("overrides", {})

    model_raw = _read_yaml(root_path / component_roots["model"] / f"{exp['model']}.yaml")
    data_raw = _read_yaml(root_path / component_roots["data"] / f"{exp['data']}.yaml")
    train_raw = _read_yaml(root_path / component_roots["train"] / f"{exp['train']}.yaml")

    model_raw = _deep_merge(model_raw, overrides.get("model", {}))
    data_raw = _deep_merge(data_raw, overrides.get("data", {}))
    train_raw = _deep_merge(train_raw, overrides.get("train", {}))

    return RunConfig(
        name=experiment,
        seed=int(settings.seed),
        device=str(settings.device),
        amp=bool(settings.amp),
        out_dir=str(settings.out_dir),
        model=_build_model(model_raw),
        data=_build_data(data_raw),
        train=_build_train(train_raw),
    )
