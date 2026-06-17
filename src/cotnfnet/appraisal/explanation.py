"""Explanation-quality measurement.

Ref: Sec. 4.16, Table 14 (faithfulness via feature occlusion, compactness as predicates per
rule) and Fig. 5C (rule-activation matrix).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from cotnfnet.folios.batch import Batch
from cotnfnet.network import CotNfnet


@dataclass
class ExplanationReport:
    faithfulness: float
    compactness: float
    active_rules: int


@torch.no_grad()
def compactness(model: CotNfnet) -> float:
    predicates = 0
    rules = 0
    for stage in model.cascade.ordered():
        active = int(stage.rule_mask.sum().item()) if not model.cfg.flat_tsk else stage.num_rules
        predicates += active * stage.spec.input_groups
        rules += active
    return float(predicates / max(rules, 1))


@torch.no_grad()
def faithfulness(model: CotNfnet, batch: Batch) -> float:
    model.eval()
    base = model(batch)[0].onset_prob()
    feat_mean = batch.static.mean(dim=0, keepdim=True)
    deltas = []
    for j in range(batch.static.shape[1]):
        occluded = batch.static.clone()
        occluded[:, j] = feat_mean[0, j]
        masked = Batch(
            static=occluded,
            sequence=batch.sequence,
            mask=batch.mask,
            onset=batch.onset,
            severity=batch.severity,
            decline=batch.decline,
        )
        perturbed = model(masked)[0].onset_prob()
        deltas.append((base - perturbed).abs().mean())
    return float(torch.stack(deltas).mean())


@torch.no_grad()
def rule_activation_matrix(model: CotNfnet, batch: Batch) -> torch.Tensor:
    model.eval()
    _, stages = model(batch)
    return torch.cat([s.firing for s in stages], dim=1)


def explanation_report(model: CotNfnet, batch: Batch) -> ExplanationReport:
    stages = model.cascade.ordered()
    active = (
        stages[0].num_rules
        if model.cfg.flat_tsk
        else int(sum(int(s.rule_mask.sum().item()) for s in stages))
    )
    return ExplanationReport(
        faithfulness=faithfulness(model, batch),
        compactness=compactness(model),
        active_rules=active,
    )
