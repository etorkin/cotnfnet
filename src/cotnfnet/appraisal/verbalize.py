"""Rule linguistic interpretation.

Ref: Sec. 3.4 (rule linguistic interpretation) and Table 12 (chain-of-thought rule chains).
"""

from __future__ import annotations

import torch

from cotnfnet.folios.batch import Batch
from cotnfnet.network import CotNfnet
from cotnfnet.rounding.stage import FuzzyStage

_GROUP_NAMES: dict[str, tuple[str, ...]] = {
    "exposure": (
        "exposure duration",
        "dust concentration",
        "PPE usage",
        "job category",
        "cumulative dust dose",
    ),
    "susceptibility": ("age", "pack-years", "baseline FVC", "coal rank"),
    "integration": ("exposure risk", "susceptibility", "FVC trajectory"),
}
_TARGET: dict[str, str] = {
    "exposure": "exposure risk",
    "susceptibility": "susceptibility",
    "integration": "outcome",
}


def _labels(count: int) -> list[str]:
    base = ["Low", "Moderate", "High", "Very High", "Extreme"]
    if count <= len(base):
        return base[:count]
    return [f"L{i}" for i in range(count)]


def _group_name(stage: FuzzyStage, m: int) -> str:
    names = _GROUP_NAMES.get(stage.spec.name)
    if names is not None and m < len(names):
        return names[m]
    return f"factor {m + 1}"


def _set_label(stage: FuzzyStage, m: int, k: int) -> str:
    centers = stage.membership.centers[m]
    order = torch.argsort(centers).tolist()
    rank = order.index(k)
    return _labels(stage.spec.fuzzy_sets)[rank]


@torch.no_grad()
def _rule_sentence(stage: FuzzyStage, rule: int) -> str:
    antecedent = stage.antecedents[rule]
    clauses = [
        f"{_group_name(stage, m)} is {_set_label(stage, m, int(antecedent[m]))}"
        for m in range(stage.spec.input_groups)
    ]
    bias = stage.consequent.bias[rule].unsqueeze(0)
    score = float(torch.sigmoid(stage.readout(bias)).squeeze())
    return (
        f"IF {' AND '.join(clauses)} THEN {_TARGET.get(stage.spec.name, 'outcome')} is {score:.2f}"
    )


@torch.no_grad()
def verbalize_rules(model: CotNfnet) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for stage in model.cascade.ordered():
        active = (stage.rule_mask > 0).nonzero(as_tuple=False).flatten().tolist()
        out[stage.spec.name] = [_rule_sentence(stage, r) for r in active]
    return out


@torch.no_grad()
def chain_for_sample(model: CotNfnet, batch: Batch, index: int) -> list[str]:
    model.eval()
    single = Batch(
        static=batch.static[index : index + 1],
        sequence=batch.sequence[index : index + 1],
        mask=batch.mask[index : index + 1],
        onset=batch.onset[index : index + 1],
        severity=batch.severity[index : index + 1],
        decline=batch.decline[index : index + 1],
    )
    _, stages = model(single)
    sentences = []
    for stage_module, stage_out in zip(model.cascade.ordered(), stages, strict=False):
        top = int(stage_out.firing.argmax(dim=1).item())
        sentences.append(_rule_sentence(stage_module, top))
    return sentences
