"""Concordance of generated rules with ILO-style diagnostic criteria.

Ref: Sec. 4.8, Table 5. The reference criterion is the monotone occupational-medicine
expectation exposure -> susceptibility -> outcome: a rule whose antecedents describe a more
severe exposure profile should push the onset risk up. For each active rule we compare the
direction of its antecedent severity against the direction in which its firing strength moves
the model's onset probability, and label it concordant / partial / discordant.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from cotnfnet.collation.regression import pearson
from cotnfnet.folios.batch import Batch
from cotnfnet.network import CotNfnet
from cotnfnet.rounding.stage import FuzzyStage

_NEUTRAL_BAND = 0.05


def _antecedent_severity(stage: FuzzyStage, rule: int) -> float:
    antecedent = stage.antecedents[rule]
    ranks = []
    for m in range(stage.spec.input_groups):
        order = torch.argsort(stage.membership.centers[m]).tolist()
        ranks.append(order.index(int(antecedent[m])) / max(stage.spec.fuzzy_sets - 1, 1))
    return float(sum(ranks) / len(ranks))


@dataclass
class ConcordanceReport:
    concordant: float
    partial: float
    discordant: float
    total_rules: int


@torch.no_grad()
def concordance(model: CotNfnet, batch: Batch) -> ConcordanceReport:
    model.eval()
    prediction, stages = model(batch)
    onset = prediction.onset_prob().cpu().numpy().astype(np.float64)

    concordant = 0
    partial = 0
    discordant = 0
    total = 0
    for stage_module, stage_out in zip(model.cascade.ordered(), stages, strict=False):
        firing = stage_out.firing.cpu().numpy().astype(np.float64)
        active = (stage_module.rule_mask > 0).nonzero(as_tuple=False).flatten().tolist()
        for rule in active:
            total += 1
            antecedent = _antecedent_severity(stage_module, rule) - 0.5
            column = firing[:, rule]
            direction = pearson(column, onset) if column.std() > 0 else 0.0
            if abs(antecedent) < _NEUTRAL_BAND or abs(direction) < _NEUTRAL_BAND:
                partial += 1
            elif antecedent * direction > 0:
                concordant += 1
            else:
                discordant += 1
    denom = max(total, 1)
    return ConcordanceReport(
        concordant=100.0 * concordant / denom,
        partial=100.0 * partial / denom,
        discordant=100.0 * discordant / denom,
        total_rules=total,
    )
