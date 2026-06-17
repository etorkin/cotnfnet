from __future__ import annotations

import hypothesis.strategies as st
import torch
from hypothesis import given, settings

from cotnfnet.quires.configtypes import StageSpec
from cotnfnet.rounding.membership import GaussianMembership
from cotnfnet.rounding.rules import rule_strength
from cotnfnet.rounding.stage import FuzzyStage, _sample_antecedents


@given(
    groups=st.integers(min_value=1, max_value=6),
    sets=st.integers(min_value=2, max_value=5),
    value=st.floats(min_value=-5.0, max_value=5.0),
)
@settings(max_examples=50, deadline=None)
def test_membership_in_unit_interval(groups: int, sets: int, value: float) -> None:
    layer = GaussianMembership(groups, sets)
    out = layer(torch.full((3, groups), value))
    assert torch.all(out >= 0.0)
    assert torch.all(out <= 1.0 + 1e-6)


def test_rule_strength_is_bounded_product() -> None:
    spec = StageSpec("exposure", input_groups=5, fuzzy_sets=3, max_rules=30)
    layer = GaussianMembership(spec.input_groups, spec.fuzzy_sets)
    memberships = layer(torch.randn(8, spec.input_groups))
    antecedents = _sample_antecedents(spec, seed=0)
    strength = rule_strength(memberships, antecedents)
    assert strength.shape == (8, antecedents.shape[0])
    assert torch.all(strength >= 0.0)
    assert torch.all(strength <= 1.0 + 1e-6)


def test_stage_output_is_convex_combination() -> None:
    spec = StageSpec("integration", input_groups=3, fuzzy_sets=4, max_rules=20)
    stage = FuzzyStage(in_dim=16, out_dim=8, spec=spec, seed=1)
    x = torch.randn(5, 16)
    out = stage(x)
    consequents = stage.consequent(x)
    lo = consequents.min(dim=1).values
    hi = consequents.max(dim=1).values
    assert torch.all(out.vector >= lo - 1e-4)
    assert torch.all(out.vector <= hi + 1e-4)


def test_membership_gradient_matches_finite_difference() -> None:
    layer = GaussianMembership(2, 3)
    x = torch.tensor([[0.3, -0.4]])
    layer.zero_grad()
    out = layer(x).sum()
    out.backward()
    analytic = layer.centers.grad.clone()

    eps = 1e-4
    numeric = torch.zeros_like(analytic)
    with torch.no_grad():
        for i in range(analytic.shape[0]):
            for j in range(analytic.shape[1]):
                layer.centers[i, j] += eps
                plus = layer(x).sum()
                layer.centers[i, j] -= 2 * eps
                minus = layer(x).sum()
                layer.centers[i, j] += eps
                numeric[i, j] = (plus - minus) / (2 * eps)
    assert torch.allclose(analytic, numeric, atol=3e-3)


def test_pruning_respects_threshold() -> None:
    spec = StageSpec("exposure", input_groups=5, fuzzy_sets=3, max_rules=30)
    stage = FuzzyStage(in_dim=16, out_dim=8, spec=spec, seed=0)
    mean_firing = torch.zeros(stage.num_rules)
    mean_firing[:5] = 1.0
    kept = stage.prune(mean_firing, threshold=0.5)
    assert kept == 5
