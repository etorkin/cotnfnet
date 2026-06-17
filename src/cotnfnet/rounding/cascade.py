"""Chain-of-thought three-stage cascade.

Ref: Sec. 3.2, Eq. (1) and Sec. 3.4: each stage output is carried forward as a fact,
Stage 2 receives [r1 || h0], Stage 3 receives [r2 || r1 || h0]. The flat variant collapses
the progressive structure into a single TSK layer (Sec. 4.7, w/o CoT ablation).
"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn

from cotnfnet.quires.configtypes import ModelConfig, StageSpec
from cotnfnet.rounding.stage import FuzzyStage, StageOutput


class ChainOfThought(nn.Module):
    def __init__(self, cfg: ModelConfig, seed: int) -> None:
        super().__init__()
        self.flat = cfg.flat_tsk
        self.stage_dim = cfg.stage_dim
        latent = cfg.latent_dim
        specs = list(cfg.fuzzy_stages)
        if self.flat:
            merged = StageSpec(
                name="flat",
                input_groups=max(s.input_groups for s in specs),
                fuzzy_sets=max(s.fuzzy_sets for s in specs),
                max_rules=sum(s.max_rules for s in specs),
            )
            self.stages = nn.ModuleList([FuzzyStage(latent, self.stage_dim, merged, seed)])
            self._output_dim = self.stage_dim
        else:
            modules: list[FuzzyStage] = []
            carried = 0
            for offset, spec in enumerate(specs):
                in_dim = latent + carried
                modules.append(FuzzyStage(in_dim, self.stage_dim, spec, seed + offset))
                carried += self.stage_dim
            self.stages = nn.ModuleList(modules)
            self._output_dim = self.stage_dim * len(specs)

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def ordered(self) -> list[FuzzyStage]:
        return [cast(FuzzyStage, stage) for stage in self.stages]

    def forward(self, h0: torch.Tensor) -> tuple[list[StageOutput], torch.Tensor]:
        if self.flat:
            out = self.ordered()[0](h0)
            return [out], out.vector

        outputs: list[StageOutput] = []
        facts = h0
        for stage in self.ordered():
            out = stage(facts)
            outputs.append(out)
            facts = torch.cat([out.vector, facts], dim=-1)
        concat = torch.cat([o.vector for o in outputs], dim=-1)
        return outputs, concat
