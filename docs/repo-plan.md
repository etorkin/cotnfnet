# Repository Plan

## Final tree

    cotnfnet/
    ├── README.md
    ├── LICENSE
    ├── pyproject.toml
    ├── requirements.txt
    ├── environment.yml
    ├── Dockerfile
    ├── .gitignore
    ├── .pre-commit-config.yaml
    ├── settings.yaml
    ├── configs/
    │   ├── model/cotnfnet.yaml
    │   ├── data/{round4.yaml, round1.yaml}
    │   ├── train/default.yaml
    │   └── experiment/
    │       ├── main.yaml
    │       ├── ablation_flat_tsk.yaml
    │       ├── ablation_no_stage1.yaml
    │       ├── ablation_no_stage2.yaml
    │       ├── ablation_no_stage3.yaml
    │       ├── ablation_no_stage12.yaml
    │       ├── ablation_no_sparsity.yaml
    │       ├── ablation_no_gru.yaml
    │       ├── ablation_single_task.yaml
    │       ├── supplementary_external_round1.yaml
    │       ├── supplementary_lambda_s_{0,1e-4,1e-3,5e-3,1e-2}.yaml
    │       ├── supplementary_taskweights_*.yaml
    │       ├── supplementary_fuzzysets_k{2,4,5}.yaml
    │       ├── supplementary_missing_{10,20,30}.yaml
    │       └── _smoke.yaml
    ├── src/cotnfnet/
    │   ├── folios/      schema, synthetic, nscwp, collate, missingness
    │   ├── sewing/      static_path, sequence_path, fuse  (Eq. 2–5)
    │   ├── rounding/    membership, rules, stage, cascade  (Eq. 6–10)
    │   ├── tooling/     heads                              (Eq. 11–13)
    │   ├── gilding/     objective, sparsity                (Eq. 10, 14)
    │   ├── collation/   binary, ordinal, regression, significance
    │   ├── press/       loop, optim, checkpoint
    │   ├── appraisal/   report, concordance, verbalize, explanation, cost
    │   ├── quires/      seed, logconf, configtypes, tensorutil
    │   └── bindery/     __main__ (clize: train/eval/infer/export_onnx)
    ├── scripts/{stitch_train.sh, proof_eval.sh, gather_data.sh}
    ├── tests/
    ├── docs/{project-context, implementation-map, repo-plan, deviations}.md
    └── assets/

## Module responsibilities

- `folios` — dataset construction. `schema.py` holds the static feature lists and a TypedDict
  record. `synthetic.py` draws a deterministic cohort whose marginals match Table 1. `nscwp.py`
  adapts the public NIOSH files (column mapping documented). `collate.py` pads variable-length
  spirometry and emits a length mask. `missingness.py` injects MCAR + mean imputation for Table 11.
- `sewing` — the deep feature encoder. Static three-layer FC-BN-GELU, BiGRU + additive temporal
  attention, fusion to the shared 64-d latent.
- `rounding` — the chain-of-thought fuzzy reasoning. Gaussian membership, product rule strength,
  first-order TSK consequents, normalized weighted aggregation, three stages cascaded with the
  prior stage carried forward as a fact.
- `tooling` — the three prediction heads over the concatenated stage outputs.
- `gilding` — the composite training objective and the L1 firing-strength penalty.
- `collation` — endpoint metrics and paired-bootstrap significance.
- `press` — the training loop, AdamW optimizer factory, early stopping, atomic checkpoints,
  rule pruning, AMP toggle, DDP-readiness, seed capture/restore.
- `appraisal` — evaluation orchestration: main report, external validation, ILO concordance,
  rule verbalization, explanation quality, computational-cost probe.
- `quires` — seed control, logging config, config dataclasses/TypedDict, tensor helpers.
- `bindery` — the `clize` command surface: train, eval, infer, export_onnx.

## Dependencies (pinned)

    torch>=2.1,<2.13
    numpy>=1.26
    dynaconf>=3.2
    clize>=5.0
    pyyaml>=6.0

Dev: pytest>=8, hypothesis>=6.100, ruff>=0.5, mypy>=1.10, black, isort, pre-commit.

## Test coverage target

- `folios`: schema integrity, synthetic marginals vs Table 1, collate masking, missingness rate.
- `sewing`: output shapes, attention weights sum to 1, GRU bidirectionality.
- `rounding`: membership ∈ [0,1] (Hypothesis), rule strength ∈ [0,1], weighted-average convexity,
  numerical-gradient check on membership backward, rule-count caps respected.
- `tooling`: head output ranges (sigmoid ∈ (0,1), softmax sums to 1).
- `gilding`: loss positivity, sparsity term monotone in firing magnitude.
- `collation`: AUC against a known ranking, κ_w bounds, RMSE/MAE/ρ sanity.
- end-to-end: single-batch overfit drives total loss down; 2-step smoke on `_smoke.yaml`.
