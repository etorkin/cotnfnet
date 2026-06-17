# cotnfnet — Bindery Work Order

> A hand-bindery treats a book as a sequence of operations: gather the sheets, fold them,
> sew the sections, forward the block, finish the cover. CoT-NFNet reasons the same way —
> exposure, susceptibility, outcome — one signature stitched onto the next. This work order
> tells a binder how to assemble the volume from stock.

    ┌─────────────────────────────────────────────────────────────────────┐
    │ JOB TICKET                                                           │
    │   Title       CoT-NFNet — chain-of-thought neuro-fuzzy network       │
    │   Endpoints   onset (binary) · severity (ILO 0–3) · FVC decline      │
    │   Stock       NSCWP Round 4 (bind) · NSCWP Round 1 (proof)           │
    │   Press       1× NVIDIA A100 40 GB · PyTorch 2.x · fp32              │
    │   Edition     three seeds {42, 123, 2024}, reported mean ± SD        │
    └─────────────────────────────────────────────────────────────────────┘

## Overview

CoT-NFNet predicts three coupled occupational-lung-disease endpoints in a single forward pass
while emitting human-readable fuzzy rules at each reasoning step. A deep encoder maps a worker's
static record and longitudinal spirometry into a shared latent; a three-stage Takagi–Sugeno–Kang
cascade reasons exposure → susceptibility → outcome, carrying each stage's output forward as a
fact; a multi-endpoint head reads the concatenated stage outputs. An L1 penalty on rule firing
strengths keeps the active rule base small enough to inspect. The package mirrors the binding
metaphor:

| Section      | Module                | Role                                            |
|--------------|-----------------------|-------------------------------------------------|
| `folios`     | data                  | schema, synthetic cohort, NIOSH adapter, collate|
| `sewing`     | encoder               | static FC–BN–GELU, BiGRU + temporal attention   |
| `rounding`   | fuzzy reasoning       | Gaussian membership, TSK rules, three-stage chain|
| `tooling`    | prediction heads      | onset / severity / decline                       |
| `gilding`    | objective             | BCE + ordinal CE + Huber + sparsity              |
| `collation`  | metrics               | AUC, κ_w, RMSE/ρ, paired bootstrap               |
| `press`      | training              | AdamW, pruning, atomic checkpoints, early stop   |
| `appraisal`  | evaluation            | reports, concordance, rule verbalization, cost   |
| `bindery`    | command line          | train / evaluate / infer / export               |

## Gathering — installation

pip:

    python -m pip install -e .

conda:

    conda env create -f environment.yml
    conda activate cotnfnet

Docker:

    docker build -t cotnfnet .
    docker run --rm --gpus all cotnfnet train main

Development extras (tests, linters, type-checker):

    python -m pip install -e ".[dev]"

## Stock — data

| Cohort        | Role                | n     | Static feat. | License                | Source |
|---------------|---------------------|-------|--------------|------------------------|--------|
| NSCWP Round 4 | bind (primary)      | 3,194 | 18           | U.S. public domain     | NIOSH Dataset 1003 |
| NSCWP Round 1 | proof (external)    | 4,064 | 15           | U.S. public domain     | NIOSH Dataset 1002 |

- Round 4: https://www.cdc.gov/niosh/data/datasets/1003/default.html
- Round 1: https://www.cdc.gov/niosh/data/datasets/1002/default.html

The cohorts are public-domain NIOSH releases. The published fixed-width files do not expose the
paper's extracted modelling view (18/15 static features, ILO profusion target, aligned
longitudinal spirometry), so `folios/synthetic.py` draws a deterministic cohort whose marginals
match the reported summary statistics (onset prevalence, ILO severity fractions, age and
cumulative-dust distributions), and `folios/nscwp.py` documents the column mapping for anyone who
downloads the originals. Fetch the originals with:

    bash scripts/gather_data.sh data/raw

The synthetic cohort is reproducible from the seed; no preprocessing step is required to run the
pipeline offline.

## Folding — configuration

Configurations compose three layers — a model file, a data file, a train file — named by an
experiment file under `configs/experiment/`. Settings load through `dynaconf`
(`settings.yaml` holds the run-level knobs and can be overridden with `DYNACONF_*` environment
variables). The primary result uses `configs/experiment/main.yaml`. The compute profile in
`configs/train/default.yaml` (AdamW, lr 3e-4, weight decay 1e-4, batch 128, 200 epochs) matches
the reported training recipe; `_smoke.yaml` is for the test suite only and must not be used for
reporting.

## Sewing — training

One command per reported experiment:

    cotnfnet train main                         # Table 2, primary result
    cotnfnet train ablation_flat_tsk            # Table 4, w/o CoT
    cotnfnet train ablation_no_stage1           # Table 4, w/o exposure stage
    cotnfnet train supplementary_lambda_s_1e-3  # Table 8, sparsity sweep
    cotnfnet train supplementary_fuzzysets_k4   # Table 13, granularity sweep

On the press above, `main` trains in roughly 15 minutes and holds well under 2 GB of device
memory. Checkpoints are written atomically to `runs/<experiment>/best.ckpt` whenever validation
AUC improves; the seed is stored in every checkpoint.

## Forwarding — evaluation

    cotnfnet evaluate-run main --checkpoint runs/main/best.ckpt

Reported figures on the NSCWP Round 4 test set (mean ± SD over three seeds), to compare against:

| Endpoint | Metric  | Expected            |
|----------|---------|---------------------|
| onset    | AUC     | 0.884 ± 0.005       |
| onset    | sens.   | 0.812 ± 0.009       |
| severity | mAUC    | 0.841 ± 0.007       |
| severity | κ_w     | 0.703 ± 0.011       |
| decline  | RMSE    | 31.3 ± 1.0 mL/year  |
| decline  | ρ       | 0.791 ± 0.009       |

External proof on Round 1 (`supplementary_external_round1`) is expected near AUC 0.836 ± 0.007.
Severity is the hardest endpoint: per-stage sensitivity for advanced ILO stages stays below 0.5,
consistent with the limits of tabular-only staging.

Inspect the reasoning chain for individual workers:

    cotnfnet infer main --checkpoint runs/main/best.ckpt --count 5

## Finishing — export

    cotnfnet export-onnx main --checkpoint runs/main/best.ckpt --out cotnfnet.onnx

## Compute budget

- 1× NVIDIA A100 40 GB, single device (the loop is DDP-ready; AMP optional via `amp` in
  `settings.yaml`).
- ~15 minutes wall-clock for the 200-epoch primary run; early stopping typically fires well
  before the cap.
- Under 2 GB device memory; inference is sub-millisecond per worker.
- The fuzzy reasoning module holds ~0.18 M parameters; see `docs/deviations.md` for how the
  total parameter count relates to the explicitly specified layer widths.

## Checkpoints

Trained weights are available upon reasonable request. Every checkpoint stores the model state,
optimizer state, seed, epoch, and validation metric, and a resumed run restores the seed.

## Quality gate

    pytest -q
    ruff check .
    mypy --strict src/cotnfnet
