# Implementation Map

Every numbered equation, the single algorithm box, all reported tables and ablations, and the
evaluation protocol are traced to the module that realizes them.

## Equations and algorithm

| Paper item | Eq./Alg. | File | Symbol/object | Notes |
|---|---|---|---|---|
| Forward composition h, (r1,r2,r3), (ŷ) | Eq. 1 | `network.py`, `rounding/cascade.py`, `tooling/heads.py` | `CotNfnet.forward` | wiring of the three modules |
| Static encoder FC-BN-GELU | Eq. 2 | `sewing/static_path.py` | `StaticEncoder` | W1∈128×d, W2∈128×128, W3∈64×128 |
| BiGRU sequence path | Eq. 3 | `sewing/sequence_path.py` | `SequencePath` | 32 per direction -> 64 |
| Additive temporal attention | Eq. 4 | `sewing/sequence_path.py` | `TemporalAttention` | softmax over T, weighted sum |
| Static+sequence fusion projection | Eq. 5 | `sewing/fuse.py` | `Fusion` | W_f∈64×128, concat then linear |
| Gaussian membership μ_{m,k} | Eq. 6 | `rounding/membership.py` | `GaussianMembership` | learnable c, σ |
| Rule firing strength w_r = ∏ μ | Eq. 7 | `rounding/rules.py` | `rule_strength` | product over selected sets |
| First-order TSK consequent z_r | Eq. 8 | `rounding/rules.py` | `TskConsequent` | p_r·h0 + q_r |
| Weighted-average stage output r_k | Eq. 9 | `rounding/stage.py` | `FuzzyStage.forward` | normalized firing-weighted mean |
| L1 firing-strength sparsity | Eq. 10 | `gilding/sparsity.py` | `firing_l1` | Σ_k Σ_r ‖w_r^{(k)}‖_1 |
| Onset head (sigmoid) | Eq. 11 | `tooling/heads.py` | `OnsetHead` | σ(w·[r1‖r2‖r3]+b) |
| Severity head (softmax, 4 class) | Eq. 12 | `tooling/heads.py` | `SeverityHead` | ordinal 0–3 |
| Decline head (linear) | Eq. 13 | `tooling/heads.py` | `DeclineHead` | mL/year |
| Total loss L | Eq. 14 | `gilding/objective.py` | `CotNfnetLoss` | BCE + λ1·ordCE + λ2·Huber + sparsity |
| Training procedure | Alg. 1 | `press/loop.py` | `Trainer.fit` | Kaiming init, AdamW, prune τ=1e-3, best-val-AUC ckpt |

## Stage configuration (§3.4–3.5)

| Stage | Inputs M_k | Sets K_k | Max rules R'_k | Carried fact | File |
|---|---|---|---|---|---|
| 1 Exposure risk | 5 | 3 | 30 | h0 | `rounding/cascade.py` |
| 2 Susceptibility | 4 | 3 | 25 | [r1‖h0] | `rounding/cascade.py` |
| 3 Outcome integration | 3 | 4 | 20 | [r2‖r1‖h0] | `rounding/cascade.py` |

## Datasets and splits (§4.1, Table 1)

| Item | Where | File | Notes |
|---|---|---|---|
| Round 4 cohort (n=3194) | Table 1 | `folios/synthetic.py`, `folios/nscwp.py` | primary; 70/15/15 stratified split |
| Round 1 cohort (n=4064) | Table 1 | `folios/synthetic.py`, `folios/nscwp.py` | external validation only |
| Feature schema (18/15 static + spirometry) | §4.1 | `folios/schema.py` | TypedDict column map |
| Variable-length collate | §3.1 | `folios/collate.py` | pad + length mask |

## Metrics and statistics (§4.3)

| Metric | Endpoint | File | Notes |
|---|---|---|---|
| AUC, sensitivity, specificity, F1 | onset | `collation/binary.py` | threshold from val |
| macro-AUC (OvR), κ_w, macro-F1 | severity | `collation/ordinal.py` | quadratic-weighted kappa |
| RMSE, MAE, ρ | decline | `collation/regression.py` | Pearson correlation |
| paired bootstrap 10,000, α=0.05 | all | `collation/significance.py` | Efron & Tibshirani 1993 |
| per-class severity sensitivity S0–S3 | Table 6 | `collation/ordinal.py` | one-vs-rest sensitivity |

## Reported tables and ablations

| Table | Content | Realized by |
|---|---|---|
| Table 1 | cohort summary stats | `folios/synthetic.py` marginals |
| Table 2 | main results Round 4 | `configs/experiment/main.yaml` + `appraisal/report.py` |
| Table 3 | external validation Round 1 | `configs/experiment/supplementary_external_round1.yaml` |
| Table 4 | ablation study | `configs/experiment/ablation_*.yaml` |
| Table 5 | ILO concordance | `appraisal/concordance.py` |
| Table 6 | per-class severity sensitivity | `collation/ordinal.py` |
| Table 7 | computational cost | `appraisal/cost.py` (param/timing probe) |
| Table 8 | λs sensitivity | `configs/experiment/supplementary_lambda_s_*.yaml` |
| Table 9 | λ1/λ2 sensitivity | `configs/experiment/supplementary_taskweights_*.yaml` |
| Table 11 | missing-data robustness | `configs/experiment/supplementary_missing_*.yaml`, `folios/missingness.py` |
| Table 12 | qualitative rule chains | `appraisal/verbalize.py` |
| Table 13 | fuzzy-set count K sweep | `configs/experiment/supplementary_fuzzysets_k*.yaml` |
| Table 14 | explanation-quality (faithfulness/compactness) | `appraisal/explanation.py` |

## Ablation variants (Table 4)

| Variant | Toggle | Config |
|---|---|---|
| w/o CoT (flat TSK) | single-stage fuzzy | `ablation_flat_tsk.yaml` |
| w/o Stage 1 | drop exposure stage | `ablation_no_stage1.yaml` |
| w/o Stage 2 | drop susceptibility stage | `ablation_no_stage2.yaml` |
| w/o Stage 3 | drop integration stage | `ablation_no_stage3.yaml` |
| w/o sparsity (λs=0) | disable L1 | `ablation_no_sparsity.yaml` |
| w/o sequential encoder | drop BiGRU path | `ablation_no_gru.yaml` |
| w/o multi-task | single-endpoint heads | `ablation_single_task.yaml` |
| Stages 1&2 removed | drop both | `ablation_no_stage12.yaml` |

## Figures

| Figure | Content | Coverage |
|---|---|---|
| Fig. 1 | graphical abstract | conceptual; no code object |
| Fig. 2 | system design | realized by `sewing`+`rounding`+`tooling`+`gilding` |
| Fig. 3 | computational pipeline | realized by `CotNfnet.forward` |
| Fig. 4 | results panel | `appraisal/report.py` aggregation |
| Fig. 5 | SHAP / rule-activation | `appraisal/explanation.py` (rule-activation matrix) |
