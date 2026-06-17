# Project Context

    project_name       : cotnfnet                                   [HIGH]
    domain             : occupational lung-disease risk             [HIGH]
                         stratification — tabular + longitudinal
                         spirometry, multi-endpoint neuro-fuzzy
    framework          : PyTorch 2.x, plain torch.nn (hand-written  [HIGH]
                         fuzzy layers; no third-party ANFIS lib)
    venue              : EAAI (Engineering Applications of          [HIGH]
                         Artificial Intelligence)
    primary_datasets   : 2 datasets (see §6)                        [HIGH]
    compute_target     : 1x NVIDIA A100 40 GB                       [HIGH]
    hparams_reference  : §4.4 + §3.6 + Tables 7/8/9/13              [HIGH]
    supp_path          : none
    extra_signals      : 1 algorithm box, 14 numbered equations,
                         14 tables, 5 figures, no released
                         checkpoints, ethics section present

    NEEDS_USER_DECISION: 0
    Build mode         : local build only (no remote publication)

---

## 1. project_name — `cotnfnet`  [HIGH]

The model is named CoT-NFNet (Chain-of-Thought Neuro-Fuzzy Network), Abstract and §3.2
("the CoT-NFNet architecture is composed of three sequential modules"). Stopwords stripped
from the title leave the three content tokens *chain-of-thought / neuro-fuzzy / network*,
which collapse to the established model abbreviation. Package name `cotnfnet`.

## 2. supp_path — `none`  [HIGH]

No supplementary file accompanies the manuscript. The sibling PDFs in `paper/` are unrelated
submissions (npj PO / TMI titles) and are not cross-referenced from this paper. All algorithm
boxes, equations and tables are inline in the main PDF (36 pages).

## 3. domain — occupational lung-disease risk stratification  [HIGH]

Multi-endpoint prediction over tabular worker records plus variable-length longitudinal
spirometry. Targets (§3.1, L240–250): binary CWP onset, ordinal ILO severity (0–3), continuous
annual FVC decline rate. Not generic ML — the task encodes the occupational-medicine reasoning
chain exposure -> susceptibility -> outcome (§3.4).

## 4. framework — PyTorch 2.x, plain `torch.nn`  [HIGH]

§4.4 L430 states "PyTorch (version 2.1) was employed". The fuzzy machinery (Gaussian membership
Eq. 6, product rule strength Eq. 7, first-order TSK consequents Eq. 8, weighted aggregation
Eq. 9, L1 firing-strength sparsity Eq. 10) has no faithful off-the-shelf implementation and is
written by hand against `torch.nn`. Encoder uses BatchNorm (Ioffe & Szegedy 2015) and GELU
(Hendrycks & Gimpel 2016); sequence path uses a BiGRU (Cho et al. 2014) with additive temporal
attention (Bahdanau et al. 2015). Optimizer AdamW (Loshchilov & Hutter 2019).

## 5. venue — EAAI  [HIGH]

(a) Manuscript filename prefix `EAAI_...`. (b) §2.1 cites prior work "published in this journal"
— Zhao & Shen (2024) and Ala et al. (2024), the latter listed in References as *Eng. Appl.
Artif. Intell.* 131, 107889. Together these fix the venue as Engineering Applications of
Artificial Intelligence.

## 6. primary_datasets  [HIGH]

Both cohorts come from the NIOSH National Study of Coal Workers' Pneumoconiosis (NSCWP),
U.S. public domain.

### 6.1 NSCWP Round 4 — primary evaluation
- name / version: NSCWP Round 4 (1985–1988; Attfield & Kuempel 2008), NIOSH Dataset 1003.
- size: n = 3,194 underground bituminous coal miners.
- license: U.S. Government public domain (NIOSH/CDC), no use restriction.
- access URL (verified live): https://www.cdc.gov/niosh/data/datasets/1003/default.html
- key statistics (Table 1): onset prevalence 26.8 %; severity 0/1/2/3 = 73.2/15.1/8.2/3.5 %;
  mean age 46.1 ± 10.3; mean cumulative dust index 52.4 ± 36.8 mg·yr/m³; 18 static features;
  median 4 spirometric time points; 100 % male.

### 6.2 NSCWP Round 1 — external validation
- name / version: NSCWP Round 1 (1969–1971; Attfield & Seixas 1995), NIOSH Dataset 1002.
- size: n = 4,064 miners, 31 mining sites.
- license: U.S. Government public domain (NIOSH/CDC).
- access URL (verified live): https://www.cdc.gov/niosh/data/datasets/1002/default.html
- key statistics (Table 1): onset prevalence 33.2 %; severity 66.8/17.9/10.4/4.9 %; mean age
  41.7 ± 11.8; mean cumulative dust index 89.3 ± 54.1; 15 static features; median 2 time points.

### 6.3 Link-verification note (deviation logged)
The base listing URL printed in the paper's Data Availability statement
(`https://www.cdc.gov/niosh/data/datasets/`) returns 404 / connection-reset after the 2024–25
CDC site reorganization. The two per-dataset pages above resolve and are indexed with the
correct titles, so we use them in place of the dead base URL. Because the public CDC files do
not expose the paper's exact extracted view (18/15 static features + ILO profusion + aligned
longitudinal spirometry), the loader ships a deterministic synthetic cohort whose marginals
match Table 1, plus a real-data adapter documenting the column mapping against the public files.

## 7. compute_target — 1x NVIDIA A100 40 GB  [HIGH]

§4.4: "The NVIDIA A100 (40 GB) was the sole GPU". Single device, no DDP required (code stays
DDP-ready). Table 7: 1.47 M parameters, train time 15.3 min, inference 0.22 ms/sample, 1.6 GB
GPU memory. §3.7: 0.18 M of the parameters reside in the fuzzy reasoning module; ~4200 FLOPs per
sample in the fuzzy module vs 1.2 M multiply-adds in the encoder. Precision not stated -> fp32
default (PINN-style double-backward not present, but fp32 is the faithful baseline; AMP optional
via config).

## 8. hparams_reference  [HIGH]

Primary source §4.4 (Implementation Details) and §3.6 (Training Objective), corroborated by
Tables 8 (λs sweep), 9 (λ1/λ2 sweep), 13 (fuzzy-set count K sweep).

- optimizer: AdamW; learning rate 3e-4; weight decay 1e-4; batch size 128.
- epochs: 200, early stopping after validation plateau (~epoch 20).
- init: Kaiming (He et al. 2015), Alg. 1 L1.
- seeds: {42, 123, 2024}; report mean ± SD; five-fold cross-validation for tuning.
- loss weights: λ1 = 0.8 (severity), λ2 = 1.2 (decline) — Eq. 14, §3.6 L347.
- sparsity coefficient: λs = 5e-4 (§4.4 L433); pruning threshold τ = 1e-3 mean firing (Alg. 1 L9).
- encoder: static FC 3-layer with W1∈R^{128×d}, W2∈R^{128×128}, W3∈R^{64×128}, BN+GELU (Eq. 2);
  single-layer BiGRU (32 per direction -> 64) + additive temporal attention (Eq. 3–4);
  fusion projection W_f∈R^{64×128} (Eq. 5).
- fuzzy stages: Stage 1 M1=5 input groups, K1=3 fuzzy sets, ≤30 rules; Stage 2 M2=4, K2=3,
  ≤25 rules; Stage 3 M3=3, K3=4, ≤20 rules; post-pruning ~45 active rules
  (18±4 / 15±3 / 12±2 per stage, §3.5 L328).

## 9. extra_signals  [HIGH]

- algorithm boxes: 1 (Algorithm 1, Training procedure for CoT-NFNet).
- numbered equations: 14 (Eq. 1–14).
- tables: 14 (Table 1 cohort stats … Table 14 explanation-quality comparison).
- figures: 5 (Fig. 1 graphical abstract, Fig. 2 system design, Fig. 3 pipeline, Fig. 4 results
  panel, Fig. 5 SHAP/rule-activation panel).
- released checkpoints: none. Paper states code released upon acceptance; this repo marks
  weights "available upon reasonable request".
- proprietary tokenizer: none.
- SI-only experiments: none; every reported analysis is in the main text.
- ethics: present — de-identified public NIOSH/CDC data, NSCWP nonresearch designation,
  operational screening requires professional and regulatory validation (§5.3 L711, Ethics).
- README must not reproduce a verbatim code-availability statement or a citation/BibTeX block.

Ready to proceed to Turn 1.
