# Deviations

Entries record any departure from the paper, each with a paper-section link and a justification.

## D1 — Data Availability base URL replaced with per-dataset URLs
- Paper location: Data Availability statement (p. 34) and §4.1 footnote 1.
- Paper prints `https://www.cdc.gov/niosh/data/datasets/` as the access point for NIOSH
  Datasets 1002 and 1003.
- Observed: the base listing URL returns 404 / connection-reset after the 2024–25 CDC site
  reorganization. The two per-dataset pages resolve and carry the correct titles:
  - Round 4 -> `https://www.cdc.gov/niosh/data/datasets/1003/default.html`
  - Round 1 -> `https://www.cdc.gov/niosh/data/datasets/1002/default.html`
- Action: we cite the live per-dataset URLs. The dead base URL is dropped.

## D2 — Synthetic cohort stands in for the extracted tabular view
- Paper location: §4.1, Table 1.
- The public CDC files do not expose the paper's exact extracted view (18/15 static features,
  ILO profusion target, aligned variable-length spirometry). We ship a deterministic synthetic
  cohort whose marginals match Table 1, plus a real-data adapter that documents the column
  mapping against the public files. No claim of numeric reproduction of Table 2 from synthetic
  data; the synthetic path exists so the pipeline runs end-to-end offline.

## D3 — Total parameter count honours the explicit layer widths, not Table 7's headline
- Paper location: Eq. (2)-(5) (encoder widths W1∈128×d, W2∈128×128, W3∈64×128, BiGRU 32/dir),
  §3.5 L328 (post-pruning rule counts), §3.7 (0.18 M parameters in the fuzzy module), Table 7
  (1.47 M total parameters).
- The widths fixed by Eq. (2)-(5) make the encoder ~47 k parameters; with the per-stage TSK
  consequents sized so the fuzzy reasoning module lands at 0.18 M (matching §3.7 exactly, via
  `stage_dim = 27`), the assembled network totals ~0.23 M parameters.
- Reaching the 1.47 M headline in Table 7 would require inflating the explicitly specified layer
  widths, which violates R1. We honour the equation-level specification and the §3.7 fuzzy-module
  figure, and record that the global total is below Table 7. `stage_dim` is exposed in
  `configs/model/cotnfnet.yaml` for anyone who wants to scale the consequents up.

(Any further deviation introduced during implementation is appended here with the same format.)
