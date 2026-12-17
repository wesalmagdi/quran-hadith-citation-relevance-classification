# Member 3 MLP follow-up: stronger L2 and revised stopping

This follow-up was designed after reviewing the original CV/development results. It is further model development, not an independent blind confirmation. The original E1–E7 files/model/development results remain unchanged. No development examples or labels were loaded/scored in this follow-up.

## Predeclared comparisons

Capacity remains 32 hidden units; semantic inputs and representation choices remain those selected inside the original folds. ReLU/Adam, learning rate 0.001, seed 7, no resampling and maximum 200 epochs stay fixed. U1/U2 extend alpha to 0.1/1. U3 revises custom question-disjoint stopping to 20 initial training epochs and patience 10. The best inner checkpoint is tracked from epoch 1, so its restored epoch can be below 20. U4/U5 test combinations. U0 remains a fallback. No scaling/dropout/new embeddings are added.

All candidates are assessed on the same frozen outer folds, but their outer scores never choose the per-fold winner. U_SELECTED uses inner Macro-F1, then a fresh outer-training refit for the inner-selected epoch budget. Three-fold sample standard deviations are descriptive.

| Trial | Change | Training Macro-F1 | Outer Macro-F1 mean ± std | Gap | Official outer F1 |
|---|---|---:|---:|---:|---:|
| U0 | Parent configuration | 0.9993 | 0.6680 ± 0.0214 | 0.3313 | 0.8472 |
| U1 | Alpha 0.1 only | 0.9281 | 0.6594 ± 0.0110 | 0.2687 | 0.8648 |
| U2 | Alpha 1 only | 0.4733 | 0.4601 ± 0.0031 | 0.0133 | 0.8699 |
| U3 | Revised stopping only | 0.7957 | 0.6413 ± 0.0451 | 0.1544 | 0.8686 |
| U_SELECTED | Chosen on inner validation in each fold | 0.9295 | 0.6530 ± 0.0132 | 0.2766 | 0.8527 |
| U4 | Alpha 0.1 + revised stopping | 0.7784 | 0.6601 ± 0.0334 | 0.1183 | 0.8640 |
| U5 | Alpha 1 + revised stopping | 0.4556 | 0.4555 ± 0.0076 | 0.0000 | 0.8698 |

Inner-selected follow-up minus matched parent outer Macro-F1: -0.0150. The remaining mean training–validation gap is 0.2766. A smaller gap alone does not establish improvement: validation performance must also be considered.

## Final internal choice and additional checkpoint

The original 3996/961 split independently chooses a final candidate using the same six trials. These internal scores are model-selection estimates, separate from the outer table.

- Selected trial: U1; representation: P0-F.
- Settings: `{"alpha": 0.1, "group_stop": false, "hidden_units": 32, "oversample": false}`.
- Full-pool epoch budget: 200.
- Current-runtime parent internal Macro-F1: 0.678837.
- Selected internal Macro-F1: 0.709828; change +0.030991.
- Internal official question F1: 0.873115.
- The additional checkpoint is refitted on all 4957 training-pool rows. It has no new development score.
- Do not attach the original E7 development score to this additional model or replace its checkpoint silently.

## Files and reproducibility

`study_manifest.json` fixes the candidate order/tie rule; `environment.json` records versions/hashes. `fold*_inner_metrics.csv`, `followup_decisions.json`, `followup_fold_metrics.csv`, `followup_cv_summary.csv`, `early_stopping_diagnostics.csv`, `parent_reproduction.csv`, and `followup_frozen_config.json` preserve the selection and results. All train/validation per-class metrics, official scores, confusion matrices, fitting times and parameter counts are recorded. Private artifacts contain checkpoints, histories, question-disjoint split traces, ID-aligned predictions and official scorer logs.

Run `python -m src.member3_followup` or the follow-up notebook using the Member 3 environment. An identical completed run reuses matching checkpoints. Existing different identities are rejected. The original frozen development results remain in `results/phase2/member3_reference/`.
