# Member 1 handoff

Use the **finalized 64-unit MLP configuration** as the classifier for the next matched lexical and semantic comparison. The other MLP settings below are experiments.

## Results to carry forward

The [finalized MLP](../results/mlp_baseline/final_model.json) is the original Version C model with one 64-unit layer and alpha 0.0001. It led the original internal validation comparison. The table shows why the lexical candidate is worth reporting while the official selection follows validation.

| Comparison | Original MLP | Selected lexical candidate |
| --- | ---: | ---: |
| Internal validation macro-F1 | 0.7194 | 0.7052 |
| Reserved development macro-F1 | 0.5078 | 0.5479 |
| Reserved development official F1 | 0.5123 | 0.5550 |

The lexical candidate used Version C, 2,000 chi-square features, one 64-unit layer, and alpha 0.01. The [optimization notebook](../notebooks/mlp_lexical_optimization.ipynb) selects it among the new lexical candidates on validation, then refits on train plus validation. The original MLP scored higher on internal validation. On the previously examined development set, the candidate found 106 of 151 relevant citations, compared with 93 for the original MLP. The candidate reached the training epoch cap. Its development result belongs to this configuration only.

## What the overfitting checks showed

Run `python -m src.mlp_capacity_check` to reproduce the layer and regularization comparison. [capacity_check.csv](../results/mlp_lexical_optimization/capacity_check.csv) records every measured checkpoint. The command prints the best checkpoint for each configuration. All runs use the same 2,000 lexical features selected using training labels only. In the earlier run of the 64-unit setting, validation macro-F1 at epoch 1 was 0.4580.

The best new checkpoint by internal validation macro-F1 used one 32-unit hidden layer, L2 alpha 0.01, seed 7, and 55 epochs. The 64-unit, 35-epoch result was effectively tied and stopped earlier. Neither exceeded the historical 0.7194 validation macro-F1. The two-layer model nearly perfectly fitted its training rows but performed worse on validation. This supports a capacity-related explanation in this experiment. It does not establish that the model needs semantic features or explain the full development gap.

The separate grouped screening used 32 units and 35 epochs for all four runs. Mean validation macro-F1 was 0.6732 with context, 0.5611 without context, 0.6712 with stronger L2, and 0.6907 with context and training-only oversampling. Train macro-F1 for the oversampled model was 0.9441, so the gap remained. Oversampling improved two of three folds. These are exploratory model-selection results from `grouped_diagnostics.csv`, recorded from the session run. They do not replace the final development result.

## Reproduce and hand over

From the repository root, use the prepared data and official scorer described in the README:

```powershell
python -m src.grouped_splits
python -m src.mlp_baseline
python -m src.final_mlp
```

- **Shared folds.** [grouped_folds.csv](../results/mlp_baseline/grouped_folds.csv) assigns each of the 4,957 retained citations to one validation fold. For fold `k`, hold out rows where `validation_fold == k` and fit on the other rows. Join features by `question_id`, `Response_ID`, and `Annotation_ID`. The [split audit](../results/mlp_baseline/split_audit.json) records counts and class balance for the original 3,996 training, 961 validation, and 282 reserved development rows.
- **Baseline reproduction.** [metrics.csv](../results/mlp_baseline/metrics.csv) records train and validation scores and timing for the original MLP and majority baseline. [run.json](../results/mlp_baseline/run.json) records the environment and the match with historical scores. Generated prediction TSVs and the training reference stay local.
- **Final refit.** The final command trains on all 4,957 retained rows and saves the feature builder and classifier together at `results/predictions/final_mlp/model.joblib`. The artifact stays local. Use the scikit-learn version recorded with it and load only trusted files.
- **Next comparison.** Hold the [finalized classifier settings](../results/mlp_frozen_config.json) fixed and fit a fresh MLP for each representation on the same folds. Fit learned transforms on the training portion only. If tuning again, use a separate question-disjoint inner split. The 32-unit configuration in `capacity_selected.json` records an experimental checkpoint.
