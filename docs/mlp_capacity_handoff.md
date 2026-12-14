# Member 1 handoff

Use [the baseline guide](mlp_baseline.md) to reproduce the original MLP and majority baseline. The original partitions contain 3,996 training rows, 961 validation rows, and 282 reserved development rows. Use `results/mlp_baseline/grouped_folds.csv` for the shared three-fold comparison and join features by `question_id`, `Response_ID`, and `Annotation_ID`.

## Results to carry forward

The finalized MLP is the original Version C model with one 64-unit layer and alpha 0.0001. It leads the candidates on the original internal validation split. Run `python -m src.final_mlp` to refit it on all 4,957 retained rows and save the fitted feature builder and classifier together. The command writes the local model to `results/predictions/final_mlp/model.joblib` and records its settings and scores in `results/mlp_baseline/final_model.json`. Load only a model file you trust, using the scikit-learn version recorded with it.

| Comparison | Original MLP | Selected lexical candidate |
| --- | ---: | ---: |
| Internal validation macro-F1 | 0.7194 | 0.7052 |
| Reserved development macro-F1 | 0.5078 | 0.5479 |
| Reserved development official F1 | 0.5123 | 0.5550 |

The lexical candidate used Version C, 2,000 chi-square features, one 64-unit layer, and alpha 0.01. The [optimization notebook](../notebooks/mlp_lexical_optimization.ipynb) selects it among the new lexical candidates on validation, then refits on train plus validation. The original MLP scored higher on internal validation. On the previously examined development set, the candidate found 106 of 151 relevant citations, compared with 93 for the original MLP. The candidate reached the training epoch cap. Its development result belongs to this configuration only.

## What the overfitting checks showed

Run `python -m src.mlp_capacity_check` from the repository root to reproduce the lexical capacity comparison. Read `results/mlp_lexical_optimization/capacity_summary.csv` for the best checkpoint of each configuration and `capacity_check.csv` for the training curve. All runs use the original preprocessing and the same 2,000 lexical features selected using training labels only.

The best new checkpoint by internal validation macro-F1 used one 32-unit hidden layer, L2 alpha 0.01, seed 7, and 55 epochs. The 64-unit, 35-epoch result was effectively tied and stopped earlier. Neither exceeded the historical 0.7194 validation macro-F1. The two-layer model nearly perfectly fitted its training rows but performed worse on validation. This supports a capacity-related explanation in this experiment. It does not establish that the model needs semantic features or explain the full development gap.

The separate grouped screening used 32 units and 35 epochs for all four runs. Mean validation macro-F1 was 0.6732 with context, 0.5611 without context, 0.6712 with stronger L2, and 0.6907 with context and training-only oversampling. Train macro-F1 for the oversampled model was 0.9441, so the gap remained. Oversampling improved two of three folds. These are exploratory model-selection results from `grouped_diagnostics.csv`, recorded from the session run. They do not replace the final development result.

## What Member 2 needs

- Keep the frozen citation IDs and return IDs alongside each feature row. The original text and lexical inputs give the semantic features a common evaluation set.
- Use the shared lexical comparison and the 32-unit MLP settings in `capacity_selected.json` as a candidate for a matched comparison. Fit a fresh classifier for each input representation. Lexical weights and the chi-square selector cannot be reused on semantic columns.
- Hold the classifier settings fixed when comparing inputs. Fit learned transforms within each training fold. Use a group-disjoint inner split if tuning again before scoring an outer fold.
