# Member 1 handoff

From the repository root, use the prepared data and official scorer described in the README:

```powershell
python -m src.grouped_splits
python -m src.mlp_baseline
```

The original train, validation, and development partitions are unchanged. The split audit checks them against the committed question IDs, counts missing and duplicate fields, and reports class prevalence. Development contributes only to the audit.

`results/mlp_baseline/grouped_folds.csv` assigns each retained citation to one validation fold. For fold `k`, use rows with `validation_fold == k` for validation and all other rows in the manifest for fitting. Join using `question_id`, `Response_ID`, and `Annotation_ID` so the assignment follows the citation even if row order changes. `pool_index` is the zero-based position in the original train-then-validation concatenation. Fit learned feature transformations on each training fold independently. Use a separate group-disjoint inner split when tuning or early stopping and reporting an independent outer score.

The baseline command trains the frozen Version C MLP once on the original train split. It scores that model and the always-relevant baseline on both train and internal validation. `metrics.csv` includes ordinary macro-F1, official question F1, per-class metrics, accuracy, balanced accuracy, confusion matrices, and timing. `run.json` records the installed software versions and compares the reproduced validation metrics with the historical values.

Prediction TSVs and official score JSONs are written locally under `results/mlp_baseline/predictions/`. The TSVs contain source citation text and stay out of Git, as does the generated training reference. The historical results remain in their original files.
