# Member 3 handoff to Member 4, then Member 5

## Completed stage

E1–E6 controlled comparisons, B0 baseline, three-fold E7 nested selection, final internal selection/refit, once-frozen development predictions, checkpoint verification, diagnostics, tests and report are complete. Existing E5 matrices and frozen folds were reused; no embeddings were regenerated.

## Frozen MLP

- Text/features: P0-F.
- Hidden units: 32; alpha: 0.01; epoch budget: 200; seed: 7.
- Actual selected network has 3,843 inputs and 123,041 trainable parameters. It uses ReLU/Adam, no extra scaler, no resampling and no built-in early stopping.
- Checkpoint: `artifacts/phase2/member3_reference/selected_model.joblib` after extracting `Member3_MLP_Trained_Handoff.tar.gz`.
- Integrity receipt: `artifacts/phase2/member3_reference/selected_model_receipt.json`.
- Small, Git-tracked results: `results/phase2/member3_reference/`.
- Full methods/results: `report/member3_phase2_results.md` and `docs/phase2/member3_methods.md`.
- Error examples/counts: `docs/phase2/member3_error_analysis.md` plus the private error tables in the trained archive.

## Choose the correct comparison table

### Shared three-fold outer assessment

| Model | Macro-F1 mean ± sample std | Official F1 mean ± sample std |
|---|---:|---:|
| B0 | 0.4555 ± 0.0076 | 0.8698 ± 0.0207 |
| E1 | 0.6930 ± 0.0322 | 0.8643 ± 0.0110 |
| E2 | 0.6980 ± 0.0231 | 0.8643 ± 0.0105 |
| E3 | 0.5702 ± 0.0072 | 0.8069 ± 0.0200 |
| E4 | 0.5577 ± 0.0084 | 0.7901 ± 0.0092 |
| E5 | 0.6603 ± 0.0153 | 0.8419 ± 0.0084 |
| E6 | 0.6740 ± 0.0164 | 0.8520 ± 0.0132 |
| E7 | 0.6682 ± 0.0217 | 0.8474 ± 0.0099 |

E7 is the nested selection procedure; different outer folds may choose different semantic configurations. Do not label its CV mean as the score of one globally fixed configuration. The matched-representation optimization effect is in `paired_optimization.csv`.

### Original common single split

If a Transformer can only use one internal split, use the original prepared train/val partitions (3,996/961 rows; 309/78 disjoint questions) and compare with this separate table. Do not compare a single-split Transformer point directly against the three-fold mean.

| Model | Internal Macro-F1 | Internal official F1 |
|---|---:|---:|
| B0 | 0.4580 | 0.8594 |
| E1 | 0.7096 | 0.8695 |
| E7 | 0.6820 | 0.8424 |

These internal scores were used for selection and are labeled as model-selection estimates.

### Previously examined development — final frozen models

| Model | Macro-F1 | Official F1 |
|---|---:|---:|
| B0 | 0.3487 | 0.6177 |
| E1 | 0.5160 | 0.5222 |
| E7_fixed_semantic_control | 0.6352 | 0.6057 |
| E7 | 0.6390 | 0.6212 |

The frozen E7 model improves development scores relative to the freshly reproduced E1 in this runtime, while the nested semantic procedure has lower outer CV scores than lexical E1. Both findings must be reported. The official development margin above B0 is small; the ordinary/official metrics are distinct. This development partition was already examined in Phase 1, not an untouched blind test.

## Member 4: your next stage

- Implement the planned AraT5v2 encoder–decoder classifier with native tokenizer and shared P1 text. Do not use E5 vectors or `query:` prefixes as AraT5 inputs.
- Use the same prepared rows and question grouping. Use the frozen outer folds if feasible. If using the original common split, keep its comparison separate as above.
- Select settings/checkpoint using grouped internal validation. Freeze first, then refit/score development once using the shared evaluator.
- Preserve the record keys and emit binary predictions in original row order. The shared evaluator checks one-to-one ID/label alignment and calls the original official scorer.
- Pass your checkpoint/config/predictions/metrics to Member 5. Member 5 implements AraBERT and consolidates already saved results without retraining other members.

## Checkpoint verification

After restoring the archive and installing Member 2’s features:

```powershell
python -m src.member3_predict --expected results/phase2/member3_reference/E7_development_predictions_ids.csv
```

Expected: 282 ID-aligned predictions and an exact match with the recorded IDs/predictions, without training or scoring.

## Validation and storage

- 234 automated tests passed, including all original 214 tests.
- All 13 notebook code cells executed in order through IPython, including the exact 282-row saved-model prediction check. This host restricts Jupyter TCP kernel startup; the notebook's Python execution was verified in-process, while VS Code's interface itself was not exercised.
- Member 2 archive checksum, all 12 matrices and the frozen fold manifest were verified.
- Full real-data E1–E7 and final frozen evaluation were executed on CPU. Versions and source/data hashes are saved.
- Binary checkpoints, raw-text official scorer artifacts and error cases are shared in `Member3_MLP_Trained_Handoff.tar.gz`; the ignored archive directory is not a Git commit payload.
- The baseline historical score was not exactly reproduced in this runtime; Member 1’s unchanged baseline implementation returned the same fresh result as Member 3’s implementation. Historical and fresh scores are kept separate.

## Suggested PR description

Implements Member 3’s controlled MLP comparisons E1–E6 and nested semantic optimization E7 using the existing E5 features and frozen question-grouped folds. Adds resumable CPU training, a frozen full-pool checkpoint/prediction interface, fold/common-split/development comparisons, diagnostics, tests, methods and handoff documentation. The shared evaluator gains optional log capture without changing its scoring behavior.

Validation: 234 tests passed; complete real-data fold and final frozen evaluations; checkpoint predictions reloaded and checked. Findings are mixed across CV/development and are reported without tuning on development or claiming overfitting is solved.
