# Member 3 methods — new final plan

## Inputs and provenance

The source baseline is online main `7ce35106c8467e9b663fc2198268ca457d2fb21e`. Member 1's original MLP is read from `results/mlp_frozen_config.json`; the separate capacity/chi-square experiments are not substituted for that control. Member 1's committed grouped-fold manifest is reused unchanged. Member 2's archive hash, E5 checkpoint config, source commit and exact fold assignments are verified before installation.

The 4,957 retained rows comprise 387 question groups. Their original split remains 3,996/961. The development partition has 282 rows/111 questions. The loader joins by question_id/Response_ID/Annotation_ID and rejects misalignment. IDs and labels are not model features. No E5 model is retrained or re-extracted, and no development data is fitted by any transformation.

P0 and P1 are applied through Member 2's `preprocess_phase2`. The existing FeatureBuilder remains unchanged. Frozen E5 D/E/F arrays are consumed through the existing reusable loader and are not rescaled in the primary controls. Signed embedding coordinates/products are valid MLP inputs.

## E1–E6 fixed controls

All controls use the original 64-unit ReLU layer, Adam, alpha 0.0001, learning rate 0.001, batch 128, maximum 200 epochs, seed 7 and no resampling. Their only experimental change is the assigned text/feature representation. The input dimension and consequently parameter count necessarily differ.

The original lexical vocabulary/IDF/scaling is freshly fitted on each outer training partition. Deterministic cleaning can be applied to all text beforehand; it learns no statistics. Frozen semantic vectors can also be loaded before CV because E5 was not fitted on this dataset. No vocabulary fitted on the complete pool is reused inside CV.

The same three frozen outer folds assess every controlled representation. Primary selection/interpretation uses two-class Macro-F1, with the actual official question-level F1 as an essential separate result. Training and scoring metrics are recorded on the same fit, including each class, balanced accuracy, confusion matrix, fit/inference times and parameter counts.

## E7 nested procedure

The complete representation + hyperparameter selection algorithm is assessed inside each outer fold:

1. Take only that outer fold's training rows.
2. Use GroupShuffleSplit with question_id groups, validation fraction 0.2, seed `7 + outer_fold`; retry deterministically only if one class is absent.
3. On these inner fit/validation rows, compare P1-D/E/F and P0-F using the fixed original MLP. Choose the highest inner Macro-F1; a tie keeps the first predeclared candidate.
4. On that inner-selected representation, compare the original baseline; 32/64 units × alpha 0.001/0.01 × custom stopping off/on; and one separate original-settings oversampling candidate. There are ten candidates. The baseline is an explicit fallback. A Macro-F1 tie retains the first predeclared configuration, without consulting outer or development results.
5. For custom stopping, use partial_fit once per epoch and a persistent seeded NumPy RandomState object, so the shuffle RNG advances across calls. Built-in sklearn early_stopping stays False. Checkpoint the complete best model on inner Macro-F1; patience 5, minimum improvement 0.0001, cap 200 epochs. Restore the best checkpoint, not the final patience epoch.
6. Refit a fresh selected model on all outer training rows for the selected inner epoch budget, then score the outer validation rows. Its labels never choose representation, parameters or epoch.
7. Also score a fixed original MLP on the same inner-selected representation for a matched optimization comparison.

The selected representation/configuration may vary across folds. Therefore E7's outer mean/std describes this adaptive procedure, not a single globally optimized configuration. Inner-grid summaries are selection diagnostics, grouped by representation/configuration and showing the number of inner folds represented; they are not unbiased outer scores.

Oversampling duplicates only inner/outer training examples as applicable, using the training class counts. Evaluation rows and their prevalence remain unchanged. This is the optional imbalance method supported by the pinned sklearn version; unsupported MLP class/sample weighting arguments are not used. Dropout, additional scaling and sentence-selection variants are optional extensions and were not added to this primary small study.

## Final choice and checkpoint

After the CV protocol, the final representation and settings are selected on the original 3,996/961 question-disjoint internal split using the same two-stage rule. This is a separate model-selection table, not a replacement for nested CV. The chosen feature/config and epoch budget are written before fitting/scoring development. A fresh model is refitted on all 4,957 training-pool rows for exactly that budget, then saved with preprocessing/encoder feature configuration, training IDs, environment and an integrity receipt.

The frozen JSON's `phase1_base_parameters` field explicitly identifies the original Phase 1 control defaults; `spec` contains selected overrides (hidden_units, alpha, custom stopping and oversampling). For the original E7 checkpoint, `spec.hidden_units=32` and `spec.alpha=0.01` are the selected values. The implementation applies these overrides when constructing the actual MLP. Inference uses the saved fitted model itself.

Older saved checkpoints used the label `parameters` for the same Phase 1 defaults. The frozen-config receipt hash canonicalizes that field name only, accepting either schema without changing the trained weights or rescoring. Parameter values and selected settings remain integrity-protected. Historical model binaries, predictions, scores and follow-up provenance hashes are retained as originally recorded.

Only then is development loaded for final scoring. The selected E7 model, the original lexical E1 control, an original-settings semantic control on the selected representation, and B0 are assessed once. Existing final results are reused, and incompatible frozen identities are rejected. Development was examined in Phase 1, so no blind-test claim is made and no iterative retuning is performed from its scores.

## Artifacts and reproducibility

All individual fitting runs are keyed by the data, fold manifest, representation/configuration, source hashes, package versions and training/scoring indices. Model and JSON/CSV writes are committed atomically. Interrupted work can reuse completed matching runs. Model caches, raw-text scorer references/predictions, histories and full error cases remain in the ignored artifacts directory. Small aggregate tables, ID-only predictions, reports and code are the Git handoff.

The measured reference run and new local runs are separated to avoid mixing results from different numerical environments. Exact historical baseline scores were not reproduced here; the fresh implementation was cross-checked against Member 1's unchanged baseline code, which returned the same fresh metrics. The discrepancy's cause was not isolated. Historical scores are retained separately.

Validation completed with 234 automated tests and full real-data E1–E7/frozen development execution. All 13 notebook code cells were executed sequentially using IPython in-process, and the saved checkpoint reproduced all 282 recorded development IDs/predictions exactly. This host blocks Jupyter TCP kernel startup; VS Code's interface was not tested. The CPU exposed by the host is AMD EPYC 9V45 96-Core Processor; the study limits numerical-library threads to two and does not claim access to all host cores.

## Interpretation

P1-C vs P0-C tests cleaning within the lexical pipeline. P1-E vs P1-D tests added semantic relationships. P1-F vs P1-E tests context. P1-F vs P0-F tests cleaning within semantic F. P1-C vs P1-F compares complete lexical/semantic pipelines with matched input fields, not only an embedding algorithm, because feature dimensions/parameter counts differ.

There are only three outer folds; report sample standard deviations and avoid statistical significance claims from small differences alone. The 282 development rows are also question-correlated. Training/validation gaps remain visible and overfitting is not described as eliminated. Class-prevalence shift and overfitting are separate issues. An ordinary Macro-F1 gain does not imply an official-F1 gain.
