# Member 3 — PCA and imbalance optimization: reproducibility guide

This work starts from main at merge **14c726f** (PR #21). The previously merged Member 3 PR #20 (b840e4d, commits b4ef9ba and f89943e) is not modified. Member 2's audit, PCA and SMOTE implementation and Member 4/5's transformer work are also untouched.

## Setup

From the repository root, using the team's Python environment (the reference run used Python 3.12, scikit-learn 1.5.2, NumPy 2.2.6, pandas 2.2.3, scipy 1.17.0 and imbalanced-learn 0.14.2):

```powershell
python -m pip install -r requirements-member3.txt
python -m src.download_data
python -m src.download_data --verify
python -m src.prepare_data
```

Use the three supplied archives. Verify the SHA-256 hashes from
`docs/phase2/member2_optimization_handoff.md` (PowerShell: `Get-FileHash <archive> -Algorithm SHA256`).
Extract them to a temporary location or the appropriate ignored artifact directory:

- Original `member3_handoff.tar.gz`: extract its `member3_handoff/features/` directory into `artifacts/phase2/features/`.
- `member3_pca_handoff.tar.gz`: extract into `artifacts/phase2/` (creates `pca/`).
- `member3_smote_handoff.tar.gz`: extract into `artifacts/phase2/` (creates `augmentation/`).

The final paths must contain `features/P1/train/F.npy`, `features/P0/train/F.npy`, `pca/fold1/inner/train/F1.npy` and `augmentation/fold1/inner/F1/train_augmented.npy` relative to `artifacts/phase2/`. Retain the original dev features for final inference only. Do not commit the archives or generated artifacts.

## Reproduce without overwriting committed results

The checked-in CSVs and notebook already contain the completed run. The CLI rejects a run if the target results directory already has a frozen configuration, preventing accidental re-selection/re-evaluation. Create a fresh configuration with separate output paths:

```powershell
python -c "import json,pathlib; p=pathlib.Path('configs/member3_pca_smote.json'); c=json.loads(p.read_text()); c['results_directory']+='_repro'; c['artifact_directory']+='_repro'; pathlib.Path('configs/member3_pca_smote.local.json').write_text(json.dumps(c,indent=2))"
python -m src.member3_pca_smote --config configs/member3_pca_smote.local.json --verify-only
python -m pytest -q
python -m src.member3_pca_smote --config configs/member3_pca_smote.local.json --workers 1 --final-dev
```

Use `--workers 3` if memory/CPU allow (three folds in parallel, two numerical threads each). For a training-only rerun omit `--final-dev`. Do not tune after looking at development scores. Delete only the local experiment config if you no longer need it; it is not a team configuration. Do not commit the repro result folder or locally generated model artifacts.

## What the experiment does

- Validates all 24 supplied PCA/SMOTE combinations, frozen fold and nested decision hashes, exact row order, labels, training PCA mean and numerical projection, per-file augmentation checksums and original rows.
- F0 uses P1/F at 3843 dimensions. F1–F4 use the independently fitted PCA dimensions 512/256/128/64. With each reduced representation compare no augmentation, supplied SMOTE, and matched-ratio training-only random oversampling (ROS).
- Also compare unreduced P1/F with matched ROS, and unreduced P0/F without augmentation (P0-REF, accounting for the earlier E7 preprocessing variant). These are not exact historical E7 reproductions because they use the new controlled training protocol.
- Apply the same three candidate MLP specs to all 15 conditions: 32 neurons/alpha .01, 32/.1 and 16/.1; activation, solver, batch size and other settings remain the frozen Phase 1 defaults. Use group-aware early stopping from the prior follow-up (max 200 epochs, minimum training period 20, patience 10, min delta .0001). Every spec disables legacy oversampling, including when external SMOTE or matched ROS is used.
- Inner-fold Macro-F1 selects hyperparameters and checkpoint epoch. Each condition's selected spec is refit on its outer training partition for diagnostic comparisons; the actual nested estimate uses only the condition/spec selected on that fold's inner split. Outer labels are never passed to the fit or selection function.
- Choose the single final configuration by mean inner validation Macro-F1 for the same condition/spec across the three inner splits; exact ties follow predeclared order. Use the median of its selected epochs. Freeze this decision before any outer or dev scoring. Refit PCA on all 4957 retained original rows, augment only training if selected, and fit the classifier at the frozen epoch count.
- Evaluate the already-frozen model on the 282 dev examples once. Both the original E7 and follow-up results stay in their existing folders.

## Outputs

`results/phase2/mlp_pca_smote/` contains all inner and outer metrics, per-condition means and standard deviations, nested winners, frozen config, original-row training metrics, final development metrics, predictions and receipt. The notebook `notebooks/phase2_mlp_pca_smote.ipynb` displays the saved results; running its analysis cells does not rerun model fitting. The report is `report/member3_pca_smote_results.md`.

The trained `selected_model.joblib` is an ignored local artifact, not a Git file. It contains the classifier, fresh full-pool PCA, frozen configuration and fit information. A model supplied with this handoff can be loaded locally using the same package versions. The receipt contains its SHA-256; compare it before use. To predict P1/F vectors, load the trusted local checkpoint with joblib, call its PCA transformer with the selected dimension (64), then call its classifier's predict. Never load an untrusted joblib file.

## Important interpretation

This follow-up was motivated by prior CV/development inspection. The dev results are not independent untouched test confirmation. Overfitting is reduced in grouped validation; lower dimensionality does not establish the sole cause of prior overfitting. Similar inner rankings are not evidence of a statistically significant difference between ROS and SMOTE. Report the worse selected-model development performance honestly; do not change the frozen model based on dev and do not replace the historical E7 result table.
