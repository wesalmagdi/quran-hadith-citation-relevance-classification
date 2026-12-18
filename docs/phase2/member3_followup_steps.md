# Member 3 — continue here before Section 11

You already completed Sections 1–10 of the original guide. **Continue from your current project and branch.** Your Python environment, raw/prepared data, Member 2 features and original trained-model archive are already installed. The old E1–E7 notebook ran in reference mode and verified the supplied results. This new notebook performs the additional training on your computer.

The original E1–E7 experiment is complete. This is a small, documented **follow-up after viewing its results**. It does not silently replace the original study, model or development scores. No development partition is requested for training, model selection or scoring here. The shared prepared-data loader reads its combined prepared file and returns only the requested train/validation rows; development rows never enter this follow-up's model matrices or metrics.

## 1. Download and extract the update outside the repository

Save `Member3_MLP_Followup.zip` in your downloads directory, for example `D:\Member3_Downloads`. Right-click → **Extract All**, producing:

```text
D:\Member3_Downloads\Member3_MLP_Followup
```

The extracted directory contains:

- `Member3_MLP_Followup.patch`: installs only the new follow-up files at their proper project paths.
- `MEMBER3_FOLLOWUP_STEPS.md`: this guide.
- `files/`: readable copies of the new project files; the patch installs these automatically.
- `reference_model/`: the additional fitted checkpoint from the verification run, with its hash receipt. Keep it outside Git; your own run creates its own checkpoint automatically.
- `FILE_MANIFEST.json`: file hashes and provenance.

Use your actual download location in the commands below. Keep your original `member3_handoff.tar.gz` and all earlier files; nothing needs to be regenerated.

## 2. Open your current project and activate its existing environment

Open the same project folder in VS Code. Open a PowerShell terminal at its root, where `src`, `notebooks`, `configs` and `.git` are located. Close the old notebook's running kernel to free memory.

```powershell
git rev-parse --show-toplevel
git branch --show-current
git status --short
.\.venv-member3\Scripts\Activate.ps1
python -c "import sys, sklearn; print(sys.executable); print(sklearn.__version__)"
```

Expected:

- Your branch is the Member 3 feature branch created earlier, usually `feature/m3-phase2-mlp`.
- `git status` lists the original uncommitted Member 3 additions. That is expected because you stopped before Section 11.
- Python points inside `.venv-member3`; sklearn is `1.5.2`.

Continue on this existing branch. The reset/clean steps from the original guide are already finished; repeating them now would discard your installed Member 3 code. There is no need to reinstall Python, dependencies, data or embeddings.

## 3. Apply the follow-up patch

```powershell
$member3Followup = "D:\Member3_Downloads\Member3_MLP_Followup"
git apply --check "$member3Followup\Member3_MLP_Followup.patch"
git apply "$member3Followup\Member3_MLP_Followup.patch"
git status --short
```

The check/apply normally return no text when successful. The new patch adds files; it does not edit your original notebook, existing helper modules, original results, original checkpoint or shared folds/features.

Main new project files:

| Path | Purpose |
|---|---|
| `notebooks/phase2_mlp_followup.ipynb` | Run the follow-up and inspect its results |
| `src/member3_followup.py` | Group-aware training, comparison, selection and checkpointing |
| `configs/member3_mlp_followup.json` | Fixed six-comparison protocol |
| `tests/test_member3_followup.py` | Ten new checks |
| `docs/phase2/member3_followup_steps.md` | This continuation guide |
| `results/phase2/mlp_followup_reference/` | Measured verification-run tables/plot, kept separate from your local run |
| `report/member3_mlp_followup_reference.md` | Report describing the verification run |

If the patch check fails, keep the error. An “already exists” message can mean this update has already been applied. Do not force the patch or delete existing experiment outputs to make it pass.

## 4. Run all tests

```powershell
python -m pytest -q
```

Expected ending:

```text
244 passed
```

A deprecation warning may appear. This includes the previous 234 tests plus 10 new checks for the minimum training period, patience reset, best-checkpoint restoration, unchanged no-stopping fitting, exact-epoch refitting and development-scoring block.

The complete real-data follow-up was executed before packaging. All nine notebook code cells were then executed in order through IPython in-process, including checkpoint integrity/inference checks. An instrumented loader audit confirmed that only train/validation splits were requested. This host restricts Jupyter TCP kernel startup, so VS Code's interface itself was not exercised here.

## 5. Understand exactly what the follow-up changes

Keep the same data, features, frozen outer folds, original inner question splits, 32 hidden units, ReLU/Adam, learning rate 0.001, seed 7, no balancing and a maximum of 200 epochs.

Each outer fold retains the semantic representation selected inside that fold in the original run. The original final internal split retains P0-F. This keeps the follow-up focused on L2/stopping.

| Trial | Alpha | Stopping | Purpose |
|---|---:|---|---|
| U0 | Original internally selected alpha | Original fitting | Matched fallback/control |
| U1 | 0.1 | Original fitting | Stronger regularization only |
| U2 | 1.0 | Original fitting | Still stronger regularization only |
| U3 | Same alpha as U0 | Revised grouped stopping | Stopping change only |
| U4 | 0.1 | Revised grouped stopping | Combine both changes |
| U5 | 1.0 | Revised grouped stopping | Combine both changes |

Revised stopping allows 20 initial training epochs, then waits for 10 epochs without sufficient inner Macro-F1 improvement. It tracks the best checkpoint from epoch 1. The stopping experiment therefore cannot terminate before epoch 30, but it can restore an earlier checkpoint if that remains best. In an outer/full-pool refit, only the selected epoch budget is run; there is no further stopping or use of scoring labels.

U_SELECTED reports the full procedure that chooses among U0–U5 **using inner validation only**. A Macro-F1 tie keeps the earlier candidate, with U0 first. All six outer comparisons are reported, but their scores do not choose U_SELECTED. For the final follow-up checkpoint, the same six candidates are compared independently on the original internal split.

These extra alpha values are a small extension of the plan's original grid. Scaling, dropout, a different encoder and new feature extraction are outside this particular follow-up.

## 6. Run the new notebook locally

1. Open **`notebooks/phase2_mlp_followup.ipynb`**.
2. Choose **Select Kernel → Python Environments → `.venv-member3`**.
3. Choose **Restart Kernel → Run All**.
4. Leave the training cells running until all cells finish.

This notebook has **9 code cells** and performs real training on your computer. It ships with the verification run's outputs for preview; Restart/Run All replaces them with your own execution. It does not have the old notebook's `RUN_MODE='reference'` switch.

The fold-training cell is the longest. Normal progress looks like:

```text
DONE fold1_U0_inner: train=... | validation=... | epoch=200 (executed 200)
DONE fold1_U3_inner: train=... | validation=... | epoch=... (executed ...)
DONE fold1_U0_outer: train=... | validation=... | epoch=... (executed ...)
...
Finished all three folds.
```

The exact scores/epochs depend on the candidate and runtime. Stronger regularization can cause underfitting; a poor score in a completed trial is still a valid result. Allow several minutes and keep the kernel running. No GPU or paid service is used.

If interrupted, restart and run the notebook again with the same code/config/environment. `REUSED` indicates a completed matching fit was loaded; unfinished fits are rerun. Do not change parameters midway and mix the resulting tables.

The later checkpoint check should report:

```text
Verified checkpoint integrity and 961 ID-aligned validation predictions; no gold scoring.
Completed: original results preserved; no development evaluation performed.
```

Those 961 rows were included in the new full-pool refit. The checkpoint cell checks inference/IDs, not held-out performance. It intentionally does not predict or score development.

Equivalent terminal command, if preferred:

```powershell
python -m src.member3_followup
```

Use the notebook for the full visible tables/plot and checkpoint-format check. If you run the terminal command first, the notebook reuses its matching fits.

## 7. Where your new outputs are saved

| Path | Contents |
|---|---|
| `results/phase2/mlp_followup/` | Your local measured CSV/JSON tables and plot |
| `report/member3_mlp_followup_local.md` | Your local follow-up report |
| `artifacts/phase2/member3_mlp_followup/selected_model.joblib` | Additional full-pool fitted checkpoint |
| `artifacts/phase2/member3_mlp_followup/selected_model_receipt.json` | Checkpoint hash/config receipt |
| `artifacts/phase2/member3_mlp_followup/runs/` | Per-fit caches, histories, split traces, predictions and official scorer artifacts |

Key files under the results directory:

- `followup_cv_summary.csv`: training and outer-validation mean/sample std.
- `followup_fold_metrics.csv`: all six matched trials plus U_SELECTED, including per-class metrics, gaps, parameter counts and runtime.
- `fold1_inner_metrics.csv` / fold2 / fold3: actual inner candidate selection results.
- `early_stopping_diagnostics.csv`: executed epochs versus selected best epoch.
- `parent_reproduction.csv`: fresh U0 versus the supplied original E7 fold results; runtime differences are visible.
- `followup_decisions.json`: candidates chosen inside each outer fold.
- `final_internal_inner_metrics.csv`: final original-split comparison; separate from outer CV.
- `followup_frozen_config.json`: additional checkpoint's chosen settings and epoch budget.
- `study_manifest.json` / `environment.json`: candidate protocol, package versions, data/source hashes and no-development-scoring record.

The original `results/phase2/member3_reference/`, original `notebooks/phase2_mlp.ipynb` and original checkpoint remain your primary completed E1–E7 record. Your local follow-up outputs and supplied follow-up reference outputs are separate numerical runs; do not silently mix their numbers.

## 8. How to interpret the results before pushing

Look at **validation Macro-F1 and the gap together**. Lower training scores alone do not mean success. Do not pick whichever candidate has the nicest outer score after inspecting the table and call that the inner-selected result.

The verification run found:

| Comparison | Training Macro-F1 | Outer validation Macro-F1 | Gap |
|---|---:|---:|---:|
| Original E7 / U0 | 0.9993 | 0.6682 | 0.3311 |
| Alpha 0.1 only / U1 | 0.9280 | 0.6587 | 0.2693 |
| Alpha 0.1 + revised stopping / U4 | 0.7784 | 0.6601 | 0.1183 |
| Inner-selected procedure / U_SELECTED | 0.9297 | 0.6523 | 0.2774 |

The gap shrank, but the inner-selected follow-up's primary outer CV score did not improve. The final internal split selected U1 (alpha 0.1, 200 epochs), improving its internal score from 0.6820 to 0.7098; that is a model-selection score, not an independent confirmation. Alpha 1 was too strong in this run and often collapsed toward the majority prediction.

Keep the original E7 as the primary completed model record, and present this as a supplementary regularization/stopping study. The additional internally selected checkpoint is saved for reproducibility, with **no new development score**. Do not give it the old E7's development score. Do not repeatedly evaluate development to choose which extra experiment to keep.

This study is useful even when an attempted improvement loses. It shows that reducing memorization does not automatically improve generalization, and it documents what was actually tested.

## 9. Save, review and stage both parts of your work

Save the new notebook with **Ctrl+S** after Run All. The executed cells should have no red error traceback. The original notebook's already saved outputs can remain.

```powershell
git status --short
git diff --stat
```

You have not committed the original work yet, so stage the original files from Section 11 plus the new follow-up. These commands use explicit paths to avoid adding archives, environments, datasets or model binaries:

```powershell
git add .gitignore README.md NLP_Phase_2_Final_MLP_Plan.md requirements-member3.txt
git add configs/member3_mlp.json notebooks/phase2_mlp.ipynb
git add src/phase2_mlp.py src/member3_handoff.py src/member3_predict.py src/member3_report.py src/evaluation.py
git add tests/test_member3_mlp.py tests/test_member3_evaluation.py
git add docs/phase2/member3_run_guide.md docs/phase2/member3_methods.md docs/phase2/member3_handoff_to_member4.md
git add docs/phase2/member3_error_analysis.md research/member3_semantic_mlp.md
git add report/member3_phase2_results.md results/phase2/member3_reference

git add configs/member3_mlp_followup.json notebooks/phase2_mlp_followup.ipynb
git add src/member3_followup.py tests/test_member3_followup.py docs/phase2/member3_followup_steps.md
git add report/member3_mlp_followup_reference.md results/phase2/mlp_followup_reference
git add report/member3_mlp_followup_local.md results/phase2/mlp_followup

git diff --cached --stat
git diff --cached --check
```

The last check should produce no errors. Confirm the staged list includes both notebooks, the original code/docs/reference results and the new follow-up code/docs/results. It should exclude `.venv-member3`, raw/prepared data, `.npy` arrays, `.joblib` models, downloads/archives, private scorer references and the `artifacts/` directory. The existing artifact ignore rule already covers the new checkpoint directory.

If you separately ran the original notebook in training mode, `results/phase2/mlp/` may also exist. Do not accidentally mix that run with the supplied reference study; review it separately rather than using `git add .`.

## 10. Commit and push your current feature branch

After the tests/notebook finish and the staged file list is correct:

```powershell
git commit -m "Complete Member 3 MLP experiments and regularization follow-up"
git push -u origin HEAD
```

`HEAD` pushes your current feature branch, so it also works if you used a different Member 3 branch name. Confirm you are on that feature branch before running these commands. Open the pull request from it into `main`.

Suggested PR description:

> Completes Member 3 E1–E6 controlled comparisons and nested semantic MLP optimization E7 using the existing E5 features and frozen grouped folds. Adds the fitted-model interface, reports, diagnostics and handoff. A separate predeclared follow-up tests stronger L2 and revised question-disjoint stopping, keeping the original study unchanged. Its smaller training gaps did not yield a higher inner-selected outer CV Macro-F1; both outcomes are reported. The follow-up performs no additional development scoring. Validation: 244 tests, complete real-data comparisons and notebook/checkpoint checks.

## 11. What Member 4 receives

Your original handoff remains `docs/phase2/member3_handoff_to_member4.md`; add a link to this follow-up guide and `report/member3_mlp_followup_local.md` in the PR/handoff description. The original E7 development metrics belong to the original checkpoint. The additional follow-up checkpoint has internal/CV measurements only.

Share model binaries outside Git when needed. Your original trained archive remains valid. Your local additional checkpoint and hash receipt are under the paths in Section 7. The verification checkpoint is also available in the update ZIP's external `reference_model/` folder. Members 4/5 still use the shared P1 text and their native tokenizers; this follow-up does not change their inputs, folds or assignment.

## 12. If something fails

- **Import not found:** make sure the patch was applied from the project root and the notebook uses `.venv-member3`.
- **Feature/fold error:** your already installed Member 2 handoff and frozen folds must remain intact; keep the error rather than changing row order or regenerating features.
- **Old outputs already have another identity:** this protects against mixing code/config/runtime results. Preserve that directory and use a separately named result/artifact directory in a new config for a new predefined run.
- **Scores differ from the included reference:** compare U0 with the other candidates from the same local run. Versions/platform numerical differences are recorded; do not edit saved values to match the reference.
- **A trial's selected epoch is 1:** the stopping experiment may still have trained 30 epochs and restored the first best checkpoint. Check executed versus selected epochs. It can indicate an unhelpful or overly regularized candidate.
- **Interrupted training:** rerun unchanged; complete matching fits are reused.
