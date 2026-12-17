# Member 3 — start here: the new final plan

This package replaces the earlier, unused Member 3 proposal. It implements your current stage only: **E1–E6 controlled MLP comparisons and E7 optimization**, using Member 1's frozen folds/evaluator and Member 2's completed E5 features. It does not regenerate embeddings or train Members 4/5's Transformers.

The implementation was prepared against online `main` commit **7ce35106c8467e9b663fc2198268ca457d2fb21e**, matching the latest commit in your PDF. The supplied Member 2 archive was verified against its documented SHA-256.

## 1. Understand the three downloads

| Item | Owner/purpose |
|---|---|
| `member3_handoff.tar.gz` — the original file you received | Member 2's completed features and fold/config metadata. Keep this file. |
| `Member3_NewPlan_Code.zip` — the new code package | Patch, notebook, helpers, configuration, tests, methods, reports and measured reference results for your E1–E7 work. |
| `Member3_MLP_Trained_Handoff.tar.gz` — the new trained-model archive | Your fitted E7 MLP, integrity receipt, predictions and scoring/error-analysis artifacts. |

Put downloaded archives **outside your local Git repository** before cleaning it, for example under `D:\Member3_Downloads`. Extract the code ZIP into `D:\Member3_Downloads\Member3_NewPlan_Code`. Change the example paths below to your actual locations.

The original Member 2 archive is about 184 MB. The new package does not duplicate its E5 features. You do not need another E5 download, Torch, Transformers, a GPU, Colab or paid inference for this stage.

## 2. Replace the outdated local checkout with online main

You said that the current local edits are unwanted. These commands deliberately discard tracked edits and remove untracked files, then make your local `main` match `origin/main`. Ignored data/environment folders are preserved. Keep the downloaded handoff files outside the repository so they are not removed.

Close old running notebook kernels. Open the existing project folder in VS Code, then open a PowerShell terminal **inside the repository root** — the directory containing `src`, `notebooks`, `configs` and `.git`.

First confirm you are in the correct repository:

```powershell
git rev-parse --show-toplevel
git remote get-url origin
git status
```

The remote should be:

```text
https://github.com/wesalmagdi/quran-hadith-citation-relevance-classification.git
```

Now fetch the online version and discard the unwanted work:

```powershell
git fetch origin
git reset --hard
git clean -nd
```

`git clean -nd` lists the untracked files that the next command removes. This includes unwanted untracked notebooks/scripts, so do this before installing the new package. Then:

```powershell
git clean -fd
git switch -C main origin/main
git reset --hard origin/main
git status
git rev-parse HEAD
git rev-parse origin/main
```

The last two hashes must match. `git status` should say you are on `main` with a clean working tree. `git switch -C main origin/main` works even if you started on your old `feature/m3-eda` branch. There is no need to pull/merge that outdated branch.

Do **not** add `-x` to `git clean`: that would also remove ignored environments/data. Ignored files are runtime artifacts; they do not alter the checked-out tracked source. The later hash and alignment checks verify the data used by this stage.

Create your new branch:

```powershell
git switch -c feature/m3-phase2-mlp
```

If that exact branch name already exists from another attempt, use a new name such as `feature/m3-phase2-mlp-v2`; keep the clean online `main` as the starting point.

## 3. Install the new code with the supplied patch

The patch installs the files at their correct paths automatically. Do not manually copy the code folder into the repository first.

```powershell
$member3Code = "D:\Member3_Downloads\Member3_NewPlan_Code"
git apply --check "$member3Code\Member3_NewPlan.patch"
git apply "$member3Code\Member3_NewPlan.patch"
git status --short
```

The check must succeed before applying. If online main has changed and the patch check fails, do not force it or overwrite teammates' newer source files. Keep the error and current `git log -1` so the patch can be adapted to that version.

Main file placement after applying:

| Relative path inside your existing project | Role |
|---|---|
| `NLP_Phase_2_Final_MLP_Plan.md` | The exact new plan you attached |
| `notebooks/phase2_mlp.ipynb` | Your E1–E7 notebook and reference inspection |
| `src/phase2_mlp.py` | Controlled CV, nested selection, checkpoints, frozen refit and final scoring |
| `src/member3_handoff.py` | Verified installation of Member 2's existing archive |
| `src/member3_predict.py` | Reload the fitted model and verify/reproduce predictions without retraining |
| `src/member3_report.py` | Result comparisons, plots and report generation |
| `configs/member3_mlp.json` | Predeclared small optimization search and run paths |
| `requirements-member3.txt` | CPU-only Member 3 dependencies |
| `tests/test_member3_*.py` | Additional checks for your stage |
| `results/phase2/member3_reference/` | The completed measured run, provided for inspection/consolidation |
| `report/member3_phase2_results.md` | Your methods/results/findings from that run |
| `docs/phase2/member3_methods.md` | Detailed protocol and leakage prevention |
| `docs/phase2/member3_handoff_to_member4.md` | What Members 4 and 5 receive from you |

Existing shared preprocessing, semantic feature construction/loading and frozen folds stay unchanged. The shared evaluator only gains an optional `quiet=True` logging mode; its scoring behavior and default calls are preserved. The README links the new plan/guide, and `.gitignore` also excludes the new environment directory.

## 4. Create a clean Python environment

A new environment avoids mixing the older local setup with the verified one:

```powershell
py -0p
py -3.12 -m venv .venv-member3
.\.venv-member3\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-member3.txt
```

`py -0p` shows installed Python versions. Python 3.12 was used for verification. If `py -3.12` is unavailable, install Python 3.12 from python.org before creating this environment. The project previously mentioned Python 3.13; this is a separate, documented environment for your stage. Runtime versions are saved, and exact scores can vary across numerical libraries/platforms.

The requirements pin sklearn 1.5.2 and NumPy 2.2.6. This keeps the original sklearn MLP interface and uses training-only oversampling for the optional imbalance experiment. sklearn 1.5.2 does not provide MLP sample weighting, so the implementation does not pass an unsupported `sample_weight` or `class_weight` argument.

In VS Code, open your notebook and choose **Select Kernel → Python Environments → `.venv-member3`**. Install the Microsoft Python/Jupyter extensions if needed. Use this same environment for terminal commands.

## 5. Prepare the pinned source data

If your existing ignored raw files are missing, download them with the original downloader:

```powershell
python src/download_data.py
```

Then:

```powershell
python src/download_data.py --verify
python src/prepare_data.py
```

Expected counts:

```text
train_rows        6231 OK
dev_rows           282 OK
shared_questions   109 OK
excluded_rows     1274 OK
retained_rows     4957 OK
Split rows: {'train': 3996, 'val': 961, 'dev': 282}
Split questions: {'train': 309, 'val': 78, 'dev': 111}
```

The prepared training pool is train + validation = 4,957 rows / 387 questions. Development remains a separate 282 rows / 111 questions.

**Do not regenerate Member 1's grouped folds.** Use the committed `results/mlp_baseline/grouped_folds.csv`. The loader/installer checks it against the copy inside Member 2's archive.

## 6. Install Member 2's features — no embedding regeneration

```powershell
python -m src.member3_handoff --archive "D:\Member3_Downloads\member3_handoff.tar.gz" --validate
```

Expected checksum:

```text
663d73942c7043d0503864ada74c310846f0b9d3b827092171c396d35e0355b2
```

The installer verifies this before extraction. It compares the E5 configuration and frozen fold manifest, rejects unsafe archive entries and validates all 12 matrices. It places them under `artifacts/phase2/features/`, exactly where Member 2's loading functions expect them.

Expected final table:

| Variant | Features | Pooled train+validation rows | Dimensions | Folds |
|---|---|---:|---:|---|
| P0 | F | 4,957 | 3,843 | 1, 2, 3 |
| P1 | D | 4,957 | 1,536 | 1, 2, 3 |
| P1 | E | 4,957 | 3,073 | 1, 2, 3 |
| P1 | F | 4,957 | 3,843 | 1, 2, 3 |

A repeated installation of the matching archive preserves the installed features. If you already manually copied a features folder and have no installer receipt, either use `python -m src.member3_handoff --validate` directly or move that folder aside before using the installer; it will not silently overwrite it.

These features are **already produced from E5**. Your MLP consumes them as numerical inputs. This stage does not call `src.extract_semantic_features` or rerun Member 2's extraction notebook.

## 7. Run the tests

```powershell
python -m pytest -q
```

The supplied implementation has **234 tests**: Member 2's 214 plus 20 additional tests. They cover training-only balancing, question-disjoint inner selection, fixed-control equivalence, best-epoch restoration, exact-epoch refit, development guards, safe handoff installation and unchanged scoring in quiet mode.

Expected ending: `234 passed` (an environment/deprecation warning may also be shown). No GPU is needed.

## 8. Restore and inspect the completed work

The complete measured results are already in the code package under `results/phase2/member3_reference/`. Restore the matching fitted-model archive:

```powershell
tar -xzf "D:\Member3_Downloads\Member3_MLP_Trained_Handoff.tar.gz" -C .
```

It extracts into the ignored `artifacts/phase2/member3_reference/` directory. It does not overwrite Member 2's features or source files.

Open `notebooks/phase2_mlp.ipynb`. Its default is:

```python
RUN_MODE = 'reference'
RUN_FINAL_DEVELOPMENT = False
```

Use **Restart Kernel → Run All**. This validates the feature handoff and shows the completed E1–E7 results, diagrams/plots, frozen configuration, common-split table and final development results. It does not repeat model training. A checkpoint-verification cell reloads the supplied model and checks all development predictions against the recorded ID-aligned CSV.

The notebook is supplied with its measured outputs. All 13 code cells were verified in order through IPython in-process; this execution host restricts Jupyter TCP kernel startup, so VS Code's interface itself was not tested here. Your local notebook uses the standard VS Code/Jupyter kernel selected in Section 4.

You can verify that checkpoint from the terminal too:

```powershell
python -m src.member3_predict --expected results/phase2/member3_reference/E7_development_predictions_ids.csv
```

Expected messages:

```text
Saved 282 ID-aligned predictions ...
Exact match with all recorded IDs and predictions.
No training, feature regeneration, threshold tuning or gold scoring was performed.
```

Only load the supplied/your own trusted joblib checkpoint. Its SHA-256 is checked against the accompanying receipt.

## 9. Reproduce E1–E7 on your computer

To do a fresh local training run, set:

```python
RUN_MODE = 'run'
RUN_FINAL_DEVELOPMENT = False
```

Restart and Run All. New local results go to `results/phase2/mlp/` and model/checkpoint artifacts to `artifacts/phase2/member3_mlp/`. The supplied reference results remain separate. Completed matching configurations are checkpointed and reused on a repeated run in the same environment/data/code configuration.

The notebook follows this order:

1. Validate Member 2's aligned features and Member 1's frozen folds.
2. Reproduce original E1 on the original 3,996/961 split and display historical/new scores separately.
3. Run E1–E6 and the majority baseline on the three frozen outer folds.
4. For each E7 outer fold, select representation and model configuration on an inner question-disjoint split only, then refit and score the outer fold.
5. Summarize training/validation metrics, mean/std, per-class results, runtime, parameter counts and controlled differences.
6. Choose the final representation/configuration on the original internal split; freeze it and refit all 4,957 training-pool rows for the internally selected epoch budget.
7. Optionally score development once after that freeze.

For the last step, after freezing, set `RUN_FINAL_DEVELOPMENT=True` and run its cell. The final configuration and model checkpoint already exist before development data is loaded for scoring. Do not change model settings after reading development scores.

Equivalent terminal commands:

```powershell
python -m src.phase2_mlp --stage reproduce
python -m src.phase2_mlp --stage all
```

After the configuration is frozen, optional final scoring:

```powershell
python -m src.phase2_mlp --stage final --final-dev
python -m src.member3_report --results results/phase2/mlp --report report/member3_phase2_results_local.md
```

Or reproduce the complete measured protocol in one command:

```powershell
python -m src.phase2_mlp --stage all --final-dev
```

That command still selects/fits/freezes internally before the final development stage. It does not tune on development. An existing final evaluation is reused; if a changed configuration would overwrite an existing final result, the guard stops it. Use a separate run directory/config for a genuinely new predefined study.

The small search is predeclared: baseline; 32/64 units × alpha 0.001/0.01 × custom stopping off/on; plus one original-settings training-only oversampling candidate. Each inner search has ten candidates, including the baseline fallback. Raw D/E/F features are unscaled in primary comparisons. No old 50-experiment workflow, AraBERT embedding extractor, PyTorch/dropout requirement or other unused earlier code is included.

## 10. Where outputs are and what they mean

| File under the selected results directory | Meaning |
|---|---|
| `baseline_reproduction.csv` | Historical / Member 1 saved / current-runtime baseline scores |
| `controlled_fold_metrics.csv` | B0 and E1–E6 training + outer-validation measurements |
| `optimized_fold_metrics.csv` | E7 nested outer results |
| `cv_summary.csv` | Mean/sample std across shared outer folds |
| `controlled_ablation_differences.csv` | Paired preprocessing/feature differences |
| `paired_optimization.csv` | E7 versus fixed MLP on the same selected representation in each outer fold |
| `outer_fold*_selection.csv` | Each inner representation/grid search; selection diagnostics |
| `optimization_grid_inner_summary.csv` | Inner candidate summaries grouped by representation/configuration; not outer estimates |
| `nested_decisions.json` | Exact inner/outer selection trace and chosen configurations |
| `common_split_metrics.csv` | Separate original 3,996/961 comparison for Members 4/5's single-split comparison |
| `frozen_config.json` | Final selected representation, settings and full-pool epoch budget |
| `development_metrics.csv` | Once-frozen B0/E1/E7/fixed-semantic-control evaluation on previously examined development |
| `E7_development_predictions_ids.csv` | Three record keys plus binary predictions, aligned to the source data |
| `*_errors_by_type.csv` | Counts of correct predictions / false positives / false negatives by citation type |
| `environment.json` | Versions, hashes, seed, encoder provenance and CPU setup |
| `figures/` | CV comparison, training/validation, matched optimization and final confusion matrices |

The private artifact directory contains the fitted model, receipt, per-run official prediction TSVs/scores/logs, histories and full error examples. Do not commit that directory; the existing `/artifacts/phase2/` rule already ignores it.

The report explains conclusions from actual outputs. Some changes may perform worse. Ordinary Macro-F1 is the selection metric; official question-level F1 is a distinct required metric. Do not call an official-score improvement if only ordinary Macro-F1 rises.

The historical 0.7194 baseline was not exactly reproduced in this runtime. The fresh original configuration produced 0.7096; running Member 1's unchanged baseline implementation separately produced the same fresh value. The cause was not isolated. Both are reported honestly instead of substituting the historical value for a new measurement. Fresh controlled comparisons all use the same runtime/settings/folds.

## 11. Finish and push your branch

If you are using the supplied verified run, publish its reference results/report. If you choose a new local run, review its measured outputs and update your report before pushing; do not silently mix metrics from different runtimes or protocols.

Inspect what changed:

```powershell
git status --short
git diff --stat
git diff -- src/evaluation.py
```

Stage the intended source/docs/results only:

```powershell
git add .gitignore README.md NLP_Phase_2_Final_MLP_Plan.md requirements-member3.txt
git add configs/member3_mlp.json notebooks/phase2_mlp.ipynb
git add src/phase2_mlp.py src/member3_handoff.py src/member3_predict.py src/member3_report.py
git add src/evaluation.py
git add tests/test_member3_mlp.py tests/test_member3_evaluation.py
git add docs/phase2/member3_run_guide.md docs/phase2/member3_methods.md docs/phase2/member3_handoff_to_member4.md
git add docs/phase2/member3_error_analysis.md research/member3_semantic_mlp.md
git add report/member3_phase2_results.md results/phase2/member3_reference
```

Check the staged list; it should not contain raw datasets, `.venv-member3`, E5 arrays, joblib checkpoints, archives or credentials:

```powershell
git diff --cached --stat
git status --short
git commit -m "Complete Member 3 controlled MLP comparisons and semantic optimization"
git push -u origin feature/m3-phase2-mlp
```

If you used a different new branch name, use it in the push command. Open a pull request **from your new branch into `main`**, and use the supplied handoff document/PR description. Do not force-push main.

Share the trained-model archive and your result paths with Member 4, then Member 5. They consume the shared P1 texts for their Transformers; they do not feed E5 vectors into AraT5/AraBERT. The handoff explains which table is CV and which is the common single split.

## 12. Troubleshooting

- **Patch fails:** confirm the repository is the intended one and main matches origin/main; keep the failing check output. Do not force an old full-file replacement over newer teammate changes.
- **Feature path missing:** install Member 2's archive with the new installer; there must be no extra `member3_handoff/` folder between `artifacts/phase2/features/` and `P0`/`P1`.
- **Alignment/fold check fails:** keep the failure. Restore the exact pinned dataset and frozen folds rather than sorting arrays or regenerating embeddings/folds to hide the mismatch.
- **Import works in terminal but not notebook:** select `.venv-member3` as the notebook kernel and restart it.
- **Checkpoint missing:** extract the new trained-model archive into the project root. The original 184 MB archive contains E5 features, not your fitted MLP.
- **Different final run identity:** reference outputs/checkpoints are separate from fresh local runs. Do not point a new run at an old final-evaluation directory.
- **Convergence warning:** the original/control models have a 200-epoch cap; hit-cap information and histories are recorded. A cap warning is not a Python execution failure or a reason to alter the development-selected configuration.
- **Want faster CPU runs:** keep `threads` modest (default two). Do not change epochs/features/folds and still label the result as the predefined full comparison.
