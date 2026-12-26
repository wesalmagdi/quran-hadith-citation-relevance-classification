# Quran & Hadith Citation Relevance Classification

Course project (Phase 1) on **IslamicEval 2026, Subtask 4**: given an Arabic question and a supplied Qur'anic verse (Ayah) or Hadith text (matn) cited in a generated answer, predict whether the citation is relevant (1) or not (0).

We compare five classical models (Logistic Regression, Multinomial Naive Bayes, small MLP, Linear SVM, Random Forest) on three feature versions (A/B/C). See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the full plan.

## Phase 2 — Member 1

- Shared question-disjoint splits, three frozen grouped folds, evaluation
  protocol, majority baseline and reproduction of the original MLP.
- Additional **semantic Logistic Regression** study using the frozen E5
  representations D/E/F and matched P0/C and P1/C lexical controls.
  All five conditions use the Phase 1 selected Logistic Regression settings
  on the common internal validation split and three grouped folds (20 runs).
- Semantic context (P1/F) achieved 69.82% common validation macro-F1 and
  71.42% mean grouped CV macro-F1. The original P0/C baseline remained
  strongest at 72.72% and 72.30%, respectively. The extension uses internal
  partitions only.

See [Member 1 methods and error analysis](docs/phase2/member1_semantic_lr.md),
[the notebook](notebooks/phase2_semantic_lr.ipynb), and
[the grouped CV results](results/phase2/member1_semantic_lr/grouped_cv_summary.csv).
With Member 2's P1 feature artifacts available, run
`python -m src.member1_semantic_lr` from the repository root.

## Current Phase 2 — Member 3

The current scope is the [final MLP + semantic representations plan](NLP_Phase_2_Final_MLP_Plan.md).
Members 1 and 2 have completed the frozen folds, preprocessing and E5 feature handoff.
Follow [Member 3's run guide](docs/phase2/member3_run_guide.md) for E1–E7, the notebook,
precomputed features, trained checkpoint and results. No embedding regeneration is needed.
The original Phase 1 instructions and results below remain historical references.

## Dataset

[IslamicEval 2026](https://github.com/Watheq9/IslamicEval2026), CC BY-NC 4.0, research use only. Raw data is **not** committed; see [data/README.md](data/README.md) for which files to place in `data/raw/`. This is a research classifier, not a source of religious guidance.

## Setup

```powershell
git clone https://github.com/wesalmagdi/quran-hadith-citation-relevance-classification.git
cd quran-hadith-citation-relevance-classification
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Then follow [Run order](#run-order) to download and prepare the data.

Team Python version: **3.13** (record the actual package versions you test with).


## Run order

Run these from the repository root, with the virtual environment activated. Steps 1–3 are needed once per clone (rerun if the config or code changes).

```powershell
# 1. Download the pinned Task 4 files into data/raw/ (about 24 MB, not committed)
python src/download_data.py

# 2. Check your files match the team's pinned version (every file should say OK)
python src/download_data.py --verify

# 3. Join, audit, extract context and apply the fixed split -> data/processed/prepared.tsv
python src/prepare_data.py

# 4. Run the tests (all should pass)
python -m pytest
```

Expected output of step 3 (if any line says `DIFFERENT`, stop and tell Member 1):

```text
  train_rows         expected  6231  actual  6231  OK
  dev_rows           expected   282  actual   282  OK
  shared_questions   expected   109  actual   109  OK
  excluded_rows      expected  1274  actual  1274  OK
  retained_rows      expected  4957  actual  4957  OK
Split rows: {'train': 3996, 'val': 961, 'dev': 282}
```

## Working on your part

After preparing the dataset, open [the Linear SVM notebook](notebooks/04_linear_svm.ipynb)
to run Member 4's A/B/C comparison and validation tuning. It writes the
run table to `results/linear_svm_validation.csv` and scorer outputs under
`results/predictions/linear_svm/`. Keep the final development cell disabled
until the team freezes all model configurations.

To use the shared features in another model, run this from the repository root.

```python
from src.features import FeatureBuilder
from src.prepare_data import load_config, load_prepared
from src.preprocessing import preprocess_dataframe

settings = load_config()["features"].copy()
settings.pop("versions")
train = preprocess_dataframe(load_prepared("train"))
val = preprocess_dataframe(load_prepared("val"))
builder = FeatureBuilder(**settings).fit(train)
train_x = builder.transform(train, "B")
val_x = builder.transform(val, "B")
names = builder.get_feature_names_out("B")
```

A concatenates the question and citation word TF-IDF vectors fitted with a
shared vocabulary. B adds absolute difference, product, word and character
cosine, unique-token overlap, Jaccard similarity, directional coverage, token
and character lengths, and citation type. Overlap count and lengths are scaled
by their training maxima. C adds a separate context TF-IDF vector. All versions
return non-negative CSR matrices and preserve input row order.

```powershell
git switch main
git pull --ff-only
git switch -c feature/m<N>-<topic>   # e.g. feature/m2-cleaning
# ... work, then:
git add <your files>
git commit -m "Describe the change"
git push -u origin feature/m<N>-<topic>
```

Open a pull request into `main` and ask a teammate to review. Don't push unfinished work directly to `main`.

## Repository layout

| Path | Contents |
|---|---|
| `configs/experiment.json` | Seed, split, context window, feature settings |
| `data/raw/` | Upstream files (ignored by Git) |
| `data/processed/` | Prepared tables (ignored by Git) |
| `data/splits/` | Fixed question-ID split manifests (committed) |
| `src/` | Shared code: data preparation, cleaning, features, evaluation |
| `notebooks/` | EDA + one notebook per model |
| `research/` | Literature review |
| `results/` | Run logs, comparison tables, figures |
| `tests/` | Unit tests (`pytest`) |
| `report/` | Final report |



## Team

| Member | Shared component | Model | Branch |
|---|---|---|---|
| 1 | Data join, context extraction, splits | Logistic Regression | `feature/m1-data` |
| 2 | Arabic cleaning | Multinomial Naive Bayes | `feature/m2-cleaning` |
| 3 | EDA and charts | Small MLP | `feature/m3-eda` |
| 4 | Feature pipeline | Linear SVM | `feature/m4-features` |
| 5 | Evaluation, baseline, results | Random Forest | `feature/m5-evaluation` |
