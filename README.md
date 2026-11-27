# Quran & Hadith Citation Relevance Classification

Course project (Phase 1) on **IslamicEval 2026, Subtask 4**: given an Arabic question and a supplied Qur'anic verse (Ayah) or Hadith text (matn) cited in a generated answer, predict whether the citation is relevant (1) or not (0).

We compare five classical models (Logistic Regression, Multinomial Naive Bayes, small MLP, Linear SVM, Random Forest) on three feature versions (A/B/C). See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the full plan.

## Dataset

[IslamicEval 2026](https://github.com/Watheq9/IslamicEval2026), CC BY-NC 4.0, research use only. Raw data is **not** committed; see [data/README.md](data/README.md) for which files to place in `data/raw/`. This is a research classifier, not a source of religious guidance.

## Setup

```powershell
git clone https://github.com/wesalmagdi/quran-hadith-citation-relevance-classification.git
cd quran-hadith-citation-relevance-classification
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python src/download_data.py          # downloads the pinned Task 4 files into data/raw/
```

Team Python version: **3.13** (record the actual package versions you test with).

## Working on your part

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

## Run order

_To be filled in as components are merged._

## Team

| Member | Shared component | Model | Branch |
|---|---|---|---|
| 1 | Data join, context extraction, splits | Logistic Regression | `feature/m1-data` |
| 2 | Arabic cleaning | Multinomial Naive Bayes | `feature/m2-cleaning` |
| 3 | EDA and charts | Small MLP | `feature/m3-eda` |
| 4 | Feature pipeline | Linear SVM | `feature/m4-features` |
| 5 | Evaluation, baseline, results | Random Forest | `feature/m5-evaluation` |
