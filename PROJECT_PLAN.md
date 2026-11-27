# Citation Relevance Classification — Phase 1

**Instructor requirements:** Review and compare approaches, perform data analysis/cleaning/preprocessing and visualizations, extract features, and have each member implement and understand at least one approach from the comparative study.

**Our proposed choices:** The model names, feature versions A/B/C, extra experiments, exact split/seed, and numerical settings below are our implementation plan. They are not individually specified by the instructor.

## 1. Member tasks and models

First prepare shared components. Then everyone trains their own model in parallel.

| Member | Shared preparation task | Own model |
|---|---|---|
| **1** | Join citation/question files, check records, prepare question-based splits, and extract nearby answer context before cleaning for Version C, shared by all five models. | **Logistic Regression** |
| **2** | Write Arabic cleaning, inspect duplicates, help prepare character similarity, and optionally test extra Alef normalization. | **Multinomial Naive Bayes** |
| **3** | Analyze class balance, citation types, and text lengths; make charts. | **Small MLP:** one hidden layer; 32/64 units are suggested settings. |
| **4** | Build word TF-IDF and the shared feature pipeline; add vector differences/products for Version B and context TF-IDF for Version C. | **Linear SVM** |
| **5** | Prepare overlap/length features, shared evaluation, the majority baseline, and the results table. | **Random Forest** |

**Everyone:** Read relevant studies, contribute a research-summary entry, implement/evaluate their own model, and explain its errors. Deliver one model notebook plus your shared component.

Members 1/2 cooperate on data checks; Members 2/4/5 cooperate on features.

## 2. Preprocessing

1. Join Task 4 TSV rows to JSONL question/context records using response/question IDs. Use supplied **span_text** as the citation.
2. Check missing values and duplicate annotation keys. Repeated citations with different questions/contexts are not automatically errors.
3. Keep originals; clean a copy using Unicode normalization, consistent spacing, and removal of Arabic diacritics, Qur’anic marks, and tatweel.
4. Preserve negation, numbers, and meaning. Start without aggressive stemming or generic stopword removal; tokenize appropriately for Arabic.
5. For Version C, extract nearby explanation before/after the citation in its generated answer using original character positions **before cleaning**. Use the same context extraction rule for all five models. Keep IDs and gold annotation labels out of input features.

## 3. Features and experiments

| Suggested version | Proposed features |
|---|---|
| **A** | Separate question/citation **TF-IDF**, with unigrams and bigrams. |
| **B** | A plus vector differences/products, word/character cosine similarity, overlap/coverage, lengths, and citation type. |
| **C** | B plus a separate **TF-IDF vector of the nearby answer context**. The question and citation remain inputs; context is the surrounding explanation in the generated answer. |

Use a shared training vocabulary; start with **4,000 word features**. Fit vectorizers on training only. Keep matrices sparse and features non-negative for Naive Bayes.

**Suggested additional experiments:**

- Compare each of the five models on **A, B, and C: 15 initial runs**, before tuning.
- A few settings per model, including weighting/priors to address imbalance.
- Extra Alef normalization (**أ/إ/آ/ٱ → ا**) on one model.

## 4. Our implementation and evaluation rules

- **Split by question:** The supplied sets share 109 questions. Preserve originals and exclude 1,274 training rows whose questions occur in development, leaving **4,957**. Split this pool by question into training/validation using **80%/20% of question groups, seed 7**. Share fixed split IDs.
- **Reserve final evaluation:** Choose settings on internal validation, then refit on the 4,957-row pool and evaluate the **282 development examples**. Describe this filtered course setup; it is not directly comparable with full-training benchmark results.
- **Check both classes:** Include an always-“relevant” majority baseline. Select settings using ordinary **two-class macro-F1**; report per-class precision/recall/F1, accuracy, and a confusion matrix.
- **Use official scoring too:** Reuse the supplied question-level scorer; its calculation differs from ordinary class macro-F1.
- **Explain results:** Each member inspects validation mistakes and records settings/runtime; no fixed number of mistakes was specified by the instructor. Everyone uses the same environment, split, and evaluation. The MLP must use the shared grouped validation set.

**Final outputs:** Prepared data/splits, cleaning/features, EDA charts, five model notebooks, research comparison, results table, and error explanations.

## Essential resources

[Dataset](https://github.com/Watheq9/IslamicEval2026) · [Task instructions](https://sites.google.com/view/islamiceval2026/subtask-4) · [Official scorer](https://github.com/Watheq9/IslamicEval2026/blob/main/Scoring_scripts/task4_scoring.py)

Research: [IslamicEval overview](https://aclanthology.org/2026.arabicnlp-sharedtasks.125/) · [Arabic relevance/SVM](https://aclanthology.org/S17-2059/) · [SVM/NB/MLP](https://link.springer.com/article/10.7603/s40601-016-0016-9) · [Arabic classifier comparison](https://doi.org/10.1016/j.procs.2021.12.239). Related-task scores are not directly comparable to ours.

---

# Implementation addendum — GitHub, execution and high-mark checklist

The original plan above is unchanged. The sections below translate it into work packages and acceptance checks. The additional engineering practices and enrichment experiments are team recommendations, not confirmed instructor bonus criteria. No separate marking rubric or bonus list was supplied; check these with the instructor before treating any optional item as compulsory.

## 5. Requirements and evidence of completion

| Requirement from the existing plan | Evidence to submit | Owner(s) |
|---|---|---|
| Review and compare published approaches | Literature matrix, model rationale, comparison of methods and limitations, properly cited sources | All five |
| Data analysis | Dataset audit, class/type distributions, lengths and question-level statistics | 1, 3 |
| Cleaning and preprocessing | Reusable Arabic cleaning code, before/after examples, documented decisions and tests | 1, 2 |
| Visualizations | EDA plots with captions and interpretation; comparative performance plots and confusion matrices | 3, 5; each model owner |
| Feature extraction | Shared A/B/C pipeline, feature descriptions, dimensions, examples and leakage checks | 2, 4, 5 |
| Each member implements and understands an approach | Five individually authored model notebooks, settings, metrics, errors, explanation of algorithm and feature effects | All five |
| Coherent comparative study | Same data, features and metrics; baseline, 15 initial model/feature runs, selected tuning and final evaluation | All five; 5 integrates |

The five-model comparison, A/B/C experiments and evaluation protocol remain our agreed choices. Do not claim published benchmark equivalence or a guaranteed grade.

## 6. Shared GitHub repository

Suggested name: `Arabic-Citation-Relevance`. Create one private team repository initially; invite all five members and give the instructor access if required. Do not confuse our repository with the official dataset repository. Keep the upstream dataset separate and cite it.

```text
Arabic-Citation-Relevance/
├── README.md
├── PROJECT_PLAN.md
├── requirements.txt
├── .gitignore
├── configs/
│   └── experiment.json
├── data/
│   ├── README.md
│   ├── raw/                     # original upstream files, ignored by Git
│   ├── processed/               # generated locally, ignored by Git
│   └── splits/                  # fixed question IDs and split manifest
├── src/
│   ├── __init__.py
│   ├── download_data.py
│   ├── prepare_data.py
│   ├── preprocessing.py
│   ├── similarity.py
│   ├── features.py
│   └── evaluation.py
├── notebooks/
│   ├── 00_eda.ipynb
│   ├── 01_logistic_regression.ipynb
│   ├── 02_naive_bayes.ipynb
│   ├── 03_mlp.ipynb
│   ├── 04_linear_svm.ipynb
│   └── 05_random_forest.ipynb
├── research/
│   └── literature_review.md
├── results/
│   ├── validation_runs.csv
│   ├── final_comparison.csv
│   ├── figures/
│   └── predictions/             # generated prediction TSVs; ignore if sensitive/large
├── tests/
└── report/
    └── report.md
```

- README: problem, dataset source/license, setup, run order, feature definitions, results, team contributions and limitations.
- Requirements: Python, pandas, NumPy, SciPy, scikit-learn, matplotlib, seaborn, Jupyter, pytest. Agree one Python version (e.g., 3.11) and record the actual tested package versions. CPU is sufficient for the planned classical models; monitor MLP and RF memory/runtime.
- Config: seed 7, grouped split ratio, vocabulary limit 4000, n-grams, context window, feature version, model settings. Record data version (upstream commit SHA), file hashes and run IDs. Do not hardcode teammates' local paths.
- Ignore raw/generated data, model binaries, virtual environments, caches, notebook checkpoints and secrets. Commit code, configuration, split IDs, compact results and selected plots; download data separately using the official links and observe CC BY-NC 4.0 research-use terms. Do not present the dataset as religious guidance.

### Git collaboration and responsibility

| Branch | Main deliverables | Review dependency |
|---|---|---|
| `feature/m1-data` | download, join, context, splits; LR notebook | Member 2 checks audit |
| `feature/m2-cleaning` | Arabic cleaning, character similarity contribution; NB notebook | Member 4 checks interfaces |
| `feature/m3-eda` | EDA notebook and MLP notebook | Member 1 checks data; Member 5 checks evaluation |
| `feature/m4-features` | Shared feature builder, SVM notebook | Members 2 and 5 check non-negativity and leakage |
| `feature/m5-evaluation` | Similarity, metrics, baseline, comparison; RF notebook | Member 4 checks feature interface |

Use GitHub Issues for each shared deliverable and model notebook; assign owner, dependencies and acceptance checks. Use small commits and pull requests (PRs) into `main`; at least one teammate reviews each PR. Merge shared components before dependent model runs. Members may open separate branches for their later model notebooks if useful. Avoid pushing unfinished code directly to `main`. Keep contribution history genuine.

```bash
# After the owner creates the repo and shares its real URL:
git clone <TEAM_REPOSITORY_URL>
cd Arabic-Citation-Relevance
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
git switch main
git pull --ff-only
git switch -c feature/m1-data  # use your own branch name
# After implementing and testing your assigned files:
git add <YOUR_FILES>
git commit -m "Implement assigned component"
git push -u origin feature/m1-data  # use your own branch name
# Open a PR on GitHub and request review.
```

## 7. Dataset implementation contract (Task 4 only)

Download these exact upstream files from a recorded repository revision:

| Upstream path | Use |
|---|---|
| `train_set/train.jsonl` | Questions, answers and original annotation locations |
| `train_set/train_task_4.tsv` | Training citation rows and target |
| `dev_set/dev.jsonl` | Reserved evaluation questions and answer context |
| `dev_set/dev_task_4.tsv` | Reserved evaluation citation rows and target |
| `Scoring_scripts/task4_scoring.py` | Official scoring; reuse unchanged |

Read TSV in UTF-8 with explicit identifier/text types; preserve the original values and row keys. The expected TSV column order is `question_id, Response_ID, Annotation_ID, span_type, span_text, relevance_label`. JSONL uses `id`, `question_id`, `question`, `generated_answer`, `annotations`. Match `Response_ID` to JSONL `id` together with `question_id` using a many-to-one join. Assert exactly one matching response per citation. The unique citation key is `(question_id, Response_ID, Annotation_ID)`.

Task 4 predicts relevance of a supplied correct or corrected citation; do not solve span detection, authenticity or correction. `Ayah` and `matn` are the expected citation types. Keep both types. Topical similarity alone does not establish relevance. Keep original supplied `span_text` as citation input even when it differs from the answer's original quotation. Inspect label values before mapping: the public task is binary, and the official scorer accepts 0 as negative and 1/2 as positive (including numeric string variants). If legacy label 2 appears, map it to 1 in a derived target and document its count; investigate missing/unsupported labels instead of silently filling them.

### Context extraction for Version C

1. Find the matching JSONL annotation (`annotation_id` equals TSV `Annotation_ID` after type normalization).
2. Find its segment with `type` matching `span_type` (`Ayah` or `matn`). Use the segment's `span_start` and exclusive `span_end` in the original `generated_answer`.
3. Validate `0 <= start < end <= len(answer)` and verify that each row has one unambiguous match. Do not search for the supplied corrected `span_text` inside the answer.
4. Suggested initial window: 300 original characters before and 300 after the span, excluding the target span itself. Trim at document boundaries; clean only after extraction. Record this rule in config and use it for every model. A genuine empty boundary context is allowed; a failed annotation match is an audit issue, not an empty context.
5. Store original offsets and raw context for traceability; do not pass annotation labels, correction fields, IDs or relevance labels into the features. The supplied citation itself remains a permitted input.

### Shared prepared data

One row per Task 4 citation: identifiers, `span_type`, raw question/citation/context, cleaned question/citation/context, binary `label` and `split`. Keep raw answer and offsets in preparation/audit data as needed, not as extra features. Each notebook imports the same shared loader and uses the same split manifests.

Check counts, label frequencies, missing values, duplicate keys, unmatched rows, offsets and exact/normalized question text overlap in addition to question IDs. Investigate any identical question text under distinct IDs before declaring leakage-free data. Do not remove legitimate repeated citations or change the fixed split silently. GitHub file metadata supports 6,231 train and 282 dev data rows (one header each); the 109 shared questions, 1,274 exclusions and 4,957 remaining rows are expected from our original plan and must be reproduced in the local audit. If counts differ, check revision, parsing and IDs, and record the discrepancy before any training.

Save the 80/20 grouped split with seed 7 (e.g., `GroupShuffleSplit` with `groups=question_id` and `test_size=0.2`). Sort input deterministically before splitting, save the actual question IDs, confirm both classes appear in train and internal validation, and assert disjoint question IDs across all three sets. The original dev set stays reserved. Avoid inspecting its labels for exploratory decisions, model selection or tuning.

## 8. Shared NLP and model implementation details

**Preprocessing:** use Unicode NFC, remove tatweel, Arabic diacritics and Qur'anic annotation marks carefully (document codepoint rules and protect meaningful letters/negation), normalize whitespace; retain numbers and meaningful text. Apply identical cleaning to question, citation and context. Compare original vs cleaned samples and test idempotence. Optional Alef normalization remains an experiment, not a mandatory default.

**Feature A:** fit a single word TF-IDF vocabulary on training questions and citations together, with `ngram_range=(1,2)` and `max_features=4000`. Transform question and citation separately and horizontally concatenate them. Up to 8,000 dimensions; actual size depends on the fitted vocabulary. Use an Arabic-compatible tokenizer; document its behavior on short words and numbers.

**Feature B:** include all A features; add element-wise absolute difference `|Q-C|` and product `Q*C` of aligned sparse vectors, row-wise word cosine, character n-gram cosine (e.g., 3–5 grams using a training-fitted char vectorizer), token-set overlap/Jaccard and question/citation coverage, text lengths and one-hot citation type. Define zero-denominator behavior as zero. Use sparse matrices and non-negative numeric features; if scaling lengths, fit scaling on training only and avoid centering sparse features. No IDs or gold fields.

**Feature C:** include all B features plus a separate context TF-IDF block (suggested initial limit 4000, word 1–2 grams). Fit on training context only. Use identical context definition across models.

Suggested interface: `fit(train_df)` then `transform(df, version='A'|'B'|'C')`, returning sparse matrices with identical column order for every partition. Store feature names/dimensions and verify non-negative, finite values and correct row order. Reuse the same feature settings across all five models for the initial comparison.

| Model | Initial implementation | Small validation tuning options |
|---|---|---|
| Logistic Regression | `LogisticRegression(max_iter=1000, random_state=7)` | C: 0.1, 1, 10; class_weight None/balanced |
| Multinomial NB | `MultinomialNB(alpha=1.0)` | alpha: 0.1, 0.5, 1; empirical vs uniform class priors |
| Small MLP | `MLPClassifier(hidden_layer_sizes=(32,), random_state=7, early_stopping=False)` | 32/64 units; alpha; epochs selected on shared validation via explicit epoch loop or fixed epoch trials |
| Linear SVM | `LinearSVC(random_state=7)` | C: 0.1, 1, 10; class_weight None/balanced |
| Random Forest | `RandomForestClassifier(n_estimators=100, random_state=7)` | 100/200 trees; depth None/20; class_weight None/balanced |

Settings are starting suggestions, not instructor-prescribed. Do not run an unnecessarily large Cartesian grid. For MLP, do not use automatic random validation; if weighting is explored, check installed estimator support or use training-only resampling as a separately documented experiment. Use the same model settings across A/B/C in the first 15 runs. Tune only on internal validation, recording every trial, not on reserved dev.

## 9. Evaluation and reporting protocol

- Member 5 provides one evaluation function: accuracy, precision/recall/F1 for both labels (0 and 1), ordinary two-class macro-F1, confusion matrix, official question-level F1 and runtime. Use explicit labels `[0, 1]` and consistent zero-division handling. Include the always-relevant baseline; it needs no feature fitting.
- Save each run to `validation_runs.csv`: model, feature version, parameter settings, seed, split ID, feature dimension, train/validation counts, all metrics and fit/prediction times. Do not fabricate results. Plot a 5-by-3 comparison and class-specific F1, and show confusion matrices for selected models.
- Official prediction TSV: copy the five non-target columns from the corresponding original Task 4 rows, in the exact order, and insert predicted 0/1 as `relevance_label`. Use UTF-8, no index, one row per original key, with complete coverage. For internal validation, construct its reference TSV from matching original training rows. For reserved evaluation, use the original dev TSV.

```bash
python <path-to-official-scorer>/task4_scoring.py --ref <gold.tsv> --pred <predictions.tsv> --output <run-output-dir>
```

The scorer averages question-level scores, with special treatment for questions with no relevant citations (correctly predicting all negative earns 1 for such a question). It is not the same as sklearn's two-class macro-F1. Preserve its `scores.json` output for reproducibility. See the actual official script linked below.

- Freeze one selected feature/model configuration per model using internal validation macro-F1 before accessing reserved dev labels. Refit feature transformers and model on all 4,957 retained training rows, then score the five frozen systems and baseline on the 282 original dev rows. No further tuning or selecting based on dev. Report final scores separately from the internal 15-run comparison; do not mix partitions in a ranking.
- Each member explains false positives and false negatives using validation examples: topical overlap without answering the question, indirect support, rare vocabulary, negation, citation type, or context issues. Only assign categories supported by inspection; a high score does not prove religious correctness. Report limitations, including class imbalance and possible repeated citation texts.

## 10. Execution sequence and integration gates

| Stage | Work | Gate before moving on |
|---|---|---|
| 1 — Today | Owner creates repo; everyone clones, sets up environment and begins assigned research. Member 1 downloads and inspects four files; other members draft interfaces and synthetic test cases. | Repository, requirements, raw file manifest and initial schema audit |
| 2 — Shared data | M1 joins, extracts context and splits; M2 cleans/audits; M3 analyzes training data; M5 implements metric functions. | No unexplained join/key/offset errors; frozen split IDs; both classes represented; data contract agreed |
| 3 — Shared features | M4 builds A, then B/C with M2/M5; M3 finishes plots; M5 runs baseline. | Feature shapes, row alignment, sparse/non-negative matrices, no leakage; tests pass |
| 4 — Parallel models | All five implement their notebooks and run each model with A/B/C. | 15 validation runs + majority baseline, all reproducible; each member can explain their classifier |
| 5 — Improve | Limited parameter tuning, imbalance checks, optional enrichment and validation error analysis. | Settings and feature choice frozen for every model; results and rationale logged |
| 6 — Final evaluation | Refit on retained pool; run final reserved-dev scoring, generate comparison and confusion matrices. | Complete predictions, official outputs and no dev-driven tuning |
| 7 — Submission | Integrate literature review, methods, plots, results, limitations and individual contributions; run end-to-end from clean environment. | README, notebooks, report and repository ready; rehearse viva |

These are dependency stages, not a promised seven-day schedule. Work on literature review in parallel from Stage 1. Do not block everyone while Member 1 prepares data: use synthetic examples to develop cleaning, similarity and metrics, but do not report synthetic performance as real results.

## 11. High-mark enrichment / potential bonuses (after core work)

The following strengthen the scientific and engineering evidence. They are proposed enhancements; the instructor's actual bonus rubric is not in the supplied files.

| Priority | Enhancement | Evidence / owner |
|---|---|---|
| P1 | A/B/C ablation and majority baseline | Already in original plan; table of 15 runs and absolute macro-F1 changes; all |
| P1 | Class imbalance experiment | Compare weighted/unweighted or alternative priors, only on training/validation; all |
| P1 | Error and subgroup analysis | Report F1/support for Ayah vs matn and question/citation length groups on internal validation; M3/M5 with model owners |
| P1 | Reproducibility and unit tests | Tests for normalization, negation, duplicate keys, corrected citation offsets, disjoint splits, sparse non-negative features and TSV format; all |
| P2 | Extra Alef normalization | Already suggested in original plan; compare one fixed model and feature version with/without it; M2 |
| P2 | Threshold tuning / PR curve | Use validation decision scores for one strong model; optimize macro-F1 and freeze threshold before dev; M1/M4 |
| P2 | Stability on grouped splits | If time permits, repeat selected configurations with a few predefined grouped splits inside the retained pool; fit features anew each time, report mean and SD separately without replacing the main seed-7 comparison; M5 |
| P3 | Small semantic-feature benchmark | Only if instructor permits and time remains: add a clearly separate experiment with frozen Arabic/multilingual sentence embeddings on question/citation, compare to the strongest classical setup on internal validation. Do not replace any assigned model or the A/B/C runs; check license and available resources. |
| P3 | Optional blind-test evaluation | After model/threshold freeze, use upstream Task 4 test input and `reference.jsonl` if context is needed, and the official Hugging Face evaluator. Do not tune from repeated test feedback. Report separately and disclose our filtered training protocol. |

Do not add unrelated RAG, agents, a large chatbot, or a UI merely to appear advanced. A rigorous, complete comparison and clear understanding by each student matter first. If a demo is requested, a simple question/citation prediction notebook is enough; label it as a research classifier, not a religious advice system.

## 12. Literature review, final deliverables and viva checklist

For every paper, record citation/year/venue, task, dataset, input, preprocessing/features, models, split, metric, reported results, limitations, relevance to our project and what we will adopt. Start with the IslamicEval overview and original resources above; include direct Task 4 system papers if available, then relevant Arabic text-pair/relevance/classification research. Verify papers before claiming results; never compare unrelated task scores as if they were our benchmark. Each person must connect their own model choice to literature or clearly explain it as a baseline.

- [ ] All five members have a literature entry, authored shared component and individual model notebook.
- [ ] Data audit, EDA charts with interpretations, Arabic preprocessing examples and feature descriptions are in the report.
- [ ] Baseline, 15 initial runs, limited tuning, error analysis, and final scores are reproducible.
- [ ] Both ordinary macro-F1 and the official scorer are reported with their distinction explained.
- [ ] Final dev is untouched until settings freeze; no train/dev question overlap; all transformations training-fitted.
- [ ] Each notebook shows model fitting, metrics, error examples and a plain-English explanation of the method, hyperparameters and feature effects.
- [ ] Report includes problem, literature review, data, methodology, experiments, results, discussion, limitations, references and contribution table; final notebook/figures match the reported metrics.
- [ ] Each member can explain the whole pipeline plus their own algorithm, class imbalance, TF-IDF, Arabic preprocessing, leakage, both F1 metrics and why errors occur.
- [ ] A teammate reproduces the run from a clean clone; README gives actual commands; all PRs merged; repository accessible to instructor if required.
- [ ] Check the instructor's actual marking and bonus criteria against the evidence table before submission; add any missing required deliverable explicitly.

### Immediate first meeting checklist

Create the repo and copy this plan as `PROJECT_PLAN.md`; assign the five member numbers and GitHub issues; agree Python environment and the shared data/feature interfaces; pin upstream revision; run the first data audit; confirm question overlap and labels; start literature entries. Do not start real training until shared data and split checks pass.

### Verified upstream technical references

- [Official dataset repository and license](https://github.com/Watheq9/IslamicEval2026)
- [Dataset codebook — JSONL fields, annotation IDs and offsets](https://github.com/Watheq9/IslamicEval2026/blob/main/CODEBOOK.md)
- [Dataset description — Task 4 relevance scope](https://github.com/Watheq9/IslamicEval2026/blob/main/DATASET_README.md)
- [Task 4 definition and relevance guidelines](https://sites.google.com/view/islamiceval2026/subtask-4)
- [Official scoring script](https://raw.githubusercontent.com/Watheq9/IslamicEval2026/main/Scoring_scripts/task4_scoring.py)
- [Training TSV](https://github.com/Watheq9/IslamicEval2026/blob/main/train_set/train_task_4.tsv) and [development TSV](https://github.com/Watheq9/IslamicEval2026/blob/main/dev_set/dev_task_4.tsv)

Verification note: official schema, task definition, TSV metadata, scoring implementation and license were checked against the upstream documentation. A full raw-data download and execution were not possible in the authoring environment; the audit and tests above must be run by the team. No repository has been created by this plan update and no experiment has been executed.
