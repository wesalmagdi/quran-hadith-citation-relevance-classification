# Phase 2 — Dataset Quality Audit

## Objective

Investigate class imbalance, duplicate records,
conflicting relevance labels, and potential
cross-fold similarity risks before applying
dimensionality reduction and augmentation.

## Dataset scope

The audit uses the retained training and validation
pool and the existing frozen grouped folds.

- Records: 4,957
- Unique questions: 387
- Positive records: 4,148 (83.68%)
- Negative records: 809 (16.32%)
- Majority-to-minority ratio: approximately 5.13:1
- Mean records per question: 12.81
- Median records per question: 12
- Maximum records per question: 40
- All-positive questions: 96
- All-negative questions: 8
- Mixed-label questions: 283

The development set was excluded from this audit.

## Frozen fold distribution

| Fold | Records | Questions | Negative | Positive |
|------|---------|-----------|----------|----------|
| 1 | 1686 | 129 | 323 | 1363 |
| 2 | 1533 | 128 | 239 | 1294 |
| 3 | 1738 | 130 | 247 | 1491 |

Question-level grouping is preserved.

## Exact duplicate methodology

Records were grouped using three representations:

1. Question, citation, and context.
2. Question and citation.
3. Citation only.

The audit compared raw text and the P0 and P1
preprocessing variants where applicable.

A conflicting group contains more than one
relevance label. A cross-fold group contains
records assigned to different frozen folds.

## Exact duplicate results

| Variant | Representation | Duplicate groups | Conflicting groups | Cross-fold groups |
|---------|----------------|------------------|--------------------|-------------------|
| Raw | Full input | 0 | 0 | 0 |
| Raw | Question + citation | 212 | 2 | 0 |
| P0 | Full input | 0 | 0 | 0 |
| P0 | Question + citation | 448 | 7 | 0 |
| P0 | Citation only | 721 | 200 | 486 |
| P1 | Full input | 0 | 0 | 0 |
| P1 | Question + citation | 248 | 2 | 0 |
| P1 | Citation only | 620 | 140 | 435 |

No exact full-input duplicate groups were detected.

Compared with P0, P1 produces:

- 44.64% fewer question-citation duplicate groups.
- 71.43% fewer question-citation conflicting groups.

These findings are consistent with reduced
preprocessing-induced text collisions, but do not
independently establish improved classification.

Citation-only label differences are not necessarily
annotation errors because relevance depends on the
question and surrounding context.

## Near-duplicate methodology

P1 text was represented using character-level
TF-IDF with character n-grams of lengths 3 to 5.

Cosine similarity was calculated between records
using batched sparse matrix operations.

Thresholds of 0.90, 0.95, and 0.98 were examined.

Exact text matches were excluded from this
near-duplicate analysis.

TF-IDF was fitted on the retained pool exclusively
for diagnostic purposes. It was not used as a
predictive feature or supplied to a classifier.

## Near-duplicate results

| Representation | Threshold | Similar pairs | Cross-fold pairs | Different-label pairs |
|----------------|-----------|---------------|------------------|-----------------------|
| Question + citation | 0.90 | 790 | 33 | 87 |
| Question + citation | 0.95 | 228 | 6 | 10 |
| Question + citation | 0.98 | 46 | 2 | 1 |
| Full input | 0.90 | 97 | 1 | 11 |
| Full input | 0.95 | 9 | 0 | 3 |
| Full input | 0.98 | 0 | 0 | 0 |

No non-identical question-only pairs exceeded
the examined thresholds.

Counts represent unordered record pairs rather
than unique records.

## Manual inspection

Three full-input pairs with different labels
and similarity of at least 0.95 were inspected.

The single cross-fold full-input pair exceeding
0.90 similarity was also inspected.

| Question IDs | Similarity | Labels | Finding |
|--------------|------------|--------|---------|
| Q01841 | 0.964613 | 1, 0 | Different target citations within similar contexts |
| Q05433 | 0.955355 | 0, 1 | Different citation relevance to the same question |
| Q03514 | 0.950121 | 0, 1 | Different Quranic excerpts addressing different topics |
| Q00809 / Q06951 | 0.922651 | 1, 0 | Identical long Hadith but different questions and contexts |

The inspected pairs did not provide sufficient
evidence to justify relabeling or removing records.

The cross-fold pair illustrates how long shared
citations can dominate character-level similarity.

## Decisions

- Retain all original records and relevance labels.
- Preserve the frozen grouped folds.
- Retain P1 as the primary semantic preprocessing
  candidate while preserving P0 as a control.
- Investigate minority-class augmentation.
- Keep detailed duplicate reports local.
- Version aggregate reports and reproducible scripts.

## Limitations

- Character-level similarity is not semantic
  equivalence.
- Similarity thresholds are exploratory.
- Long citations and contexts can dominate scores.
- Different representations use separately fitted
  TF-IDF spaces, limiting direct comparisons.
- Question-only near-duplicate analysis excludes
  exact text matches and therefore cannot establish
  the absence of identical text across question IDs.
- Only four flagged pairs were manually inspected.
- Manual inspection is not formal expert
  reannotation.
- Citation reuse across folds remains a potential
  memorization risk.
- The audit does not establish the absence of all
  forms of data leakage.
- No classification improvement is established
  by these diagnostic findings alone.

## Reproduction

From the repository root:

    python -m src.dataset_quality_audit
    python -m src.near_duplicate_audit

Aggregate reports are stored in:

    results/phase2/data_quality/

Detailed duplicate reports are generated locally
and excluded from version control.
