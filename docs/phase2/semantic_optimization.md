# Phase 2 — Semantic Feature Optimization

## Motivation

Member 3's experiments demonstrated substantial
training-validation performance gaps.

High-dimensional semantic representations and
class imbalance were investigated as possible
contributing factors, rather than established
causes of overfitting.

The proposed interventions are:

1. Dataset quality auditing.
2. Principal Component Analysis (PCA).
3. Minority-class feature augmentation using SMOTE.
4. Exploratory Arabic question paraphrasing.

## Experimental scope

- Semantic preprocessing: P1
- Encoder: frozen multilingual E5-base
- Representation: F
- Original dimensionality: 3843
- Retained records: 4957
- Unique questions: 387
- Positive records: 4148
- Negative records: 809
- Random seed: 7

Existing frozen grouped folds and Member 3's
nested training partitions are preserved.

The development set is excluded from PCA fitting,
augmentation, and dataset quality auditing.

## 1. Principal Component Analysis

PCA projects the original semantic representation
onto a lower-dimensional space while retaining
as much training variance as possible.

### Experimental configurations

| Experiment | Dimensions | Reduction |
|------------|------------|-----------|
| F0 | 3843 | 0% |
| F1 | 512 | 86.68% |
| F2 | 256 | 93.34% |
| F3 | 128 | 96.67% |
| F4 | 64 | 98.33% |

F0 is the original representation and serves as
the unreduced comparison condition.

### Implementation

- Randomized PCA.
- Maximum fitted components: 512.
- Random seed: 7.
- Mean centering through PCA.
- No additional feature standardization.
- No whitening.
- Output dtype: float32.

One 512-component PCA model is fitted independently
for each training partition. Smaller representations
use the corresponding leading principal components.

### Leakage prevention

For each of the three outer folds:

1. Fit PCA on the inner training partition.
2. Transform inner training and validation data.
3. Independently fit PCA on the outer training partition.
4. Transform outer training and validation data.

The inner and outer PCA models are separate.

Validation records are never used to fit their
corresponding PCA model.

Question-level separation and row alignment are
checked before transformation.

All reconstructed partition indices were verified
against Member 3's saved nested decisions.

### Explained variance results

Values below are cumulative percentages of
training variance retained.

| Fold | Scope | F1 | F2 | F3 | F4 |
|------|-------|----|----|----|----|
| 1 | Inner | 90.90 | 80.95 | 67.18 | 51.76 |
| 1 | Outer | 89.32 | 78.45 | 64.21 | 49.19 |
| 2 | Inner | 90.78 | 80.79 | 67.03 | 51.35 |
| 2 | Outer | 89.23 | 78.36 | 64.10 | 48.97 |
| 3 | Inner | 90.73 | 80.69 | 66.82 | 51.36 |
| 3 | Outer | 89.31 | 78.43 | 64.15 | 49.07 |

### Mean explained variance

| Scope | F1 | F2 | F3 | F4 |
|-------|----|----|----|----|
| Inner | 90.80 | 80.81 | 67.01 | 51.49 |
| Outer | 89.29 | 78.41 | 64.15 | 49.08 |

No constant or near-zero-variance features
were detected in the six training partitions
using a variance threshold of 1e-10.

Explained variance measures retained statistical
variance, not retained classification information.

The optimal dimensionality must be selected
using inner-validation classification metrics.

### Generated artifacts

- Six independently fitted PCA parameter archives.
- Forty-eight reduced feature matrices.
- Twenty-four experiment summary rows.
- Training and validation row metadata.
- Feature variance and explained variance reports.
- Extraction manifest.

All generated feature matrices were verified
for expected shape, dtype, and finite values.

## 2. SMOTE augmentation

SMOTE generates synthetic minority-class vectors
by interpolating between neighboring minority
examples in feature space.

It does not generate Arabic text or new citations.

### Configuration

- Minority class: label 0.
- Majority class: label 1.
- Target minority-to-majority ratio: 0.5.
- Nearest neighbors: 5.
- Random seed: 7.
- imbalanced-learn version: 0.14.2.

The target negative count is the ceiling of
half the positive count.

The original positive records are unchanged.

### Processing order

Original semantic features
    -> Fold-specific PCA
    -> Training-only SMOTE
    -> Classifier training

Validation data is transformed using PCA but
is never augmented.

SMOTE is independently applied to each reduced
representation in each training partition.

### Augmentation results

The following counts apply independently
to each of F1, F2, F3, and F4.

| Fold | Scope | Original rows | Original negatives | Positives | Final negatives | Synthetic rows | Final rows |
|------|-------|---------------|--------------------|-----------|-----------------|----------------|------------|
| 1 | Inner | 2612 | 387 | 2225 | 1113 | 726 | 3338 |
| 1 | Outer | 3271 | 486 | 2785 | 1393 | 907 | 4178 |
| 2 | Inner | 2670 | 476 | 2194 | 1097 | 621 | 3291 |
| 2 | Outer | 3424 | 570 | 2854 | 1427 | 857 | 4281 |
| 3 | Inner | 2634 | 438 | 2196 | 1098 | 660 | 3294 |
| 3 | Outer | 3219 | 562 | 2657 | 1329 | 767 | 3986 |

Total synthetic vectors per dimensionality: 4538.

Total synthetic vectors across all configurations:
18152.

These vectors belong to overlapping experimental
partitions and alternative representations.
They are not 18152 independent dataset examples.

The minority proportion after augmentation is
approximately 33.33%.

### Independent verification

All 24 augmentation configurations were checked:

- Feature matrix shape and dtype.
- Finite numerical values.
- Label and feature alignment.
- Original feature rows preserved exactly.
- Original labels preserved exactly.
- Synthetic rows appended after original rows.
- Synthetic masks correctly identify generated rows.
- All synthetic labels equal 0.
- Majority-class counts remain unchanged.
- Target minority counts are achieved.
- Source training and validation checksums match.
- Generated feature, label, and mask checksums match.

### Generated artifacts

- 24 augmented training matrices.
- 24 training label arrays.
- 24 synthetic masks.
- 24 individual audit reports.
- Augmentation summary and manifest.

## 3. Exploratory Arabic question paraphrasing

Model: Qwen/Qwen2.5-3B-Instruct.

The objective was to generate alternative Arabic
questions while preserving their exact meaning
and citation relevance relationships.

The citation and context were intended to remain
unchanged.

### Pilot configurations

Five questions were examined, with two candidate
paraphrases per question.

| Setting | First pilot | Second pilot |
|---------|-------------|--------------|
| Temperature | 0.7 | 0.45 |
| Top-p | 0.95 | 0.9 |
| Repetition penalty | 1.1 | 1.0 |
| Maximum new tokens | 128 | 256 |
| Arabic-only filter | No | Yes |
| Preliminary accepted candidates | 2/10 | 5/10 |

The second configuration also strengthened
instructions concerning grammatical correctness,
gender preservation, and semantic consistency.

### Observed problems

- Mixed-language generation.
- Added religious or legal conditions.
- Changes in grammatical gender.
- Grammatical errors.
- Contradictory wording.
- Limited paraphrase diversity.

### Decision

Text augmentation was discontinued because the
observed quality was insufficient for reliable
automatic label inheritance.

No generated questions were incorporated into
the dataset or used for classifier training.

The acceptance counts are preliminary manual
assessments on a small pilot, not representative
estimates of model performance.

## 4. Evaluation requirements

PCA and SMOTE are experimental interventions.

Their effectiveness must be evaluated through
controlled classifier training.

Recommended comparisons:

- F0: original semantic representation.
- F1-F4: PCA without augmentation.
- F1-F4: PCA with SMOTE.

Use identical frozen folds, evaluation metrics,
and comparable classifier selection procedures.

Choose dimensionality and augmentation settings
using inner validation only.

Do not combine SMOTE with the existing random
oversampling procedure unintentionally.

A matched-ratio random oversampling control is
recommended when isolating the effect of SMOTE.

## 5. Limitations

- PCA can discard discriminative information.
- High explained variance does not guarantee
  high classification performance.
- SMOTE interpolation may produce unrealistic
  semantic feature vectors.
- Citation reuse across folds remains a potential
  memorization risk.
- No classifier performance improvement has
  been established by these experiments.
- No final full-pool PCA model has been fitted.
- No development-set optimization was performed.

Final preprocessing, PCA fitting, augmentation,
and model training must be performed only after
the experimental configuration has been selected.

## 6. Implementation files

- src/semantic_pca.py
- src/extract_pca_features.py
- src/semantic_augmentation.py
- src/extract_augmented_features.py
- src/dataset_quality_audit.py
- src/near_duplicate_audit.py

## 7. Validation status

The complete local repository test suite passed:

316 tests in 4.43 seconds.

The dataset quality reports were reproduced
without changes to their aggregate files.

PCA and SMOTE artifacts were generated in Colab
and independently verified.

Large numerical artifacts are stored externally
rather than committed to Git.
