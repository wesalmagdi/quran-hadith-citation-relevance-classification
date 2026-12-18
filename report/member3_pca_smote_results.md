# Member 3 — PCA and class imbalance follow-up

## 1. Background

The previous semantic MLP E7 improved reserved development Macro-F1 to 63.90%, but training performance was very high compared with grouped validation. Member 2 audited the 4,957 retained annotations (387 questions), finding 809 negatives and 4,148 positives (5.13:1). No exact full-input duplicates were detected, although citations recur across folds. The original P1/F vector has 3,843 features: fewer than the complete 4,957-row pool, but more than the 2,612–2,670 inner-training rows and the 3,219–3,424 outer-training rows. This motivated dimensionality reduction and imbalance handling, not a proven causal explanation.

This study starts from main merge 14c726f. The original E7 and U1 results remain unchanged. Original E5 vectors and the two new supplied archives were validated by SHA-256; all 24 reduced/augmented partitions passed independent metadata, projection, source-checksum and SMOTE integrity checks. No original record or frozen fold was altered.

## 2. Method

For each of the three frozen outer folds: compare 15 conditions and 3 MLP settings on the question-disjoint inner split (135 candidate runs), select by inner Macro-F1, and refit each condition's best candidate on outer training (45 refits). The fold-specific winner is identified before outer scoring and gives the nested estimate. Use the same grid for every condition (32 neurons with alpha .01 or .1; 16 neurons with alpha .1) and the prior follow-up's grouped early stopping. Validation is original-only; training metrics are measured on original rows, never augmented duplicates or synthetic points. Legacy random oversampling is disabled for every run.

F0 is P1/F (3843 features); F1–F4 are training-fitted PCA (512, 256, 128, 64). SMOTE interpolates minority feature vectors and ROS duplicates minority vectors at the exact same target (minority count = ceiling of 0.5 × majority count). F0-ROS is an unreduced matched ROS comparator, and P0-REF is the P0/F no-augmentation comparator. Fixed condition results use the same candidate grid but may select different training budgets/settings, so these are comparisons of tuned pipelines, not proof of an isolated causal effect.

## 3. Outer-fold diagnostic comparisons

| Condition | Train Macro-F1 | Validation Macro-F1 (mean ± SD) | Gap | Official question F1 | Minority recall |
|---|---:|---:|---:|---:|---:|
| F0 | 75.63% | 63.17% ± 4.44 pp | 12.46 pp | 87.12% | 28.12% |
| F0-ROS | 80.26% | 70.01% ± 1.74 pp | 10.26 pp | 85.39% | 53.03% |
| F1 | 84.55% | 66.88% ± 1.19 pp | 17.66 pp | 86.33% | 36.50% |
| F1-SMOTE | 84.31% | 70.18% ± 2.05 pp | 14.13 pp | 85.30% | 52.82% |
| F1-ROS | 84.86% | 70.16% ± 2.14 pp | 14.70 pp | 85.07% | 52.41% |
| F2 | 78.48% | 67.15% ± 1.04 pp | 11.33 pp | 86.55% | 36.62% |
| F2-SMOTE | 79.64% | 69.91% ± 1.33 pp | 9.73 pp | 84.65% | 53.69% |
| F2-ROS | 80.06% | 70.12% ± 1.62 pp | 9.95 pp | 85.36% | 54.57% |
| F3 | 71.32% | 63.59% ± 6.72 pp | 7.72 pp | 86.08% | 29.60% |
| F3-SMOTE | 74.76% | 70.76% ± 0.87 pp | 4.00 pp | 85.22% | 55.19% |
| F3-ROS | 76.35% | 70.47% ± 2.01 pp | 5.88 pp | 84.93% | 54.84% |
| F4 | 70.80% | 64.53% ± 2.21 pp | 6.27 pp | 86.53% | 29.90% |
| F4-SMOTE | 73.48% | 71.10% ± 1.56 pp | 2.38 pp | 85.36% | 58.76% |
| F4-ROS | 73.59% | 71.04% ± 1.44 pp | 2.55 pp | 85.00% | 58.23% |
| P0-REF | 85.01% | 68.25% ± 4.22 pp | 16.76 pp | 87.01% | 37.07% |

The lowest-dimensional augmented representations produced some of the strongest outer Macro-F1 and the smallest gaps. F4-SMOTE and F4-ROS were nearly tied (71.10% and 71.04%). PCA alone did not consistently improve Macro-F1 or monotonically reduce the gap (F1 without augmentation had a larger gap than F0). F0-ROS reached 70.01% without reducing dimensions, suggesting imbalance handling also matters. A smaller gap is not sufficient on its own; the validation score must be considered as well. These outer values are descriptive, never used for final selection.

## 4. Nested selection result

| Fold | Inner-selected condition | Hidden units | Alpha | Epoch budget | Outer Macro-F1 | Original-row train Macro-F1 |
|---|---|---:|---:|---:|---:|---:|
| 1 | F3-ROS | 32 | 0.1 | 15 | 71.31% | 75.16% |
| 2 | F4-SMOTE | 32 | 0.01 | 16 | 72.27% | 73.17% |
| 3 | F0-ROS | 32 | 0.01 | 21 | 70.66% | 82.82% |

| Model/strategy | Train Macro-F1 | Outer CV Macro-F1 | Gap | Official question F1 |
|---|---:|---:|---:|---:|
| Original E7 | 99.93% | 66.82% | 33.11 pp | 84.74% |
| Earlier U1 (stronger L2, historical) | 92.81% | 65.94% | 26.87 pp | 86.48% |
| New inner-selected strategy | 77.05% | **71.41% ± 0.81 pp** | **5.64 pp** | 85.01% |

Compared with E7, the new strategy improves mean grouped CV Macro-F1 by 4.60 pp and reduces the gap by 27.48 pp. It also exceeds the historical lexical E1 grouped-CV Macro-F1 (69.30%); however E1's official F1 (86.43%) is higher than the new strategy's. The nested mean describes a selection procedure, not the exact single final model.

## 5. Single final model — selection before outer/development scoring

The same candidate must be evaluated on all three inner splits. We ranked by average inner validation Macro-F1 and used the median selected epoch of that fixed candidate. No outer or dev scores were used.

| Rank | Condition | Spec | Mean inner Macro-F1 | Median epoch |
|---:|---|---|---:|---:|
| 1 | F4-ROS | h32_a0.1_es1_ros0 | 71.0392% | 27 |
| 2 | F3-ROS | h32_a0.1_es1_ros0 | 71.0195% | 21 |
| 3 | F0-ROS | h32_a0.1_es1_ros0 | 70.9601% | 25 |
| 4 | F4-ROS | h32_a0.01_es1_ros0 | 70.8496% | 16 |
| 5 | F0-ROS | h16_a0.1_es1_ros0 | 70.8382% | 30 |
| 6 | F4-SMOTE | h32_a0.01_es1_ros0 | 70.7538% | 30 |

Winner: **F4-ROS, 64 PCA components, 32 hidden neurons, alpha 0.1, 27 epochs**. F3-ROS was only 0.0197 percentage points behind: this is a narrow selection, not statistically established superiority. ROS is external matched-ratio oversampling; the legacy ModelSpec oversample flag is correctly false.

We fitted a NEW randomized 512-component PCA on all 4,957 original retained rows, retained the first 64 components (98.33% dimensionality reduction, 45.72% training variance), duplicated 1,265 minority rows (809 → 2,074; positives unchanged at 4,148), and trained on 6,222 vectors. The classifier has 2,113 trainable parameters; a 32-neuron unreduced MLP has 123,041. We saved the PCA and classifier together. Development is transformed by the training-fitted PCA only.

## 6. Final development results

| Metric | Original E7 | Frozen F4-ROS |
|---|---:|---:|
| Accuracy | 64.18% | 57.09% |
| Macro-F1 | **63.90%** | 56.07% |
| Official question F1 | **62.12%** | 46.11% |
| Negative recall (0) | 59.54% | 77.86% |
| Positive recall (1) | 68.21% | 39.07% |

Frozen model confusion matrix (rows actual 0/1, columns predicted 0/1): [[102, 29], [92, 59]]. Original-pool Macro-F1 is 73.46%. The model detects more non-relevant citations but misses more relevant citations on the development examples (131 negative, 151 positive). Development Macro-F1 decreases by 7.83 pp; official F1 also decreases. Consequently the new pipeline improves the grouped-CV estimate and reduces apparent overfitting, but **does not establish a better final generalizing classifier**. Do not replace or erase E7, nor change the inner-selected configuration using dev labels. Report both outcomes.

## 7. Limitations and handoff

High dimensionality may contribute, but sample size, class imbalance, model capacity and distribution shift remain plausible factors. The PCA projection can discard discriminative information. ROS may shift the decision boundary; SMOTE interpolations may not correspond to meaningful textual inputs. Citation reuse across folds remains a memorization risk despite grouped questions. The development set was inspected in earlier work, and this is further model development rather than independent untouched test confirmation. A new held-out test set would be needed to make a stronger generalization claim. Members 4/5 train on raw text, so they should retain their grouped folds and investigate their own class weighting, training-only text oversampling and regularization; the PCA/SMOTE arrays are not their transformer inputs.

The notebook and results directory document the successful runs. The classifier is deliberately external to Git. No training dataset, features, or model artifacts are added to the repository.
