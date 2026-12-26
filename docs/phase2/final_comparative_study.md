# Final comparative study — Phase 1 and Phase 2

## Scope and protocol
IslamicEval 2026 Task 4 binary Quran–Hadith citation relevance. Label 0 irrelevant, label 1 relevant (raw 1/2 mapped to 1). Exclude 1,274 training citations from 109 questions shared with development; retain 4,957; grouped seed-7 split 3,996/961, 309/78 questions. Development 282 citations, 111 questions. Macro-F1 is the primary selection metric; official question-level F1 is distinct. Phase 1 uses historical saved scores; Phase 2 uses the primary experiment matrix and verified saved-prediction comparison. E1 is a reproduction, not identical to historical Phase 1 MLP. Optional exploratory variants are not ranked here. Development previously examined, not a blind test; E8 exploratory follow-ups used development feedback. E9 frozen before final development. No further tuning.

## Historical and primary development results
| phase | model | macro_f1 | official_question_f1 | accuracy | balanced_accuracy |
| --- | --- | --- | --- | --- | --- |
| Phase 1 | Logistic Regression | 53.82% | 45.96% | 53.90% | 54.48% |
| Phase 1 | Linear SVM | 52.03% | 44.26% | 52.13% | 52.72% |
| Phase 1 | Multinomial NB | 51.13% | 56.52% | 54.96% | 53.25% |
| Phase 1 | MLP | 50.78% | 51.23% | 51.77% | 51.02% |
| Phase 1 | Random Forest | 49.34% | 38.74% | 50.35% | 51.62% |
| Phase 1 | Majority baseline | 34.87% | 61.77% | 53.55% | 50.00% |
| Phase 2 | B0 | 34.87% | 61.77% | 53.55% | 50.00% |
| Phase 2 | E7 | 63.90% | 62.12% | 64.18% | 63.88% |
| Phase 2 | E7_fixed_semantic_control | 63.52% | 60.57% | 63.83% | 63.50% |
| Phase 2 | E1 | 51.60% | 52.22% | 52.84% | 51.97% |
| Phase 2 | E8 | 61.27% | 58.29% | 61.35% | 61.33% |
| Phase 2 | E9 | 66.29% | 66.16% | 66.67% | 66.25% |

## Common internal validation (model-selection estimates)
| experiment | macro_f1 | official_question_f1 | accuracy | balanced_accuracy |
| --- | --- | --- | --- | --- |
| B0 | 45.80% | 85.94% | 84.50% | 50.00% |
| E1 | 70.96% | 86.95% | 85.33% | 70.22% |
| E2 | 68.65% | 86.78% | 84.39% | 67.75% |
| E3 | 55.46% | 78.93% | 75.65% | 55.73% |
| E4 | 58.71% | 79.08% | 76.80% | 59.42% |
| E5 | 65.08% | 82.48% | 80.23% | 66.38% |
| E6 | 66.92% | 82.37% | 80.65% | 69.09% |
| E7 | 68.20% | 84.24% | 81.48% | 70.41% |
| E8 | 74.12% | 86.70% | 85.85% | 75.19% |
| E9 | 74.88% | 89.24% | 88.55% | 71.86% |

E1 P0/C; E2 P1/C; E3 P1/D; E4 P1/E; E5 P1/F; E6 P0/F; E7 optimized P0/F; E8 AraT5v2; E9 AraBERT. E1 vs E2 does not show an improvement from P1 in this lexical setting; E5 improves on E4, E6 improves on E5, E7 improves on E6 on this split. E2 vs E5 compares pipelines, not isolated embeddings. E7 development exceeds E1 by 12.30 pp; E7 fixed semantic control is 63.52% vs E7 63.90%, a small difference. E9 exceeds E7 by 2.38 pp and E8 by 5.02 pp on development macro-F1. E8 has higher validation balanced accuracy than E9. Historical Phase 1 best classical macro-F1 is logistic regression (53.82%).

## Grouped CV (separate from common split)
| experiment | partition | macro_f1_mean | macro_f1_std | official_question_f1_mean | official_question_f1_std |
| --- | --- | --- | --- | --- | --- |
| B0 | train | 45.56% | 0.39% | 86.98% | 1.03% |
| B0 | validation | 45.55% | 0.76% | 86.98% | 2.07% |
| E1 | train | 100.00% | 0.00% | 100.00% | 0.00% |
| E1 | validation | 69.30% | 3.22% | 86.43% | 1.10% |
| E2 | train | 99.92% | 0.04% | 99.97% | 0.02% |
| E2 | validation | 69.80% | 2.31% | 86.43% | 1.05% |
| E3 | train | 83.97% | 2.50% | 94.32% | 1.10% |
| E3 | validation | 57.02% | 0.72% | 80.69% | 2.00% |
| E4 | train | 97.19% | 1.85% | 99.00% | 0.66% |
| E4 | validation | 55.77% | 0.84% | 79.01% | 0.92% |
| E5 | train | 99.86% | 0.13% | 99.89% | 0.09% |
| E5 | validation | 66.03% | 1.53% | 84.19% | 0.84% |
| E6 | train | 100.00% | 0.00% | 100.00% | 0.00% |
| E6 | validation | 67.40% | 1.64% | 85.20% | 1.32% |
| E7 | train | 99.93% | 0.08% | 99.96% | 0.04% |
| E7 | validation | 66.82% | 2.17% | 84.74% | 0.99% |

## Member 1 extension ? semantic Logistic Regression

The extension holds the Phase 1 selected LR settings fixed (C=1, balanced class weights, seed 7, maximum 1,000 iterations). It compares two lexical controls and three frozen E5 representations on the common 3,996/961 split and the three committed grouped folds. All 20 runs were reproduced. The encoder weights, training and validation row IDs, feature shapes, hashes, and official scorer outputs were verified.

| Representation | Common macro-F1 | Common official F1 | CV macro-F1 mean ? SD | CV official F1 mean |
|---|---:|---:|---:|---:|
| P0/C original lexical | 72.72% | 85.28% | 72.30 ? 3.08% | 85.24% |
| P1/C semantic-friendly lexical | 67.16% | 82.74% | 71.14 ? 3.61% | 84.47% |
| P1/D question and citation | 53.40% | 58.73% | 54.88 ? 1.13% | 61.91% |
| P1/E adds pair interactions | 56.76% | 63.98% | 56.44 ? 1.21% | 65.21% |
| P1/F adds answer context | 69.82% | 81.85% | 71.42 ? 1.48% | 83.51% |

Adding context to semantic LR increased mean CV macro-F1 by 14.97 percentage points (E?F). The semantic F pipeline slightly exceeded P1/C in mean CV macro-F1 (0.28 pp), while P0/C had the highest common and CV macro-F1. The mean CV training?validation macro-F1 gap decreased from 20.52 pp in P0/C to 7.64 pp in F, alongside a lower training score. On common validation, F recovered more non-relevant citations (65.77% recall vs 62.42%) but fewer relevant citations (83.62% vs 88.18%). These descriptive results show the usefulness of context and a trade-off between the two classes. The extension used internal partitions only; it has no development result for ranking with E7?E9.

Sources: [Member 1 report](member1_semantic_lr.md), [common validation](../../results/phase2/member1_semantic_lr/common_validation.csv), [grouped CV](../../results/phase2/member1_semantic_lr/grouped_cv_summary.csv), [extraction receipt](../../results/phase2/member1_semantic_lr/extraction_receipt.json).

## Development per-class scores and confusion matrices
| model | precision_0 | recall_0 | f1-score_0 | precision_1 | recall_1 | f1-score_1 | confusion_matrix |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | 0.00% | 0.00% | 0.00% | 53.55% | 100.00% | 69.75% | [[0, 131], [0, 151]] |
| E7 | 61.90% | 59.54% | 60.70% | 66.03% | 68.21% | 67.10% | [[78, 53], [48, 103]] |
| E7_fixed_semantic_control | 61.60% | 58.78% | 60.16% | 65.61% | 68.21% | 66.88% | [[77, 54], [48, 103]] |
| E1 | 49.06% | 39.69% | 43.88% | 55.11% | 64.24% | 59.33% | [[52, 79], [54, 97]] |
| E8 | 57.97% | 61.07% | 59.48% | 64.58% | 61.59% | 63.05% | [[80, 51], [58, 93]] |
| E9 | 65.29% | 60.31% | 62.70% | 67.70% | 72.19% | 69.87% | [[79, 52], [42, 109]] |

## Corrected citation-type errors
| Experiment | Ayah FP | Ayah FN | matn FP | matn FN |
|---|---:|---:|---:|---:|
| B0 | 82 | 0 | 49 | 0 |
| E1 | 49 | 29 | 30 | 25 |
| E7 | 30 | 21 | 23 | 27 |
| E7 fixed semantic control | 32 | 22 | 22 | 26 |
| E8 | 29 | 36 | 22 | 22 |
| E9 | 30 | 19 | 22 | 23 |

Ayah 158 rows, matn 124. E9 achieves 68.99% Ayah accuracy and 63.71% matn accuracy; E8 matn accuracy 64.52%. E9 has 94 total errors. Qualitative themes and 27 unique examples are in [qualitative analysis](qualitative_error_analysis.md).

## Compute and limitations
E9: 135,194,882 trainable parameters, RTX A3000 Laptop GPU, FP16 training, fit 1,182.47 s, inference 3.70 s. E8: 367,508,736 parameters, Kaggle T4, FP32, fit 1,459.09 s, inference 11.01 s. Different hardware, tokenizers, pretraining and training protocols preclude controlled architecture or speed claims. E9 validation-to-development decrease 8.60 pp; E7 4.30 pp; E8 12.85 pp. Class prevalence shifts from 84.50% relevant in validation to 53.55% in development. Differences are descriptive, not statistically significant claims. Single-seed transformer results and previously examined development limit generalization. E8 checkpoint reload was verified on all 282 development rows (zero prediction differences and zero maximum score difference); E9 reload verified on validation. No independent blind test. See [E9 methods](member5_arabert_methods.md), [E8 handoff](member4_handoff_to_member5.md), [E7 methods](member3_methods.md) and repository research literature entries.

## Reproducibility and alignment audit
The original comparison used an outer merge on string IDs and returned predictions in merge order, causing 14 E9 mismatches despite identical aggregate scores. The corrected function restores gold row order. Local regression tests 5/5; full suite 347/347; all six exports verified against paired predictions (1,692 assignments, zero missing or mismatched). Corrected subgroup counts above are from the user's local rerun. No models retrained. Sources: `results/comparison/final_development.csv`, `results/phase2/member3_reference/`, `results/phase2/arat5/`, `results/phase2/arabert/`, corrected `results/phase2/comparison/`. Historical and primary scores are consolidated in `phase1_phase2_comparison.csv`; retain the original files and separate CV table.


## Comparison with published research

### Direct IslamicEval 2026 Subtask 4 studies

The shared-task overview reports 765 official test citations (432 Ayah, 333 matn) and a majority baseline of 71.24% official F1. Our course setup removes overlapping training questions and reports results on 282 previously examined development citations, with a 61.77% official majority baseline. The official test scores below provide context for the research literature; the different partitions, training protocols and resource budgets prevent a direct leaderboard comparison. [Shared-task overview, Alharbi et al. (2026), Tables 1 and 3](https://aclanthology.org/2026.arabicnlp-sharedtasks.125/).

| Published system | Approach | Official test F1 |
|---|---|---:|
| HIAST, Sonbol (2026) | Hybrid BM25/E5 retrieval over authenticated sources, enriched citation context and fine-tuned AraBERTv02 | 77.21% |
| AhmedNLP, Almatrafi (2026) | ALLaM-7B with LoRA, within-response pairwise ranking and calibrated first-token scores | 76.79% |
| HaDe, Alowaidi et al. (2026) | ALLaM-7B prompting; also studied triplet-loss sentence encoders | 74.84% |
| Qahera, Ajlan and Mohamed (2026) | Corpus grounding and Gemma-3-4B relevance judgments from two prompt formulations | 67.26% |
| Official majority | Predict all citations relevant | 71.24% |

Sources: [HIAST](https://aclanthology.org/2026.arabicnlp-sharedtasks.127/), [AhmedNLP](https://aclanthology.org/2026.arabicnlp-sharedtasks.128/), [HaDe](https://aclanthology.org/2026.arabicnlp-sharedtasks.130/), [Qahera](https://aclanthology.org/2026.arabicnlp-sharedtasks.134/), [official overview](https://aclanthology.org/2026.arabicnlp-sharedtasks.125/). Qahera's system paper rounds the official test F1 to 0.673; the overview reports 67.26%. HaDe's reported development prompting score (0.774) belongs to a separate development experiment.

HIAST is especially relevant because it combines two components examined in our project, E5 and AraBERT, with external evidence retrieval. AhmedNLP emphasizes relative relevance within the same generated answer. HaDe compares prompted judgment with learned embeddings. Qahera shows that a compact LLM can still be sensitive to prompt and decision design. Our controlled context ablations and comparison of frozen features with fine-tuned Transformers investigate smaller supervised systems under the course protocol.

### Foundational papers and their connection to our methods

| Paper | Published contribution and results | Connection to our project |
|---|---|---|
| Mohammad, Alwada'n and Al-Momani (2016), Arabic text categorization | Arabic document classification with SVM, NB and MLP; the authors report SVM as strongest | Motivates classical classifier comparisons. The document-topic task differs from citation relevance. |
| Torki, Hasanain and Elsayed (2017), QU-BIGIR | Linear SVM using lexical and word2vec similarity for Arabic answer ranking; best MAP run reports 59.48 MAP and 62.19 F1 on its official test | Motivates question?citation pair and similarity features. This is a different ranking dataset. |
| Antoun, Baly and Hajj (2020), AraBERT | Arabic-specific contextual encoder pretrained for language understanding | Foundation for E9's fine-tuned sequence classifier. |
| Nagoudi, Elmadany and Abdul-Mageed (2022), AraT5; Elmadany et al. (2023), Octopus | Arabic text-to-text transfer and multitask generation | Foundation for E8's encoder?decoder likelihood-based binary prediction. |
| Wang et al. (2024), Multilingual E5 | Contrastive pretraining on multilingual text pairs followed by supervised tuning | Foundation for the frozen 768-dimensional E5 field vectors used by Member 3's MLP and Member 1's LR extension. |

Sources: [Mohammad et al.](https://doi.org/10.7603/s40601-016-0016-9), [QU-BIGIR](https://aclanthology.org/S17-2059/), [AraBERT](https://aclanthology.org/2020.osact-1.2/), [AraT5](https://aclanthology.org/2022.acl-long.47/), [Octopus](https://aclanthology.org/2023.arabicnlp-1.20/), [Multilingual E5](https://arxiv.org/abs/2402.05672).

### Overall findings

- AraBERT E9 has the highest ordinary macro-F1 (66.29%) and official F1 (66.16%) among the primary development models in the course study.
- The optimized MLP E7 improved on reproduced E1 development macro-F1 by 12.30 percentage points. Its gain over the fixed semantic control is only 0.38 points.
- Context helps both MLP and LR semantic pipelines, but lexical LR P0/C remains the strongest internally evaluated LR representation. Semantic and lexical pipelines differ in feature structure and capacity.
- Fine-tuning gives the contextual encoder a task-specific learning signal. External studies additionally use retrieval, response-level ranking or prompted judgments; those approaches are research context for future work.
- Performance is affected by class imbalance, a distribution shift between internal validation and development, a small development sample, and the absence of an independent blind test. Report the two F1 metrics together and treat comparisons as descriptive.
