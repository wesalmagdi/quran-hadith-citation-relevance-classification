# Member 5 — AraBERT (E9): completed methods and execution record

## Protocol
Shared P1 preprocessing followed by official checkpoint-specific ArabertPreprocessor (v0.2, no Farasa). Native tokenizer constructs `[CLS] question [SEP] citation [SEP] context [SEP]`, with question as segment A and citation/context as segment B. Maximum 512 tokens including separators; retain central context tokens when truncating, cut citation tail only if necessary; oversized questions fail explicitly. No E5 vectors, resampling or class weighting. Full encoder and two-label classification head fine-tuned with cross-entropy, AdamW, linear warmup/decay and gradient clipping.

Question-disjoint training/validation: 3,996/961 rows; refit pool 4,957; previously examined development 282 rows, 111 questions. Selection uses validation macro-F1, ties smaller LR then earlier epoch. Pilot diagnostic only. Development not used to select E9. Original Kaggle experiments are historical and not pooled with the local experiment.

## Local execution
- Model `aubmindlab/bert-base-arabertv02`, revision `016fb9d6768f522a59c6e0d2d5d5d43a4e1bff60`; 135,194,882 trainable parameters.
- NVIDIA RTX A3000 Laptop GPU (6 GB), Python 3.12.13, torch 2.14.1+cu130, transformers 4.57.6, arabert 1.0.1, numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1.
- Seed 7, FP16 training, FP32 evaluation, gradient checkpointing, batch 2, accumulation 8 (effective 16), evaluation batch 2, warmup 0.1. Warn-only determinism; not bitwise reproducible.
- Baseline learning rates 2e-5 and 3e-5; R1 at 3e-5 with hidden/classifier dropout 0.2; R2 at 3e-5 with weight decay 0.1; R3 at 1e-5; R4 at 3e-5 with dropout 0.2 and weight decay 0.1. Default weight decay 0.01. Three epochs each (18 candidates).
- Frozen winner: baseline 2e-5, epoch 3, weight decay 0.01. Train macro-F1 90.13%, validation 74.88%, gap 15.25 percentage points. Epoch 2 validation 74.50% and smaller gap 10.44 pp; epoch 3 retained under the predeclared criterion. No regularization variant beat the winner.

## Selection history
| experiment | learning_rate | epoch | train_macro_f1 | val_macro_f1 | gap |
| --- | --- | --- | --- | --- | --- |
| E9 | 2e-05 | 1 | 73.89% | 70.31% | 3.57% |
| E9 | 2e-05 | 2 | 84.95% | 74.50% | 10.44% |
| E9 | 2e-05 | 3 | 90.13% | 74.88% | 15.25% |
| E9 | 3e-05 | 1 | 74.76% | 72.51% | 2.25% |
| E9 | 3e-05 | 2 | 79.58% | 67.57% | 12.01% |
| E9 | 3e-05 | 3 | 85.27% | 68.47% | 16.81% |
| E9-R1 | 3e-05 | 1 | 73.62% | 70.70% | 2.92% |
| E9-R1 | 3e-05 | 2 | 82.06% | 68.23% | 13.83% |
| E9-R1 | 3e-05 | 3 | 86.13% | 68.50% | 17.62% |
| E9-R2 | 3e-05 | 1 | 73.08% | 72.02% | 1.05% |
| E9-R2 | 3e-05 | 2 | 77.99% | 71.90% | 6.08% |
| E9-R2 | 3e-05 | 3 | 84.00% | 70.84% | 13.17% |
| E9-R3 | 1e-05 | 1 | 66.65% | 68.28% | -1.63% |
| E9-R3 | 1e-05 | 2 | 77.68% | 71.65% | 6.03% |
| E9-R3 | 1e-05 | 3 | 77.05% | 66.02% | 11.03% |
| E9-R4 | 3e-05 | 1 | 73.65% | 70.26% | 3.39% |
| E9-R4 | 3e-05 | 2 | 82.57% | 69.68% | 12.89% |
| E9-R4 | 3e-05 | 3 | 86.74% | 68.62% | 18.12% |

## Input audit
Refit pool: 4957 rows, {'none': 4954, 'context': 3}; development: 282 rows, {'none': 282}. Changed-field counts (checkpoint preprocessing relative to P1): pool {'question_changed': 3251, 'citation_changed': 4469, 'context_changed': 4957}; development {'question_changed': 165, 'citation_changed': 220, 'context_changed': 282}. These flags do not establish semantic preservation; manual before/after review is not independently documented.

## Final refit and evaluation
Fresh pretrained initialization, frozen settings, all 4,957 rows, three epochs. Loss 0.38355 → 0.26208 → 0.17465. Fit 1,182.47 s; development encoding 0.59 s, inference 3.70 s; pool encoding 14.80 s. Checkpoint reload matched all 961 validation predictions. Local checkpoint `artifacts/phase2/arabert/final` (not in Git; owner must retain/share privately if needed).

Development accuracy 66.67%, macro-F1 66.29%, official question F1 66.16%, balanced accuracy 66.25%. Class 0 F1 62.70%, class 1 F1 69.87%; confusion matrix [[79,52],[42,109]]. Ayah FP/FN 30/19; matn 22/23. Validation-to-development macro-F1 decrease 8.60 pp; different class prevalence (validation 812/961 relevant, development 151/282) and refit mean this is not a pure overfitting measure.

See `results/phase2/arabert/` for frozen config, histories, input audits, receipts and prediction exports. See [comparative study](final_comparative_study.md) and [qualitative analysis](qualitative_error_analysis.md). No tuning after final development evaluation.
