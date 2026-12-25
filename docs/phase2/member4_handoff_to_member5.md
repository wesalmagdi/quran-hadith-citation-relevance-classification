# Member 4 handoff to Member 5 — AraT5v2 (E8)

Final model: **E8** (`notebooks/phase2_arat5.ipynb`, `configs/phase2_arat5.json`).

## Setup

| Item | Value |
|---|---|
| Model | `UBC-NLP/AraT5v2-base-1024` (revision: `3c74d91ba69456bf63c4657e37b0af39faecb26d`) |
| Fine-tuning | Full |
| Text | Member 2's P1 text, AraT5 native tokenizer, no E5 vectors or prefixes |
| Input template | `السؤال: … \n الاستشهاد: … \n السياق: …` |
| Target text | `0` / `1`; padded label positions = -100 |
| Prediction rule | Higher log-likelihood of the two label sequences (incl. EOS) |
| Max input tokens | 512 (of 4,957 train + val rows: 15 with context cut, 4 with the citation also cut; dev: 1 citation cut) |
| Learning rate / epochs / batch / accumulation | 5e-5 / 3 / 4 / 4 (effective batch 16) |
| Loss | Standard, no class weights |
| Seed | 7 |
| Hardware and runtime | Kaggle Tesla T4; about 58 min selection + 24 min final training |
| Trainable parameters | 367,508,736 |

## Selection

- Split used for selection: original 3,996 / 961 question-disjoint internal split.
- Settings tried: learning rates 3e-5 and 5e-5, epochs 1 to 3. Chosen by validation macro-F1: 5e-5, 3 epochs. The final model was then retrained on all 4,957 train + val rows.
- Development labels were not used for training, or to choose the learning rate or epochs.
- **How to describe the result:** validation-selected, on *previously examined* development data. It is not a blind test: development was already examined in Phase 1 and in earlier exploratory AraT5v2 runs, which are not part of this handoff. Please keep this wording in the final report.

## Results

### Internal validation (model-selection estimate)

| Model | Macro-F1 | Official F1 |
|---|---:|---:|
| AraT5v2 | 0.741 | 0.867 |

### Previously examined development (frozen model, scored once)

| Model | Macro-F1 | Official F1 | Confusion matrix |
|---|---:|---:|---|
| AraT5v2 | 0.613 | 0.583 | [[80, 51], [58, 93]] |

Confusion matrix rows are the true labels (0, 1). Development macro-F1 by type: Ayah 0.586 (158 rows), Hadith 0.629 (124 rows).

Files in `results/phase2/arat5/`: `development_metrics.csv`, `development_predictions_ids.csv`, `epoch_history.csv`, `selection_summary.csv`, `frozen_config.json`, `environment.json`, `errors_by_type.csv`, `input_length_audit.csv`, `train_vs_val.png`, `confusion_matrices.png`.

## Checkpoint

Not in Git. The model and tokenizer (7 files, about 1.5 GB) are in the Output of Member 4's saved Kaggle notebook version, under `repo/artifacts/phase2/arat5/final`. Ask Member 4 for access to the notebook.

To use it, load that folder with `AutoModelForSeq2SeqLM` and `AutoTokenizer`, then call `predict` from `src/phase2_arat5_model.py` on the dev inputs (sections 4 and 8 of the notebook show how they are built). The saved predictions are in `development_predictions_ids.csv`; use those for tables and error analysis. **Checkpoint check: passed** (Kaggle GPU, `notebooks/phase2_arat5_checkpoint_check.ipynb`). The reloaded model gave the same 282 development predictions as the saved file, with no score difference. Result: `results/phase2/arat5/checkpoint_check.json`.

## Notes for Member 5

- Compare single-split results only with single-split tables, and fold means only with fold means.
- Known limitations:
  - One seed, and GPU training was not deterministic. Repeating the same settings can select a different number of epochs and give a clearly different development score.
  - Development has only 282 rows. A bootstrap over questions gives a 95% range of about 0.53 to 0.69, so small gaps to other models are not conclusive.
  - Validation is easier than development (0.741 against 0.613). In train and val, answers with markdown are mostly relevant (92% and 91%, against 53% and 56% without); in development this link almost disappears (55% against 53%). The models may partly rely on it.
  - Four train + val citations and one development citation were too long and had to be cut.
  - When the last group of an epoch has fewer than 4 batches, its loss is still divided by 4, so that update is slightly smaller.
  - `requirements.txt` gives version ranges. The exact versions used are in `environment.json` (Python 3.13.16, torch 2.11.0+cu130, transformers 4.57.6).

Literature: see *AraT5v2 for Arabic citation relevance* in `research/literature_review.md`.
