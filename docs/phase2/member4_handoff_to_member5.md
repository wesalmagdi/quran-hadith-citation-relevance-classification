# Member 4 handoff to Member 5 — AraT5v2 (E8)

Final model: **E8, run 3** (`notebooks/phase2_arat5.ipynb`, `configs/phase2_arat5.json`).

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
- Development labels were not used for training, or to choose the learning rate or epochs. Run 3 was started after the development scores of earlier runs were known (see Other runs).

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

### Other runs

| Run | Setting chosen | Val macro-F1 | Dev macro-F1 | Dev official F1 |
|---|---|---:|---:|---:|
| E8 run 1 | 5e-5, 3 epochs | 0.717 | 0.613 | 0.583 |
| E8 run 2 | 5e-5, 1 epoch | 0.696 | 0.477 | 0.366 |
| **E8 run 3 (final)** | 5e-5, 3 epochs | **0.741** | **0.613** | **0.583** |
| E8b: class-balanced loss, 3 seeds | 3e-5, 4 epochs | 0.720 | 0.352 | 0.271 |
| E8c: formatting removed, label x formatting weights | 3e-5, 3 epochs | 0.617 | 0.526 | 0.502 |

Runs 1 to 3 use the same settings. Run 3 has the highest validation macro-F1 of all runs. Runs 1 and 3 have identical final training losses (3.8028, 0.2187, 0.1643) and development scores, so count them as one reproduced result, not two independent ones. Files for the other runs are not in the results folder.

## Checkpoint

Not in Git. The model and tokenizer (7 files, about 1.5 GB) are in the Output of Member 4's saved Kaggle notebook version, under `repo/artifacts/phase2/arat5/final`. Ask Member 4 for access to the notebook.

To use it, load that folder with `AutoModelForSeq2SeqLM` and `AutoTokenizer`, then call `predict` from `src/phase2_arat5_model.py` on the dev inputs (sections 4 and 8 of the notebook show how they are built). The saved predictions are in `development_predictions_ids.csv`; use those for tables and error analysis. Reloading the checkpoint has not been tested.

## Notes for Member 5

- Compare single-split results only with single-split tables, and fold means only with fold means.
- Known limitations:
  - Training is sensitive: the same settings gave 0.613 and 0.477 on development, depending on the number of epochs chosen. GPU training was not in deterministic mode.
  - Development has only 282 rows. A bootstrap over questions gives run 3 a 95% range of about 0.53 to 0.69, so small gaps to other models are not conclusive.
  - Validation is easier than development (0.741 against 0.613). In train and val, answers with markdown are mostly relevant (92% and 91%, against 53% and 56% without); in development this link almost disappears (55% against 53%). The models may partly rely on it.
  - E8b, E8c and run 3 came after development scores were known, so development is not an untouched test set.
