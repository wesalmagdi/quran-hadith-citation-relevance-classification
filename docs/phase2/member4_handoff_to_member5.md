# Member 4 handoff to Member 5 — AraT5v2 (E8)

> Draft. Fill each section after the run; delete this line when done.

## Setup

| Item | Value |
|---|---|
| Model | `UBC-NLP/AraT5v2-base-1024` (revision: …) |
| Fine-tuning | Full / parameter-efficient (say which) |
| Text | Member 2's P1 text, AraT5 native tokenizer, no E5 vectors or prefixes |
| Input template | `السؤال: … \n الاستشهاد: … \n السياق: …` |
| Target text | `0` / `1`; padded label positions = -100 |
| Prediction rule | Higher log-likelihood of the two label sequences (incl. EOS) |
| Max input tokens | … (rows with context cut: …) |
| Learning rate / epochs / batch / accumulation | … |
| Seed | 7 |
| Hardware and runtime | … |
| Trainable parameters | … |

## Selection

- Split used for selection: original 3,996 / 961 question-disjoint internal split (or frozen folds: say which).
- Settings tried and chosen: …
- Development labels were not used for training or selection.

## Results

### Internal validation (model-selection estimate)

| Model | Macro-F1 | Official F1 |
|---|---:|---:|
| AraT5v2 | … | … |

### Previously examined development (frozen model, scored once)

| Model | Macro-F1 | Official F1 | Confusion matrix |
|---|---:|---:|---|
| AraT5v2 | … | … | … |

Files in `results/phase2/arat5/`: …

## Checkpoint

Not in Git. Location: … How to load and reproduce the 282 dev predictions: …

## Notes for Member 5

- Compare single-split results only with single-split tables, and fold means only with fold means.
- Known limitations: …
