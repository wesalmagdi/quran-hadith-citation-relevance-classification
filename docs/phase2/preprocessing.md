# Phase 2 Arabic Preprocessing

## Objective

Compare the original lexical preprocessing policy (P0)
with minimal semantic-friendly preprocessing (P1).

## Implementation

- P0 reuses the Phase 1 preprocessing implementation
  with Alef normalization disabled.
- P1 preserves Arabic diacritics, Quranic linguistic
  marks, original letters, punctuation and negation.
- Both variants remove known annotation tags,
  formatting characters and encoded line breaks.
- Both retain the original context windows and offsets.
- Neither uses stemming, lemmatization or stopword removal.

## Training partition results

| Field | Changed rows | Percentage | P0 vocabulary | P1 vocabulary |
|---|---:|---:|---:|---:|
| Question | 968 | 24.22% | 2101 | 2128 |
| Citation | 3385 | 84.71% | 8720 | 13436 |
| Context | 3819 | 95.57% | 27233 | 33618 |

## Integrity

- Training: 3996 records, 309 questions.
- Validation: 961 records, 78 questions.
- Development: 282 records, 111 questions.
- All original columns and records preserved.
- No duplicate citation keys within partitions.
- No empty cleaned fields.

## Testing

- 69 existing preprocessing regression tests passed.
- 39 new Phase 2 preprocessing tests passed.
- All 182 project tests passed.

## Reproduction

python -m src.phase2_preprocessing_audit
python -m pytest -q

## Limitations

Preserving diacritics increases lexical vocabulary size.
Whether P1 improves classification must be established
through controlled model experiments.

Development text was audited without using its labels
for preprocessing or model selection.
