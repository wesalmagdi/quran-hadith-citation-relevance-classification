# Member 1 — Semantic Logistic Regression

This additional experiment asks whether the frozen multilingual E5 features help
a linear classifier, complementing the team's MLP and Transformer experiments.
It uses the Phase 1 selected Logistic Regression configuration (C=1, balanced
class weights, seed 7, maximum 1,000 iterations) for every representation.

| Condition | Representation |
|---|---|
| P0/C | Original Phase 1 preprocessing and lexical Version C |
| P1/C | Minimal semantic-friendly preprocessing and lexical Version C |
| P1/D | E5 question and citation embeddings (1,536 columns) |
| P1/E | D plus pairwise difference, product and cosine (3,073 columns) |
| P1/F | E plus context and context similarities (3,843 columns) |

P0/C vs P1/C measures the preprocessing change within the lexical pipeline.
P1/C vs P1/F compares complete feature pipelines with the same text fields.
P1/D vs P1/E and P1/E vs P1/F test the additional semantic feature blocks.
The fixed classifier settings make this a controlled representation comparison;
they may not be optimal for every representation.

The original 3,996/961 question-disjoint split and all three committed grouped
folds are used. TF-IDF and length scaling are fitted inside each training side.
The E5 encoder is frozen and the original row IDs, encoder metadata and feature
dimensions are checked before training. No development rows are used in the
experiment. Report the common split and grouped CV separately.

## Reproduction

With the prepared data and official scorer present, place Member 2's P1 feature
artifacts under `artifacts/phase2/features/P1/{train,val}`. Each folder must
contain D.npy, E.npy, F.npy, row_ids.csv and audit.json. Alternatively regenerate
them using the shared extraction script and the pinned encoder in
`configs/phase2.json`.

```powershell
python -m src.extract_semantic_features --variants P1 --splits train val --device cuda --batch-size 8
python -m src.member1_semantic_lr
```

While the E5 artifacts are being downloaded or generated, the two lexical
controls can also be run independently with
`python -m src.member1_semantic_lr --lexical-only`. Their intermediate results
are saved under `artifacts/phase2/member1_lr_lexical_controls/`.

The notebook `notebooks/phase2_semantic_lr.ipynb` runs the same experiment.
Outputs are written to `results/phase2/member1_semantic_lr/`, with per-run
predictions and official score files under `results/predictions/member1_semantic_lr/`.
The compact paired predictions file stores aligned binary predictions for each
representation, including the three held-out folds.
The generated feature matrices remain in the ignored artifact directory.

## Results and interpretation

| Condition | Common macro-F1 | Common official F1 | Grouped CV macro-F1 (mean ± SD) | CV official F1 (mean) |
|---|---:|---:|---:|---:|
| P0/C | 72.72% | 85.28% | 72.30 ± 3.08% | 85.24% |
| P1/C | 67.16% | 82.74% | 71.14 ± 3.61% | 84.47% |
| P1/D | 53.40% | 58.73% | 54.88 ± 1.13% | 61.91% |
| P1/E | 56.76% | 63.98% | 56.44 ± 1.21% | 65.21% |
| P1/F | 69.82% | 81.85% | 71.42 ± 1.48% | 83.51% |

All 20 runs completed. P0/C reproduced the Phase 1 common validation macro-F1
exactly. Semantic F improved on semantic E by 13.06 percentage points on the
common split and 14.97 points in mean grouped CV. This is evidence that
surrounding answer context helps the semantic linear classifier. Compared
with P1/C, F improved common macro-F1 by 2.66 points and mean CV macro-F1
by 0.28 points. The original P0/C remained the strongest by both primary
macro-F1 and official F1 in these comparisons.

The mean CV training–validation macro-F1 gap was 20.52 points for P0/C and
7.64 points for P1/F. The smaller gap accompanies a lower training score and
does not establish better generalization on an independent test. On the common
split, F increased minority-class recall from 62.42% (P0/C) to 65.77%, while
relevant-class recall fell from 88.18% to 83.62%.

### Validation errors

F produced 51 false positives and 133 false negatives, versus 56 and 96 for
P0/C. Among its 553 Ayah rows it made 31 false positives and 71 false negatives.
Among 408 matn rows it made 20 false positives and 62 false negatives.

- **Q01478 / R002963 / 2 (false positive):** the question asks about the timing
  and valuation of share zakat. The citation discusses intentions generally.
  Contextual relevance signals can still admit overly broad supporting text.
- **Q00663 / R000158 / 1 (false negative):** the question asks about a lease
  ending in ownership. The citation contrasts lawful trade and forbidden
  usury. The gold annotation treats it as relevant, illustrating that indirect
  supporting evidence can be missed even with contextual features.

These interpretations are based on the observed text pairs. They do not
establish which individual feature caused the predictions.

The GPU-generated features use the exact pinned encoder revision and the same
P1 cleaning, 512-token budget and feature definitions as Member 2. There were
31 truncated training citations and 15 validation citations. The local GPU
and software versions differ from the original extraction environment, so
bitwise equality with Member 2's original matrices is not assumed.

This extension uses fixed hyperparameters previously selected on the common
split. The common and CV scores are descriptive comparisons of that fixed
configuration. No new development evaluation or model selection is performed.
