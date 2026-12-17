# Member 3 error analysis — frozen E7 development predictions

These observations use the dataset's labels and the once-frozen predictions. They were written after scoring, without changing any model setting.

The E7 model made 53 false positives and 48 false negatives among 282 citation rows. By citation type:

| Citation type | Correct | False positive | False negative | Total | Error fraction |
|---|---:|---:|---:|---:|---:|
| Ayah | 107 | 30 | 21 | 158 | 32.28% |
| matn | 74 | 23 | 27 | 124 | 40.32% |

These are row-level descriptive counts; multiple rows may belong to one question. The official scorer's per-question weighting is reported separately.

## Measured examples

| Record key | Dataset label → model prediction | Observation |
|---|---|---|
| Q00027 / R000804 / 2 | 0 → 1 | The question concerns continued travel restrictions after an acquittal, while the citation concerns intentions. The surrounding answer discusses the legal scenario. This illustrates a false positive where broad answer relevance does not establish the annotated citation's relevance. |
| Q00127 / R004274 / 2 | 0 → 1 | The question asks how eclipse prayer is performed; the cited passage concerns gathering people on a certain day. The surrounding answer discusses eclipse prayer. Again, useful surrounding context coexists with an annotated non-relevant citation. |
| Q00342 / R001757 / 1 | 1 → 0 | The question concerns marital anger/conflict and the citation concerns reconciliation/arbitration between spouses. The dataset marks it relevant, but the classifier rejected it. |
| Q00342 / R001757 / 3 | 1 → 0 | A shorter related citation from the same response was also rejected. These are correlated examples from one question, not independent evidence of two separate failure mechanisms. |
| Q00781 / R003940 / 2 | 1 → 0 | The question includes Ramadan and the last ten nights, and the citation discusses increased activity in those nights. The dataset marks the relationship relevant; the model rejected it. |

One possible explanation for some false positives is excessive reliance on broadly relevant answer context or thematic language. Some false negatives require recognizing an indirect or partial question–citation relationship. These are hypotheses consistent with the examples, not feature-attribution results or proven internal causes.

Member 2's audit records no over-512-token development citations for the selected P0 representation, while P1 has nine such citation rows. Therefore the selected P0 model's illustrated development errors should not simply be attributed to citation truncation. This does not rule out other representation limitations or prove the reason for P0/P1 performance differences.

The complete source question, citation, context, label and prediction are in `artifacts/phase2/member3_reference/errors/E7/development_cases.tsv`. Summary counts are in `results/phase2/member3_reference/E7_errors_by_type.csv`. Do not commit the raw-text artifact tables as additional dataset copies.
