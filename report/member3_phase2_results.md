# Member 3 — controlled MLP experiments and optimization

This implements the new final plan on online main `7ce3510`. Member 1 supplied the frozen grouped folds/evaluator; Member 2 supplied the completed P0/P1 E5 features. No embeddings, text variants or folds were regenerated. Phase 1 classifiers and their saved results remain historical records.

## Protocol

E1–E6 use the fixed original one-layer 64-unit ReLU MLP, Adam, alpha=0.0001, learning_rate_init=0.001, batch_size=128, max_iter=200, random_state=7 and built-in early_stopping=False. A fresh lexical builder is fitted on the training rows in each fold. E5 arrays are already frozen; raw D/E/F matrices are used without an extra learned scaler.

E7 is a nested selection procedure, not a globally tuned configuration scored on the same outer fold. Within each outer training partition, a question-disjoint inner split first selects among P1-D/E/F and P0-F using the fixed MLP. A predeclared small MLP grid is then selected on that inner split. Outer validation labels do not choose representation, model settings or stopping epoch. The selected model is freshly refitted on the full outer training partition for its inner-selected epoch budget. The chosen representation may differ by outer fold. A matched fixed MLP on that same representation is reported for each outer fold.

The grid contains the original baseline, 32/64 hidden units × alpha 0.001/0.01 × custom early stopping off/on, and a separate original-settings training-only random-oversampling candidate. Custom stopping uses partial_fit, a persistent seeded RandomState, patience 5 and best inner Macro-F1 checkpoint restoration. Built-in random row-split stopping is never enabled. No PyTorch/dropout, scaling or optional context-selection expansion is used.

After CV, the final configuration is selected on the original 3,996/961 question-disjoint internal split, using the same two-stage selection rule. It is frozen and refitted on all 4,957 retained examples before development scoring. The final development partition was previously examined in Phase 1; it is not described as an untouched blind test. No settings were chosen from development results.

## Baseline verification

| Metric | Historical Phase 1 | Member 1 saved reproduction | This runtime |
|---|---:|---:|---:|
| accuracy | 0.857440 | 0.857440 | 0.853278 |
| macro_f1 | 0.719428 | 0.719428 | 0.709565 |
| official_question_f1 | 0.871672 | 0.871672 | 0.869535 |

Exact historical scores were not reproduced in this runtime. Running Member 1’s unchanged baseline implementation separately produced the same fresh metrics as this implementation. The original parameters and P0 features are preserved. Runtime differences are recorded; a single cause of the numerical discrepancy was not isolated. Historical and freshly measured scores are kept separate.

## Shared three-fold results

Standard deviations below are sample standard deviations across three shared outer folds. E1–E6 are fixed controls; E7 measures the nested adaptive procedure.

| Experiment | Outer Macro-F1 mean ± std | Official F1 mean ± std | Balanced accuracy mean |
|---|---:|---:|---:|
| B0 | 0.4555 ± 0.0076 | 0.8698 ± 0.0207 | 0.5000 |
| E1 | 0.6930 ± 0.0322 | 0.8643 ± 0.0110 | 0.6890 |
| E2 | 0.6980 ± 0.0231 | 0.8643 ± 0.0105 | 0.6945 |
| E3 | 0.5702 ± 0.0072 | 0.8069 ± 0.0200 | 0.5661 |
| E4 | 0.5577 ± 0.0084 | 0.7901 ± 0.0092 | 0.5626 |
| E5 | 0.6603 ± 0.0153 | 0.8419 ± 0.0084 | 0.6610 |
| E6 | 0.6740 ± 0.0164 | 0.8520 ± 0.0132 | 0.6714 |
| E7 | 0.6682 ± 0.0217 | 0.8474 ± 0.0099 | 0.6630 |

E7 minus E1 in outer CV: Macro-F1 -0.0249; official F1 -0.0170. This is the comparison of the complete selected semantic procedure with the lexical baseline. The matched-representation optimization comparison is reported separately below.

### Training gaps

| Experiment | Mean training Macro-F1 | Mean outer Macro-F1 | Mean gap |
|---|---:|---:|---:|
| B0 | 0.4556 | 0.4555 | 0.0000 |
| E1 | 1.0000 | 0.6930 | 0.3070 |
| E2 | 0.9992 | 0.6980 | 0.3013 |
| E3 | 0.8397 | 0.5702 | 0.2695 |
| E4 | 0.9719 | 0.5577 | 0.4142 |
| E5 | 0.9986 | 0.6603 | 0.3382 |
| E6 | 1.0000 | 0.6740 | 0.3260 |
| E7 | 0.9993 | 0.6682 | 0.3311 |

High training scores and remaining gaps must not be described as overfitting being solved. Smaller capacity, different representations and stronger regularization are measured interventions; their success is assessed from held-out scores.


## Controlled differences

| Comparison | Purpose | Mean Macro-F1 difference | Mean official-F1 difference |
|---|---|---:|---:|
| E2 minus E1 | Cleaning within lexical C | +0.0050 | -0.0000 |
| E4 minus E3 | Semantic pair relationships | -0.0125 | -0.0168 |
| E5 minus E4 | Semantic context | +0.1026 | +0.0517 |
| E5 minus E6 | Cleaning within semantic F | -0.0137 | -0.0102 |
| E5 minus E2 | Semantic vs lexical pipelines; matched fields | -0.0376 | -0.0224 |

E2 versus E5 compares complete pipelines with the same question/citation/context fields and fixed classifier settings. Their dimensions and parameter counts differ, so this is not a pure embedding-algorithm ablation.

## Paired optimization effect

| Outer fold | Selected representation | Fixed MLP Macro-F1 | Optimized Macro-F1 | Difference |
|---|---|---:|---:|---:|
| 1 | P0-F | 0.6648 | 0.6925 | +0.0276 |
| 2 | P1-F | 0.6506 | 0.6615 | +0.0109 |
| 3 | P0-F | 0.6644 | 0.6505 | -0.0139 |

Mean paired optimization change in outer Macro-F1: +0.0082. The fixed control uses the representation selected inside that fold; no outer-fold score chooses the control representation.

## Final frozen model

- Representation: P0-F.
- Model settings: `{"alpha": 0.01, "group_stop": false, "hidden_units": 32, "oversample": false}`.
- Full-pool epoch budget: 200, selected internally.
- Internal selection Macro-F1: 0.681977; official F1: 0.842396.
- Internal selection scores are model-selection estimates. They are separate from the nested outer-CV table.
- The full-pool checkpoint and ID-aligned predictions are supplied separately from Git-tracked code/results.

## Previously examined development partition: one frozen evaluation

| Model | Macro-F1 | Official question F1 | Balanced accuracy | Class 0 recall | Class 1 recall |
|---|---:|---:|---:|---:|---:|
| B0 | 0.3487 | 0.6177 | 0.5000 | 0.0000 | 1.0000 |
| E7 | 0.6390 | 0.6212 | 0.6388 | 0.5954 | 0.6821 |
| E7_fixed_semantic_control | 0.6352 | 0.6057 | 0.6350 | 0.5878 | 0.6821 |
| E1 | 0.5160 | 0.5222 | 0.5197 | 0.3969 | 0.6424 |

E7 minus freshly reproduced E1: Macro-F1 +0.1230; official question-level F1 +0.0989. These are separate metrics. A Macro-F1 improvement alone does not establish an official-score improvement.

E7 minus majority on development: Macro-F1 +0.2903; official F1 +0.0035. The development and CV findings must both be retained; the previously examined development set does not replace an independent blind test.

## Diagnostics, limits and downstream use

- Training and validation per-class precision/recall/F1, balanced accuracy, confusion matrices, parameter counts, epoch counts, runtime and train–validation gaps are saved per fold/configuration. Inner-grid summaries remain selection diagnostics, not unbiased outer scores.
- False positives/negatives by citation type are saved for the frozen development comparisons. Full examples and official scorer artifacts are in the private artifact handoff; small ID-only predictions and summary tables are in results.
- Class prevalence differs between the internal partitions (about 84% relevant) and development (about 53.5% relevant). This can affect generalization; it is distinct from the training/validation overfitting gap. Evaluation partitions are not rebalanced.
- Only three outer folds and 282 development rows are available. Differences can be unstable. No semantics, regularization, preprocessing or optimization benefit is assumed in advance.
- E7 uses frozen E5 features; the MLP is trained. AraT5v2/AraBERT remain Members 4/5’s assignments. Those models consume shared texts/native tokenizers, not these E5 matrices.
- For a single-split Transformer comparison, use the separately saved common original-split table. Do not compare a Transformer single-split score directly against a CV mean as if their evaluation conditions matched.
- E5 extraction happened in Member 2’s stage. Its extraction runtime is not available in the supplied handoff; it is not reported as zero. Current feature loading/transform, MLP fit and inference costs are recorded separately.

## Runtime

```json
{
  "python": "3.12.16",
  "numpy": "2.2.6",
  "pandas": "2.2.3",
  "scipy": "1.17.0",
  "scikit_learn": "1.5.2",
  "processor": "",
  "machine": "x86_64",
  "threads": 2,
  "device": "CPU",
  "identity": "e577ecea195da9f607b7f83f46b3b1e7466a0a14fcb75415172be105d1f8c092",
  "base_commit": "7ce35106c8467e9b663fc2198268ca457d2fb21e",
  "encoder": {
    "model": "intfloat/multilingual-e5-base",
    "revision": "d128750597153bb5987e10b1c3493a34e5a4502a",
    "embedding_dim": 768,
    "max_length": 512,
    "prefix": "query: ",
    "pooling": "mean",
    "normalize_embeddings": true,
    "frozen": true,
    "batch_size": 8,
    "dtype": "float32"
  },
  "folds_sha256": "8ddd1a130bcdf447632c78aed40bf72db3b54e49e1e5c816fe7dcd188c29fa18",
  "embedding_regeneration": false,
  "learned_feature_scaling": false
}
```

## Primary technical references

- Wang et al. (2024), [Multilingual E5 Text Embeddings: A Technical Report](https://arxiv.org/abs/2402.05672).
- [Multilingual E5 base model card](https://huggingface.co/intfloat/multilingual-e5-base): representation format and pretrained encoder used in Member 2’s handoff.
- [Scikit-learn 1.5.2 MLPClassifier documentation](https://scikit-learn.org/1.5/modules/generated/sklearn.neural_network.MLPClassifier.html): L2 regularization, iterative fitting and built-in stopping behavior.
- [IslamicEval official repository](https://github.com/Watheq9/IslamicEval2026): the unchanged official scorer used by the shared evaluator.
