# NLP Project — Phase 2 Final Plan (MLP + Semantic Representations)

**Project:** Quran–Hadith Citation Relevance Classification | IslamicEval 2026 Subtask 4

## 1. Objective and model selection

Investigate whether improved Arabic preprocessing, semantic embeddings and MLP regularization improve generalization on unseen questions. Compare the optimized MLP with two fine-tuned pretrained Transformers: AraT5v2 and AraBERT.

We select MLP as the optimization target, not as the best Phase 1 classifier. Its recorded training Macro-F1 was 100%, validation Macro-F1 71.94%, development Macro-F1 50.78%, and development official F1 51.23%. The training–validation gap makes it a useful candidate for studying overfitting. Phase 1's selected configuration was Version C (20,012 features), one 64-unit ReLU hidden layer, Adam, alpha=0.0001, learning rate=0.001, batch size=128, max_iter=200, early_stopping=False, seed=7, no resampling. Verify reproduction against `results/mlp_frozen_config.json` and saved results. Preserve the five original classifiers and majority baseline as historical results.

## 2. Sequential responsibilities

| Stage | Owner | Responsibility | Handover |
|---|---|---|---|
| 1 | Member 1 | Grouped splits, evaluation, original MLP baseline | Frozen split manifest, evaluator, original baseline scores and configuration |
| 2 | Member 2 | Arabic preprocessing and frozen E5 semantic feature extraction | Text variants, context fields, reusable embedding/feature pipeline and aligned features |
| 3 | Member 3 | Controlled MLP experiments and optimization | Preprocessing and representation comparisons, optimized MLP checkpoint and predictions |
| 4 | Member 4 | AraT5v2 fine-tuning | Encoder–decoder checkpoint, predictions and experiment records |
| 5 | Member 5 | AraBERT full fine-tuning | Encoder-only checkpoint, predictions and consolidated comparison using previous handovers |

Each member owns one stage. Each stage includes its own documentation, checks and results before handing over. No member needs to return for a second technical assignment. Final report and presentation assemble these contributions. Members 4 and 5 use the shared text dataset, not the MLP embeddings as Transformer inputs.

## 3. Member 1 — Baseline and evaluation

- Preserve the Phase 1 question-disjoint partitions for direct historical comparisons; retain the 4,957-row non-overlapping training pool (387 questions) and reserve the 282-row development partition (111 questions).
- Audit class counts, question counts, duplicates, missing fields, and question-ID overlap. Document the relevant-class prevalence shift (about 84% in internal training/validation versus 53.5% in development). Do not rebalance evaluation data.
- Reproduce the original MLP Version C configuration and majority baseline using the original 3,996/961 internal split. Save train/validation metrics, class recalls, runtime and predictions.
- Build reproducible 3-fold StratifiedGroupKFold on the retained training pool, grouping by `question_id` (seed=7, shuffle=True). Check no question overlap, both labels in every fold and reasonable class proportions; stratification is approximate, not guaranteed. Store exact indices/IDs. All learned transformations are fit within the training side of each fold.
- For model tuning, use grouped inner validation when possible. For a strict nested estimate, use a question-disjoint inner split within each outer training fold; do not choose hyperparameters or early-stop on the outer fold being scored. If time requires simpler CV selection, explicitly label the CV scores as model-selection estimates, not unbiased final estimates.
- Fix ordinary Macro-F1 as the primary model-selection metric (balanced class performance); report the official question-level F1 as an essential secondary metric, with majority baseline. Do not claim a competition improvement unless official F1 improves. Any alternative official-F1 threshold experiment must be selected internally and reported separately.
- Provide a single evaluator that aligns IDs, checks binary predictions, and uses the official scorer. Record per-class precision/recall/F1, balanced accuracy, accuracy, Macro-F1, official F1 and confusion matrices. Keep all predictions and scores.

**Gate:** Split files, evaluation function and baseline run are reproducible before handover.

## 4. Member 2 — Meaningful Arabic preprocessing and semantic representation

### 4.1 Preserve source data and offsets

Use the original question, annotated citation (`span_text`), generated answer and context offsets; retain question ID, response ID, annotation ID, citation type and gold label for alignment/evaluation. Never feed IDs or labels into a model. Extract context using original offsets before changing text. Preserve the existing 300-character window on either side for the controlled experiments, excluding the target occurrence. Keep before/after text separately in metadata; remove partial known tags using source positions as in Phase 1. Do not globally delete every identical phrase elsewhere in the answer. Do not overwrite raw columns.

### 4.2 Define two reproducible text variants

| Step | P0: original Phase 1 | P1: minimal semantic-friendly cleaning |
|---|---|---|
| Unicode normalization | Existing NFC | NFC; preserve Arabic letters and combining marks |
| Dataset annotation tags and encoded line breaks | Existing source-aware removal | Same removal of known structural tags, preserving textual content |
| Tatweel, direction controls, decorative structural markers | Existing removal | Remove verified formatting-only characters; do not delete meaningful Quranic letters/marks |
| Whitespace | Existing normalization | Normalize spaces while retaining punctuation and sentence boundaries |
| Arabic diacritics/Quranic marks | Existing removal rules | Preserve by default; optional controlled diacritic-removal experiment only |
| Alef normalization | Disabled by default | Preserve original letters (including hamza, ya and ta marbuta); no aggressive letter folding |
| Stopword removal, stemming, lemmatization | None | None; preserve negation, numbers and religious terminology |
| Tokenization | Existing Arabic word/char feature tokenization | Model-specific tokenizer for Transformers; same old tokenizer for the TF-IDF control |

P1 is a proposed variant, not a claim that it is superior. Compare P0 and P1 with the same representation and classifier. Keep cleaning deterministic and independent of labels. Review sample Quranic verses and Hadith before/after; test empty strings, truncation, known tag fragments, punctuation and negation. Flag empty context rather than dropping rows; fail on missing required question/citation fields and resolve from raw data.

### 4.3 Frozen semantic embedding model

Use `intfloat/multilingual-e5-base` (768 dimensions). It supports Arabic and is pretrained for multilingual text representations. Freeze weights, use the official tokenizer, attention-mask-aware mean pooling and L2 normalization (SentenceTransformer `encode(..., normalize_embeddings=True)`), no fitting on development. The model card recommends a `query: ` prefix for non-retrieval tasks; apply it consistently to question, citation and context for the classification features. Keep prefixes in English even for Arabic text. Limit inputs to 512 tokens; log truncation and empty fields. Use a zero vector for genuinely empty context and define its similarities as zero. Cache embeddings by text variant, field, model revision and prefix; preserve exact row IDs. Frozen embeddings can be precomputed without fitting on the dataset; any learned scaling/selection must remain fold-local.

### 4.4 Semantic feature versions

Let q, s and c be normalized 768-dimensional question, citation and context vectors.

| Version | Feature blocks | Dimensions |
|---|---|---:|
| D | q, s | 1,536 |
| E | D + abs(q-s) + q*s + cosine(q,s) | 3,073 |
| F | E + c + cosine(q,c) + cosine(s,c) | 3,843 |

Cosine equals the dot product for unit vectors; abs and product are element-wise operations. Product features and embedding coordinates may be negative; MLP supports these. Do not treat cosine alone as relevance, or interpret every embedding dimension as a named concept. Store float32 arrays with matching row IDs; verify shapes, finite values and deterministic inference.

### 4.5 Optional semantic context selection (after the primary feature comparison)

Only if time permits: split the before/after context separately on sentence punctuation/newlines, preserve boundary fragments, and rank candidate sentences by E5 question–sentence cosine. For this retrieval operation use `query: ` for the question and `passage: ` for candidate sentences. Select up to two top sentences, restore original order, then embed the combined context with the classification prefix. Keep the target citation occurrence excluded; use no gold label for sentence selection. Compare F with full window against F with selected context, using identical model settings and partitions. Do not change context selection during the primary P0/P1 or lexical/semantic comparisons.

**Gate:** Deliver P0/P1 text and D/E/F features (at least P1 for all versions; P0 F for control), tests, and documented checkpoint/tokenization/prefix settings. No model training is required from Member 2.

## 5. Member 3 — MLP controlled experiments and optimization

First use the original scikit-learn MLP settings for every controlled experiment (same 64 hidden units, optimizer, alpha, max epochs, batch size, seed and no resampling). Only the tested feature or preprocessing factor changes; input layer size necessarily changes when dimensions change. Use the frozen folds, fit TF-IDF and any scalers on the training fold only, and save all scores. For dense embeddings, use raw normalized features initially; any additional scaling is a separately documented optimization.

Then optimize the best semantic feature version selected internally. Prefer a small search: hidden units 32/64, stronger L2 (alpha 0.001/0.01), and group-aware early stopping. Use `MLPClassifier` with `early_stopping=False` and an explicit question-disjoint inner validation loop (`partial_fit`, one epoch per call, checkpoint the best validation Macro-F1; patience e.g. 5 epochs). Do not use its built-in randomly row-split early stopping. A smaller architecture changes capacity; record parameter count and training–validation gap. Test class weighting through supported sample weights (check installed sklearn version) or training-only random oversampling as a separate optional experiment. Never resample evaluation sets. Dropout is optional only if using PyTorch; do not switch framework mid-ablation without an equivalent control. Tune one factor at a time or use a small predeclared grid.

For each configuration, report training and internal validation results on the same run, per-class errors, fit time and mean/std across shared folds. Choose the optimized model internally before final development scoring. Refit on the training pool using the selected epoch budget (or retain a group-disjoint stopping subset); document the exact procedure. Save a fitted model, feature configuration and ID-aligned predictions.

**Gate:** All required controlled comparisons, selected MLP configuration, training/validation diagnostics, and final development predictions documented.

## 6. Member 4 — AraT5v2 (Encoder–Decoder)

- Use `UBC-NLP/AraT5v2-base-1024`, `AutoTokenizer`, `AutoModelForSeq2SeqLM`. Apply shared P1 text and native tokenizer; no E5 prefixes, manual stemming or separate TF-IDF. Use the same full context fields as F for the primary comparison.
- Input template: `السؤال: [question] \n الاستشهاد: [citation] \n السياق: [context]`. Target text is `0` or `1`. Check tokenizer output for both targets, including EOS. Mask padded target labels with -100 during loss calculation.
- Prefer comparing conditional log-likelihoods of the two allowed label sequences (including EOS, fixed scoring convention) and selecting the larger score; this guarantees valid binary output. Alternatively constrain decoding to the two labels and document the rule. Never silently map malformed outputs to a majority label.
- Preserve question and target citation when allocating token budget; truncate context first; start with 256–512 input tokens after auditing lengths. Use a small pilot, then full fine-tuning with a modest initial learning rate (e.g. 2e-5 to 5e-5), 2–3 epochs, small batch and gradient accumulation if necessary; choose final settings on internal grouped validation only. Record actual GPU, runtime and trainable parameters. If full fine-tuning is infeasible, label a parameter-efficient alternative explicitly rather than claiming full fine-tuning.
- Save model/tokenizer, config, internal metrics, final development predictions and errors. Use the shared evaluator.

**Gate:** Valid label outputs, reproducible model and results; no use of development labels for training or selection.

## 7. Member 5 — AraBERT (Encoder-only)

- Use `aubmindlab/bert-base-arabertv02` and its official `ArabertPreprocessor` configured for this checkpoint (v0.2 does not require Farasa segmentation). Apply it to the shared P1 text; audit actual changes to religious text. Use native tokenizer and `AutoModelForSequenceClassification(num_labels=2)`.
- Encode question as first sequence and citation plus context as second sequence with a clear separator; retain the question and citation when truncating, truncate context first. No E5 prefix or E5 vectors.
- Fine-tune with cross-entropy and a small initial learning rate (e.g. 2e-5), 2–3 epochs and appropriate batch size. Select checkpoint on internal grouped validation only. Record trainable parameters, compute, actual input lengths and truncation. Save checkpoint and predictions with the shared evaluator.
- Assemble final model comparison from each stage's saved outputs; do not retrain other members' models. Compare AraT5 and AraBERT as pretrained systems, not as a pure architecture ablation (pretraining, tokenizers and model-specific preprocessing differ).

## 8. Experiment matrix

| ID | Model | Text | Features / training | Scientific purpose |
|---|---|---|---|---|
| B0 | Majority | — | Always relevant | Official and ordinary baseline |
| E1 | Original MLP | P0 | Phase 1 Version C | Reproduced baseline |
| E2 | Original MLP | P1 | Phase 1 Version C | Effect of text cleaning (E1 vs E2) |
| E3 | Original MLP | P1 | D | Semantic text pair baseline |
| E4 | Original MLP | P1 | E | Semantic relationship ablation (E3 vs E4) |
| E5 | Original MLP | P1 | F | Semantic context ablation (E4 vs E5); compare E2 vs E5 for matched input fields |
| E6 | Original MLP | P0 | F | Cleaning effect on semantic features (E6 vs E5) |
| E7 | Optimized MLP | Selected internally | Selected semantic features | Optimization effect vs corresponding fixed MLP run |
| E8 | AraT5v2 | P1 + native tokenizer | Fine-tuned seq2seq | Advanced model comparison |
| E9 | AraBERT | P1 + official preprocessing/tokenizer | Fine-tuned classifier | Advanced model comparison |
| Optional | Same MLP | P1 | F + selected context instead of full window | Context selection effect |

E2 vs E5 compares lexical and semantic feature *pipelines* with the same input fields and classifier settings; it does not isolate only the embedding algorithm because the feature blocks and parameter counts differ. If needed, add matched question/citation-only TF-IDF vs D under P1 for a cleaner representation comparison. E7 uses the same text/features as its unoptimized control to isolate model optimization. No need to optimize the other four classical models.

## 9. Evaluation and reporting protocol

- Use original split reproduction for historical comparison; use shared grouped CV for classical experiments. For the two costly Transformers, use the same folds when feasible; if not, use a single predeclared common question-disjoint split for both Transformers AND the baseline/selected MLP, reporting this separate comparison rather than comparing a CV average with a single split. Use group-disjoint inner validation for tuning/early stopping if claiming independent outer scores.
- Final development scoring occurs only after each model configuration is frozen. This partition was already examined in Phase 1: call it previously examined development, not an untouched blind test. If an official blind test becomes available, reserve it for a final independent evaluation. No iterative tuning based on development scores.
- Report Macro-F1, official question-level F1, per-class metrics, accuracy, balanced accuracy and confusion matrices. Official score averages per-question relevance F1 with scorer-specific all-negative handling; use the actual scorer, not sklearn macro-F1 as a substitute. Report both metrics even when conclusions differ.
- Record train/validation gaps, mean/std of fold scores (if CV), errors by citation type, false positives/negatives and class prevalence. Compare paired predictions on identical question IDs; optionally use a question-level bootstrap for paired differences (small dev sample warrants caution).
- Record hardware, model revision, seed, versions, trainable parameters, feature extraction time, training time and inference cost separately. Reuse identical evaluation inputs wherever possible. No assumption that semantics or optimization guarantees improvement; distinguish confirmed findings from hypotheses.

## 10. GitHub, timeline and deliverables

Suggested new files (adapt names to existing repository): `src/phase2_splits.py`, `src/phase2_preprocessing.py`, `src/semantic_features.py`, `notebooks/phase2_mlp.ipynb`, `notebooks/phase2_arat5.ipynb`, `notebooks/phase2_arabert.ipynb`, `configs/phase2.json`, `results/phase2/`, `docs/phase2/`. Keep Phase 1 intact. One feature branch per member; merge after handover tests pass. Do not commit large checkpoints, private datasets or credentials; record storage locations and reproduction commands. Each owner writes their methods/results and relevant literature before handing off.

| Target date | Sequential stage |
|---|---|
| Dec 14 | Member 1: splits, evaluation and baseline |
| Dec 15 | Member 2: preprocessing and E5 features |
| Dec 16 | Member 3: MLP ablations and optimization |
| Dec 17 | Member 4: AraT5v2 |
| Dec 18 | Member 5: AraBERT and result consolidation |
| Dec 19 | Assemble report, comparative study, repository and presentation |
| Dec 20 onward | Final discussion |

Timeline is ambitious, not a guarantee. Check GPU capacity and availability up front. Prioritize required controlled comparisons and one run per advanced model on a common split over optional experiments or large hyperparameter searches. Document unfinished runs rather than fabricate results. Final deliverables: source code, frozen split manifest, configs, tests, predictions and metrics, updated comparative study, technical report and presentation.

## 11. Technical references

- [IslamicEval 2026 official repository](https://github.com/Watheq9/IslamicEval2026)
- [Multilingual E5 Base model card](https://huggingface.co/intfloat/multilingual-e5-base) — pooling, prefixes, normalization, token limit.
- [Multilingual E5 technical report](https://arxiv.org/abs/2402.05672)
- [AraBERT v0.2 model card](https://huggingface.co/aubmindlab/bert-base-arabertv02) — checkpoint-specific preprocessing.
- [AraT5v2 model card](https://huggingface.co/UBC-NLP/AraT5v2-base-1024) — native tokenizer and seq2seq checkpoint.
- [Scikit-learn StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)
- [Scikit-learn MLPClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html) — original settings, early stopping and incremental fitting.

**Main research question:** Can a controlled change from lexical to semantic features, followed by regularized MLP optimization, improve generalization on Arabic Quran–Hadith citation relevance compared with the original MLP and two fine-tuned Transformer systems?
