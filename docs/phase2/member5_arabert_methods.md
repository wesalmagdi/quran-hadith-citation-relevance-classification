# Member 5 — E9 methods and execution record

Status: implementation prepared; GPU results pending. No scores are claimed.

Use shared P1 text followed by the checkpoint-specific ArabertPreprocessor (v0.2, no Farasa segmentation). The native tokenizer constructs `[CLS] question [SEP] citation [SEP] context [SEP]`; question is segment A and citation/context segment B. The extra separator counts toward the 512-token budget. Context is shortened first, retaining its central tokens; only then is the citation tail shortened, and an oversized question fails explicitly. Audit the changed-field flags and truncation counts. Inspect actual before/after religious text locally before training; do not commit raw examples.

Full fine-tuning uses the pretrained encoder and a new two-label classification head, ordinary cross-entropy, AdamW, linear warmup/decay, gradient clipping, batch 8 and accumulation 2 (effective 16), seed 7. Two learning rates (2e-5, 3e-5) and three epochs are predeclared. Select highest validation macro-F1, ties smaller LR then earlier epoch. Refit from the same pretrained revision on all 4,957 rows for selected epochs; schedule is recomputed for the refit. Single seed and warn-only deterministic algorithms are limitations. The pilot is diagnostic only. No E5 inputs or resampling.

The original 3,996/961 split is a model-selection estimate, not an independent test. Development was examined in Phase 1 and by Member 4; E9 selection must not use its labels or results. E8 follow-ups are exploratory. Compare systems, not isolated encoder versus encoder-decoder architecture effects. Report both macro-F1 and official question-level F1; a macro-F1 gain alone is not competition improvement. Keep MLP CV separate from single-split scores.

After running: record observed preprocessing changes, selected configuration, GPU and runtime, parameter count, train/validation gap, development metrics, FP/FN patterns by citation type, checkpoint storage link and limitations. Use generated CSVs; do not invent findings. Inspect misclassified examples locally and write qualitative observations before submission.
