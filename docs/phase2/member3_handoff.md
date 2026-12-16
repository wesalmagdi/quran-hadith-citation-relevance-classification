# Member 2 to Member 3 — Phase 2 Handover

## Completed deliverables

- P0/P1 Arabic preprocessing
- Frozen multilingual E5 encoder
- Persistent embedding cache
- Semantic feature sets D, E and F
- All 12 required feature matrices
- Record identifiers and extraction audits
- Validation reports
- Lexical FeatureBuilder compatibility
- Semantic feature-loading utilities

## Required experiments

| Experiment | Preprocessing | Features |
|---|---|---|
| E1 | P0 | Lexical C |
| E2 | P1 | Lexical C |
| E3 | P1 | Semantic D |
| E4 | P1 | Semantic E |
| E5 | P1 | Semantic F |
| E6 | P0 | Semantic F |
| E7 | Selected configuration | Optimized MLP |

## Artifact archive

File: member3_handoff.tar.gz

Source commit: f600a21

SHA-256:
663d73942c7043d0503864ada74c310846f0b9d3b827092171c396d35e0355b2

The archive is shared separately through Google Drive.

Verify its SHA-256 before extraction.

Extract the archive and place its features directory under:

    artifacts/phase2/features/

Alternatively, pass the extracted features directory
explicitly as feature_root to the loading functions.

## Semantic feature loading

    from src.load_semantic_features import (
        load_semantic_split,
        load_grouped_semantic_pool,
    )

    X, metadata = load_grouped_semantic_pool(
        variant="P1",
        feature_set="F",
    )

    y = metadata["label"].to_numpy()
    folds = metadata["validation_fold"].to_numpy()

    for fold in (1, 2, 3):
        train_mask = folds != fold
        val_mask = folds == fold

        X_train = X[train_mask]
        y_train = y[train_mask]

        X_val = X[val_mask]
        y_val = y[val_mask]

        # Fit all learned transformations and the MLP
        # using this fold's training rows only.

## Development evaluation

    X_dev, dev_metadata = load_semantic_split(
        "dev",
        variant="P1",
        feature_set="F",
    )

Keep development data separate from model selection.

## Lexical experiments

Use the existing FeatureBuilder without modification.

    from src.phase2_preprocessing import preprocess_phase2
    from src.features import FeatureBuilder

    train_clean = preprocess_phase2(
        fold_train, variant="P1"
    )

    val_clean = preprocess_phase2(
        fold_val, variant="P1"
    )

    builder = FeatureBuilder()
    builder.fit(train_clean)

    X_train = builder.transform(train_clean, version="C")
    X_val = builder.transform(val_clean, version="C")

For E1 use P0. For E2 use P1.

Fit a fresh FeatureBuilder within every training fold.
Do not reuse a vocabulary fitted on the complete pool.

## Leakage prevention

- Use the frozen grouped-fold manifest from Member 1.
- Keep all records belonging to one question in the same fold.
- Fit scaling, feature selection and other learned
  transformations on training rows only.
- Apply oversampling only to training rows.
- Do not use development results for hyperparameter selection.
- Preserve question_id, Response_ID and Annotation_ID.

Frozen semantic embeddings can be computed before cross-validation
because the encoder is not fitted on the dataset.

## Interpretation

E1 versus E2 isolates preprocessing within the lexical pipeline.

E3 versus E4 measures the addition of semantic pair interactions.

E4 versus E5 measures the addition of semantic context features.

E5 versus E6 compares preprocessing within the semantic pipeline.

E2 versus E5 compares lexical and semantic pipelines, but does
not isolate representation type from feature dimensionality.

No classification performance conclusions are claimed in this
handover.
