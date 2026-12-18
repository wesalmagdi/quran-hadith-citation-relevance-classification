# Member 2 — Semantic Optimization Handoff

## Status

Completed:

- Dataset quality and class imbalance audit.
- Exact and near-duplicate analysis.
- Manual inspection of four flagged record pairs.
- Feature variance analysis.
- Leakage-safe nested PCA.
- Training-only SMOTE augmentation.
- Independent artifact verification.
- External artifact backup.
- Exploratory Arabic paraphrasing pilot.
- 316 passing repository tests.

Arabic paraphrasing was discontinued after the
pilot because of insufficient generation quality.

No original records, labels, or frozen folds
were modified.

## 1. Documentation

Read:

- docs/phase2/dataset_quality.md
- docs/phase2/semantic_optimization.md
- docs/phase2/semantic_features.md
- docs/phase2/preprocessing.md

## 2. Artifact locations

Google Drive directory:

    MyDrive/NLP_Phase2/

Original semantic features:

    phase2/features/

PCA artifacts:

    phase2/pca/

SMOTE artifacts:

    phase2/augmentation/

Portable archives:

    member3_handoff.tar.gz
    member3_pca_handoff.tar.gz
    member3_smote_handoff.tar.gz

Approximate archive sizes:

| Archive | Size |
|---------|------|
| Original semantic features handoff | 176 MB |
| PCA handoff | 127 MB |
| SMOTE handoff | 76 MB |

The archives are not committed to Git.

Google Drive access must be provided separately.

## 3. Archive integrity

SHA-256 checksums:

Original semantic handoff:

    663d73942c7043d0503864ada74c310846f0b9d3b827092171c396d35e0355b2

PCA handoff:

    9bb2b975a2f0bb18a4601f9adab3942935ad714ec5a94e6bb176ff726cc5fd17

SMOTE handoff:

    d06bf977bc26c9312997487db0a18bb9fba8cba8d62c87cccdd0b03604eb83eb

Verify downloaded archives using:

    sha256sum member3_pca_handoff.tar.gz
    sha256sum member3_smote_handoff.tar.gz

## 4. Extracting the artifacts

From the repository root, assuming the archives
are available in the current directory:

    mkdir -p artifacts/phase2

    tar -xzf member3_pca_handoff.tar.gz \
        -C artifacts/phase2

    tar -xzf member3_smote_handoff.tar.gz \
        -C artifacts/phase2

The resulting directories are:

    artifacts/phase2/pca/
    artifacts/phase2/augmentation/

Do not commit these generated artifacts.

## 5. Experimental configurations

| ID | Representation | Dimensions |
|----|----------------|------------|
| F0 | Original P1/F | 3843 |
| F1 | PCA | 512 |
| F2 | PCA | 256 |
| F3 | PCA | 128 |
| F4 | PCA | 64 |

Each reduced representation is available
with and without SMOTE augmentation.

Three outer folds are available.

Each fold contains independent inner and
outer training/validation partitions.

## 6. PCA directory structure

    pca/
        manifest.json
        pca_summary.csv
        fold1/
            inner/
                pca_parameters.npz
                feature_variance.csv
                explained_variance.csv
                train/
                    row_ids.csv
                    F1.npy
                    F2.npy
                    F3.npy
                    F4.npy
                val/
                    row_ids.csv
                    F1.npy
                    F2.npy
                    F3.npy
                    F4.npy
            outer/
                ...
        fold2/
            ...
        fold3/
            ...

Training and validation labels are stored
in their corresponding row_ids.csv files.

## 7. SMOTE directory structure

    augmentation/
        manifest.json
        augmentation_summary.csv
        fold1/
            inner/
                F1/
                    train_augmented.npy
                    train_labels.npy
                    synthetic_mask.npy
                    audit.json
                F2/
                    ...
                F3/
                    ...
                F4/
                    ...
            outer/
                ...
        fold2/
            ...
        fold3/
            ...

Synthetic rows do not correspond to original
question IDs or citation IDs.

The synthetic mask identifies generated rows.

Validation matrices must always be loaded
from the corresponding PCA directory.

## 8. Loading an experimental partition

Example Python code:

    from pathlib import Path

    import numpy as np
    import pandas as pd

    ROOT = Path("artifacts/phase2")

    def load_experiment(
        fold,
        scope,
        experiment,
        use_smote=False,
    ):
        assert fold in (1, 2, 3)
        assert scope in ("inner", "outer")
        assert experiment in ("F1", "F2", "F3", "F4")

        dimensions = {
            "F1": 512,
            "F2": 256,
            "F3": 128,
            "F4": 64,
        }[experiment]

        pca = (
            ROOT / "pca"
            / f"fold{fold}" / scope
        )

        train_meta = pd.read_csv(
            pca / "train/row_ids.csv",
            dtype={
                "question_id": str,
                "Response_ID": str,
                "Annotation_ID": str,
            },
        )

        val_meta = pd.read_csv(
            pca / "val/row_ids.csv",
            dtype={
                "question_id": str,
                "Response_ID": str,
                "Annotation_ID": str,
            },
        )

        X_original = np.load(
            pca / "train" / f"{experiment}.npy",
            allow_pickle=False,
        )

        y_original = train_meta["label"].to_numpy(
            dtype=np.int64
        )

        X_val = np.load(
            pca / "val" / f"{experiment}.npy",
            allow_pickle=False,
        )

        y_val = val_meta["label"].to_numpy(
            dtype=np.int64
        )

        if use_smote:
            aug = (
                ROOT / "augmentation"
                / f"fold{fold}" / scope
                / experiment
            )

            X_train = np.load(
                aug / "train_augmented.npy",
                allow_pickle=False,
            )

            y_train = np.load(
                aug / "train_labels.npy",
                allow_pickle=False,
            )

            mask = np.load(
                aug / "synthetic_mask.npy",
                allow_pickle=False,
            )
        else:
            X_train = X_original
            y_train = y_original

            mask = np.zeros(
                len(y_train), dtype=bool
            )

        assert X_train.shape == (
            len(y_train), dimensions
        )

        assert X_val.shape == (
            len(y_val), dimensions
        )

        assert X_original.shape == (
            len(y_original), dimensions
        )

        assert X_train.dtype == np.float32
        assert X_val.dtype == np.float32

        assert np.isfinite(X_train).all()
        assert np.isfinite(X_val).all()

        assert mask.dtype == bool
        assert mask.shape == (len(y_train),)

        assert np.array_equal(
            X_train[~mask], X_original
        )

        assert np.array_equal(
            y_train[~mask], y_original
        )

        assert (y_train[mask] == 0).all()

        assert not (
            set(train_meta["question_id"])
            & set(val_meta["question_id"])
        )

        return {
            "X_train": X_train,
            "y_train": y_train,
            "X_val": X_val,
            "y_val": y_val,
            "X_original": X_original,
            "y_original": y_original,
            "synthetic_mask": mask,
            "train_metadata": train_meta,
            "val_metadata": val_meta,
        }

Example:

    data = load_experiment(
        fold=1,
        scope="inner",
        experiment="F1",
        use_smote=True,
    )

Expected shapes:

    X_train: (3338, 512)
    y_train: (3338,)
    X_val: (659, 512)
    y_val: (659,)
    X_original: (2612, 512)

Expected synthetic count: 726.

## 9. Integration with Member 3's MLP

The existing FeatureBank and classifier
training code remain unchanged.

The supplied artifacts provide an alternative
feature-loading path.

Member 3 should adapt the training entry point
to consume the selected experiment matrices.

The MLP input dimension must match the
selected representation.

When using SMOTE, disable the existing random
oversampling mechanism.

Any additional scaling or learned feature
transformation must be fitted using the
corresponding training partition only.

## 10. Recommended experimental comparisons

| Condition | Dimensions | Augmentation |
|-----------|------------|--------------|
| F0 | 3843 | None |
| F1 | 512 | None |
| F2 | 256 | None |
| F3 | 128 | None |
| F4 | 64 | None |
| F1-SMOTE | 512 | SMOTE |
| F2-SMOTE | 256 | SMOTE |
| F3-SMOTE | 128 | SMOTE |
| F4-SMOTE | 64 | SMOTE |

These are proposed evaluation conditions,
not completed classifier experiments.

For a stronger controlled comparison, also
evaluate random oversampling at the same
minority-to-majority ratio of 0.5.

Retain the existing Member 3 results as
historical reference conditions.

## 11. Nested evaluation procedure

For each outer fold:

1. Load the inner training and validation data.
2. Compare dimensionality and augmentation
   configurations using inner validation.
3. Select the configuration and training budget
   without consulting outer validation labels.
4. Load the corresponding outer training data.
5. Retrain using the selected configuration.
6. Evaluate on the untouched outer validation data.
7. Record metrics and selection decisions.

Use the existing evaluation implementation
and frozen grouped folds.

Recommended reporting:

- Macro F1.
- Official task metric.
- Per-class precision, recall, and F1.
- Original training macro F1.
- Validation macro F1.
- Training-validation performance gap.
- Training time.
- Feature dimensionality.
- Synthetic training row count.

Training metrics used for generalization
comparisons should be computed on original
training records, not synthetic examples.

Do not select the final configuration based
on outer validation or development scores.

## 12. Final development evaluation

After selecting the final configuration using
the prescribed training-only selection procedure:

1. Load the original retained training pool.
2. Fit a new PCA model on that pool if selected.
3. Transform the retained training pool.
4. Apply SMOTE if selected.
5. Train the final classifier.
6. Transform development features using the
   final training-fitted PCA model.
7. Evaluate on the development set.

No PCA fitting or SMOTE augmentation is
performed on development records.

The final PCA parameters must be saved
alongside the classifier for inference.

No final full-pool PCA or classifier has
been trained as part of this handoff.

## 13. Reproducing extraction

From the repository root, with original
semantic artifacts available:

    python -m src.extract_pca_features \
        --feature-root artifacts/phase2/features \
        --output artifacts/phase2/pca

    python -m src.extract_augmented_features \
        --pca-root artifacts/phase2/pca \
        --output artifacts/phase2/augmentation

Use fresh output directories.

Install imbalanced-learn==0.14.2 in a compatible
environment if it is not already installed.

Use the saved artifact manifests to check
the original extraction environment.

## 14. Validation

Run:

    python -m pytest -q

Expected test count at handoff: 316.

PCA artifacts:

- 6 fitted parameter archives.
- 48 reduced matrices.
- 24 experiment summary rows.

SMOTE artifacts:

- 24 augmented training matrices.
- 24 label arrays.
- 24 synthetic masks.
- 24 audit reports.

All 24 augmentation configurations passed
independent verification in Colab.

## 15. Responsibility boundary

Member 2 delivers:

- Dataset diagnostics.
- Semantic preprocessing.
- Frozen semantic feature extraction.
- PCA implementation and artifacts.
- SMOTE implementation and artifacts.
- Documentation and reproducibility instructions.

Member 3 is responsible for:

- Classifier integration.
- Controlled training experiments.
- Hyperparameter and dimensionality selection.
- Performance evaluation.
- Final model fitting.

No classifier performance improvement is
claimed until these experiments are completed.
