"""Generate training-only SMOTE artifacts from frozen PCA partitions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import imblearn
import sklearn

from src.prepare_data import ROOT, KEY, load_prepared
from src.semantic_pca import PCA_DIMENSIONS
from src.semantic_augmentation import (
    augment_training_features,
    SMOTE_RATIO,
    SMOTE_SEED,
    SMOTE_NEIGHBORS,
)


def sha256(path):
    digest = hashlib.sha256()

    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_partition_rows(folder, expected_indices, frozen, fold):
    rows = pd.read_csv(
        folder / "row_ids.csv",
        dtype={key: str for key in KEY},
    )

    required = set(KEY) | {
        "pool_index", "label", "validation_fold"
    }

    require(
        required.issubset(rows.columns),
        "Missing row metadata columns.",
    )

    require(
        not rows[list(required)].isna().any().any(),
        "Missing row metadata values.",
    )

    require(
        not rows.duplicated(KEY).any(),
        "Duplicate record identifiers.",
    )

    np.testing.assert_array_equal(
        rows["pool_index"].to_numpy(),
        np.asarray(expected_indices),
    )

    expected = frozen.loc[expected_indices]

    for column in KEY + ["validation_fold", "label"]:
        np.testing.assert_array_equal(
            rows[column].to_numpy(),
            expected[column].to_numpy(),
        )

    require(
        set(rows["label"].unique()) == {0, 1},
        "Invalid binary labels.",
    )

    return rows


def validate_partition(train, val, fold, scope):
    require(
        set(train.pool_index).isdisjoint(val.pool_index),
        "Training and validation row overlap.",
    )

    require(
        set(train.question_id).isdisjoint(val.question_id),
        "Question-level leakage.",
    )

    require(
        train.validation_fold.ne(fold).all(),
        "Outer validation records in training.",
    )

    if scope == "outer":
        require(
            val.validation_fold.eq(fold).all(),
            "Incorrect outer validation records.",
        )
    else:
        require(
            val.validation_fold.ne(fold).all(),
            "Outer validation records in inner validation.",
        )


def load_matrix(path, rows, dimensions):
    X = np.load(path, allow_pickle=False)

    require(
        X.shape == (rows, dimensions),
        f"Incorrect matrix shape: {path}",
    )

    require(
        X.dtype == np.float32,
        f"Incorrect matrix dtype: {path}",
    )

    require(
        np.isfinite(X).all(),
        f"Non-finite features: {path}",
    )

    return X


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pca-root",
        type=Path,
        default=ROOT / "artifacts/phase2/pca",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts/phase2/augmentation",
    )

    args = parser.parse_args()

    require(
        not args.output.exists(),
        "Output already exists. Use a fresh output directory.",
    )

    pca_manifest_path = args.pca_root / "manifest.json"

    manifest = json.loads(
        pca_manifest_path.read_text()
    )

    require(
        manifest["variant"] == "P1"
        and manifest["feature_set"] == "F"
        and manifest["pool_shape"] == [4957, 3843]
        and manifest["dimensions"] == PCA_DIMENSIONS
        and manifest["development_loaded"] is False,
        "Unexpected PCA manifest.",
    )

    folds_path = (
        ROOT / "results/mlp_baseline/grouped_folds.csv"
    )

    require(
        sha256(folds_path) == manifest["fold_manifest_sha256"],
        "Frozen fold manifest checksum mismatch.",
    )

    frozen = pd.read_csv(
        folds_path,
        dtype={key: str for key in KEY},
    ).set_index("pool_index", verify_integrity=True)

    require(
        len(frozen) == 4957
        and set(frozen.index) == set(range(4957)),
        "Invalid frozen pool indices.",
    )

    # Independently verify labels against the prepared dataset.
    prepared = pd.concat(
        [load_prepared("train"), load_prepared("val")],
        ignore_index=True,
    )

    for key in KEY:
        prepared[key] = prepared[key].astype(str)

    require(
        len(prepared) == 4957
        and not prepared.duplicated(KEY).any(),
        "Invalid prepared training pool.",
    )

    prepared_labels = prepared.set_index(KEY)["label"]

    frozen_keys = pd.MultiIndex.from_frame(frozen[KEY])

    aligned_labels = prepared_labels.reindex(frozen_keys)

    require(
        not aligned_labels.isna().any(),
        "Frozen records missing from prepared dataset.",
    )

    require(
        set(aligned_labels.unique()) == {0, 1},
        "Invalid prepared labels.",
    )

    frozen["label"] = aligned_labels.to_numpy(dtype=np.int64)

    decisions_path = (
        ROOT
        / "results/phase2/member3_reference/nested_decisions.json"
    )

    decisions = json.loads(decisions_path.read_text())

    require(
        len(decisions) == 3
        and {int(d["fold"]) for d in decisions} == {1, 2, 3},
        "Invalid nested decisions.",
    )

    summary = []

    for decision in decisions:
        fold = int(decision["fold"])

        for scope in ("inner", "outer"):

            if scope == "inner":
                fit_indices = decision["inner_fit_indices"]
                val_indices = decision["inner_validation_indices"]
            else:
                fit_indices = decision["outer_training_indices"]
                val_indices = decision["outer_validation_indices"]

            source = args.pca_root / f"fold{fold}" / scope

            train = load_partition_rows(
                source / "train",
                fit_indices,
                frozen,
                fold,
            )

            val = load_partition_rows(
                source / "val",
                val_indices,
                frozen,
                fold,
            )

            validate_partition(train, val, fold, scope)

            y = train["label"].to_numpy(dtype=np.int64)

            for experiment, dimensions in PCA_DIMENSIONS.items():

                train_path = source / "train" / f"{experiment}.npy"
                val_path = source / "val" / f"{experiment}.npy"

                X = load_matrix(
                    train_path, len(train), dimensions
                )

                load_matrix(
                    val_path, len(val), dimensions
                )

                source_hash = sha256(train_path)
                validation_hash = sha256(val_path)

                Xa, ya, mask, audit = augment_training_features(
                    X, y
                )

                output = (
                    args.output
                    / f"fold{fold}"
                    / scope
                    / experiment
                )

                output.mkdir(parents=True, exist_ok=False)

                np.save(output / "train_augmented.npy", Xa)
                np.save(output / "train_labels.npy", ya)
                np.save(output / "synthetic_mask.npy", mask)

                audit.update({
                    "fold": fold,
                    "scope": scope,
                    "experiment": experiment,
                    "validation_rows": len(val),
                    "validation_augmented": False,
                    "development_loaded": False,
                    "source_train_sha256": source_hash,
                    "source_validation_sha256": validation_hash,
                    "source_train_metadata_sha256": sha256(
                        source / "train" / "row_ids.csv"
                    ),
                    "source_validation_metadata_sha256": sha256(
                        source / "val" / "row_ids.csv"
                    ),
                    "augmented_features_sha256": sha256(
                        output / "train_augmented.npy"
                    ),
                    "augmented_labels_sha256": sha256(
                        output / "train_labels.npy"
                    ),
                    "synthetic_mask_sha256": sha256(
                        output / "synthetic_mask.npy"
                    ),
                })

                require(
                    sha256(train_path) == source_hash
                    and sha256(val_path) == validation_hash,
                    "Source PCA matrix changed.",
                )

                (output / "audit.json").write_text(
                    json.dumps(audit, indent=2)
                )

                summary.append(audit)

                print(
                    f"Fold {fold} {scope} {experiment}: "
                    f"{len(X)} -> {len(Xa)} rows; "
                    f"{audit['synthetic_rows']} synthetic"
                )

    summary = pd.DataFrame(summary)

    require(
        len(summary) == 24,
        "Expected 24 augmentation experiments.",
    )

    summary.to_csv(
        args.output / "augmentation_summary.csv",
        index=False,
    )

    output_manifest = {
        "method": "SMOTE",
        "target_ratio": SMOTE_RATIO,
        "seed": SMOTE_SEED,
        "k_neighbors": SMOTE_NEIGHBORS,
        "dimensions": PCA_DIMENSIONS,
        "experiments": len(summary),
        "validation_augmented": False,
        "development_loaded": False,
        "pca_manifest_sha256": sha256(pca_manifest_path),
        "fold_manifest_sha256": sha256(folds_path),
        "nested_decisions_sha256": sha256(decisions_path),
        "imbalanced_learn_version": imblearn.__version__,
        "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__,
    }

    (args.output / "manifest.json").write_text(
        json.dumps(output_manifest, indent=2)
    )

    print("\nAugmentation complete.")
    print("Saved to:", args.output)


if __name__ == "__main__":
    main()
