"""Load and align frozen Phase 2 semantic features."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.prepare_data import ROOT, KEY, load_prepared
from src.semantic_features import FEATURE_DIMENSIONS


def load_semantic_split(
    split,
    variant="P1",
    feature_set="F",
    feature_root=None,
):
    """Return feature matrix and aligned dataset metadata."""

    allowed = {
        "P0": ("F",),
        "P1": ("D", "E", "F"),
    }

    if variant not in allowed or feature_set not in allowed[variant]:
        raise ValueError("Unsupported variant/feature combination")

    if split not in ("train", "val", "dev"):
        raise ValueError("Invalid split")

    root = (
        Path(feature_root)
        if feature_root is not None
        else ROOT / "artifacts/phase2/features"
    )

    folder = root / variant / split

    X = np.load(
        folder / f"{feature_set}.npy",
        allow_pickle=False,
    )

    ids = pd.read_csv(
        folder / "row_ids.csv",
        dtype={key: str for key in KEY},
    )

    raw = load_prepared(split).copy()

    for key in KEY:
        raw[key] = raw[key].astype("string")
        ids[key] = ids[key].astype("string")

    for frame in (raw, ids):
        if frame[KEY].isna().any().any():
            raise ValueError("Missing record identifiers")
        if frame.duplicated(KEY).any():
            raise ValueError("Duplicate record identifiers")

    if len(ids) != len(raw):
        raise ValueError("Record count mismatch")

    if not np.array_equal(
        ids["row_index"].to_numpy(),
        np.arange(len(ids)),
    ):
        raise ValueError("Invalid row indices")

    pd.testing.assert_frame_equal(
        ids[KEY].reset_index(drop=True),
        raw[KEY].reset_index(drop=True),
    )

    expected_shape = (
        len(raw),
        FEATURE_DIMENSIONS[feature_set],
    )

    if X.shape != expected_shape:
        raise ValueError("Unexpected feature dimensions")

    if X.dtype != np.float32 or not np.isfinite(X).all():
        raise ValueError("Invalid feature values")

    return X, raw.reset_index(drop=True)


def load_grouped_semantic_pool(
    variant="P1",
    feature_set="F",
    feature_root=None,
    folds_path=None,
):
    """Return train+val features and frozen fold assignments."""

    X_train, train = load_semantic_split(
        "train", variant, feature_set, feature_root
    )

    X_val, val = load_semantic_split(
        "val", variant, feature_set, feature_root
    )

    X = np.concatenate([X_train, X_val], axis=0)
    metadata = pd.concat([train, val], ignore_index=True)

    path = (
        Path(folds_path)
        if folds_path is not None
        else ROOT / "results/mlp_baseline/grouped_folds.csv"
    )

    folds = pd.read_csv(
        path,
        dtype={key: str for key in KEY},
    )

    for key in KEY:
        folds[key] = folds[key].astype("string")

    if folds[KEY].isna().any().any():
        raise ValueError("Missing fold identifiers")

    if len(folds) != len(metadata):
        raise ValueError("Fold manifest size mismatch")

    metadata = metadata.merge(
        folds[KEY + ["validation_fold"]],
        on=KEY,
        how="left",
        sort=False,
        validate="one_to_one",
    )

    if metadata["validation_fold"].isna().any():
        raise ValueError("Missing fold assignments")

    if set(metadata["validation_fold"]) != {1, 2, 3}:
        raise ValueError("Unexpected fold assignments")

    if not metadata.groupby("question_id")[
        "validation_fold"
    ].nunique().eq(1).all():
        raise ValueError("Question-level fold leakage")

    return X, metadata
