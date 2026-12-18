"""Extract fold-specific PCA representations without leakage."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.prepare_data import ROOT, KEY
from src.load_semantic_features import load_grouped_semantic_pool
from src.semantic_pca import PCA_DIMENSIONS, fit_pca_partition
from src.phase2_mlp import group_inner_indices


def sha256(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def extract_partition(
    X, metadata, fit_indices, val_indices,
    output, fold, scope,
):
    output.mkdir(parents=True, exist_ok=True)

    print(f"\nProcessing fold {fold}: {scope}", flush=True)

    reducer, train, val = fit_pca_partition(
        X,
        metadata,
        fit_indices,
        val_indices,
        max_components=512,
        seed=7,
    )

    pca = reducer.pca_

    np.savez_compressed(
        output / "pca_parameters.npz",
        components=pca.components_,
        mean=pca.mean_,
        explained_variance=pca.explained_variance_,
        explained_variance_ratio=pca.explained_variance_ratio_,
        singular_values=pca.singular_values_,
    )

    for name, indices in (
        ("train", fit_indices),
        ("val", val_indices),
    ):
        folder = output / name
        folder.mkdir(exist_ok=True)

        rows = metadata.iloc[indices][
            KEY + ["label", "validation_fold"]
        ].copy()

        rows.insert(0, "pool_index", indices)

        rows.to_csv(
            folder / "row_ids.csv", index=False
        )

    variance = np.var(
        X[fit_indices], axis=0, dtype=np.float64
    )

    pd.DataFrame({
        "feature_index": np.arange(X.shape[1]),
        "training_variance": variance,
    }).to_csv(
        output / "feature_variance.csv", index=False
    )

    pd.DataFrame({
        "component": np.arange(1, 513),
        "explained_variance_ratio":
            pca.explained_variance_ratio_,
        "cumulative_explained_variance":
            np.cumsum(pca.explained_variance_ratio_),
    }).to_csv(
        output / "explained_variance.csv", index=False
    )

    results = []

    for experiment, dimension in PCA_DIMENSIONS.items():
        train_reduced = np.ascontiguousarray(
            train[:, :dimension], dtype=np.float32
        )

        val_reduced = np.ascontiguousarray(
            val[:, :dimension], dtype=np.float32
        )

        assert train_reduced.shape == (
            len(fit_indices), dimension
        )

        assert val_reduced.shape == (
            len(val_indices), dimension
        )

        assert np.isfinite(train_reduced).all()
        assert np.isfinite(val_reduced).all()

        np.save(
            output / "train" / f"{experiment}.npy",
            train_reduced,
            allow_pickle=False,
        )

        np.save(
            output / "val" / f"{experiment}.npy",
            val_reduced,
            allow_pickle=False,
        )

        retained = reducer.explained_variance(dimension)

        results.append({
            "fold": fold,
            "scope": scope,
            "experiment": experiment,
            "original_dimensions": X.shape[1],
            "reduced_dimensions": dimension,
            "train_rows": len(fit_indices),
            "validation_rows": len(val_indices),
            "train_negative": int(
                metadata.iloc[fit_indices].label.eq(0).sum()
            ),
            "train_positive": int(
                metadata.iloc[fit_indices].label.eq(1).sum()
            ),
            "validation_negative": int(
                metadata.iloc[val_indices].label.eq(0).sum()
            ),
            "validation_positive": int(
                metadata.iloc[val_indices].label.eq(1).sum()
            ),
            "explained_variance_ratio": retained,
            "reduction_percent":
                100 * (1 - dimension / X.shape[1]),
            "zero_variance_features":
                int((variance == 0).sum()),
            "near_zero_variance_features":
                int((variance < 1e-10).sum()),
        })

        print(
            f"{experiment}: "
            f"train={train_reduced.shape}, "
            f"val={val_reduced.shape}, "
            f"variance={retained:.4%}",
            flush=True,
        )

    return results


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--feature-root",
        type=Path,
        default=ROOT / "artifacts/phase2/features",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts/phase2/pca",
    )

    args = parser.parse_args()

    folds_path = (
        ROOT / "results/mlp_baseline/grouped_folds.csv"
    )

    X, metadata = load_grouped_semantic_pool(
        variant="P1",
        feature_set="F",
        feature_root=args.feature_root,
        folds_path=folds_path,
    )

    assert X.shape == (4957, 3843)

    args.output.mkdir(parents=True, exist_ok=True)

    print("Original matrix:", X.shape)
    print("Unique questions:", metadata.question_id.nunique())

    results = []

    for fold in (1, 2, 3):
        outer_train = np.flatnonzero(
            metadata.validation_fold.ne(fold)
        )

        outer_val = np.flatnonzero(
            metadata.validation_fold.eq(fold)
        )

        inner_fit, inner_val = group_inner_indices(
            metadata,
            outer_train,
            seed=7 + fold,
            fraction=0.2,
        )

        assert not set(inner_fit) & set(inner_val)
        assert (
            set(inner_fit) | set(inner_val)
        ) == set(outer_train)

        for scope, fit, val in (
            ("inner", inner_fit, inner_val),
            ("outer", outer_train, outer_val),
        ):
            results.extend(
                extract_partition(
                    X, metadata, fit, val,
                    args.output / f"fold{fold}" / scope,
                    fold, scope,
                )
            )

    summary = pd.DataFrame(results)

    summary.to_csv(
        args.output / "pca_summary.csv",
        index=False,
    )

    manifest = {
        "variant": "P1",
        "feature_set": "F",
        "pool_shape": list(X.shape),
        "seed": 7,
        "solver": "randomized",
        "whiten": False,
        "standardized": False,
        "dimensions": PCA_DIMENSIONS,
        "development_loaded": False,
        "source_hashes": {
            split: sha256(
                args.feature_root / "P1" / split / "F.npy"
            )
            for split in ("train", "val")
        },
        "fold_manifest_sha256": sha256(folds_path),
    }

    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )

    print("\nPCA summary:")
    print(summary.to_string(index=False))

    print("\nSaved to:", args.output)


if __name__ == "__main__":
    main()
