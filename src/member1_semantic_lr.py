"""Controlled lexical and semantic Logistic Regression extension to Phase 2."""

import argparse
from hashlib import sha256
from importlib.metadata import version as package_version
import json
import platform
from pathlib import Path
from time import perf_counter
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from src.evaluation import classification_metrics, evaluate
from src.features import FeatureBuilder
from src.load_semantic_features import load_grouped_semantic_pool
from src.phase2_preprocessing import preprocess_phase2
from src.prepare_data import KEY, ROOT, TSV_COLUMNS, load_config, load_prepared


EXPERIMENTS = [("P0", "C"), ("P1", "C"), ("P1", "D"), ("P1", "E"), ("P1", "F")]
MODEL_SETTINGS = {"C": 1.0, "class_weight": "balanced", "max_iter": 1000, "random_state": 7}
OUTPUT = ROOT / "results/phase2/member1_semantic_lr"


def run_experiments(feature_root, output=OUTPUT, *, lexical_only=False):
    """Use fixed settings for each representation on the common split and frozen folds."""
    output = Path(output)
    feature_root = Path(feature_root)
    train = load_prepared("train")
    val = load_prepared("val")
    pool = pd.concat([train, val], ignore_index=True)
    expected_ids = pool[KEY].astype(str)
    if (len(train), len(val), pool.question_id.nunique()) != (3996, 961, 387):
        raise ValueError("Unexpected fixed dataset size")

    folds = pd.read_csv(ROOT / "results/mlp_baseline/grouped_folds.csv",
                        dtype={key: str for key in KEY})
    pool = pool.merge(folds[KEY + ["validation_fold"]], on=KEY, how="left",
                      validate="one_to_one", sort=False)
    pd.testing.assert_frame_equal(pool[KEY].astype(str), expected_ids)
    if len(folds) != len(pool) or pool.validation_fold.isna().any():
        raise ValueError("Incomplete fold manifest")
    if set(pool.validation_fold) != {1, 2, 3}:
        raise ValueError("Unexpected fold assignments")

    encoder_settings = json.loads((ROOT / "configs/phase2.json").read_text())["semantic_encoder"]
    semantic = {}
    feature_hashes = {}
    experiments = EXPERIMENTS[:2] if lexical_only else EXPERIMENTS
    if not lexical_only:
        for split in ("train", "val"):
            audit = json.loads((feature_root / "P1" / split / "audit.json").read_text())
            for field in ("question", "citation", "context"):
                field_audit = audit["embedding_fields"][field]
                for key in ("model", "revision", "prefix", "max_length"):
                    if field_audit[key] != encoder_settings[key]:
                        raise ValueError(f"Unexpected E5 {key} for {split}/{field}")
        for feature in ("D", "E", "F"):
            matrix, metadata = load_grouped_semantic_pool("P1", feature, feature_root=feature_root)
            for split in ("train", "val"):
                path = feature_root / "P1" / split / f"{feature}.npy"
                feature_hashes[f"P1/{split}/{feature}.npy"] = sha256(path.read_bytes()).hexdigest()
            pd.testing.assert_frame_equal(metadata[KEY].astype(str), expected_ids)
            np.testing.assert_array_equal(pool.validation_fold, metadata.validation_fold)
            semantic[feature] = matrix
        np.testing.assert_array_equal(semantic["D"], semantic["E"][:, :semantic["D"].shape[1]])
        np.testing.assert_array_equal(semantic["E"], semantic["F"][:, :semantic["E"].shape[1]])
    cleaned = {variant: preprocess_phase2(pool, variant) for variant in ("P0", "P1")}
    settings = load_config()["features"].copy()
    settings.pop("versions")
    partitions = [("common", np.flatnonzero(pool.split == "train"),
                   np.flatnonzero(pool.split == "val"))]
    for fold in (1, 2, 3):
        partitions.append((f"fold{fold}", np.flatnonzero(pool.validation_fold != fold),
                           np.flatnonzero(pool.validation_fold == fold)))

    output.mkdir(parents=True, exist_ok=True)
    scorer_output = ROOT / "results/predictions/member1_semantic_lr"
    rows = []
    type_errors = []
    paired_predictions = []
    for partition, fit_indices, val_indices in partitions:
        fit_rows = pool.iloc[fit_indices]
        val_rows = pool.iloc[val_indices]
        if set(fit_rows.question_id) & set(val_rows.question_id):
            raise ValueError("Question groups overlap")
        if set(fit_rows.label) != {0, 1} or set(val_rows.label) != {0, 1}:
            raise ValueError("Both labels must appear in each partition")
        reference = scorer_output / f"{partition}_reference.tsv"
        reference.parent.mkdir(parents=True, exist_ok=True)
        val_rows[TSV_COLUMNS].to_csv(reference, sep="\t", index=False, encoding="utf-8")
        paired = val_rows[KEY + ["span_type", "label"]].copy()
        paired.insert(0, "partition", partition)
        for variant, feature in experiments:
            run_id = f"{partition}_{variant}_{feature}"
            start = perf_counter()
            if feature == "C":
                fit_text = cleaned[variant].iloc[fit_indices]
                val_text = cleaned[variant].iloc[val_indices]
                builder = FeatureBuilder(**settings).fit(fit_text)
                x_fit = builder.transform(fit_text, "C")
                x_val = builder.transform(val_text, "C")
            else:
                x_fit = semantic[feature][fit_indices]
                x_val = semantic[feature][val_indices]
            feature_seconds = perf_counter() - start
            with threadpool_limits(limits=4), warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                model = LogisticRegression(**MODEL_SETTINGS)
                start = perf_counter()
                model.fit(x_fit, fit_rows.label)
                fit_seconds = perf_counter() - start
                start = perf_counter()
                predictions = model.predict(x_val)
                predict_seconds = perf_counter() - start
                train_predictions = model.predict(x_fit)
            metrics = evaluate(val_rows, predictions, reference, run_id,
                               output_dir=scorer_output, quiet=True)
            train_metrics = classification_metrics(fit_rows.label, train_predictions)
            predictions_ids = val_rows[KEY + ["span_type", "label"]].copy()
            predictions_ids["prediction"] = predictions
            predictions_ids.to_csv(scorer_output / run_id / "predictions_ids.csv", index=False)
            paired[f"{variant}_{feature}"] = predictions
            if partition == "common":
                for citation_type, group in predictions_ids.groupby("span_type"):
                    type_errors.append({
                        "run_id": run_id, "span_type": citation_type, "rows": len(group),
                        "false_positives": int(((group.label == 0) & (group.prediction == 1)).sum()),
                        "false_negatives": int(((group.label == 1) & (group.prediction == 0)).sum()),
                        **classification_metrics(group.label, group.prediction),
                    })
            rows.append({
                "partition": partition, "variant": variant, "feature_version": feature,
                "run_id": run_id, "train_rows": len(fit_rows), "validation_rows": len(val_rows),
                "n_features": x_fit.shape[1], "feature_seconds": feature_seconds,
                "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
                "train_macro_f1": train_metrics["macro_f1"], **metrics,
            })
            print(f"{run_id}: macro-F1={metrics['macro_f1']:.4f}, "
                  f"official F1={metrics['official_question_f1']:.4f}", flush=True)
        paired_predictions.append(paired)

    results = pd.DataFrame(rows)
    results.to_csv(output / "all_runs.csv", index=False)
    pd.concat(paired_predictions, ignore_index=True).to_csv(
        output / "paired_predictions_ids.csv", index=False
    )
    common = results[results.partition == "common"].copy()
    common.to_csv(output / "common_validation.csv", index=False)
    pd.DataFrame(type_errors).to_csv(output / "common_errors_by_type.csv", index=False)
    cv = results[results.partition != "common"]
    summary = cv.groupby(["variant", "feature_version"], sort=False)[
        ["macro_f1", "official_question_f1", "accuracy", "balanced_accuracy",
         "train_macro_f1", "fit_seconds"]
    ].agg(["mean", "std"])
    summary.columns = ["_".join(column) for column in summary.columns]
    summary.reset_index().to_csv(output / "grouped_cv_summary.csv", index=False)
    (output / "protocol.json").write_text(json.dumps({
        "model": "LogisticRegression", "settings": MODEL_SETTINGS,
        "experiments": experiments, "folds": "results/mlp_baseline/grouped_folds.csv",
        "encoder": encoder_settings,
        "feature_sha256": feature_hashes,
        "python": platform.python_version(), "sklearn": sklearn.__version__,
        "numpy": np.__version__, "pandas": pd.__version__,
        "scipy": package_version("scipy"),
        "development_evaluation": False,
    }, indent=2) + "\n", encoding="utf-8")
    labels = [f"{v}/{f}" for v, f in experiments]
    positions = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(positions - 0.18, common.macro_f1, 0.36, label="Common validation")
    ax.bar(positions + 0.18, summary.macro_f1_mean, 0.36,
           yerr=summary.macro_f1_std, capsize=4, label="Grouped CV mean ± SD")
    ax.set(xticks=positions, xticklabels=labels, ylabel="Two-class macro-F1",
           ylim=(0, 1), title="Logistic Regression with lexical and semantic features")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "macro_f1_comparison.png", dpi=160)
    plt.close(fig)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-root", type=Path, default=ROOT / "artifacts/phase2/features")
    parser.add_argument("--lexical-only", action="store_true", help="Run only the lexical controls.")
    args = parser.parse_args()
    output = ROOT / "artifacts/phase2/member1_lr_lexical_controls" if args.lexical_only else OUTPUT
    run_experiments(args.feature_root, output=output, lexical_only=args.lexical_only)
