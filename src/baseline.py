"""Run the always-relevant validation baseline: python -m src.baseline."""
from time import perf_counter

import numpy as np
import pandas as pd

from src.evaluation import evaluate
from src.prepare_data import ROOT, load_config, load_prepared


def majority_predictions(train_labels, n_samples):
    """Verify that class 1 is the strict training majority, then predict 1."""
    labels = np.asarray(train_labels)
    if labels.ndim != 1 or not labels.size or not np.isin(labels, [0, 1]).all():
        raise ValueError("Training labels must be a non-empty binary vector")
    if np.count_nonzero(labels == 1) <= np.count_nonzero(labels == 0):
        raise ValueError("Class 1 is not the strict training majority; check the split")
    if not isinstance(n_samples, (int, np.integer)) or n_samples <= 0:
        raise ValueError("n_samples must be a positive integer")
    return np.ones(n_samples, dtype=int)


def run_baseline(*, root=ROOT):
    """Evaluate only internal validation and save one SVM-compatible CSV row."""
    train = load_prepared("train")
    val = load_prepared("val")
    seed = load_config()["seed"]
    run_id = "majority_baseline_val"
    start = perf_counter()
    predictions = majority_predictions(train["label"], len(val))
    predict_seconds = perf_counter() - start
    metrics = evaluate(
        rows=val,
        predictions=predictions,
        reference=root / "data/processed/val_reference.tsv",
        run_id=run_id,
        output_dir=root / "results/predictions",
    )
    result = {
        "run_id": run_id, "model": "Majority baseline", "stage": "initial",
        "feature_version": "none", "C": None, "class_weight": "none",
        "seed": seed, "split_id": f"grouped-seed-{seed}", "n_features": 0,
        "train_rows": len(train), "validation_rows": len(val),
        "feature_fit_seconds": 0.0, "transform_seconds": 0.0,
        "fit_seconds": 0.0, "predict_seconds": predict_seconds,
        **metrics,
    }
    # Preserve the existing SVM CSV field ordering.
    result = {k: result[k] for k in (
        "run_id", "model", "stage", "feature_version", "C", "class_weight",
        "seed", "split_id", "n_features", "train_rows", "validation_rows",
        "feature_fit_seconds", "transform_seconds", "fit_seconds", "predict_seconds",
        "accuracy", "macro_f1", "official_question_f1", "precision_0", "recall_0",
        "f1-score_0", "support_0", "precision_1", "recall_1", "f1-score_1",
        "support_1", "confusion_matrix",
    )}
    path = root / "results/baseline_validation.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([result]).to_csv(path, index=False)
    print("Training label counts:", train["label"].value_counts().to_dict())
    print(f"Accuracy: {metrics['accuracy']:.6f}")
    print(f"Macro-F1: {metrics['macro_f1']:.6f}")
    print(f"Official question F1: {metrics['official_question_f1']:.6f}")
    print(f"Saved: {path}")
    return result


if __name__ == "__main__":
    run_baseline()
