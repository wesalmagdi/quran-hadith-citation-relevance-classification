"""Reproduce the frozen MLP and majority baseline on the original internal split."""

import json
import platform
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.neural_network import MLPClassifier

from src.baseline import majority_predictions
from src.evaluation import evaluate
from src.features import FeatureBuilder
from src.grouped_splits import OUTPUT_DIR
from src.prepare_data import ROOT, TSV_COLUMNS, load_config, load_prepared
from src.preprocessing import preprocess_dataframe


def run_baselines():
    frozen = json.loads((ROOT / "results" / "mlp_frozen_config.json").read_text(encoding="utf-8"))
    config = load_config()
    if frozen["resampling"] != "none" or frozen["upstream_commit"] != config["data"]["upstream_commit"]:
        raise ValueError("Prepared data or sampling differs from the frozen MLP configuration")
    if frozen["model_parameters"]["early_stopping"]:
        raise ValueError("The original baseline uses no validation-based early stopping")
    train = load_prepared("train")
    validation = load_prepared("val")
    if (len(train), len(validation)) != (3996, 961) or (
        set(train.question_id) & set(validation.question_id)
    ):
        raise ValueError("Unexpected original training and validation partitions")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_reference = OUTPUT_DIR / "train_reference.tsv"
    train[TSV_COLUMNS].to_csv(train_reference, sep="\t", index=False)
    validation_reference = ROOT / "data" / "processed" / "val_reference.tsv"
    prediction_dir = OUTPUT_DIR / "predictions"
    scores = []

    for split, rows, reference in (
        ("train", train, train_reference), ("validation", validation, validation_reference)
    ):
        start = perf_counter()
        predictions = majority_predictions(train.label, len(rows))
        elapsed = perf_counter() - start
        metrics = evaluate(rows, predictions, reference, f"majority_{split}", output_dir=prediction_dir)
        scores.append(dict(model="Majority baseline", split=split, rows=len(rows),
                           feature_fit_seconds=0.0, transform_seconds=0.0, fit_seconds=0.0,
                           predict_seconds=elapsed, **metrics))

    train = preprocess_dataframe(train)
    validation = preprocess_dataframe(validation)
    start = perf_counter()
    builder = FeatureBuilder(**frozen["feature_settings"]).fit(train)
    feature_fit_seconds = perf_counter() - start
    start = perf_counter()
    train_x = builder.transform(train, frozen["feature_version"])
    validation_x = builder.transform(validation, frozen["feature_version"])
    transform_seconds = perf_counter() - start
    parameters = frozen["model_parameters"].copy()
    parameters["hidden_layer_sizes"] = tuple(parameters["hidden_layer_sizes"])
    start = perf_counter()
    model = MLPClassifier(**parameters).fit(train_x, train.label)
    fit_seconds = perf_counter() - start
    for split, rows, matrix, reference in (
        ("train", train, train_x, train_reference),
        ("validation", validation, validation_x, validation_reference),
    ):
        start = perf_counter()
        predictions = model.predict(matrix)
        elapsed = perf_counter() - start
        metrics = evaluate(rows, predictions, reference, f"mlp_{split}", output_dir=prediction_dir)
        scores.append(dict(model="Original MLP", split=split, rows=len(rows), n_features=matrix.shape[1],
                           epochs_run=model.n_iter_, feature_fit_seconds=feature_fit_seconds,
                           transform_seconds=transform_seconds, fit_seconds=fit_seconds,
                           predict_seconds=elapsed, **metrics))

    results = pd.DataFrame(scores)
    results.to_csv(OUTPUT_DIR / "metrics.csv", index=False)
    historical = pd.read_csv(ROOT / "results" / "mlp_validation.csv").set_index("run_id")
    previous = historical.loc[frozen["selected_run_id"]]
    comparison = {
        metric: {"saved": float(previous[metric]), "reproduced": metrics[metric]}
        for metric in ("accuracy", "macro_f1", "official_question_f1")
    }
    run = {
        "frozen_configuration": "results/mlp_frozen_config.json",
        "selected_run_id": frozen["selected_run_id"],
        "seed": parameters["random_state"],
        "environment": {
            "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
        },
        "validation_comparison": comparison,
    }
    (OUTPUT_DIR / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    print(results[["model", "split", "macro_f1", "official_question_f1", "balanced_accuracy"]])


if __name__ == "__main__":
    run_baselines()
