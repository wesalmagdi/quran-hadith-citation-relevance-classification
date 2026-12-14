"""Refit and save the MLP selected on the original validation split."""

import json
import platform

import joblib
import pandas as pd
import sklearn
from sklearn.neural_network import MLPClassifier

from src.evaluation import evaluate
from src.features import FeatureBuilder
from src.prepare_data import ROOT, load_prepared
from src.preprocessing import preprocess_dataframe


def run():
    results = ROOT / "results"
    config = json.loads((results / "mlp_frozen_config.json").read_text(encoding="utf-8"))
    comparison = pd.read_csv(results / "mlp_lexical_optimization" / "validation.csv")
    winner = comparison.loc[comparison.val_macro_f1.idxmax()]
    if winner.run_id != config["selected_run_id"]:
        raise ValueError("The frozen configuration differs from the validation winner")

    pool = pd.concat([load_prepared("train"), load_prepared("val")], ignore_index=True)
    pool = preprocess_dataframe(pool)
    if (len(pool), pool.question_id.nunique()) != (4957, 387):
        raise ValueError("Unexpected size of the refit pool")

    version = config["feature_version"]
    builder = FeatureBuilder(**config["feature_settings"]).fit(pool)
    parameters = config["model_parameters"].copy()
    parameters["hidden_layer_sizes"] = tuple(parameters["hidden_layer_sizes"])
    model = MLPClassifier(**parameters)
    model.fit(builder.transform(pool, version), pool.label)

    output = results / "predictions" / "final_mlp"
    output.mkdir(parents=True, exist_ok=True)
    artifact = output / "model.joblib"
    joblib.dump({"feature_builder": builder, "feature_version": version, "model": model},
                artifact, compress=3)

    # Score the saved model after selection and refitting are complete.
    saved = joblib.load(artifact)
    dev = preprocess_dataframe(load_prepared("dev"))
    if len(dev) != 282 or not set(pool.question_id).isdisjoint(dev.question_id):
        raise ValueError("Unexpected reserved development partition")
    features = saved["feature_builder"].transform(dev, saved["feature_version"])
    predictions = saved["model"].predict(features)
    metrics = evaluate(dev, predictions, ROOT / "data/raw/dev_task_4.tsv",
                       "development", output_dir=output)
    record = {
        "selected_run_id": winner.run_id,
        "selection_metric": "internal validation macro-F1",
        "validation_macro_f1": float(winner.val_macro_f1),
        "configuration": "results/mlp_frozen_config.json",
        "artifact": artifact.relative_to(ROOT).as_posix(),
        "train_rows": len(pool),
        "development_rows": len(dev),
        "epochs_run": int(model.n_iter_),
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "development_metrics": metrics,
    }
    (results / "mlp_baseline" / "final_model.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved {artifact}")
    print(f"Development macro-F1: {metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    run()
