"""Compare MLP layer sizes and regularization on the original internal split."""

from copy import deepcopy
import json

import pandas as pd
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier

from src.features import FeatureBuilder
from src.prepare_data import ROOT, load_prepared
from src.preprocessing import preprocess_dataframe


def run():
    results = ROOT / "results"
    output = results / "mlp_lexical_optimization"
    output.mkdir(parents=True, exist_ok=True)
    frozen = json.loads((results / "mlp_frozen_config.json").read_text(encoding="utf-8"))
    train = preprocess_dataframe(load_prepared("train"))
    val = preprocess_dataframe(load_prepared("val"))
    if not set(train.question_id).isdisjoint(val.question_id):
        raise ValueError("Training and validation share questions")

    # Every model gets the same columns, learned from train only.
    builder = FeatureBuilder(**frozen["feature_settings"]).fit(train)
    selector = SelectKBest(chi2, k=2000)
    train_x = selector.fit_transform(builder.transform(train, "C"), train.label)
    val_x = selector.transform(builder.transform(val, "C"))

    settings = [
        ("one_layer_64", (64,), 0.01),
        ("one_layer_32", (32,), 0.01),
        ("two_layers_32_16", (32, 16), 0.01),
        ("one_layer_64_stronger_l2", (64,), 0.05),
    ]
    rows = []
    best = None
    best_model = None
    for name, layers, alpha in settings:
        model = MLPClassifier(hidden_layer_sizes=layers, alpha=alpha, batch_size=128, random_state=7)
        for epoch in range(1, 61):
            model.partial_fit(train_x, train.label, classes=[0, 1])
            if epoch % 5:
                continue
            train_f1 = f1_score(train.label, model.predict(train_x), average="macro")
            val_f1 = f1_score(val.label, model.predict(val_x), average="macro")
            row = dict(run=name, layers=list(layers), alpha=alpha, epoch=epoch,
                       train_macro_f1=train_f1, validation_macro_f1=val_f1, gap=train_f1 - val_f1)
            rows.append(row)
            if best is None or val_f1 > best["validation_macro_f1"]:
                best = row
                best_model = deepcopy(model)
        print(f"Finished {name}", flush=True)

    history = pd.DataFrame(rows)
    history.to_csv(output / "capacity_check.csv", index=False)
    finalists = history.loc[history.groupby("run", sort=False).validation_macro_f1.idxmax()]
    finalists.to_csv(output / "capacity_summary.csv", index=False)
    predictions = val[["question_id", "Response_ID", "Annotation_ID"]].assign(
        label=val.label, prediction=best_model.predict(val_x)
    )
    prediction_dir = results / "predictions" / "mlp_lexical_optimization"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(prediction_dir / "capacity_validation_predictions.csv", index=False)
    handoff = dict(best, features="C", feature_selection="chi2", selected_columns=2000,
                   seed=7, batch_size=128, selection_split="original internal validation",
                   assessment="model selection only; reserved development was not used")
    (output / "capacity_selected.json").write_text(json.dumps(handoff, indent=2) + "\n", encoding="utf-8")
    print(finalists.to_string(index=False))


if __name__ == "__main__":
    run()
