"""Refit the frozen configurations on the 4,957-row training pool for the demo.

No tuning happens here. Every setting comes from the saved experiment configs.
Models with a recorded development score are compared with it as a rebuild check.
Usage: python -m demo.build [--only lr svm ...]
"""

import argparse
import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

from demo.registry import MODELS, ROOT, SEMANTIC, recorded_scores
from src.features import FeatureBuilder
from src.prepare_data import KEY, load_config, load_prepared
from src.preprocessing import preprocess_dataframe

BUILDABLE = ["lr", "svm", "mlp", "rf", "nb", "semantic_lr", "e7"]


def _mlp(config, **overrides):
    parameters = {**config, **overrides}
    parameters["hidden_layer_sizes"] = tuple(parameters["hidden_layer_sizes"])
    return MLPClassifier(**parameters)


def _semantic(split, variant, rows):
    folder = ROOT / f"artifacts/phase2/features/{variant}/{split}"
    ids = pd.read_csv(folder / "row_ids.csv", dtype=str)[KEY]
    if not np.array_equal(ids.to_numpy(), rows[KEY].astype(str).to_numpy()):
        raise ValueError(f"Feature rows of {variant}/{split} do not match the prepared data")
    return np.load(folder / "F.npy")


def build(key):
    start = perf_counter()
    train, val, dev = (load_prepared(split) for split in ("train", "val", "dev"))
    pool = pd.concat([train, val], ignore_index=True)
    if len(pool) != 4957 or set(pool.question_id) & set(dev.question_id):
        raise ValueError("Unexpected training pool")
    y = pool.label.to_numpy(dtype=int)
    saved = {}
    if key in SEMANTIC:
        variant = "P1" if key == "semantic_lr" else "P0"
        x = np.concatenate([_semantic("train", variant, train), _semantic("val", variant, val)])
        # The semantic LR study used internal data only, so it gets no development check.
        z = None if key == "semantic_lr" else _semantic("dev", variant, dev)
        if key == "semantic_lr":
            settings = json.loads((ROOT / "results/phase2/member1_semantic_lr/protocol.json").read_text())["settings"]
            model = LogisticRegression(**settings)
        else:
            frozen = json.loads((ROOT / "results/phase2/member3_reference/frozen_config.json").read_text())
            if frozen["representation"] != ["P0", "F"] or frozen["spec"]["oversample"]:
                raise ValueError("Unexpected E7 configuration")
            model = _mlp(frozen["phase1_base_parameters"], hidden_layer_sizes=[frozen["spec"]["hidden_units"]],
                         alpha=frozen["spec"]["alpha"], max_iter=frozen["epoch_budget"])
        saved["variant"] = variant
    else:
        settings = load_config()["features"].copy()
        settings.pop("versions")
        alef, k = False, None
        if key == "nb":
            chosen = json.loads((ROOT / "results/naive_bayes_parameters.json").read_text())["selected"]
            alef, k = chosen["alef"], chosen["k"]
            model = MultinomialNB(alpha=chosen["alpha"], fit_prior=chosen["fit_prior"])
        elif key == "lr":
            model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=7)
        elif key == "svm":
            model = LinearSVC(C=0.1, class_weight="balanced", random_state=7, max_iter=10000)
        elif key == "rf":
            model = RandomForestClassifier(n_estimators=100, max_depth=30, min_samples_leaf=1, max_features="sqrt",
                                           class_weight="balanced", random_state=7, n_jobs=2)
        else:
            model = _mlp(json.loads((ROOT / "results/mlp_frozen_config.json").read_text())["model_parameters"])
        clean = preprocess_dataframe(pool, normalize_alef=alef)
        builder = FeatureBuilder(**settings).fit(clean)
        x = builder.transform(clean, "C")
        z = builder.transform(preprocess_dataframe(dev, normalize_alef=alef), "C")
        selector = None
        if k:
            selector = SelectKBest(chi2, k=k).fit(x, y)
            x, z = selector.transform(x), selector.transform(z)
        saved.update(feature_builder=builder, normalize_alef=alef, selector=selector)
    model.fit(x, y)
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump({**saved, "model": model}, MODELS / f"{key}.joblib", compress=3)
    line = f"{key}: saved in {perf_counter() - start:.0f}s"
    if z is not None:
        rebuilt = f1_score(dev.label.astype(int), model.predict(z), average="macro", labels=[0, 1])
        recorded = recorded_scores()[key]["development"]
        (MODELS / f"{key}.json").write_text(json.dumps({"rebuilt_development_macro_f1": rebuilt}))
        line += f" | development macro-F1 rebuilt {rebuilt:.4f}, recorded {recorded:.4f}"
    print(line, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=BUILDABLE, default=BUILDABLE)
    for name in parser.parse_args().only:
        build(name)
