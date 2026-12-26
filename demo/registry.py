"""The models offered by the demo, with the scores recorded in the repository."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "artifacts/phase2/demo"
SAVED_MLP = ROOT / "results/predictions/final_mlp/model.joblib"
CHECKPOINTS = {
    "arabert": ROOT / "artifacts/phase2/arabert/final",
    "arat5": ROOT / "artifacts/phase2/arat5/final",
}

# id, name, group, one-line description
CATALOG = [
    ("lr", "Logistic Regression", "Phase 1: word features", "TF-IDF, word overlap and context. Best Phase 1 model."),
    ("svm", "Linear SVM", "Phase 1: word features", "Same word features, with a maximum-margin classifier."),
    ("mlp", "MLP", "Phase 1: word features", "One hidden layer with 64 units."),
    ("rf", "Random Forest", "Phase 1: word features", "100 decision trees."),
    ("nb", "Naive Bayes", "Phase 1: word features", "2,000 selected word features."),
    ("semantic_lr", "Semantic Logistic Regression", "Phase 2: E5 meaning features", "Multilingual E5 vectors with context (P1/F)."),
    ("e7", "Tuned MLP (E7)", "Phase 2: E5 meaning features", "E5 vectors with context (P0/F), 32 hidden units."),
    ("arabert", "AraBERT", "Phase 2: fine-tuned Transformers", "Best development model."),
    ("arat5", "AraT5v2", "Phase 2: fine-tuned Transformers", "Compares the likelihood of writing 0 or 1."),
]
SEMANTIC = {"semantic_lr", "e7"}


def _scores(path, key):
    with open(ROOT / path, encoding="utf-8", newline="") as handle:
        return {row[key]: row for row in csv.DictReader(handle)}


def recorded_scores():
    """Validation and development macro-F1 exactly as saved by the experiments."""
    val1 = _scores("results/comparison/selected_validation.csv", "approach")
    dev1 = _scores("results/comparison/final_development.csv", "approach")
    val2 = _scores("results/phase2/comparison/common_validation_comparison.csv", "experiment")
    dev2 = _scores("results/phase2/comparison/development_comparison.csv", "experiment")
    semantic = _scores("results/phase2/member1_semantic_lr/common_validation.csv", "run_id")
    names = {"lr": "logistic_regression", "svm": "linear_svm", "mlp": "mlp", "rf": "random_forest", "nb": "naive_bayes"}
    scores = {key: (val1[name], dev1[name]) for key, name in names.items()}
    scores.update({key: (val2[name], dev2[name]) for key, name in {"e7": "E7", "arabert": "E9", "arat5": "E8"}.items()})
    scores["semantic_lr"] = (semantic["common_P1_F"], None)
    return {key: {"validation": float(val["macro_f1"]), "development": float(dev["macro_f1"]) if dev else None}
            for key, (val, dev) in scores.items()}


def unavailable_reason(key):
    """None when the model can run here, otherwise what is missing."""
    if key in CHECKPOINTS:
        folder = CHECKPOINTS[key]
        if not (folder / "config.json").exists():
            owner = "Rana (Member 5)" if key == "arabert" else "Rama (Member 4)"
            return f"Checkpoint not on this computer. Get it from {owner} and copy it to {folder.relative_to(ROOT).as_posix()}."
        if key == "arabert":
            from importlib.util import find_spec
            if find_spec("arabert") is None:
                return "Install the preprocessing package first: pip install arabert==1.0.1"
        return None
    path = SAVED_MLP if key == "mlp" and SAVED_MLP.exists() else MODELS / f"{key}.joblib"
    return None if path.exists() else f"Not built yet. Run: python -m demo.build --only {key}"
