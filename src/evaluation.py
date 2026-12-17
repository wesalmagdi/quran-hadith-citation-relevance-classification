"""Shared binary evaluation for IslamicEval Task 4 (Member 5)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.prepare_data import ROOT, TSV_COLUMNS, KEY, map_label


def _binary(values, name):
    """Reject missing, non-binary, empty or multidimensional labels."""
    arr = np.asarray(values)
    if arr.ndim != 1 or not arr.size or not np.isin(arr, [0, 1]).all():
        raise ValueError(f"{name} must be a non-empty 1D array of binary labels (0/1)")
    return arr.astype(int)


def classification_metrics(y_true, y_pred):
    """Return ordinary metrics using the existing SVM CSV schema."""
    y_true = _binary(y_true, "y_true")
    y_pred = _binary(y_pred, "y_pred")
    if len(y_true) != len(y_pred):
        raise ValueError("Actual and predicted labels must have equal length")
    report = classification_report(y_true, y_pred, labels=[0, 1],
                                   output_dict=True, zero_division=0)
    metrics = {"accuracy": float(accuracy_score(y_true, y_pred)),
               "macro_f1": float(report["macro avg"]["f1-score"])}
    for label in ("0", "1"):
        for metric in ("precision", "recall", "f1-score", "support"):
            metrics[f"{metric}_{label}"] = float(report[label][metric])
    metrics["balanced_accuracy"] = sum(
        metrics[f"recall_{label}"] for label in (0, 1) if metrics[f"support_{label}"]
    ) / len(np.unique(y_true))
    metrics["confusion_matrix"] = json.dumps(
        confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist())
    return metrics


def _check_reference(rows, reference):
    """Check one-to-one annotation identity and binary gold agreement."""
    gold = pd.read_csv(reference, sep="\t", dtype=str, keep_default_na=False)
    if list(gold.columns) != TSV_COLUMNS:
        raise ValueError("Reference TSV has unexpected columns")
    left = rows[KEY].astype(str).copy()
    left["label"] = _binary(rows.label, "rows.label")
    right = gold[KEY].copy()
    right["gold_label"] = gold.relevance_label.map(map_label)
    joined = left.merge(right, on=KEY, how="outer", validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError("Evaluation rows and reference annotation IDs do not match")
    if not joined.label.eq(joined.gold_label).all():
        raise ValueError("Prepared labels disagree with reference labels")
    # Match the reference ordering for scorer compatibility.
    return gold[KEY]


def evaluate(rows, predictions, reference, run_id, *, output_dir=None, scorer_path=None, quiet=False):
    """Compute ordinary and official scores; write scorer artifacts per run.

    Predictions must be in the same positional order as rows. Use a distinct
    run_id per experiment; rerunning it replaces its prediction and score files.
    Reserved dev evaluation requires explicitly attaching its gold labels first.
    """
    predictions = _binary(predictions, "predictions")
    metrics = classification_metrics(rows["label"], predictions)
    reference = Path(reference).resolve()
    scorer = Path(scorer_path or ROOT / "data/raw/task4_scoring.py").resolve()
    if not scorer.is_file():
        raise FileNotFoundError(f"Official scorer not found: {scorer}")
    if not isinstance(run_id, str) or not run_id or run_id in {".", ".."} or any(c in run_id for c in '/\\:'):
        raise ValueError("run_id must be a single directory name")
    order = _check_reference(rows, reference)
    submission = rows[TSV_COLUMNS].copy()
    submission[KEY] = submission[KEY].astype(str)
    submission["relevance_label"] = predictions
    submission = order.merge(submission, on=KEY, validate="one_to_one")[TSV_COLUMNS]
    run_dir = (Path(output_dir or ROOT / "results/predictions") / run_id).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = run_dir / "predictions.tsv"
    score_path = run_dir / "scores.json"
    submission.to_csv(prediction_path, sep="\t", index=False, encoding="utf-8")
    # Never accidentally read a stale score from a previous run.
    score_path.unlink(missing_ok=True)
    command = [sys.executable, str(scorer), "--ref", str(reference),
               "--pred", str(prediction_path), "--output", str(run_dir)]
    if quiet:
        # Optional logging for long CV runs; scoring and defaults stay unchanged.
        with (run_dir / "scorer.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    else:
        subprocess.run(command, check=True)
    official = json.loads(score_path.read_text(encoding="utf-8"))
    score = float(official["Macro-averaged F1"])
    if not np.isfinite(score) or not 0 <= score <= 1:
        raise ValueError(f"Invalid official F1: {score}")
    metrics["official_question_f1"] = score
    return metrics
