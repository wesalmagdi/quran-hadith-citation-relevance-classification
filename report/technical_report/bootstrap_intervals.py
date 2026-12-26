"""95% bootstrap intervals for development macro-F1, resampling whole questions.

Uses saved predictions only. The Phase 1 Logistic Regression comes from the demo rebuild,
which reproduces its recorded score. Run from the repository root:
    python -m demo.build --only lr
    python report/technical_report/bootstrap_intervals.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.prepare_data import KEY, load_prepared  # noqa: E402
from src.preprocessing import preprocess_dataframe  # noqa: E402

DRAWS, SEED = 10000, 7


def macro_f1(cells):
    """cells: (..., 4) counts ordered as true/predicted 00, 01, 10, 11."""
    tn, fp, fn, tp = np.moveaxis(cells, -1, 0)
    return (2 * tn / np.maximum(2 * tn + fp + fn, 1) + 2 * tp / np.maximum(2 * tp + fp + fn, 1)) / 2


def main():
    dev = load_prepared("dev")
    dev[KEY] = dev[KEY].astype(str)
    saved = joblib.load(ROOT / "artifacts/phase2/demo/lr.joblib")
    dev["LR"] = saved["model"].predict(saved["feature_builder"].transform(preprocess_dataframe(dev), "C"))
    paired = pd.read_csv(ROOT / "results/phase2/comparison/paired_predictions.csv", dtype={k: str for k in KEY})
    rows = paired.merge(dev[KEY + ["LR"]], on=KEY, validate="one_to_one")
    if len(rows) != 282:
        raise ValueError("Predictions do not align with the development rows")
    names = ["LR", "E1", "E7", "E8", "E9"]
    question = pd.factorize(rows.question_id)[0]
    counts = np.zeros((question.max() + 1, len(names), 4))
    for j, name in enumerate(names):
        np.add.at(counts, (question, j, 2 * rows.label.to_numpy(int) + rows[name].to_numpy(int)), 1)
    draws = np.random.default_rng(SEED).integers(0, len(counts), (DRAWS, len(counts)))
    boot = np.stack([macro_f1(counts[d].sum(0)) for d in draws])
    point = macro_f1(counts.sum(0))
    out = [(n, point[j], *np.percentile(boot[:, j], [2.5, 97.5])) for j, n in enumerate(names)]
    best = names.index("E9")
    for j, n in enumerate(names[:-1]):
        gap = boot[:, best] - boot[:, j]
        out.append((f"E9 minus {n}", point[best] - point[j], *np.percentile(gap, [2.5, 97.5])))
    table = pd.DataFrame(out, columns=["system", "macro_f1", "low", "high"])
    table.to_csv(Path(__file__).with_name("bootstrap_intervals.csv"), index=False, float_format="%.6f")
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
