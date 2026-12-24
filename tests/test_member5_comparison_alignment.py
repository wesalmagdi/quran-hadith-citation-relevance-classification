
import pandas as pd
import pytest

from src.member5_comparison import align


def make_gold():
    return pd.DataFrame({
        "question_id": ["Q1", "Q1", "Q1"],
        "Response_ID": ["R1", "R1", "R1"],
        "Annotation_ID": ["1", "2", "10"]
    })


def test_numeric_annotation_order(tmp_path):
    gold = make_gold()

    predictions = gold.copy()
    predictions["prediction"] = [0, 1, 0]

    predictions = predictions.sort_values(
        "Annotation_ID"
    )

    path = tmp_path / "predictions.csv"
    predictions.to_csv(path, index=False)

    result = align(gold, path)

    assert result.tolist() == [0, 1, 0]


def test_shuffled_predictions(tmp_path):
    gold = make_gold()

    predictions = gold.copy()
    predictions["prediction"] = [0, 1, 1]

    predictions = predictions.iloc[[2, 0, 1]]

    path = tmp_path / "predictions.csv"
    predictions.to_csv(path, index=False)

    assert align(gold, path).tolist() == [0, 1, 1]


def test_missing_prediction(tmp_path):
    gold = make_gold()

    predictions = gold.iloc[:2].copy()
    predictions["prediction"] = [0, 1]

    path = tmp_path / "predictions.csv"
    predictions.to_csv(path, index=False)

    with pytest.raises(ValueError):
        align(gold, path)


def test_extra_prediction(tmp_path):
    gold = make_gold()

    predictions = gold.copy()
    predictions["prediction"] = [0, 1, 0]

    extra = predictions.iloc[[0]].copy()
    extra["Annotation_ID"] = "99"

    predictions = pd.concat(
        [predictions, extra],
        ignore_index=True
    )

    path = tmp_path / "predictions.csv"
    predictions.to_csv(path, index=False)

    with pytest.raises(ValueError):
        align(gold, path)


def test_duplicate_prediction(tmp_path):
    gold = make_gold()

    predictions = gold.copy()
    predictions["prediction"] = [0, 1, 0]

    predictions = pd.concat(
        [predictions, predictions.iloc[[0]]],
        ignore_index=True
    )

    path = tmp_path / "predictions.csv"
    predictions.to_csv(path, index=False)

    with pytest.raises(ValueError):
        align(gold, path)
