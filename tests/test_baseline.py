
    
  
"""Baseline tests; no downloaded dataset needed."""
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.baseline import majority_predictions, run_baseline, run_final_baseline, main
from src.evaluation import classification_metrics


def test_predictions():
    np.testing.assert_array_equal(majority_predictions([1, 0, 1], 4), [1]*4)


@pytest.mark.parametrize('labels', [[0, 0, 1], [0, 1], [], [1, 2], [[1, 1]]])
def test_invalid_training_labels(labels):
    with pytest.raises(ValueError):
        majority_predictions(labels, 2)


@pytest.mark.parametrize('size', [0, -1, 1.5])
def test_invalid_size(size):
    with pytest.raises(ValueError):
        majority_predictions([1, 1, 0], size)


def test_run_baseline(tmp_path):
    train = pd.DataFrame({'label': [1, 1, 0]})
    val = pd.DataFrame({'label': [0, 1]})
    def score(**kwargs):
        assert kwargs['rows'] is val
        np.testing.assert_array_equal(kwargs['predictions'], [1, 1])
        assert kwargs['reference'] == tmp_path / 'data/processed/val_reference.tsv'
        return {**classification_metrics(val.label, kwargs['predictions']),
                'official_question_f1': .75}
    with patch('src.baseline.load_prepared', side_effect=[train, val]) as load, \
         patch('src.baseline.load_config', return_value={'seed': 7}), \
         patch('src.baseline.evaluate', side_effect=score):
        result = run_baseline(root=tmp_path)
    assert [call.args for call in load.call_args_list] == [('train',), ('val',)]
    saved = pd.read_csv(tmp_path / 'results/baseline_validation.csv')
    assert len(saved) == 1
    assert saved.loc[0, 'n_features'] == 0
    assert result['macro_f1'] == pytest.approx(1/3)
    assert saved.loc[0, 'official_question_f1'] == .75


def final_splits():
    return [pd.DataFrame({"question_id": [name]*size,
                          "label": [0] + [1]*(size-1)})
            for name, size in [("train", 3996), ("val", 961), ("dev", 282)]]


def test_final_baseline(tmp_path):
    train, val, dev = final_splits()
    existing = tmp_path / "results/baseline_validation.csv"
    existing.parent.mkdir()
    existing.write_text("original validation results")
    def score(**kwargs):
        assert kwargs["rows"] is dev
        np.testing.assert_array_equal(kwargs["predictions"], np.ones(282))
        assert kwargs["reference"] == tmp_path / "data/raw/dev_task_4.tsv"
        assert kwargs["run_id"] == "majority_baseline_final_dev"
        return {**classification_metrics(dev.label, kwargs["predictions"]),
                "official_question_f1": .75}
    with patch("src.baseline.load_prepared", side_effect=[train, val, dev]) as load, \
         patch("src.baseline.load_config", return_value={"seed": 7, "data": {"raw_dir": "data/raw"}}), \
         patch("src.baseline.evaluate", side_effect=score):
        result = run_final_baseline(root=tmp_path)
    assert [c.args for c in load.call_args_list] == [("train",), ("val",), ("dev",)]
    assert result["train_rows"] == 4957 and result["dev_rows"] == 282
    assert result["split"] == "dev"
    assert result["accuracy"] == pytest.approx(281/282)
    saved = pd.read_csv(tmp_path / "results/baseline_final.csv")
    assert len(saved) == 1 and saved.loc[0, "official_question_f1"] == .75
    assert existing.read_text() == "original validation results"


@pytest.mark.parametrize("problem", ["size", "train_val_overlap", "dev_overlap"])
def test_final_rejects_bad_splits(tmp_path, problem):
    train, val, dev = final_splits()
    if problem == "size":
        dev = dev.iloc[:-1]
    elif problem == "train_val_overlap":
        val["question_id"] = "train"
    else:
        dev["question_id"] = "val"
    with patch("src.baseline.load_prepared", side_effect=[train, val, dev]), \
         patch("src.baseline.evaluate") as score:
        with pytest.raises(ValueError):
            run_final_baseline(root=tmp_path)
        score.assert_not_called()


@pytest.mark.parametrize("args, final", [([], False), (["--final-dev"], True)])
def test_cli_dispatch(args, final):
    with patch("sys.argv", ["baseline.py", *args]), \
         patch("src.baseline.run_baseline") as validation, \
         patch("src.baseline.run_final_baseline") as development:
        main()
    assert development.call_count == int(final)
    assert validation.call_count == int(not final)

