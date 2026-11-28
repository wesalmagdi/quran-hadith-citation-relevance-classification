"""Baseline tests; no downloaded dataset needed."""
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.baseline import majority_predictions, run_baseline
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
