"""Verify the new stopping rule, one-factor controls and development isolation."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from src.member3_followup import FollowupExperiments, fit_followup, followup_candidates
from src.phase2_mlp import ModelSpec, fit_mlp


@pytest.fixture
def setup():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(40, 6))
    y = np.tile([0, 1], 20)
    val = rng.normal(size=(20, 6))
    labels = np.tile([0, 1], 10)
    config = {'seed': 7, 'max_epochs': 30, 'early_stopping_min_epochs': 8,
              'early_stopping_patience': 3, 'early_stopping_min_delta': 0.0001,
              'stronger_alpha': [0.1, 1.0]}
    parameters = {'activation': 'relu', 'solver': 'adam', 'batch_size': 16,
                  'learning_rate_init': 0.001, 'random_state': 7}
    return x, y, val, labels, config, parameters


def test_followup_changes_one_factor_then_combinations(setup):
    config = setup[-2]
    base = ModelSpec(hidden_units=32, alpha=0.01)
    trials = dict(followup_candidates(base, config))
    assert trials == {'U0': base, 'U1': replace(base, alpha=0.1),
        'U2': replace(base, alpha=1), 'U3': replace(base, group_stop=True),
        'U4': replace(base, alpha=0.1, group_stop=True),
        'U5': replace(base, alpha=1, group_stop=True)}
    assert all(s.hidden_units == 32 and s.oversample is False for s in trials.values())


def test_stopping_cannot_stop_during_initial_training_period(setup):
    x, y, v, labels, config, parameters = setup
    with patch('src.member3_followup.f1_score', return_value=0.4):
        model, info = fit_followup(x, y, parameters, ModelSpec(hidden_units=32, group_stop=True),
                                   config, stop=(v, labels))
    assert info['epochs_executed'] == 11  # 8 initial epochs, then 3 without improvement
    assert info['selected_epoch'] == 1
    assert [r['patience_count'] for r in info['history'][:8]] == [0] * 8
    assert model.early_stopping is False


def test_best_checkpoint_is_preserved_even_before_minimum_epoch(setup):
    x, y, v, labels, config, parameters = setup
    spec = ModelSpec(hidden_units=32, alpha=0.1, group_stop=True)
    with patch('src.member3_followup.f1_score', return_value=0.4):
        actual, info = fit_followup(x, y, parameters, spec, config, stop=(v, labels))
    expected, _ = fit_mlp(x, y, parameters, spec, config, exact_epochs=1)
    assert info['selected_epoch'] == 1 and info['epochs_executed'] == 11
    for a, b in zip(actual.coefs_, expected.coefs_):
        np.testing.assert_allclose(a, b, rtol=0, atol=0)


def test_improvement_after_initial_training_resets_patience(setup):
    x, y, v, labels, config, parameters = setup
    scores = [0.4] * 9 + [0.6] * 4
    with patch('src.member3_followup.f1_score', side_effect=scores):
        _, info = fit_followup(x, y, parameters, ModelSpec(hidden_units=32, group_stop=True),
                               config, stop=(v, labels))
    assert info['selected_epoch'] == 10
    assert info['epochs_executed'] == 13


def test_exact_refit_does_not_inspect_validation_labels(setup):
    x, y, _, _, config, parameters = setup
    with patch('src.member3_followup.f1_score', side_effect=AssertionError('Must not score')):
        _, info = fit_followup(x, y, parameters, ModelSpec(group_stop=True), config,
                               stop=object(), exact_epochs=3)
    assert info['selected_epoch'] == info['epochs_executed'] == 3


def test_non_stopping_control_keeps_original_fitting_behavior(setup):
    x, y, _, _, config, parameters = setup
    spec = ModelSpec(hidden_units=32, alpha=0.1)
    actual, _ = fit_followup(x, y, parameters, spec, config)
    expected, _ = fit_mlp(x, y, parameters, spec, config)
    for a, b in zip(actual.coefs_, expected.coefs_):
        np.testing.assert_allclose(a, b, rtol=0, atol=0)


def test_followup_development_is_unconditionally_blocked():
    runner = FollowupExperiments.__new__(FollowupExperiments)
    with pytest.raises(ValueError, match='no development-scoring stage'):
        runner.final_development(enabled=True)


@pytest.mark.parametrize('minimum,patience', [(-1, 3), (31, 3), (8, 0)])
def test_invalid_stopping_schedule_is_rejected(setup, minimum, patience):
    x, y, v, labels, config, parameters = setup
    config = dict(config, early_stopping_min_epochs=minimum, early_stopping_patience=patience)
    with pytest.raises(ValueError, match='Invalid minimum'):
        fit_followup(x, y, parameters, ModelSpec(group_stop=True), config, stop=(v, labels))
