"""Checks for the new plan: fixed controls, nested selection and freeze guards."""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import json
import tarfile
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score

from src.member3_handoff import validate_members, install
from src.phase2_mlp import (ModelSpec, CONTROLS, FeatureBank, Member3Experiments,
    optimization_candidates, group_inner_indices, oversample_indices, fit_mlp,
    save_joblib, save_json)
from src.phase2_preprocessing import preprocess_phase2


@pytest.fixture
def config():
    return {'seed': 7, 'max_epochs': 12, 'early_stopping_patience': 2,
        'early_stopping_min_delta': 0.0001, 'hidden_units': [32, 64],
        'alpha': [0.001, 0.01], 'early_stopping': [False, True],
        'include_training_only_oversampling': True,
        'semantic_candidates': [['P1', 'D'], ['P1', 'E'], ['P1', 'F'], ['P0', 'F']]}


@pytest.fixture
def parameters():
    return {'hidden_layer_sizes': (64,), 'activation': 'relu', 'solver': 'adam',
        'alpha': 0.0001, 'learning_rate_init': 0.001, 'batch_size': 16,
        'max_iter': 12, 'early_stopping': False, 'random_state': 7}


@pytest.fixture
def metadata():
    return pd.DataFrame({'question_id': np.repeat([f'q{i}' for i in range(18)], 3),
                         'label': np.tile([0, 1, 1], 18),
                         'validation_fold': np.repeat(np.tile([1, 2, 3], 6), 3)})


def test_required_controls_match_new_plan():
    assert CONTROLS == {'E1': ('P0', 'C'), 'E2': ('P1', 'C'), 'E3': ('P1', 'D'),
                        'E4': ('P1', 'E'), 'E5': ('P1', 'F'), 'E6': ('P0', 'F')}


def test_grid_is_small_predeclared_and_keeps_original(config):
    grid = optimization_candidates(config)
    assert len(grid) == 10
    assert grid[0] == ModelSpec()
    assert len({repr(asdict(s)) for s in grid}) == 10
    over = [s for s in grid if s.oversample]
    assert over == [ModelSpec(oversample=True)]
    assert sum(s.group_stop for s in grid) == 4


def test_inner_split_excludes_outer_questions(metadata):
    outer_fit = np.flatnonzero(metadata.validation_fold.ne(1))
    outer_val = np.flatnonzero(metadata.validation_fold.eq(1))
    fit, stop = group_inner_indices(metadata, outer_fit)
    assert set(fit) | set(stop) == set(outer_fit)
    assert not (set(fit) | set(stop)) & set(outer_val)
    assert not set(metadata.iloc[fit].question_id) & set(metadata.iloc[stop].question_id)
    fit2, stop2 = group_inner_indices(metadata, outer_fit)
    np.testing.assert_array_equal(fit, fit2)
    np.testing.assert_array_equal(stop, stop2)


def test_oversampling_retains_original_indices_and_balances_training():
    y = np.array([0] * 3 + [1] * 10)
    indices = oversample_indices(y)
    assert np.bincount(y[indices]).tolist() == [10, 10]
    assert set(indices) == set(range(len(y)))
    np.testing.assert_array_equal(indices, oversample_indices(y))


def test_fixed_control_matches_original_sklearn_fit(parameters, config):
    rng = np.random.default_rng(7)
    x, y = rng.normal(size=(64, 8)), np.tile([0, 1], 32)
    with pytest.warns(UserWarning):
        expected = MLPClassifier(**parameters).fit(x, y)
    actual, info = fit_mlp(x, y, parameters, ModelSpec(), config)
    for a, b in zip(actual.coefs_, expected.coefs_):
        np.testing.assert_allclose(a, b, rtol=0, atol=0)
    assert info['selected_epoch'] == expected.n_iter_
    assert actual.early_stopping is False


def test_early_stopping_restores_best_epoch(parameters, config):
    rng = np.random.default_rng(23)
    x = rng.normal(size=(80, 7))
    y = (x[:, 0] > 0).astype(int)
    val = rng.normal(size=(24, 7))
    labels = (val[:, 0] < 0).astype(int)
    spec = ModelSpec(hidden_units=32, alpha=0.01, group_stop=True)
    stopped, info = fit_mlp(x, y, parameters, spec, config, stop=(val, labels))
    best, exact = fit_mlp(x, y, parameters, spec, config, exact_epochs=info['selected_epoch'])
    assert stopped.early_stopping is False
    assert exact['epochs_executed'] == info['selected_epoch']
    for a, b in zip(stopped.coefs_, best.coefs_):
        np.testing.assert_allclose(a, b)
    observed = f1_score(labels, stopped.predict(val), average='macro', labels=[0, 1], zero_division=0)
    expected = info['history'][info['selected_epoch'] - 1]['inner_macro_f1']
    assert observed == pytest.approx(expected)
    assert info['epochs_executed'] >= info['selected_epoch']


def test_fixed_epoch_refit_does_not_inspect_scoring_labels(parameters, config):
    x = np.arange(120, dtype=float).reshape(20, 6) / 120
    y = np.tile([0, 1], 10)
    model, info = fit_mlp(x, y, parameters, ModelSpec(group_stop=True), config,
                         stop=('must not be read', object()), exact_epochs=3)
    assert info['selected_epoch'] == info['epochs_executed'] == 3
    assert all('inner_macro_f1' not in row for row in info['history'])


def test_no_implicit_row_split_early_stopping(parameters, config):
    with pytest.raises(ValueError, match='explicit group-disjoint'):
        fit_mlp(np.ones((8, 3)), np.tile([0, 1], 4), parameters,
                ModelSpec(group_stop=True), config)


def test_run_rejects_overlapping_questions_before_training(metadata):
    runner = Member3Experiments.__new__(Member3Experiments)
    runner.meta = metadata
    with pytest.raises(ValueError, match='question IDs overlap'):
        runner.run_model(('P1', 'D'), [0, 1], [2], tag='bad', stage='test')


def test_lexical_builder_is_fitted_only_on_fit_rows():
    bank = FeatureBank.__new__(FeatureBank)
    raw = pd.DataFrame({'question': ['التعليم مفيد', 'التعليم للجميع', 'كلمةخاصةبالتحقق'],
        'span_text': ['فوائد العلم', 'طلب العلم', 'كلمةخاصةبالتحقق'],
        'context': ['نص التعليم', 'نص التعليم', 'سياق خاص'], 'span_type': ['Ayah', 'matn', 'Ayah']})
    # P0 allows the minimal raw columns; P1's source-aware cleaning is checked upstream.
    bank.cleaned = {'P0': preprocess_phase2(raw, 'P0')}
    bank.frozen = {'feature_settings': {'word_max_features': 50, 'context_max_features': 50}}
    bank.cache = {}
    result = bank.matrices(('P0', 'C'), np.array([0, 1]), np.array([2]))
    assert 'كلمةخاصةبالتحقق' not in result['builder'].word_.vocabulary_
    assert result['x'].shape[0] == 2 and result['v'].shape[0] == 1


def test_representation_and_config_selection_only_receive_inner_indices(tmp_path, config):
    runner = Member3Experiments.__new__(Member3Experiments)
    runner.config, runner.out, runner.calls = config, tmp_path, []
    def fake_run(representation, fit, stop, spec=ModelSpec(), **kwargs):
        runner.calls.append((tuple(fit), tuple(stop)))
        return {'key': repr((representation, spec)), 'representation': list(representation),
                'validation_metrics': {'macro_f1': 0.5}, 'spec': asdict(spec)}
    runner.run_model = fake_run
    runner._rows = lambda *args: [{'macro_f1': 0.5}]
    selected = runner.select_inside(np.array([0, 1, 2]), np.array([3, 4]), scope='test')
    assert len(runner.calls) == 14
    assert all(left == (0, 1, 2) and right == (3, 4) for left, right in runner.calls)
    assert selected['spec'] == asdict(ModelSpec())  # baseline is retained in a tie


def test_development_is_blocked_before_freeze(tmp_path):
    runner = Member3Experiments.__new__(Member3Experiments)
    runner.out = tmp_path
    with patch('src.phase2_mlp.load_semantic_split', side_effect=AssertionError('must not load dev')):
        with pytest.raises(ValueError, match='requires enabled'):
            runner.final_development()
        with pytest.raises(FileNotFoundError):
            runner.final_development(enabled=True)


@pytest.mark.parametrize('name', ['/etc/passwd', '../outside', 'member3_handoff/../../outside', 'another_root/file'])
def test_handoff_rejects_unsafe_paths(name):
    member = tarfile.TarInfo(name)
    member.size = 1
    with pytest.raises(ValueError, match='Unsafe'):
        validate_members([member])


def test_handoff_rejects_links():
    member = tarfile.TarInfo('member3_handoff/link')
    member.type = tarfile.SYMTYPE
    member.linkname = '/tmp/elsewhere'
    with pytest.raises(ValueError, match='Unsupported'):
        validate_members([member])


def test_handoff_wrong_hash_is_rejected_before_extraction(tmp_path):
    path = tmp_path / 'bad.tar.gz'
    path.write_bytes(b'not the supplied archive')
    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        install(path, root=tmp_path)
    assert not (tmp_path / 'artifacts').exists()


def test_atomic_artifacts_replace_only_after_complete_write(tmp_path):
    path = tmp_path / 'model.joblib'
    save_joblib(path, {'value': np.arange(5)})
    import joblib
    np.testing.assert_array_equal(joblib.load(path)['value'], np.arange(5))
    assert not path.with_suffix('.joblib.tmp').exists()
    save_json(tmp_path / 'config.json', {'frozen': True})
    assert json.loads((tmp_path / 'config.json').read_text()) == {'frozen': True}
