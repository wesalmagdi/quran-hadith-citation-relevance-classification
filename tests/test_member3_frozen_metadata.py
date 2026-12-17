"""Metadata-only schema correction must preserve valid saved-model receipts."""
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from src.member3_handoff import file_hash
from src.phase2_mlp import Member3Experiments, frozen_config_hash, stable_hash


ROOT = Path(__file__).resolve().parents[1]


def example_configs():
    old = {'identity': 'same-trained-study', 'parameters': {
        'hidden_layer_sizes': [64], 'alpha': 0.0001},
        'spec': {'hidden_units': 32, 'alpha': 0.01},
        'development_used_for_selection': False}
    new = deepcopy(old)
    new['phase1_base_parameters'] = new.pop('parameters')
    return old, new


def test_field_rename_preserves_legacy_receipt_and_does_not_mutate_config():
    old, new = example_configs()
    before = deepcopy(new)
    assert frozen_config_hash(old) == frozen_config_hash(new) == stable_hash(old)
    assert new == before


@pytest.mark.parametrize('block,key,value', [
    ('spec', 'alpha', 0.1),
    ('spec', 'hidden_units', 64),
    ('phase1_base_parameters', 'alpha', 0.001),
])
def test_parameter_changes_still_change_integrity_hash(block, key, value):
    old, new = example_configs()
    new[block][key] = value
    assert frozen_config_hash(new) != stable_hash(old)


def test_duplicate_baseline_fields_are_rejected():
    old, new = example_configs()
    new['parameters'] = old['parameters']
    with pytest.raises(ValueError, match='both legacy and renamed'):
        frozen_config_hash(new)


def test_committed_config_separates_phase1_defaults_from_selected_model():
    folder = ROOT / 'results/phase2/member3_reference'
    config = json.loads((folder / 'frozen_config.json').read_text())
    receipt = json.loads((folder / 'development_receipt.json').read_text())
    assert 'parameters' not in config
    assert config['phase1_base_parameters']['hidden_layer_sizes'] == [64]
    assert config['phase1_base_parameters']['alpha'] == 0.0001
    assert config['spec']['hidden_units'] == 32
    assert config['spec']['alpha'] == 0.01
    assert frozen_config_hash(config) == receipt['frozen_sha256']


def test_existing_development_result_reuses_old_receipt_after_rename(tmp_path):
    old, new = example_configs()
    output = tmp_path / 'results'
    artifacts = tmp_path / 'artifacts'
    output.mkdir()
    artifacts.mkdir()
    checkpoint = artifacts / 'selected_model.joblib'
    checkpoint.write_bytes(b'original model bytes are not rewritten or loaded')
    receipt = {'frozen_sha256': stable_hash(old), 'model_sha256': file_hash(checkpoint)}
    (output / 'frozen_config.json').write_text(json.dumps(new))
    (artifacts / 'selected_model_receipt.json').write_text(json.dumps(receipt))
    (output / 'development_receipt.json').write_text(json.dumps(receipt))
    pd.DataFrame([{'experiment': 'E7', 'macro_f1': 0.639007}]).to_csv(
        output / 'development_metrics.csv', index=False)
    runner = Member3Experiments.__new__(Member3Experiments)
    runner.out, runner.artifacts, runner.identity = output, artifacts, new['identity']
    with patch('src.phase2_mlp.load_semantic_split', side_effect=AssertionError('Do not load development')):
        with patch('src.phase2_mlp.joblib.load', side_effect=AssertionError('Do not load/retrain model')):
            result = runner.final_development(enabled=True)
    assert result.iloc[0].macro_f1 == pytest.approx(0.639007)
    assert checkpoint.read_bytes() == b'original model bytes are not rewritten or loaded'
