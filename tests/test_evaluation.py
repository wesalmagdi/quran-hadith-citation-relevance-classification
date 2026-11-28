"""Tests for Member 5 evaluation; no downloaded dataset required."""
import json
import sys
from unittest.mock import patch

import pandas as pd
import pytest

from src.evaluation import classification_metrics, evaluate
from src.prepare_data import TSV_COLUMNS


def test_perfect_predictions():
    m = classification_metrics([0, 1], [0, 1])
    assert m['accuracy'] == m['macro_f1'] == 1
    assert json.loads(m['confusion_matrix']) == [[1, 0], [0, 1]]


def test_majority_baseline():
    m = classification_metrics([0]*149 + [1]*812, [1]*961)
    assert m['accuracy'] == pytest.approx(812/961)
    assert m['macro_f1'] == pytest.approx(812/(812+961))
    assert m['f1-score_0'] == 0
    assert json.loads(m['confusion_matrix']) == [[0, 149], [0, 812]]


def test_missing_class():
    m = classification_metrics([1, 1], [1, 1])
    assert m['macro_f1'] == .5
    assert m['support_0'] == 0


@pytest.mark.parametrize('truth,pred', [([], []), ([0], [1, 0]), ([2], [1]), ([0], [2]), ([0], [float('nan')]), ([[0]], [0])])
def test_invalid_labels(truth, pred):
    with pytest.raises(ValueError):
        classification_metrics(truth, pred)


@pytest.fixture
def example(tmp_path):
    rows = pd.DataFrame([['q1','r1','a1','Ayah','نص','2'],
                         ['q2','r2','a2','matn','نص آخر','0']], columns=TSV_COLUMNS)
    rows['label'] = [1, 0]
    ref = tmp_path / 'reference.tsv'
    rows[TSV_COLUMNS].iloc[::-1].to_csv(ref, sep='\t', index=False)
    scorer = tmp_path / 'task4_scoring.py'
    scorer.write_text('# placeholder', encoding='utf-8')
    return rows, ref, scorer


def test_official_interface(example, tmp_path):
    rows, ref, scorer = example
    def fake_run(args, check):
        assert args[0] == sys.executable and check
        pred = pd.read_csv(args[args.index('--pred')+1], sep='\t')
        assert list(pred.columns) == TSV_COLUMNS
        assert pred.relevance_label.tolist() == [0, 1]
        assert pred.question_id.tolist() == ['q2','q1']
        from pathlib import Path
        (Path(args[args.index('--output')+1]) / 'scores.json').write_text(json.dumps({'Macro-averaged F1': .75}))
    with patch('src.evaluation.subprocess.run', side_effect=fake_run):
        m = evaluate(rows, [1,0], ref, 'example', output_dir=tmp_path, scorer_path=scorer)
    assert m['macro_f1'] == 1 and m['official_question_f1'] == .75
    assert rows.relevance_label.tolist() == ['2','0']


def test_reference_mismatch(example, tmp_path):
    rows, ref, scorer = example
    rows.loc[0,'label'] = 0
    with pytest.raises(ValueError, match='disagree'):
        evaluate(rows, [1,0], ref, 'example', output_dir=tmp_path, scorer_path=scorer)


def test_missing_scorer(example, tmp_path):
    rows, ref, _ = example
    with pytest.raises(FileNotFoundError):
        evaluate(rows, [1,0], ref, 'example', output_dir=tmp_path, scorer_path=tmp_path/'missing.py')
