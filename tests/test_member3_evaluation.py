"""The optional quiet scorer keeps Member 1's evaluation semantics intact."""
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.evaluation import evaluate
from src.prepare_data import TSV_COLUMNS


def test_quiet_mode_records_actual_scorer_log(tmp_path):
    rows = pd.DataFrame([['q1', 'r1', 'a1', 'Ayah', 'نص', '1'],
                         ['q2', 'r2', 'a2', 'matn', 'نص آخر', '0']], columns=TSV_COLUMNS)
    rows['label'] = [1, 0]
    reference = tmp_path / 'gold.tsv'
    rows[TSV_COLUMNS].to_csv(reference, sep='\t', index=False)
    scorer = tmp_path / 'task4_scoring.py'
    scorer.write_text('# interface fixture')
    def fake_run(args, check, stdout, stderr):
        assert check
        stdout.write('Official scorer output is logged here.\n')
        folder = Path(args[args.index('--output') + 1])
        (folder / 'scores.json').write_text(json.dumps({'Macro-averaged F1': 1.0}))
    with patch('src.evaluation.subprocess.run', side_effect=fake_run):
        metrics = evaluate(rows, [1, 0], reference, 'quiet', output_dir=tmp_path,
                           scorer_path=scorer, quiet=True)
    assert metrics['macro_f1'] == metrics['official_question_f1'] == 1
    assert 'Official scorer output' in (tmp_path / 'quiet/scorer.log').read_text()
