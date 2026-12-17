"""Load Member 3's frozen MLP and predict from Member 2's aligned features.

This does not retrain, extract embeddings, tune a threshold or score gold labels.
"""
from pathlib import Path
import argparse
import json

import joblib
import pandas as pd

from src.load_semantic_features import load_semantic_split
from src.member3_handoff import file_hash
from src.prepare_data import ROOT, KEY


def predict_saved(checkpoint, split='dev', feature_root=None):
    checkpoint = Path(checkpoint)
    receipt_path = checkpoint.with_name('selected_model_receipt.json')
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if file_hash(checkpoint) != receipt['model_sha256']:
            raise ValueError('Checkpoint SHA-256 differs from its receipt')
    saved = joblib.load(checkpoint)  # Only load this supplied/your own trusted artifact.
    variant, features = saved['frozen_config']['representation']
    matrix, metadata = load_semantic_split(split, variant, features, feature_root=feature_root)
    if matrix.shape[1] != saved['model'].n_features_in_:
        raise ValueError('Feature dimension differs from the saved MLP input')
    result = metadata[KEY].copy()
    result['prediction'] = saved['model'].predict(matrix)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'artifacts/phase2/member3_reference/selected_model.joblib')
    parser.add_argument('--split', choices=['train', 'val', 'dev'], default='dev')
    parser.add_argument('--output', type=Path, default=ROOT / 'artifacts/phase2/member3_reference/check_predictions.csv')
    parser.add_argument('--expected', type=Path, help='Optional recorded ID/prediction CSV for exact checkpoint verification')
    args = parser.parse_args()
    predictions = predict_saved(args.checkpoint, args.split)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)
    print(f'Saved {len(predictions)} ID-aligned predictions to {args.output}')
    if args.expected:
        recorded = pd.read_csv(args.expected, dtype=str)
        pd.testing.assert_frame_equal(predictions.astype(str).reset_index(drop=True),
                                      recorded[predictions.columns].astype(str).reset_index(drop=True))
        print('Exact match with all recorded IDs and predictions.')
    print('No training, feature regeneration, threshold tuning or gold scoring was performed.')


if __name__ == '__main__':
    main()
