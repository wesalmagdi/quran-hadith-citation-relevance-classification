"""Verify and install Member 2's completed handoff; never regenerate embeddings."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tarfile
import tempfile

import numpy as np
import pandas as pd

from src.prepare_data import ROOT, KEY

EXPECTED_ARCHIVE_SHA256 = '663d73942c7043d0503864ada74c310846f0b9d3b827092171c396d35e0355b2'
SOURCE_COMMIT = 'f600a215adf5b9f047175d2f9bc4ea24de95270d'


def file_hash(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def validate_members(members):
    for member in members:
        path = Path(member.name)
        if path.is_absolute() or '..' in path.parts or not path.parts or path.parts[0] != 'member3_handoff':
            raise ValueError(f'Unsafe archive path: {member.name}')
        if not (member.isfile() or member.isdir()):
            raise ValueError(f'Unsupported archive entry: {member.name}')


def validate_compatibility(extracted, root=ROOT):
    extracted, root = Path(extracted), Path(root)
    if (extracted / 'source_commit.txt').read_text().strip() != SOURCE_COMMIT:
        raise ValueError('Unexpected Member 2 source commit')
    supplied = json.loads((extracted / 'phase2.json').read_text())
    current = json.loads((root / 'configs/phase2.json').read_text())
    if supplied != current:
        raise ValueError('Handoff E5 configuration differs from the current repository')
    left = pd.read_csv(extracted / 'grouped_folds.csv', dtype={k: str for k in KEY})
    right = pd.read_csv(root / 'results/mlp_baseline/grouped_folds.csv', dtype={k: str for k in KEY})
    pd.testing.assert_frame_equal(left, right, check_dtype=False)
    if len(left) != 4957 or not left.groupby('question_id').validation_fold.nunique().eq(1).all():
        raise ValueError('Frozen folds are incomplete or leak question groups')
    return supplied


def install(archive, root=ROOT):
    root, archive = Path(root).resolve(), Path(archive).resolve()
    actual = file_hash(archive)
    if actual != EXPECTED_ARCHIVE_SHA256:
        raise ValueError(f'Handoff SHA-256 mismatch. Expected {EXPECTED_ARCHIVE_SHA256}, got {actual}')
    parent = root / 'artifacts/phase2'
    parent.mkdir(parents=True, exist_ok=True)
    target = parent / 'features'
    metadata = parent / 'member2_handoff'
    if target.exists():
        if not metadata.is_dir():
            raise FileExistsError('Features already exist without this installer receipt. Keep them and use --validate instead, or move them aside first.')
        validate_compatibility(metadata, root)
        receipt = json.loads((metadata / 'installation.json').read_text())
        if receipt['archive_sha256'] != actual:
            raise ValueError('Installed features belong to another archive')
        print('Matching handoff already installed; files preserved.')
        return target
    with tempfile.TemporaryDirectory(prefix='member3_install_', dir=parent) as temporary:
        with tarfile.open(archive, 'r:gz') as tar:
            validate_members(tar.getmembers())
            # Entries were explicitly validated, including link rejection.
            tar.extractall(temporary, filter='data')
        extracted = Path(temporary) / 'member3_handoff'
        validate_compatibility(extracted, root)
        for variant, feature_sets in [('P0', ['F']), ('P1', ['D', 'E', 'F'])]:
            for split, n in [('train', 3996), ('val', 961), ('dev', 282)]:
                ids = pd.read_csv(extracted / 'features' / variant / split / 'row_ids.csv', dtype={k: str for k in KEY})
                if len(ids) != n or ids.duplicated(KEY).any():
                    raise ValueError('Invalid handoff row identifiers')
                for feature in feature_sets:
                    arr = np.load(extracted / 'features' / variant / split / f'{feature}.npy', mmap_mode='r', allow_pickle=False)
                    if arr.shape != (n, supplied_dimensions(feature)) or arr.dtype != np.float32 or not np.isfinite(arr).all():
                        raise ValueError(f'Invalid matrix: {variant}/{split}/{feature}')
        shutil.move(str(extracted / 'features'), target)
        metadata.mkdir(parents=True, exist_ok=True)
        for source in extracted.iterdir():
            if source.is_file():
                shutil.copy2(source, metadata / source.name)
        receipt = {'archive_sha256': actual, 'source_commit': SOURCE_COMMIT,
                   'feature_root': 'artifacts/phase2/features', 'embeddings_regenerated': False}
        (metadata / 'installation.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print('Verified archive/config/frozen folds and all 12 matrices.')
    print('Installed:', target)
    return target


def supplied_dimensions(feature):
    return {'D': 1536, 'E': 3073, 'F': 3843}[feature]


def validate_training_features(root=ROOT):
    from src.load_semantic_features import load_grouped_semantic_pool
    root = Path(root)
    rows = []
    for variant, feature in [('P0', 'F'), ('P1', 'D'), ('P1', 'E'), ('P1', 'F')]:
        matrix, meta = load_grouped_semantic_pool(variant, feature,
            feature_root=root / 'artifacts/phase2/features',
            folds_path=root / 'results/mlp_baseline/grouped_folds.csv')
        rows.append({'variant': variant, 'features': feature, 'rows': len(meta),
                     'dimensions': matrix.shape[1], 'folds': sorted(meta.validation_fold.unique().tolist())})
    print(pd.DataFrame(rows).to_string(index=False))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--validate', action='store_true')
    args = parser.parse_args()
    if args.archive:
        install(args.archive)
    if args.validate:
        validate_training_features()
    if not args.archive and not args.validate:
        parser.error('Use --archive PATH and/or --validate')


if __name__ == '__main__':
    main()
