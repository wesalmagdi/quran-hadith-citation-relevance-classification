"""Member 3: E1–E7 on Member 1's frozen folds and Member 2's existing E5 arrays.

No embedding extraction, GPU framework, scaling or new fold generation occurs here.
Run ``python -m src.phase2_mlp --stage all --final-dev`` from the repository root.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import argparse
import json
from pathlib import Path
import platform
from time import perf_counter
import warnings

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from src.evaluation import classification_metrics, evaluate
from src.features import FeatureBuilder
from src.load_semantic_features import load_grouped_semantic_pool, load_semantic_split
from src.member3_handoff import file_hash
from src.phase2_preprocessing import preprocess_phase2
from src.prepare_data import ROOT, KEY, TSV_COLUMNS, load_prepared

CONTROLS = {
    'E1': ('P0', 'C'), 'E2': ('P1', 'C'), 'E3': ('P1', 'D'),
    'E4': ('P1', 'E'), 'E5': ('P1', 'F'), 'E6': ('P0', 'F'),
}
DEFAULT_BASE_COMMIT = '7ce35106c8467e9b663fc2198268ca457d2fb21e'


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def stable_hash(value):
    return sha256(json.dumps(value, sort_keys=True, default=_json_default).encode()).hexdigest()


def frozen_config_hash(config):
    """Hash frozen settings while accepting the clearer Phase 1 field label.

    Older checkpoints/receipts used ``parameters`` for these same baseline
    defaults. Canonicalize only that key so a label-only correction preserves
    their receipts. Every parameter value and selected spec remains hashed.
    """
    canonical = dict(config)
    if 'phase1_base_parameters' in canonical:
        if 'parameters' in canonical:
            raise ValueError('Frozen config has both legacy and renamed baseline parameter fields')
        canonical['parameters'] = canonical.pop('phase1_base_parameters')
    return stable_hash(canonical)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=_json_default) + '\n', encoding='utf-8')
    temporary.replace(path)


def save_joblib(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    joblib.dump(value, temporary, compress=3)
    temporary.replace(path)


def save_csv(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


@dataclass(frozen=True)
class ModelSpec:
    hidden_units: int = 64
    alpha: float = 0.0001
    group_stop: bool = False
    oversample: bool = False

    @property
    def name(self):
        return f'h{self.hidden_units}_a{self.alpha:g}_es{int(self.group_stop)}_ros{int(self.oversample)}'


def optimization_candidates(config):
    """Predeclared grid; the unmodified baseline is always allowed to win."""
    candidates = [ModelSpec()]
    for hidden in config['hidden_units']:
        for alpha in config['alpha']:
            for stop in config['early_stopping']:
                candidates.append(ModelSpec(int(hidden), float(alpha), bool(stop)))
    if config['include_training_only_oversampling']:
        # Separate one-factor imbalance experiment, not a resampling/reg confound.
        candidates.append(ModelSpec(oversample=True))
    return candidates


def group_inner_indices(metadata, outer_train, seed=7, fraction=0.2):
    """Return global pool indices for a training-only, question-disjoint inner split."""
    outer_train = np.asarray(outer_train, dtype=int)
    part = metadata.iloc[outer_train]
    for attempt in range(40):
        splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed + attempt)
        left, right = next(splitter.split(part, part.label, part.question_id))
        fit, stop = outer_train[left], outer_train[right]
        if set(metadata.iloc[fit].label) == set(metadata.iloc[stop].label) == {0, 1}:
            if set(metadata.iloc[fit].question_id) & set(metadata.iloc[stop].question_id):
                raise ValueError('Inner question leakage')
            return fit, stop
    raise ValueError('Could not construct an inner grouped split with both classes')


def oversample_indices(y, seed=7):
    """Indices into training rows only; validation is never passed here."""
    y = np.asarray(y, dtype=int)
    counts = np.bincount(y, minlength=2)
    if (counts == 0).any():
        raise ValueError('Both training classes are required')
    minority = np.flatnonzero(y == counts.argmin())
    rng = np.random.default_rng(seed)
    extra = rng.choice(minority, size=int(counts.max() - counts.min()), replace=True)
    order = np.concatenate([np.arange(len(y)), extra])
    rng.shuffle(order)
    return order


def fit_mlp(x, y, parameters, spec, config, *, stop=None, exact_epochs=None):
    """Fit once, or checkpoint custom grouped stopping, or refit an epoch budget.

    The incremental model receives a RandomState object so its shuffle RNG is
    preserved across partial_fit calls instead of resetting an integer seed.
    """
    y = np.asarray(y, dtype=int)
    order = oversample_indices(y, config['seed']) if spec.oversample else np.arange(len(y))
    fit_x, fit_y = x[order], y[order]
    p = dict(parameters)
    p.update(hidden_layer_sizes=(spec.hidden_units,), alpha=spec.alpha,
             early_stopping=False, max_iter=config['max_epochs'])
    p['batch_size'] = min(int(p['batch_size']), len(fit_y))
    incremental = spec.group_stop or exact_epochs is not None
    if incremental:
        p['random_state'] = np.random.RandomState(config['seed'])
    model = MLPClassifier(**p)
    start = perf_counter()
    history, convergence = [], []
    if not incremental:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            model.fit(fit_x, fit_y)
        convergence = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
        history = [{'epoch': i + 1, 'loss': float(v)} for i, v in enumerate(model.loss_curve_)]
        selected_epoch = int(model.n_iter_)
    else:
        if exact_epochs is None and stop is None:
            raise ValueError('Custom early stopping needs an explicit group-disjoint stop set')
        budget = int(exact_epochs) if exact_epochs is not None else config['max_epochs']
        if budget < 1:
            raise ValueError('Epoch budget must be positive')
        best_score, selected_epoch, bad, best_model = -1.0, 1, 0, None
        for epoch in range(1, budget + 1):
            model.partial_fit(fit_x, fit_y, classes=np.array([0, 1]))
            entry = {'epoch': epoch, 'loss': float(model.loss_)}
            if exact_epochs is None:
                score = f1_score(stop[1], model.predict(stop[0]), labels=[0, 1],
                                 average='macro', zero_division=0)
                entry['inner_macro_f1'] = float(score)
                if score > best_score + config['early_stopping_min_delta']:
                    best_score, selected_epoch, bad = float(score), epoch, 0
                    best_model = deepcopy(model)
                else:
                    bad += 1
            history.append(entry)
            if exact_epochs is None and bad >= config['early_stopping_patience']:
                break
        if exact_epochs is not None:
            selected_epoch = budget
        else:
            model = best_model
    return model, {
        'fit_seconds': perf_counter() - start, 'epochs_executed': len(history),
        'selected_epoch': int(selected_epoch), 'training_rows_used': len(fit_y),
        'trainable_parameters': int(sum(w.size for w in model.coefs_) + sum(b.size for b in model.intercepts_)),
        'convergence_warnings': convergence, 'history': history,
    }


class FeatureBank:
    """Reuse Member 2's loader and fit lexical transformations within each fit set."""
    def __init__(self, root, config, frozen):
        self.root, self.config, self.frozen = Path(root), config, frozen
        self.train = load_prepared('train')
        self.val = load_prepared('val')
        self.metadata = pd.concat([self.train, self.val], ignore_index=True)
        self.feature_root = self.root / config['feature_root']
        self.folds_path = self.root / config['folds_path']
        self.semantic = {}
        expected = self.metadata[KEY].astype(str).reset_index(drop=True)
        for variant, feature in config['semantic_candidates']:
            matrix, aligned = load_grouped_semantic_pool(variant, feature,
                feature_root=self.feature_root, folds_path=self.folds_path)
            pd.testing.assert_frame_equal(aligned[KEY].astype(str).reset_index(drop=True), expected)
            self.semantic[(variant, feature)] = matrix
            if 'validation_fold' not in self.metadata:
                self.metadata['validation_fold'] = aligned.validation_fold.to_numpy()
            elif not np.array_equal(self.metadata.validation_fold, aligned.validation_fold):
                raise ValueError('Feature representations use inconsistent folds')
        if len(self.metadata) != 4957 or self.metadata.question_id.nunique() != 387:
            raise ValueError('Unexpected retained training pool')
        if not self.metadata.groupby('question_id').validation_fold.nunique().eq(1).all():
            raise ValueError('Frozen folds leak question groups')
        self.cleaned = {variant: preprocess_phase2(self.metadata, variant)
                        for variant in ('P0', 'P1')}
        self.cache = {}

    def matrices(self, representation, fit_indices, val_indices):
        variant, feature = tuple(representation)
        fit_indices, val_indices = np.asarray(fit_indices), np.asarray(val_indices)
        key = stable_hash([representation, fit_indices.tolist(), val_indices.tolist()])
        if key not in self.cache:
            started = perf_counter()
            if feature == 'C':
                fit = self.cleaned[variant].iloc[fit_indices]
                other = self.cleaned[variant].iloc[val_indices]
                builder = FeatureBuilder(**self.frozen['feature_settings']).fit(fit)
                fit_seconds = perf_counter() - started
                started = perf_counter()
                x, v = builder.transform(fit, 'C'), builder.transform(other, 'C')
            else:
                builder, fit_seconds = None, 0.0
                x, v = self.semantic[(variant, feature)][fit_indices], self.semantic[(variant, feature)][val_indices]
            self.cache[key] = {'x': x, 'v': v, 'builder': builder,
                               'feature_fit_seconds': fit_seconds,
                               'feature_transform_seconds': perf_counter() - started}
        return self.cache[key]

    def training_feature_hashes(self):
        return {f'{variant}/{split}/{feature}': file_hash(self.feature_root / variant / split / f'{feature}.npy')
                for variant, feature in self.semantic for split in ('train', 'val')}


class Member3Experiments:
    def __init__(self, root=ROOT, *, config_path=None, bank=None, output_suffix=''):
        self.root = Path(root).resolve()
        self.config = json.loads(Path(config_path or self.root / 'configs/member3_mlp.json').read_text())
        self.frozen = json.loads((self.root / 'results/mlp_frozen_config.json').read_text())
        self.parameters = dict(self.frozen['model_parameters'])
        self.parameters['hidden_layer_sizes'] = tuple(self.parameters['hidden_layer_sizes'])
        assert self.parameters['early_stopping'] is False
        self.bank = bank or FeatureBank(self.root, self.config, self.frozen)
        self.meta = self.bank.metadata
        self.out = self.root / (self.config['results_directory'] + output_suffix)
        self.artifacts = self.root / (self.config['artifact_directory'] + output_suffix)
        self.out.mkdir(parents=True, exist_ok=True)
        (self.artifacts / 'runs').mkdir(parents=True, exist_ok=True)
        self.environment = {'python': platform.python_version(), 'numpy': np.__version__,
            'pandas': pd.__version__, 'scipy': scipy.__version__, 'scikit_learn': sklearn.__version__,
            'processor': platform.processor(), 'machine': platform.machine(),
            'threads': self.config['threads'], 'device': 'CPU'}
        modules = ['phase2_mlp.py', 'member3_handoff.py', 'features.py', 'preprocessing.py',
                   'phase2_preprocessing.py', 'load_semantic_features.py', 'evaluation.py']
        self.identity = stable_hash({
            'config': self.config, 'frozen': self.frozen,
            'folds_sha256': file_hash(self.bank.folds_path),
            'training_features': self.bank.training_feature_hashes(),
            'rows_labels': self.meta[KEY + ['label']].astype(str).to_dict('list'),
            'cleaned_text': {k: v[['cleaned_question', 'cleaned_citation', 'cleaned_context']].to_dict('list')
                             for k, v in self.bank.cleaned.items()},
            'code': {name: file_hash(self.root / 'src' / name) for name in modules},
            'scorer': file_hash(self.root / 'data/raw/task4_scoring.py'),
            'packages': {k: self.environment[k] for k in ('python', 'numpy', 'pandas', 'scipy', 'scikit_learn')},
        })
        self.records = {}
        save_json(self.out / 'environment.json', {**self.environment, 'identity': self.identity,
            'base_commit': DEFAULT_BASE_COMMIT, 'encoder': json.loads((self.root / 'configs/phase2.json').read_text())['semantic_encoder'],
            'folds_sha256': file_hash(self.bank.folds_path),
            'embedding_regeneration': False, 'learned_feature_scaling': False})

    def _score(self, frame, predictions, folder, name):
        frame = frame.reset_index(drop=True)
        folder.mkdir(parents=True, exist_ok=True)
        reference = folder / f'{name}_reference.tsv'
        frame[TSV_COLUMNS].to_csv(reference, sep='\t', index=False, encoding='utf-8')
        return evaluate(frame, predictions, reference, name, output_dir=folder, quiet=True)

    def run_model(self, representation, fit_indices, val_indices, spec=ModelSpec(), *,
                  tag, stage, fold=None, exact_epochs=None):
        fit_indices, val_indices = np.asarray(fit_indices, dtype=int), np.asarray(val_indices, dtype=int)
        fit_rows, val_rows = self.meta.iloc[fit_indices], self.meta.iloc[val_indices]
        if set(fit_rows.question_id) & set(val_rows.question_id):
            raise ValueError('Fit/scoring question IDs overlap')
        key = stable_hash([self.identity, list(representation), fit_indices.tolist(),
                           val_indices.tolist(), asdict(spec), exact_epochs])[:20]
        folder = self.artifacts / 'runs' / key
        cache = folder / 'run.joblib'
        if cache.exists():
            result = joblib.load(cache)
            result['reused'] = True
        else:
            folder.mkdir(parents=True, exist_ok=True)
            bundle = self.bank.matrices(representation, fit_indices, val_indices)
            with threadpool_limits(limits=self.config['threads']):
                model, fit_info = fit_mlp(bundle['x'], fit_rows.label.to_numpy(), self.parameters,
                    spec, self.config,
                    stop=(bundle['v'], val_rows.label.to_numpy()) if spec.group_stop and exact_epochs is None else None,
                    exact_epochs=exact_epochs)
                start = perf_counter()
                train_pred = model.predict(bundle['x'])
                train_predict_seconds = perf_counter() - start
                start = perf_counter()
                val_pred = model.predict(bundle['v'])
                val_predict_seconds = perf_counter() - start
            result = {'model': model, 'builder': bundle['builder'], 'spec': asdict(spec),
                'representation': list(representation), 'identity': self.identity,
                'n_features': bundle['x'].shape[1], 'fit_info': fit_info,
                'feature_fit_seconds': bundle['feature_fit_seconds'],
                'feature_transform_seconds': bundle['feature_transform_seconds'],
                'train_predict_seconds': train_predict_seconds, 'val_predict_seconds': val_predict_seconds,
                'train_pred': train_pred, 'val_pred': val_pred,
                'train_metrics': self._score(fit_rows, train_pred, folder, 'train'),
                'validation_metrics': self._score(val_rows, val_pred, folder, 'validation'),
                'reused': False}
            save_json(folder / 'split_trace.json', {'fit_pool_indices': fit_indices.tolist(),
                'validation_pool_indices': val_indices.tolist(), 'tag': tag,
                'fit_question_ids': sorted(fit_rows.question_id.unique().tolist()),
                'validation_question_ids': sorted(val_rows.question_id.unique().tolist())})
            save_json(folder / 'history.json', fit_info['history'])
            save_joblib(cache, result)
        result.update(key=key, tag=tag, stage=stage, fold=fold)
        self.records[tag] = result
        print(f'{"REUSED" if result["reused"] else "DONE"} {tag}: '
              f'train={result["train_metrics"]["macro_f1"]:.4f} | '
              f'val={result["validation_metrics"]["macro_f1"]:.4f} | '
              f'official={result["validation_metrics"]["official_question_f1"]:.4f} | '
              f'epoch={result["fit_info"]["selected_epoch"]}', flush=True)
        return result

    def _rows(self, result, experiment, fold, protocol):
        common = {'experiment': experiment, 'fold': fold, 'protocol': protocol,
            'variant': result['representation'][0], 'features': result['representation'][1],
            **result['spec'], 'n_features': result['n_features'],
            **{k: v for k, v in result['fit_info'].items() if k not in ('history', 'convergence_warnings')},
            'feature_fit_seconds': result['feature_fit_seconds'],
            'feature_transform_seconds': result['feature_transform_seconds'],
            'train_macro_f1': result['train_metrics']['macro_f1'],
            'macro_f1_gap': result['train_metrics']['macro_f1'] - result['validation_metrics']['macro_f1'],
            'run_key': result['key']}
        return [{**common, 'partition': partition, **result[metric_key]}
                for partition, metric_key in [('train', 'train_metrics'), ('validation', 'validation_metrics')]]

    def reproduce(self):
        train_idx = np.flatnonzero(self.meta['split'].eq('train'))
        val_idx = np.flatnonzero(self.meta['split'].eq('val'))
        result = self.run_model(('P0', 'C'), train_idx, val_idx, tag='E1_original_split', stage='reproduction')
        saved = pd.read_csv(self.root / 'results/mlp_validation.csv')
        previous = saved[saved.run_id == self.frozen['selected_run_id']].iloc[0]
        comparison = pd.DataFrame([{'metric': k, 'historical': float(previous[k]),
             'member1_reproduced': json.loads((self.root / 'results/mlp_baseline/run.json').read_text())['validation_comparison'][k]['reproduced'],
             'member3_reproduced': result['validation_metrics'][k]}
             for k in ['accuracy', 'macro_f1', 'official_question_f1']])
        save_csv(self.out / 'baseline_reproduction.csv', comparison)
        return comparison

    def _majority(self, fit_indices, val_indices, fold):
        train, val = self.meta.iloc[fit_indices], self.meta.iloc[val_indices]
        label = int(train.label.value_counts().idxmax())
        folder = self.artifacts / 'majority' / f'fold_{fold}'
        return [{'experiment': 'B0', 'fold': fold, 'protocol': 'fixed grouped CV',
                 'variant': 'none', 'features': 'none', 'partition': part,
                 'n_features': 0, 'fit_seconds': 0.0,
                 **self._score(frame, np.full(len(frame), label, dtype=int), folder, part)}
                for part, frame in [('train', train), ('validation', val)]]

    def run_controls(self):
        rows = []
        for fold in self.config['outer_folds']:
            fit_indices = np.flatnonzero(self.meta.validation_fold.ne(fold))
            val_indices = np.flatnonzero(self.meta.validation_fold.eq(fold))
            rows += self._majority(fit_indices, val_indices, fold)
            for experiment, representation in CONTROLS.items():
                result = self.run_model(representation, fit_indices, val_indices,
                    tag=f'{experiment}_fold{fold}', stage='controlled', fold=fold)
                rows += self._rows(result, experiment, fold, 'fixed grouped CV')
                save_csv(self.out / 'controlled_fold_metrics.csv', pd.DataFrame(rows))
        self.summarize()
        return pd.DataFrame(rows)

    def select_inside(self, fit_indices, stop_indices, *, scope):
        """Both representation choice and model optimization use inner data only."""
        representation_runs = []
        for representation in self.config['semantic_candidates']:
            representation_runs.append(self.run_model(representation, fit_indices, stop_indices,
                tag=f'{scope}_representation_{representation[0]}_{representation[1]}', stage='inner_representation'))
        fixed = max(representation_runs, key=lambda r: r['validation_metrics']['macro_f1'])
        representation = fixed['representation']
        trials = []
        for spec in optimization_candidates(self.config):
            trial = self.run_model(representation, fit_indices, stop_indices, spec,
                tag=f'{scope}_candidate_{spec.name}', stage='inner_optimization')
            trials.append(trial)
        # max returns the first in a tie: baseline first, then predeclared grid order.
        selected = max(trials, key=lambda r: r['validation_metrics']['macro_f1'])
        records = []
        for stage, runs in [('representation', representation_runs), ('optimization', trials)]:
            for order, item in enumerate(runs):
                for row in self._rows(item, 'E7_inner', scope, 'inner model selection only'):
                    records.append(dict(row, selection_stage=stage, candidate_order=order,
                        selected=item['key'] == (fixed if stage == 'representation' else selected)['key']))
        save_csv(self.out / f'{scope}_selection.csv', pd.DataFrame(records))
        return selected

    def run_nested(self):
        rows, decisions, paired = [], [], []
        for fold in self.config['outer_folds']:
            outer_train = np.flatnonzero(self.meta.validation_fold.ne(fold))
            outer_val = np.flatnonzero(self.meta.validation_fold.eq(fold))
            inner_fit, inner_stop = group_inner_indices(self.meta, outer_train,
                seed=self.config['seed'] + fold, fraction=self.config['inner_validation_fraction'])
            selected = self.select_inside(inner_fit, inner_stop, scope=f'outer_fold{fold}')
            budget = selected['fit_info']['selected_epoch']
            spec = ModelSpec(**selected['spec'])
            optimized = self.run_model(selected['representation'], outer_train, outer_val, spec,
                tag=f'E7_fold{fold}', stage='nested_outer', fold=fold, exact_epochs=budget)
            rows += self._rows(optimized, 'E7', fold, 'nested grouped CV; representation and parameters selected inside')
            fixed = self.run_model(selected['representation'], outer_train, outer_val,
                tag=f'E7_fixed_control_fold{fold}', stage='matched_control', fold=fold)
            paired.append({'fold': fold, 'variant': selected['representation'][0],
                'features': selected['representation'][1], 'fixed_macro_f1': fixed['validation_metrics']['macro_f1'],
                'optimized_macro_f1': optimized['validation_metrics']['macro_f1'],
                'macro_f1_difference': optimized['validation_metrics']['macro_f1'] - fixed['validation_metrics']['macro_f1'],
                'fixed_official_question_f1': fixed['validation_metrics']['official_question_f1'],
                'optimized_official_question_f1': optimized['validation_metrics']['official_question_f1']})
            decisions.append({'fold': fold, 'representation': selected['representation'],
                'spec': selected['spec'], 'epoch_budget': budget,
                'inner_fit_indices': inner_fit.tolist(), 'inner_validation_indices': inner_stop.tolist(),
                'outer_training_indices': outer_train.tolist(), 'outer_validation_indices': outer_val.tolist(),
                'selection_metric': 'inner Macro-F1', 'outer_labels_used_for_selection': False})
            save_csv(self.out / 'optimized_fold_metrics.csv', pd.DataFrame(rows))
            save_csv(self.out / 'paired_optimization.csv', pd.DataFrame(paired))
            save_json(self.out / 'nested_decisions.json', decisions)
        self.summarize()
        selection_paths = [self.out / f'outer_fold{k}_selection.csv' for k in self.config['outer_folds']]
        searches = pd.concat([pd.read_csv(p) for p in selection_paths], ignore_index=True)
        searches = searches[searches.selection_stage.eq('optimization')]
        group = ['variant', 'features', 'hidden_units', 'alpha', 'group_stop', 'oversample', 'partition']
        grid = searches.groupby(group, dropna=False).agg(
            evaluated_inner_folds=('macro_f1', 'count'), macro_f1_mean=('macro_f1', 'mean'),
            macro_f1_std=('macro_f1', 'std'), official_f1_mean=('official_question_f1', 'mean'),
            official_f1_std=('official_question_f1', 'std')).reset_index()
        save_csv(self.out / 'optimization_grid_inner_summary.csv', grid)
        return pd.DataFrame(rows)

    def summarize(self):
        paths = [self.out / 'controlled_fold_metrics.csv', self.out / 'optimized_fold_metrics.csv']
        frames = [pd.read_csv(path) for path in paths if path.exists()]
        if not frames:
            return pd.DataFrame()
        frame = pd.concat(frames, ignore_index=True)
        metrics = ['macro_f1', 'official_question_f1', 'accuracy', 'balanced_accuracy',
                   'precision_0', 'recall_0', 'f1-score_0', 'precision_1', 'recall_1', 'f1-score_1']
        summary = frame.groupby(['experiment', 'partition'], sort=False)[metrics].agg(['mean', 'std'])
        summary.columns = [f'{metric}_{stat}' for metric, stat in summary.columns]
        summary = summary.reset_index()
        save_csv(self.out / 'cv_summary.csv', summary)
        save_csv(self.out / 'all_fold_metrics.csv', frame)
        return summary

    def freeze_final(self):
        """Select once on the original internal split, then refit the full pool."""
        fit_indices = np.flatnonzero(self.meta['split'].eq('train'))
        stop_indices = np.flatnonzero(self.meta['split'].eq('val'))
        # A common single-split table for Members 4/5, separate from CV means.
        common_rows = self._majority(fit_indices, stop_indices, 'original_split')
        for experiment, representation in CONTROLS.items():
            result = self.run_model(representation, fit_indices, stop_indices,
                tag=f'{experiment}_common_split', stage='common_split')
            common_rows += self._rows(result, experiment, 'original_split', 'original common split; model-selection estimates')
        selected = self.select_inside(fit_indices, stop_indices, scope='final_internal')
        common_rows += self._rows(selected, 'E7', 'original_split', 'original common split; model-selection estimates')
        save_csv(self.out / 'common_split_metrics.csv', pd.DataFrame(common_rows))
        frozen = {'base_commit': DEFAULT_BASE_COMMIT, 'identity': self.identity,
            'representation': selected['representation'], 'spec': selected['spec'],
            'epoch_budget': selected['fit_info']['selected_epoch'], 'seed': self.config['seed'],
            'selection_metric': 'Macro-F1 on original 3996/961 question-disjoint internal split',
            'internal_macro_f1': selected['validation_metrics']['macro_f1'],
            'internal_official_question_f1': selected['validation_metrics']['official_question_f1'],
            'development_used_for_selection': False,
            'refit_procedure': 'Fresh MLP on all 4957 retained rows, exact internally selected epoch budget',
            'phase1_base_parameters': self.parameters, 'encoder': json.loads((self.root / 'configs/phase2.json').read_text())['semantic_encoder']}
        save_json(self.out / 'frozen_config.json', frozen)
        representation, spec = frozen['representation'], ModelSpec(**frozen['spec'])
        indices = np.arange(len(self.meta))
        empty = np.empty(0, dtype=int)
        bundle = self.bank.matrices(representation, indices, empty)
        checkpoint = self.artifacts / 'selected_model.joblib'
        receipt = self.artifacts / 'selected_model_receipt.json'
        freeze_hash = frozen_config_hash(frozen)
        if checkpoint.exists() and receipt.exists() and json.loads(receipt.read_text()).get('frozen_sha256') == freeze_hash:
            print('REUSED frozen full-pool checkpoint.', flush=True)
        else:
            with threadpool_limits(limits=self.config['threads']):
                model, info = fit_mlp(bundle['x'], self.meta.label, self.parameters, spec,
                    self.config, exact_epochs=frozen['epoch_budget'])
            artifact = {'model': model, 'feature_builder': bundle['builder'],
                'frozen_config': frozen, 'fit_info': info, 'environment': self.environment,
                'training_keys': self.meta[KEY].astype(str).to_dict('list')}
            save_joblib(checkpoint, artifact)
            save_json(receipt, {'frozen_sha256': freeze_hash, 'model_sha256': file_hash(checkpoint),
                                'fit_info': {k: v for k, v in info.items() if k != 'history'}})
        return frozen

    def final_development(self, *, enabled=False):
        """Read real development data only after the frozen checkpoint exists."""
        if not enabled:
            raise ValueError('Development scoring requires enabled=True after configuration freezing')
        frozen = json.loads((self.out / 'frozen_config.json').read_text())
        if frozen['identity'] != self.identity or frozen['development_used_for_selection']:
            raise ValueError('Invalid or mismatched frozen configuration')
        checkpoint = self.artifacts / 'selected_model.joblib'
        receipt = json.loads((self.artifacts / 'selected_model_receipt.json').read_text())
        if receipt['model_sha256'] != file_hash(checkpoint) or receipt['frozen_sha256'] != frozen_config_hash(frozen):
            raise ValueError('Frozen checkpoint integrity mismatch')
        result_path = self.out / 'development_metrics.csv'
        if result_path.exists():
            record = json.loads((self.out / 'development_receipt.json').read_text())
            if record['frozen_sha256'] != frozen_config_hash(frozen):
                raise ValueError('Existing development result belongs to another configuration; do not retune on it')
            print('REUSED frozen development evaluation; no new scoring/selection.', flush=True)
            return pd.read_csv(result_path)
        artifact = joblib.load(checkpoint)
        variant, feature = frozen['representation']
        x_dev, dev = load_semantic_split('dev', variant, feature, feature_root=self.bank.feature_root)
        if set(dev.question_id) & set(self.meta.question_id) or len(dev) != 282:
            raise ValueError('Invalid reserved development partition')
        rows = []
        models = {}
        # The frozen E7 model is loaded before any development scoring.
        models['E7'] = (artifact['model'], x_dev)
        # Identical semantic inputs and fixed original MLP isolate optimization.
        full_x = self.bank.semantic[(variant, feature)]
        with threadpool_limits(limits=self.config['threads']):
            control_model, _ = fit_mlp(full_x, self.meta.label, self.parameters, ModelSpec(), self.config)
        models['E7_fixed_semantic_control'] = (control_model, x_dev)
        cleaned = self.bank.cleaned['P0']
        builder = FeatureBuilder(**self.frozen['feature_settings']).fit(cleaned)
        with threadpool_limits(limits=self.config['threads']):
            original_model, _ = fit_mlp(builder.transform(cleaned, 'C'), self.meta.label,
                                        self.parameters, ModelSpec(), self.config)
        models['E1'] = (original_model, builder.transform(preprocess_phase2(dev, 'P0'), 'C'))
        majority = np.full(len(dev), int(self.meta.label.value_counts().idxmax()), dtype=int)
        for name, pair in [('B0', None), *models.items()]:
            start = perf_counter()
            with threadpool_limits(limits=self.config['threads']):
                predictions = majority if pair is None else pair[0].predict(pair[1])
            elapsed = perf_counter() - start
            metrics = self._score(dev, predictions, self.artifacts / 'final_predictions' / name, 'development')
            rows.append({'experiment': name, 'partition': 'previously examined development',
                         'rows': len(dev), 'predict_seconds': elapsed, **metrics})
            self.write_error_analysis(dev, predictions, name)
            keys = dev[KEY].copy()
            keys['prediction'] = predictions
            save_csv(self.out / f'{name}_development_predictions_ids.csv', keys)
        save_csv(result_path, pd.DataFrame(rows))
        save_json(self.out / 'development_receipt.json', {'frozen_sha256': frozen_config_hash(frozen),
            'model_sha256': receipt['model_sha256'], 'no_development_tuning': True})
        return pd.DataFrame(rows)

    def write_error_analysis(self, rows, predictions, experiment):
        frame = rows.assign(prediction=predictions)
        frame['error'] = np.where(frame.label.eq(frame.prediction), 'correct',
                                 np.where(frame.label.eq(0), 'false_positive', 'false_negative'))
        folder = self.artifacts / 'errors' / experiment
        folder.mkdir(parents=True, exist_ok=True)
        frame.to_csv(folder / 'development_cases.tsv', sep='\t', index=False, encoding='utf-8')
        summary = frame.groupby(['span_type', 'error']).size().rename('count').reset_index()
        summary.insert(0, 'experiment', experiment)
        save_csv(self.out / f'{experiment}_errors_by_type.csv', summary)

    def run_all(self, *, final_dev=False):
        self.reproduce()
        self.run_controls()
        self.run_nested()
        frozen = self.freeze_final()
        if final_dev:
            self.final_development(enabled=True)
        return frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['all', 'reproduce', 'controls', 'optimize', 'freeze', 'final'], default='all')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--final-dev', action='store_true')
    args = parser.parse_args()
    runner = Member3Experiments(config_path=args.config)
    if args.stage == 'all':
        runner.run_all(final_dev=args.final_dev)
    elif args.stage == 'reproduce':
        print(runner.reproduce())
    elif args.stage == 'controls':
        runner.run_controls()
    elif args.stage == 'optimize':
        runner.run_nested()
    elif args.stage == 'freeze':
        print(runner.freeze_final())
    elif args.stage == 'final':
        print(runner.final_development(enabled=args.final_dev))
    print('Results:', runner.out)


if __name__ == '__main__':
    main()
