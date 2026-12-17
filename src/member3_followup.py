"""Predeclared follow-up: stronger L2 and revised grouped early stopping.

Original E1–E7 files stay unchanged. No development loading or scoring occurs.
This is further model development after viewing the original CV/dev results,
not an independent confirmation or an untouched-test estimate.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from src.member3_handoff import file_hash
from src.phase2_mlp import (Member3Experiments, ModelSpec, fit_mlp, save_csv,
                            save_joblib, save_json, stable_hash)
from src.prepare_data import ROOT, KEY


def followup_candidates(base, config):
    """Keep capacity/inputs fixed; isolate L2, stopping, then their combinations."""
    if base.group_stop or base.oversample:
        raise ValueError('This follow-up expects the supplied no-stopping/no-resampling parent')
    regularized = [replace(base, alpha=float(a)) for a in config['stronger_alpha']]
    return [('U0', base), ('U1', regularized[0]), ('U2', regularized[1]),
            ('U3', replace(base, group_stop=True)),
            ('U4', replace(regularized[0], group_stop=True)),
            ('U5', replace(regularized[1], group_stop=True))]


def fit_followup(x, y, parameters, spec, config, *, stop=None, exact_epochs=None):
    """Original fit/refit, or grouped stopping with a minimum training period.

Best checkpoints are tracked from epoch 1. Non-improvement counts only after
the first 20 epochs, so patience=10 cannot stop a run before epoch 30.
Restoring an earlier best epoch is still allowed and explicitly reported.
"""
    minimum = int(config['early_stopping_min_epochs'])
    patience = int(config['early_stopping_patience'])
    if not 0 <= minimum <= config['max_epochs'] or patience < 1:
        raise ValueError('Invalid minimum training period or patience')
    if not spec.group_stop or exact_epochs is not None:
        return fit_mlp(x, y, parameters, spec, config, exact_epochs=exact_epochs)
    if stop is None:
        raise ValueError('Explicit group-disjoint stopping data required')
    if spec.oversample:
        raise ValueError('Resampling is deliberately unchanged in this follow-up')
    p = dict(parameters)
    p.update(hidden_layer_sizes=(spec.hidden_units,), alpha=spec.alpha,
             early_stopping=False, max_iter=config['max_epochs'],
             random_state=np.random.RandomState(config['seed']))
    p['batch_size'] = min(int(p['batch_size']), len(y))
    model = MLPClassifier(**p)
    best_model, best_score, selected_epoch, bad = None, -1.0, 1, 0
    history = []
    started = perf_counter()
    for epoch in range(1, config['max_epochs'] + 1):
        model.partial_fit(x, np.asarray(y, dtype=int), classes=np.array([0, 1]))
        score = float(f1_score(stop[1], model.predict(stop[0]), labels=[0, 1],
                               average='macro', zero_division=0))
        if score > best_score + config['early_stopping_min_delta']:
            best_model, best_score, selected_epoch, bad = deepcopy(model), score, epoch, 0
        elif epoch > minimum:
            bad += 1
        else:
            bad = 0
        history.append({'epoch': epoch, 'loss': float(model.loss_),
                        'inner_macro_f1': score, 'patience_count': bad})
        if epoch > minimum and bad >= patience:
            break
    return best_model, {'fit_seconds': perf_counter() - started,
        'epochs_executed': len(history), 'selected_epoch': selected_epoch,
        'training_rows_used': len(y),
        'trainable_parameters': int(sum(a.size for a in best_model.coefs_) + sum(a.size for a in best_model.intercepts_)),
        'convergence_warnings': [], 'history': history,
        'minimum_training_epochs': minimum, 'patience': patience}


class FollowupExperiments(Member3Experiments):
    def __init__(self, root=ROOT, *, config_path=None):
        root = Path(root).resolve()
        config_path = Path(config_path or root / 'configs/member3_mlp_followup.json')
        config = json.loads(config_path.read_text())
        parent = root / config['parent_results_directory']
        # Validate the immutable parent before constructing any new output directory.
        self.parent_frozen = json.loads((parent / 'frozen_config.json').read_text())
        self.parent_decisions = json.loads((parent / 'nested_decisions.json').read_text())
        parent_environment = json.loads((parent / 'environment.json').read_text())
        if parent_environment['folds_sha256'] != file_hash(root / config['folds_path']):
            raise ValueError('Parent fold manifest differs from current frozen folds')
        if self.parent_frozen['development_used_for_selection']:
            raise ValueError('Invalid parent selection protocol')
        if any((root / config[k]).resolve() == parent.resolve()
               for k in ('results_directory', 'artifact_directory')):
            raise ValueError('Follow-up outputs must not overwrite the parent')
        super().__init__(root, config_path=config_path)
        self.parent_hashes = {name: file_hash(parent / name) for name in
            ['frozen_config.json', 'nested_decisions.json', 'optimized_fold_metrics.csv', 'environment.json']}
        self.identity = stable_hash([self.identity, file_hash(Path(__file__)), self.parent_hashes])
        environment = json.loads((self.out / 'environment.json').read_text())
        environment.update(identity=self.identity, parent_files_sha256=self.parent_hashes,
            study='Follow-up after inspecting original CV/development results',
            development_loaded=False, development_scored=False,
            comparison_scope='L2/stopping only; parent representations retained')
        if (self.out / 'study_manifest.json').exists():
            previous = json.loads((self.out / 'study_manifest.json').read_text())
            if previous['identity'] != self.identity:
                raise ValueError('Existing follow-up has another identity; use separate new output paths')
        save_json(self.out / 'environment.json', environment)
        manifest = {'identity': self.identity, 'config': self.config,
            'candidate_order': ['U0: parent', 'U1: alpha 0.1', 'U2: alpha 1',
                                'U3: revised stopping', 'U4: alpha 0.1 + revised stopping',
                                'U5: alpha 1 + revised stopping'],
            'selection_metric': 'question-disjoint INNER validation Macro-F1',
            'tie_rule': 'first candidate; parent first',
            'outer_scores_select_candidate': False, 'development_loaded': False,
            'original_results_preserved': True,
            'inference_limit': 'Follow-up model-development estimates; protocol motivated by previously inspected results'}
        save_json(self.out / 'study_manifest.json', manifest)

    def run_candidate(self, representation, fit_indices, val_indices, spec, *, tag, exact_epochs=None):
        fit_indices, val_indices = np.asarray(fit_indices, int), np.asarray(val_indices, int)
        fit_rows, val_rows = self.meta.iloc[fit_indices], self.meta.iloc[val_indices]
        if set(fit_rows.question_id) & set(val_rows.question_id):
            raise ValueError('Fit/scoring question IDs overlap')
        key = stable_hash([self.identity, representation, fit_indices.tolist(),
                           val_indices.tolist(), asdict(spec), exact_epochs])[:20]
        folder = self.artifacts / 'runs' / key
        cache = folder / 'run.joblib'
        if cache.exists():
            result = joblib.load(cache)
            if result['identity'] != self.identity:
                raise ValueError('Cached run identity mismatch')
            result['reused'] = True
        else:
            folder.mkdir(parents=True, exist_ok=True)
            bundle = self.bank.matrices(representation, fit_indices, val_indices)
            with threadpool_limits(limits=self.config['threads']):
                model, info = fit_followup(bundle['x'], fit_rows.label.to_numpy(),
                    self.parameters, spec, self.config,
                    stop=(bundle['v'], val_rows.label.to_numpy()) if spec.group_stop and exact_epochs is None else None,
                    exact_epochs=exact_epochs)
                started = perf_counter()
                train_pred = model.predict(bundle['x'])
                train_seconds = perf_counter() - started
                started = perf_counter()
                val_pred = model.predict(bundle['v'])
                val_seconds = perf_counter() - started
            result = {'model': model, 'builder': bundle['builder'], 'spec': asdict(spec),
                'representation': list(representation), 'identity': self.identity,
                'n_features': bundle['x'].shape[1], 'fit_info': info,
                'feature_fit_seconds': bundle['feature_fit_seconds'],
                'feature_transform_seconds': bundle['feature_transform_seconds'],
                'train_predict_seconds': train_seconds, 'val_predict_seconds': val_seconds,
                'train_pred': train_pred, 'val_pred': val_pred,
                'train_metrics': self._score(fit_rows, train_pred, folder, 'train'),
                'validation_metrics': self._score(val_rows, val_pred, folder, 'validation'),
                'reused': False}
            save_json(folder / 'history.json', info['history'])
            save_json(folder / 'split_trace.json', {'fit_pool_indices': fit_indices.tolist(),
                'validation_pool_indices': val_indices.tolist(), 'tag': tag,
                'fit_question_ids': sorted(fit_rows.question_id.unique().tolist()),
                'validation_question_ids': sorted(val_rows.question_id.unique().tolist())})
            save_joblib(cache, result)
        result.update(key=key, tag=tag)
        print(f'{"REUSED" if result["reused"] else "DONE"} {tag}: '
              f'train={result["train_metrics"]["macro_f1"]:.4f} | '
              f'validation={result["validation_metrics"]["macro_f1"]:.4f} | '
              f'epoch={result["fit_info"]["selected_epoch"]} '
              f'(executed {result["fit_info"]["epochs_executed"]})', flush=True)
        return result

    def select_inside_followup(self, representation, base, fit, stop, *, scope):
        trials, rows = [], []
        for name, spec in followup_candidates(base, self.config):
            result = self.run_candidate(representation, fit, stop, spec, tag=f'{scope}_{name}_inner')
            trials.append((name, result))
            rows += self._rows(result, name, scope, 'inner model selection; follow-up')
        chosen_name, selected = max(trials, key=lambda pair: pair[1]['validation_metrics']['macro_f1'])
        for row in rows:
            row['selected'] = row['experiment'] == chosen_name
        save_csv(self.out / f'{scope}_inner_metrics.csv', pd.DataFrame(rows))
        return trials, chosen_name, selected

    def run_followup_cv(self):
        rows, decisions = [], []
        for fold in self.config['outer_folds']:
            parent = next(d for d in self.parent_decisions if d['fold'] == fold)
            outer_train = np.flatnonzero(self.meta.validation_fold.ne(fold))
            outer_val = np.flatnonzero(self.meta.validation_fold.eq(fold))
            np.testing.assert_array_equal(outer_train, parent['outer_training_indices'])
            np.testing.assert_array_equal(outer_val, parent['outer_validation_indices'])
            fit, stop = np.asarray(parent['inner_fit_indices']), np.asarray(parent['inner_validation_indices'])
            if set(fit) & set(stop) or set(fit) | set(stop) != set(outer_train):
                raise ValueError('Parent inner indices do not partition outer training')
            if set(self.meta.iloc[fit].question_id) & set(self.meta.iloc[stop].question_id):
                raise ValueError('Parent inner question leakage')
            trials, chosen_name, selected = self.select_inside_followup(parent['representation'],
                ModelSpec(**parent['spec']), fit, stop, scope=f'fold{fold}')
            # All six outer comparisons were predeclared. Their scores never choose the winner.
            for name, inner in trials:
                result = self.run_candidate(parent['representation'], outer_train, outer_val,
                    ModelSpec(**inner['spec']), tag=f'fold{fold}_{name}_outer',
                    exact_epochs=inner['fit_info']['selected_epoch'])
                rows += self._rows(result, name, fold, 'predeclared matched follow-up comparison')
                if name == chosen_name:
                    rows += self._rows(result, 'U_SELECTED', fold, 'inner-selected follow-up procedure')
            decisions.append({'fold': fold, 'representation': parent['representation'],
                'selected_candidate': chosen_name, 'spec': selected['spec'],
                'epoch_budget': selected['fit_info']['selected_epoch'],
                'outer_labels_used_for_selection': False,
                'parent_inner_indices_reused': True})
            save_csv(self.out / 'followup_fold_metrics.csv', pd.DataFrame(rows))
            save_json(self.out / 'followup_decisions.json', decisions)
        frame = pd.DataFrame(rows)
        metrics = ['macro_f1', 'official_question_f1', 'balanced_accuracy', 'accuracy',
                   'precision_0', 'recall_0', 'f1-score_0', 'precision_1', 'recall_1', 'f1-score_1']
        summary = frame.groupby(['experiment', 'partition'], sort=False)[metrics].agg(['mean', 'std'])
        summary.columns = [f'{a}_{b}' for a, b in summary.columns]
        save_csv(self.out / 'followup_cv_summary.csv', summary.reset_index())
        baseline = frame[frame.experiment.eq('U0') & frame.partition.eq('validation')].set_index('fold')
        old = pd.read_csv(self.root / self.config['parent_results_directory'] / 'optimized_fold_metrics.csv')
        old = old[old.partition.eq('validation')].set_index('fold')
        save_csv(self.out / 'parent_reproduction.csv', pd.DataFrame({
            'fold': baseline.index, 'parent_saved_macro_f1': old.macro_f1,
            'followup_baseline_macro_f1': baseline.macro_f1,
            'difference': baseline.macro_f1 - old.macro_f1}).reset_index(drop=True))
        return summary.reset_index()

    def freeze_followup(self):
        fit = np.flatnonzero(self.meta['split'].eq('train'))
        stop = np.flatnonzero(self.meta['split'].eq('val'))
        representation = self.parent_frozen['representation']
        trials, name, selected = self.select_inside_followup(representation,
            ModelSpec(**self.parent_frozen['spec']), fit, stop, scope='final_internal')
        parent_score = trials[0][1]['validation_metrics']['macro_f1']
        frozen = {'identity': self.identity, 'representation': representation, 'spec': selected['spec'],
            'selected_candidate': name, 'epoch_budget': selected['fit_info']['selected_epoch'],
            'internal_macro_f1': selected['validation_metrics']['macro_f1'],
            'internal_official_question_f1': selected['validation_metrics']['official_question_f1'],
            'parent_internal_macro_f1_current_runtime': parent_score,
            'internal_macro_f1_change': selected['validation_metrics']['macro_f1'] - parent_score,
            'development_used_for_selection': False, 'development_scored': False,
            'parent_result_files_sha256': self.parent_hashes,
            'selection_metric': 'original question-disjoint internal validation Macro-F1',
            'encoder': self.parent_frozen['encoder'], 'seed': self.config['seed'],
            'refit_procedure': 'all 4957 training-pool rows; exact internally selected epoch budget',
            'study_limit': 'Further model development after original CV/development inspection'}
        save_json(self.out / 'followup_frozen_config.json', frozen)
        receipt_path = self.artifacts / 'selected_model_receipt.json'
        checkpoint = self.artifacts / 'selected_model.joblib'
        freeze_hash = stable_hash(frozen)
        if receipt_path.exists() and checkpoint.exists():
            receipt = json.loads(receipt_path.read_text())
            if receipt['frozen_sha256'] == freeze_hash and receipt['model_sha256'] == file_hash(checkpoint):
                print('REUSED follow-up full-pool checkpoint.', flush=True)
                return frozen
        indices = np.arange(len(self.meta))
        bundle = self.bank.matrices(representation, indices, np.empty(0, int))
        with threadpool_limits(limits=self.config['threads']):
            model, info = fit_followup(bundle['x'], self.meta.label.to_numpy(), self.parameters,
                ModelSpec(**selected['spec']), self.config, exact_epochs=frozen['epoch_budget'])
        save_joblib(checkpoint, {'model': model, 'feature_builder': bundle['builder'],
            'frozen_config': frozen, 'fit_info': info, 'environment': self.environment,
            'training_keys': self.meta[KEY].astype(str).to_dict('list')})
        save_json(receipt_path, {'frozen_sha256': freeze_hash, 'model_sha256': file_hash(checkpoint),
                                'fit_info': {k: v for k, v in info.items() if k != 'history'}})
        return frozen

    def final_development(self, **kwargs):
        raise ValueError('Follow-up has no development-scoring stage; preserve the original frozen evaluation')

    def run_all(self):
        self.run_followup_cv()
        frozen = self.freeze_followup()
        for name, digest in self.parent_hashes.items():
            if file_hash(self.root / self.config['parent_results_directory'] / name) != digest:
                raise ValueError('Parent result was unexpectedly modified')
        make_followup_figures(self.out)
        write_followup_report(self.out, self.root / 'report/member3_mlp_followup_local.md')
        print('Completed follow-up. Development was not loaded or scored.', flush=True)
        return frozen


def make_followup_figures(results, *, show=False):
    import matplotlib.pyplot as plt
    results = Path(results)
    summary = pd.read_csv(results / 'followup_cv_summary.csv')
    train = summary[summary.partition.eq('train')].set_index('experiment')
    val = summary[summary.partition.eq('validation')].set_index('experiment')
    figures = results / 'figures'
    figures.mkdir(exist_ok=True)
    x = np.arange(len(val))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x - .18, train.loc[val.index].macro_f1_mean, .36, label='Training')
    ax.bar(x + .18, val.macro_f1_mean, .36, yerr=val.macro_f1_std, capsize=3, label='Outer validation')
    ax.set(xticks=x, xticklabels=val.index, ylim=(0, 1), ylabel='Macro-F1',
           title='Predeclared follow-up: U_SELECTED chooses settings on inner validation only')
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / 'followup_training_validation.png', dpi=160)
    if show: plt.show()
    plt.close(fig)
    paths = sorted(results.glob('fold*_inner_metrics.csv'))
    if paths:
        frame = pd.concat([pd.read_csv(p) for p in paths])
        stopped = frame[frame.partition.eq('validation') & frame.group_stop.eq(True)]
        save_csv(results / 'early_stopping_diagnostics.csv', stopped[['experiment', 'fold',
            'alpha', 'macro_f1', 'epochs_executed', 'selected_epoch']])
    return figures


def write_followup_report(results, destination):
    results, destination = Path(results), Path(destination)
    summary = pd.read_csv(results / 'followup_cv_summary.csv')
    train = summary[summary.partition.eq('train')].set_index('experiment')
    val = summary[summary.partition.eq('validation')].set_index('experiment')
    frozen = json.loads((results / 'followup_frozen_config.json').read_text())
    descriptions = {'U0': 'Parent configuration', 'U1': 'Alpha 0.1 only', 'U2': 'Alpha 1 only',
        'U3': 'Revised stopping only', 'U4': 'Alpha 0.1 + revised stopping',
        'U5': 'Alpha 1 + revised stopping', 'U_SELECTED': 'Chosen on inner validation in each fold'}
    lines = ['# Member 3 MLP follow-up: stronger L2 and revised stopping', '',
        'This follow-up was designed after reviewing the original CV/development results. '
        'It is further model development, not an independent blind confirmation. '
        'The original E1–E7 files/model/development results remain unchanged. '
        'No development examples or labels were loaded/scored in this follow-up.', '',
        '## Predeclared comparisons', '',
        'Capacity remains 32 hidden units; semantic inputs and representation choices remain those '
        'selected inside the original folds. ReLU/Adam, learning rate 0.001, seed 7, no resampling '
        'and maximum 200 epochs stay fixed. U1/U2 extend alpha to 0.1/1. U3 revises custom '
        'question-disjoint stopping to 20 initial training epochs and patience 10. '
        'The best inner checkpoint is tracked from epoch 1, so its restored epoch can be below 20. '
        'U4/U5 test combinations. U0 remains a fallback. No scaling/dropout/new embeddings are added.', '',
        'All candidates are assessed on the same frozen outer folds, but their outer scores never '
        'choose the per-fold winner. U_SELECTED uses inner Macro-F1, then a fresh outer-training refit '
        'for the inner-selected epoch budget. Three-fold sample standard deviations are descriptive.', '',
        '| Trial | Change | Training Macro-F1 | Outer Macro-F1 mean ± std | Gap | Official outer F1 |',
        '|---|---|---:|---:|---:|---:|']
    for name, row in val.iterrows():
        training = train.loc[name].macro_f1_mean
        lines.append(f'| {name} | {descriptions[name]} | {training:.4f} | '
            f'{row.macro_f1_mean:.4f} ± {row.macro_f1_std:.4f} | '
            f'{training - row.macro_f1_mean:.4f} | {row.official_question_f1_mean:.4f} |')
    change = val.loc['U_SELECTED'].macro_f1_mean - val.loc['U0'].macro_f1_mean
    gap = train.loc['U_SELECTED'].macro_f1_mean - val.loc['U_SELECTED'].macro_f1_mean
    lines += ['', f'Inner-selected follow-up minus matched parent outer Macro-F1: {change:+.4f}. '
        f'The remaining mean training–validation gap is {gap:.4f}. '
        'A smaller gap alone does not establish improvement: validation performance must also be considered.', '',
        '## Final internal choice and additional checkpoint', '',
        'The original 3996/961 split independently chooses a final candidate using the same six trials. '
        'These internal scores are model-selection estimates, separate from the outer table.', '',
        f'- Selected trial: {frozen["selected_candidate"]}; representation: {"-".join(frozen["representation"])}.',
        f'- Settings: `{json.dumps(frozen["spec"], sort_keys=True)}`.',
        f'- Full-pool epoch budget: {frozen["epoch_budget"]}.',
        f'- Current-runtime parent internal Macro-F1: {frozen["parent_internal_macro_f1_current_runtime"]:.6f}.',
        f'- Selected internal Macro-F1: {frozen["internal_macro_f1"]:.6f}; change {frozen["internal_macro_f1_change"]:+.6f}.',
        f'- Internal official question F1: {frozen["internal_official_question_f1"]:.6f}.',
        '- The additional checkpoint is refitted on all 4957 training-pool rows. It has no new development score.',
        '- Do not attach the original E7 development score to this additional model or replace its checkpoint silently.', '',
        '## Files and reproducibility', '',
        '`study_manifest.json` fixes the candidate order/tie rule; `environment.json` records versions/hashes. '
        '`fold*_inner_metrics.csv`, `followup_decisions.json`, `followup_fold_metrics.csv`, '
        '`followup_cv_summary.csv`, `early_stopping_diagnostics.csv`, `parent_reproduction.csv`, '
        'and `followup_frozen_config.json` preserve the selection and results. '
        'All train/validation per-class metrics, official scores, confusion matrices, fitting times '
        'and parameter counts are recorded. Private artifacts contain checkpoints, histories, '
        'question-disjoint split traces, ID-aligned predictions and official scorer logs.', '',
        'Run `python -m src.member3_followup` or the follow-up notebook using the Member 3 environment. '
        'An identical completed run reuses matching checkpoints. Existing different identities are rejected. '
        'The original frozen development results remain in `results/phase2/member3_reference/`.', '']
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text('\n'.join(lines), encoding='utf-8')
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    args = parser.parse_args()
    runner = FollowupExperiments(config_path=args.config)
    runner.run_all()
    print('Results:', runner.out)
    print('Additional checkpoint:', runner.artifacts / 'selected_model.joblib')


if __name__ == '__main__':
    main()
