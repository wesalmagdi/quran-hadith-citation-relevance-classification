"""Build Member 3's comparisons, figures and report from measured E1–E7 outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.prepare_data import ROOT


def ablation_table(results):
    folds = pd.read_csv(Path(results) / 'controlled_fold_metrics.csv')
    val = folds[folds.partition.eq('validation')]
    comparisons = [('E2', 'E1', 'Cleaning within lexical C'),
                   ('E4', 'E3', 'Semantic pair relationships'),
                   ('E5', 'E4', 'Semantic context'),
                   ('E5', 'E6', 'Cleaning within semantic F'),
                   ('E5', 'E2', 'Semantic vs lexical pipelines; matched fields')]
    rows = []
    for after, before, purpose in comparisons:
        left = val[val.experiment.eq(after)].set_index('fold')
        right = val[val.experiment.eq(before)].set_index('fold')
        if not left.index.equals(right.index):
            raise ValueError('Ablation folds do not align')
        row = {'comparison': f'{after} minus {before}', 'purpose': purpose}
        for metric in ['macro_f1', 'official_question_f1']:
            differences = left[metric] - right[metric]
            row[f'{metric}_difference_mean'] = differences.mean()
            row[f'{metric}_difference_std'] = differences.std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


def make_figures(results, *, show=False):
    results = Path(results)
    figures = results / 'figures'
    figures.mkdir(exist_ok=True)
    summary = pd.read_csv(results / 'cv_summary.csv')
    validation = summary[summary.partition.eq('validation')].set_index('experiment').reindex(['B0', 'E1', 'E2', 'E3', 'E4', 'E5', 'E6', 'E7'])
    train = summary[summary.partition.eq('train')].set_index('experiment').reindex(validation.index)
    x = np.arange(len(validation))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric, title in zip(axes, ['macro_f1', 'official_question_f1'],
                                 ['Ordinary Macro-F1', 'Official question-level F1']):
        ax.bar(x, validation[f'{metric}_mean'], yerr=validation[f'{metric}_std'], capsize=3)
        ax.set(xticks=x, xticklabels=validation.index, ylim=(0, 1), title=title, ylabel='Outer-fold mean ± sample std')
    fig.suptitle('Fixed controls E1–E6; nested selection procedure E7; shared outer questions')
    fig.tight_layout()
    fig.savefig(figures / 'cv_comparison.png', dpi=160)
    if show: plt.show()
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x - .18, train.macro_f1_mean, width=.36, label='Training')
    ax.bar(x + .18, validation.macro_f1_mean, width=.36, label='Outer validation')
    ax.set(xticks=x, xticklabels=validation.index, ylim=(0, 1), ylabel='Mean Macro-F1', title='Training versus outer validation')
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / 'training_validation.png', dpi=160)
    if show: plt.show()
    plt.close(fig)

    paired = pd.read_csv(results / 'paired_optimization.csv')
    fig, ax = plt.subplots(figsize=(7, 4))
    xx = np.arange(len(paired))
    ax.bar(xx - .18, paired.fixed_macro_f1, .36, label='Matched fixed MLP')
    ax.bar(xx + .18, paired.optimized_macro_f1, .36, label='Inner-selected MLP')
    ax.set(xticks=xx, xticklabels=[f'Fold {i}' for i in paired.fold], ylim=(0, 1), ylabel='Outer Macro-F1', title='Optimization with the same representation in each fold')
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / 'matched_optimization.png', dpi=160)
    if show: plt.show()
    plt.close(fig)

    dev_path = results / 'development_metrics.csv'
    if dev_path.exists():
        dev = pd.read_csv(dev_path)
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for name, ax in zip(['E1', 'E7'], axes):
            row = dev[dev.experiment.eq(name)].iloc[0]
            matrix = np.asarray(json.loads(row.confusion_matrix))
            ax.imshow(matrix, cmap='Blues')
            for i in range(2):
                for j in range(2): ax.text(j, i, str(matrix[i, j]), ha='center', va='center')
            ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=['Non-relevant', 'Relevant'],
                   yticklabels=['Non-relevant', 'Relevant'], title=f'{name}: development', xlabel='Predicted', ylabel='Actual')
        fig.tight_layout()
        fig.savefig(figures / 'development_confusion.png', dpi=160)
        if show: plt.show()
        plt.close(fig)
    return figures


def write_report(results, destination):
    results, destination = Path(results), Path(destination)
    summary = pd.read_csv(results / 'cv_summary.csv')
    val = summary[summary.partition.eq('validation')]
    frozen = json.loads((results / 'frozen_config.json').read_text())
    environment = json.loads((results / 'environment.json').read_text())
    reproduction = pd.read_csv(results / 'baseline_reproduction.csv')
    paired = pd.read_csv(results / 'paired_optimization.csv')
    differences = ablation_table(results)
    differences.to_csv(results / 'controlled_ablation_differences.csv', index=False)
    lines = ['# Member 3 — controlled MLP experiments and optimization', '',
        'This implements the new final plan on online main `7ce3510`. Member 1 supplied the frozen grouped folds/evaluator; Member 2 supplied the completed P0/P1 E5 features. No embeddings, text variants or folds were regenerated. Phase 1 classifiers and their saved results remain historical records.', '',
        '## Protocol', '',
        'E1–E6 use the fixed original one-layer 64-unit ReLU MLP, Adam, alpha=0.0001, learning_rate_init=0.001, batch_size=128, max_iter=200, random_state=7 and built-in early_stopping=False. A fresh lexical builder is fitted on the training rows in each fold. E5 arrays are already frozen; raw D/E/F matrices are used without an extra learned scaler.', '',
        'E7 is a nested selection procedure, not a globally tuned configuration scored on the same outer fold. Within each outer training partition, a question-disjoint inner split first selects among P1-D/E/F and P0-F using the fixed MLP. A predeclared small MLP grid is then selected on that inner split. Outer validation labels do not choose representation, model settings or stopping epoch. The selected model is freshly refitted on the full outer training partition for its inner-selected epoch budget. The chosen representation may differ by outer fold. A matched fixed MLP on that same representation is reported for each outer fold.', '',
        'The grid contains the original baseline, 32/64 hidden units × alpha 0.001/0.01 × custom early stopping off/on, and a separate original-settings training-only random-oversampling candidate. Custom stopping uses partial_fit, a persistent seeded RandomState, patience 5 and best inner Macro-F1 checkpoint restoration. Built-in random row-split stopping is never enabled. No PyTorch/dropout, scaling or optional context-selection expansion is used.', '',
        'After CV, the final configuration is selected on the original 3,996/961 question-disjoint internal split, using the same two-stage selection rule. It is frozen and refitted on all 4,957 retained examples before development scoring. The final development partition was previously examined in Phase 1; it is not described as an untouched blind test. No settings were chosen from development results.', '',
        '## Baseline verification', '',
        '| Metric | Historical Phase 1 | Member 1 saved reproduction | This runtime |',
        '|---|---:|---:|---:|']
    for _, row in reproduction.iterrows():
        lines.append(f'| {row.metric} | {row.historical:.6f} | {row.member1_reproduced:.6f} | {row.member3_reproduced:.6f} |')
    lines += ['', 'Exact historical scores were not reproduced in this runtime. Running Member 1’s unchanged baseline implementation separately produced the same fresh metrics as this implementation. The original parameters and P0 features are preserved. Runtime differences are recorded; a single cause of the numerical discrepancy was not isolated. Historical and freshly measured scores are kept separate.', '',
        '## Shared three-fold results', '',
        'Standard deviations below are sample standard deviations across three shared outer folds. E1–E6 are fixed controls; E7 measures the nested adaptive procedure.', '',
        '| Experiment | Outer Macro-F1 mean ± std | Official F1 mean ± std | Balanced accuracy mean |',
        '|---|---:|---:|---:|']
    for _, row in val.iterrows():
        lines.append(f'| {row.experiment} | {row.macro_f1_mean:.4f} ± {row.macro_f1_std:.4f} | {row.official_question_f1_mean:.4f} ± {row.official_question_f1_std:.4f} | {row.balanced_accuracy_mean:.4f} |')
    indexed = val.set_index('experiment')
    e7_cv, e1_cv = indexed.loc['E7'], indexed.loc['E1']
    lines += ['', f'E7 minus E1 in outer CV: Macro-F1 {e7_cv.macro_f1_mean-e1_cv.macro_f1_mean:+.4f}; official F1 {e7_cv.official_question_f1_mean-e1_cv.official_question_f1_mean:+.4f}. '
              'This is the comparison of the complete selected semantic procedure with the lexical baseline. The matched-representation optimization comparison is reported separately below.', '',
              '### Training gaps', '', '| Experiment | Mean training Macro-F1 | Mean outer Macro-F1 | Mean gap |',
              '|---|---:|---:|---:|']
    training = summary[summary.partition.eq('train')].set_index('experiment')
    for _, row in val.iterrows():
        train_score = training.loc[row.experiment, 'macro_f1_mean']
        lines.append(f'| {row.experiment} | {train_score:.4f} | {row.macro_f1_mean:.4f} | {train_score-row.macro_f1_mean:.4f} |')
    lines += ['', 'High training scores and remaining gaps must not be described as overfitting being solved. Smaller capacity, different representations and stronger regularization are measured interventions; their success is assessed from held-out scores.', '']
    lines += ['', '## Controlled differences', '',
        '| Comparison | Purpose | Mean Macro-F1 difference | Mean official-F1 difference |',
        '|---|---|---:|---:|']
    for _, row in differences.iterrows():
        lines.append(f'| {row.comparison} | {row.purpose} | {row.macro_f1_difference_mean:+.4f} | {row.official_question_f1_difference_mean:+.4f} |')
    lines += ['', 'E2 versus E5 compares complete pipelines with the same question/citation/context fields and fixed classifier settings. Their dimensions and parameter counts differ, so this is not a pure embedding-algorithm ablation.', '',
        '## Paired optimization effect', '',
        '| Outer fold | Selected representation | Fixed MLP Macro-F1 | Optimized Macro-F1 | Difference |',
        '|---|---|---:|---:|---:|']
    for _, row in paired.iterrows():
        lines.append(f'| {int(row.fold)} | {row.variant}-{row.features} | {row.fixed_macro_f1:.4f} | {row.optimized_macro_f1:.4f} | {row.macro_f1_difference:+.4f} |')
    lines += ['', f'Mean paired optimization change in outer Macro-F1: {paired.macro_f1_difference.mean():+.4f}. The fixed control uses the representation selected inside that fold; no outer-fold score chooses the control representation.', '',
        '## Final frozen model', '',
        f'- Representation: {frozen["representation"][0]}-{frozen["representation"][1]}.',
        f'- Model settings: `{json.dumps(frozen["spec"], sort_keys=True)}`.',
        f'- Full-pool epoch budget: {frozen["epoch_budget"]}, selected internally.',
        f'- Internal selection Macro-F1: {frozen["internal_macro_f1"]:.6f}; official F1: {frozen["internal_official_question_f1"]:.6f}.',
        '- Internal selection scores are model-selection estimates. They are separate from the nested outer-CV table.',
        '- The full-pool checkpoint and ID-aligned predictions are supplied separately from Git-tracked code/results.', '']
    dev_path = results / 'development_metrics.csv'
    if dev_path.exists():
        dev = pd.read_csv(dev_path)
        lines += ['## Previously examined development partition: one frozen evaluation', '',
            '| Model | Macro-F1 | Official question F1 | Balanced accuracy | Class 0 recall | Class 1 recall |',
            '|---|---:|---:|---:|---:|---:|']
        for _, row in dev.iterrows():
            lines.append(f'| {row.experiment} | {row.macro_f1:.4f} | {row.official_question_f1:.4f} | {row.balanced_accuracy:.4f} | {row.recall_0:.4f} | {row.recall_1:.4f} |')
        selected = dev[dev.experiment.eq('E7')].iloc[0]
        original = dev[dev.experiment.eq('E1')].iloc[0]
        lines += ['', f'E7 minus freshly reproduced E1: Macro-F1 {selected.macro_f1-original.macro_f1:+.4f}; official question-level F1 {selected.official_question_f1-original.official_question_f1:+.4f}. These are separate metrics. A Macro-F1 improvement alone does not establish an official-score improvement.', '']
        majority = dev[dev.experiment.eq('B0')].iloc[0]
        lines += [f'E7 minus majority on development: Macro-F1 {selected.macro_f1-majority.macro_f1:+.4f}; official F1 {selected.official_question_f1-majority.official_question_f1:+.4f}. '
                  'The development and CV findings must both be retained; the previously examined development set does not replace an independent blind test.', '']
    lines += ['## Diagnostics, limits and downstream use', '',
        '- Training and validation per-class precision/recall/F1, balanced accuracy, confusion matrices, parameter counts, epoch counts, runtime and train–validation gaps are saved per fold/configuration. Inner-grid summaries remain selection diagnostics, not unbiased outer scores.',
        '- False positives/negatives by citation type are saved for the frozen development comparisons. Full examples and official scorer artifacts are in the private artifact handoff; small ID-only predictions and summary tables are in results.',
        '- Class prevalence differs between the internal partitions (about 84% relevant) and development (about 53.5% relevant). This can affect generalization; it is distinct from the training/validation overfitting gap. Evaluation partitions are not rebalanced.',
        '- Only three outer folds and 282 development rows are available. Differences can be unstable. No semantics, regularization, preprocessing or optimization benefit is assumed in advance.',
        '- E7 uses frozen E5 features; the MLP is trained. AraT5v2/AraBERT remain Members 4/5’s assignments. Those models consume shared texts/native tokenizers, not these E5 matrices.',
        '- For a single-split Transformer comparison, use the separately saved common original-split table. Do not compare a Transformer single-split score directly against a CV mean as if their evaluation conditions matched.',
        '- E5 extraction happened in Member 2’s stage. Its extraction runtime is not available in the supplied handoff; it is not reported as zero. Current feature loading/transform, MLP fit and inference costs are recorded separately.', '',
        '## Runtime', '',
        '```json', json.dumps(environment, indent=2), '```', '',
        '## Primary technical references', '',
        '- Wang et al. (2024), [Multilingual E5 Text Embeddings: A Technical Report](https://arxiv.org/abs/2402.05672).',
        '- [Multilingual E5 base model card](https://huggingface.co/intfloat/multilingual-e5-base): representation format and pretrained encoder used in Member 2’s handoff.',
        '- [Scikit-learn 1.5.2 MLPClassifier documentation](https://scikit-learn.org/1.5/modules/generated/sklearn.neural_network.MLPClassifier.html): L2 regularization, iterative fitting and built-in stopping behavior.',
        '- [IslamicEval official repository](https://github.com/Watheq9/IslamicEval2026): the unchanged official scorer used by the shared evaluator.', '']
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text('\n'.join(lines), encoding='utf-8')
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'results/phase2/mlp')
    parser.add_argument('--report', type=Path, default=ROOT / 'report/member3_phase2_results.md')
    args = parser.parse_args()
    make_figures(args.results)
    print(write_report(args.results, args.report))


if __name__ == '__main__':
    main()
