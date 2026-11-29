"""Compare recorded IslamicEval experiments without retraining."""
from pathlib import Path
import ast
import numpy as np
import pandas as pd

MODELS = ['baseline', 'logistic_regression', 'naive_bayes', 'mlp', 'linear_svm', 'random_forest']
METRICS = ['accuracy', 'macro_f1', 'official_question_f1', 'precision_0', 'recall_0', 'f1-score_0', 'precision_1', 'recall_1', 'f1-score_1']
ROOT = Path(__file__).resolve().parents[1]

def load_results(directory):
    directory = Path(directory)
    validation, final = [], []
    for model in MODELS:
        v = pd.read_csv(directory / f'{model}_validation.csv')
        f = pd.read_csv(directory / f'{model}_final.csv')
        for data, ntrain, ntest, count_col, supports in [(v,3996,961,'validation_rows',(149,812)),(f,4957,282,'dev_rows',(131,151))]:
            if data.empty or data.run_id.duplicated().any():
                raise ValueError(f'{model}: empty results or duplicate run IDs')
            if not data.train_rows.eq(ntrain).all() or not data[count_col].eq(ntest).all():
                raise ValueError(f'{model}: inconsistent split size')
            if 'seed' in data and not data.seed.eq(7).all():
                raise ValueError(f'{model}: inconsistent seed')
            if not data[METRICS].apply(lambda x: x.between(0,1)).all().all():
                raise ValueError(f'{model}: missing or invalid metric')
            for _, row in data.iterrows():
                cm = np.asarray(ast.literal_eval(row.confusion_matrix))
                if cm.shape != (2,2) or (cm < 0).any() or not np.array_equal(cm.sum(axis=1), supports) or not np.allclose(np.trace(cm)/ntest,row.accuracy):
                    raise ValueError(f'{model}: inconsistent confusion matrix')
                if not np.allclose((row['f1-score_0']+row['f1-score_1'])/2,row.macro_f1):
                    raise ValueError(f'{model}: inconsistent macro-F1')
            data['approach'] = model
        if len(f)!=1 or not f['split'].eq('dev').all():
            raise ValueError(f'{model}: expected one final dev result')
        if not v.split_id.eq('grouped-seed-7').all():
            raise ValueError(f'{model}: unexpected validation split ID')
        validation.append(v); final.append(f)
    return pd.concat(validation,ignore_index=True), pd.concat(final,ignore_index=True)

def build_tables(directory):
    val, final = load_results(directory)
    initial = val[val.stage.eq('initial') & val.feature_version.isin(['A','B','C'])].copy()
    if len(initial)!=15 or initial.duplicated(['approach','feature_version']).any():
        raise ValueError('Expected exactly one initial run per model and feature version')
    selected = []
    for _, row in final.iterrows():
        rid = row.get('selected_run_id')
        if pd.isna(rid): rid = row.run_id
        candidates = val[val.approach.eq(row.approach)]
        match = candidates[candidates.run_id.eq(rid)]
        if len(match)!=1: raise ValueError(f'Unmatched frozen run: {rid}')
        if not np.isclose(match.macro_f1.iloc[0],candidates.macro_f1.max()):
            raise ValueError(f'Frozen run is not a validation macro-F1 maximum: {rid}')
        selected.append(match.iloc[0])
    best = pd.DataFrame(selected).reset_index(drop=True)
    final = final.merge(best[['approach','run_id','feature_version']].rename(columns={'run_id':'matched_validation_run','feature_version':'selected_feature_version'}),on='approach',validate='one_to_one')
    gap = best[['approach']+METRICS].merge(final[['approach']+METRICS],on='approach',suffixes=('_val','_dev'),validate='one_to_one')
    for metric in METRICS: gap[metric+'_drop_pp'] = 100*(gap[metric+'_val']-gap[metric+'_dev'])
    ablation = initial.pivot(index='approach',columns='feature_version',values='macro_f1').reset_index()
    ablation['B_minus_A_pp']=100*(ablation.B-ablation.A)
    ablation['C_minus_B_pp']=100*(ablation.C-ablation.B)
    tuning=best[['approach','run_id','macro_f1','feature_version']].merge(initial.groupby('approach').macro_f1.max().rename('best_initial_macro_f1'),on='approach',how='left')
    tuning['gain_pp']=100*(tuning.macro_f1-tuning.best_initial_macro_f1)
    return {'all_validation':val,'initial':initial,'selected_validation':best,'final_development':final.sort_values('macro_f1',ascending=False),'generalization':gap,'feature_effects':ablation,'tuning_effects':tuning}

def export_tables(tables, directory):
    out=Path(directory)/'comparison'; out.mkdir(parents=True,exist_ok=True)
    for name,table in tables.items(): table.to_csv(out/f'{name}.csv',index=False)
    return out

if __name__=='__main__':
    tables=build_tables(ROOT/'results')
    print(tables['final_development'][['approach','macro_f1','accuracy','official_question_f1']].to_string(index=False))
    print('Saved:',export_tables(tables,ROOT/'results'))
