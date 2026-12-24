"""Re-score aligned saved predictions; never retrain previous models."""
from pathlib import Path
import pandas as pd
from src.prepare_data import load_prepared
from src.evaluation import evaluate
from src.phase2_arabert import KEY, select_setting
ROOT=Path(__file__).resolve().parents[1]; BASE=ROOT/'results/phase2'


def align(gold, path):
    p = pd.read_csv(
        path,
        dtype={k: str for k in KEY}
    )

    g = gold[KEY].astype(str).copy()

    # Validate gold identifiers.
    if g.duplicated(KEY).any():
        raise ValueError("Duplicate gold identifiers")

    # Validate prediction identifiers and labels.
    if p.duplicated(KEY).any():
        raise ValueError(f"Duplicate predictions: {path}")

    if not p.prediction.isin([0, 1]).all():
        raise ValueError(f"Invalid predictions: {path}")

    # Preserve the original gold row positions.
    g["_row_order"] = range(len(g))

    # Verify that both files contain exactly the same IDs.
    joined = g.merge(
        p[KEY + ["prediction"]],
        on=KEY,
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    if not joined["_merge"].eq("both").all():
        raise ValueError(f"ID mismatch: {path}")

    # Restore the original gold dataset order.
    joined = joined.sort_values(
        "_row_order"
    ).reset_index(drop=True)

    # Explicitly verify alignment before returning predictions.
    expected = g[KEY].reset_index(drop=True)

    if not joined[KEY].equals(expected):
        raise RuntimeError(f"Prediction alignment failed: {path}")

    return joined["prediction"].astype(int).to_numpy()

def run():
    import matplotlib.pyplot as plt
    out=BASE/'comparison'; out.mkdir(exist_ok=True)
    ref=BASE/'member3_reference'; t5=BASE/'arat5'; bert=BASE/'arabert'
    if not (bert/'development_receipt.json').exists(): raise RuntimeError('Complete E9 before final comparison')
    gold=load_prepared('dev'); paired=gold[KEY+['label','span_type']].copy(); records=[]
    paths={k:ref/f'{k}_development_predictions_ids.csv' for k in ['B0','E1','E7','E7_fixed_semantic_control']}
    paths.update(E8=t5/'development_predictions_ids.csv',E9=bert/'development_predictions_ids.csv')
    for k,path in paths.items():
        p=align(gold,path); paired[k]=p
        m=evaluate(gold,p,ROOT/'data/raw/dev_task_4.tsv',k,output_dir=ROOT/'artifacts/phase2/comparison',quiet=True)
        records.append({'experiment':k,**m})
    scores=pd.DataFrame(records); scores.to_csv(out/'development_comparison.csv',index=False); paired.to_csv(out/'paired_predictions.csv',index=False)
    error_rows=[]
    for k in paths:
        for typ,g in paired.groupby('span_type'):
            error_rows.append({'experiment':k,'span_type':typ,'rows':len(g),'FP':int(((g.label==0)&(g[k]==1)).sum()),'FN':int(((g.label==1)&(g[k]==0)).sum())})
    pd.DataFrame(error_rows).to_csv(out/'errors_by_type.csv',index=False)
    common=pd.read_csv(ref/'common_split_metrics.csv'); common=common[common.partition=='validation'].copy()
    cols=['experiment','macro_f1','official_question_f1','accuracy','balanced_accuracy']
    rows=common[cols].to_dict('records')
    a=pd.read_csv(t5/'epoch_history.csv'); b=pd.read_csv(bert/'epoch_history.csv')
    for k,h in [('E8',a),('E9',b)]:
        best=select_setting(h); rows.append({'experiment':k,**{c:best['val_'+c] for c in cols[1:]}})
    pd.DataFrame(rows).to_csv(out/'common_validation_comparison.csv',index=False)
    pd.read_csv(ref/'cv_summary.csv').to_csv(out/'mlp_cv_reference.csv',index=False)
    scores.set_index('experiment')[['macro_f1','official_question_f1']].plot.bar(rot=25,ylim=(0,1)); plt.ylabel('F1'); plt.tight_layout(); plt.savefig(out/'development_comparison.png'); plt.close()
    print(scores[['experiment','macro_f1','official_question_f1']].to_string(index=False))
    print('Development previously examined; E8 exploratory follow-ups used development feedback. Common validation is model selection, not independent test. CV is separate.')
if __name__=='__main__': run()
