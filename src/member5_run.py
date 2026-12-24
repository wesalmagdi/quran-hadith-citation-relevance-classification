"""Run from repository root: python -m src.member5_run {pilot,select,final}."""
import argparse, json, hashlib, time, platform, importlib.metadata as md
from pathlib import Path
import pandas as pd
import numpy as np
from src.phase2_arabert import load_rows, check_splits, encode_rows, select_setting, KEY
from src.evaluation import evaluate, classification_metrics
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/phase2/arabert'; ART=ROOT/'artifacts/phase2/arabert'

def save(path,obj): path.write_text(json.dumps(obj,indent=2,default=str),encoding='utf-8')
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def run(stage):
    import torch
    from transformers import AutoTokenizer, AutoConfig, AutoModelForSequenceClassification
    from arabert.preprocess import ArabertPreprocessor
    from src.phase2_arabert_model import new_model, fit, predict
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cfg=json.loads((ROOT/'configs/phase2_arabert.json').read_text()); out=OUT if stage!='pilot' else ART/'pilot'
    out.mkdir(parents=True,exist_ok=True); ART.mkdir(parents=True,exist_ok=True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cpu' and stage!='pilot': raise RuntimeError('GPU required for full run')
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    frozen_path=OUT/'frozen_config.json'
    if stage=='select' and (frozen_path.exists() or (OUT/'development_started.json').exists()): raise RuntimeError('Selection already frozen; do not retune after dev')
    if stage=='final':
        frozen=json.loads(frozen_path.read_text()); cfg=frozen['config']; revision=frozen['revision']
        if (OUT/'development_started.json').exists(): raise RuntimeError('Development already started; inspect saved outputs before any recovery')
    else:
        revision=AutoConfig.from_pretrained(cfg['model'])._commit_hash
        if not revision: raise RuntimeError('Could not resolve model revision')
    tokenizer=AutoTokenizer.from_pretrained(cfg['model'],revision=revision,use_fast=False)
    pre=ArabertPreprocessor(model_name=cfg['model'])
    train,val=load_rows('train'),load_rows('val'); check_splits(train,val)
    if stage=='pilot': train=train.sample(300,random_state=cfg['seed']); val=val.sample(100,random_state=cfg['seed'])
    data_hash=digest(ROOT/'data/processed/prepared.tsv')
    if stage=='final' and data_hash!=frozen['data_sha256']: raise ValueError('Prepared dataset changed')
    start=time.perf_counter(); tf,ta=encode_rows(train,tokenizer,pre,cfg['max_tokens']); vf,va=encode_rows(val,tokenizer,pre,cfg['max_tokens'])
    encode_seconds=time.perf_counter()-start
    pd.concat([ta.assign(split='train'),va.assign(split='val')]).to_csv(out/'input_length_audit.csv',index=False)
    print(pd.concat([ta,va]).groupby('cut').actual_tokens.describe())
    env={'device':device,'gpu':torch.cuda.get_device_name(0) if device=='cuda' else None,'python':platform.python_version(),'versions':{p:md.version(p) for p in ['torch','transformers','arabert','numpy','pandas','scikit-learn']},'revision':revision,'encode_seconds':encode_seconds,'precision':cfg.get('precision','fp32'),'determinism':'warn_only'}
    save(out/('final_environment.json' if stage=='final' else 'environment.json'),env)
    def model(): return new_model(cfg['model'],revision,cfg['seed'],device,cfg)
    def preds(m,f): return predict(m,f,tokenizer,cfg['eval_batch_size'],device)
    def ids(rows,p,s,path): rows[KEY].assign(prediction=p,relevance_score=s).to_csv(path,index=False)
    if stage=='pilot':
        m=model(); fit(m,tf,tokenizer,cfg,cfg['learning_rates'][0],1,device)
        p,_=preds(m,vf); print(classification_metrics(val.label,p)); return
    if stage=='select':
        history=[]
        base=cfg.copy()
        candidates=[('E9',lr,{}) for lr in base['learning_rates']]+[
            ('E9-R1',3e-5,{'hidden_dropout_prob':0.2,'classifier_dropout':0.2}),
            ('E9-R2',3e-5,{'weight_decay':0.1}),
            ('E9-R3',1e-5,{}),
            ('E9-R4',3e-5,{'hidden_dropout_prob':0.2,'classifier_dropout':0.2,'weight_decay':0.1})]
        save(out/'protocol.json',{'base':base,'candidates':candidates,'revision':revision,'data_sha256':data_hash})
        for experiment,lr,overrides in candidates:
            cfg={**base,**overrides}
            m=model(); params=sum(p.numel() for p in m.parameters() if p.requires_grad)
            def callback(epoch,loss,seconds):
                tp,ts=preds(m,tf); vp,vs=preds(m,vf); tag=f'{experiment}_lr{lr:g}_ep{epoch}'
                vm=evaluate(val,vp,ROOT/'data/processed/val_reference.tsv',tag,output_dir=ART/'scorer',quiet=True)
                tm=classification_metrics(train.label,tp)
                ids(val,vp,vs,out/f'{tag}_validation_predictions_ids.csv'); ids(train,tp,ts,out/f'{tag}_train_predictions_ids.csv')
                history.append({'experiment':experiment,'config_json':json.dumps(cfg),'learning_rate':lr,'epoch':epoch,'train_loss':loss,'fit_seconds':seconds,'trainable_parameters':params,**{'train_'+k:v for k,v in tm.items()},**{'val_'+k:v for k,v in vm.items()},'gap':tm['macro_f1']-vm['macro_f1']})
                pd.DataFrame(history).to_csv(out/'epoch_history.csv',index=False); print(tag,vm['macro_f1'],flush=True)
            fit(m,tf,tokenizer,cfg,lr,cfg['epochs'],device,callback); del m; torch.cuda.empty_cache()
        h=pd.DataFrame(history); best=select_setting(h); h.to_csv(out/'selection_summary.csv',index=False)
        save(frozen_path,{'config':json.loads(best.config_json),'experiment':best.experiment,'revision':revision,'learning_rate':float(best.learning_rate),'epochs':int(best.epoch),'selection_macro_f1':float(best.val_macro_f1),'data_sha256':data_hash,'trainable_parameters':params,'protocol':'original grouped split; model-selection estimate'})
        for (experiment,lr),g in h.groupby(['experiment','learning_rate']):
            plt.plot(g.epoch,g.train_macro_f1,'--',label=f'train {experiment} {lr:g}'); plt.plot(g.epoch,g.val_macro_f1,label=f'val {experiment} {lr:g}')
        plt.xlabel('Epoch'); plt.ylabel('Macro-F1'); plt.legend(); plt.tight_layout(); plt.savefig(out/'train_vs_val.png'); plt.close(); return
    m=model(); start=time.perf_counter(); losses=[]
    fit(m,tf+vf,tokenizer,cfg,frozen['learning_rate'],frozen['epochs'],device,lambda e,l,s: losses.append({'epoch':e,'loss':l,'seconds':s}))
    fit_seconds=time.perf_counter()-start; pd.DataFrame(losses).to_csv(out/'final_training_history.csv',index=False)
    folder=ART/'final'; m.save_pretrained(folder); tokenizer.save_pretrained(folder)
    # Check reload on validation before opening development.
    p,_=preds(m,vf); del m; torch.cuda.empty_cache()
    m=AutoModelForSequenceClassification.from_pretrained(folder).to(device)
    rp,_=preds(m,vf)
    if not np.array_equal(p,rp): raise RuntimeError('Checkpoint reload mismatch')
    save(out/'checkpoint_receipt.json',{'path':str(folder.relative_to(ROOT)),'validation_reload_match':True,'rows':len(val)})
    save(out/'development_started.json',{'frozen_config_sha256':digest(frozen_path)})
    dev=load_rows('dev'); check_splits(train,val,dev); start=time.perf_counter(); df,da=encode_rows(dev,tokenizer,pre,cfg['max_tokens']); dev_encode=time.perf_counter()-start
    da.to_csv(out/'development_input_audit.csv',index=False); start=time.perf_counter(); dp,ds=preds(m,df); seconds=time.perf_counter()-start
    metrics=evaluate(dev,dp,ROOT/'data/raw/dev_task_4.tsv','E9_final',output_dir=ART/'scorer',quiet=True)
    pd.DataFrame([{'experiment':'E9','partition':'development','fit_seconds':fit_seconds,'predict_seconds':seconds,'encode_seconds':dev_encode,**metrics}]).to_csv(out/'development_metrics.csv',index=False)
    ids(dev,dp,ds,out/'development_predictions_ids.csv')
    errors=dev[KEY+['span_type','label']].assign(prediction=dp); errors['error']=np.select([(errors.label==0)&(dp==1),(errors.label==1)&(dp==0)],['FP','FN'],default='correct'); errors.to_csv(out/'development_errors_ids.csv',index=False)
    pd.DataFrame([{'span_type':k,**classification_metrics(g.label,g.prediction)} for k,g in errors.groupby('span_type')]).to_csv(out/'errors_by_type.csv',index=False)
    from sklearn.metrics import ConfusionMatrixDisplay
    ConfusionMatrixDisplay.from_predictions(dev.label,dp,labels=[0,1]); plt.tight_layout(); plt.savefig(out/'confusion_matrix.png'); plt.close()
    save(out/'development_receipt.json',{'rows':len(dev),'questions':dev.question_id.nunique(),'frozen_config_sha256':digest(frozen_path),'status':'complete'}); print(metrics)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('stage',choices=['pilot','select','final']); run(parser.parse_args().stage)
