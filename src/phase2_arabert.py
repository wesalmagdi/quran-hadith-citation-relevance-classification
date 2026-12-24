"""Member 5: paired input construction and split checks (no GPU dependency)."""
import pandas as pd
from src.phase2_preprocessing import preprocess_phase2
from src.prepare_data import load_prepared
KEY = ['question_id', 'Response_ID', 'Annotation_ID']
MODEL = 'aubmindlab/bert-base-arabertv02'

def load_rows(split):
    return preprocess_phase2(load_prepared(split), variant='P1')

def check_splits(train, val, dev=None):
    frames = [train, val] + ([] if dev is None else [dev])
    for frame, n, q in zip(frames, [3996,961,282], [None,None,111]):
        if len(frame)!=n or frame.duplicated(KEY).any() or set(frame.label)!={0,1}:
            raise ValueError('Unexpected split size, duplicate IDs or labels')
        if q is not None and frame.question_id.nunique()!=q:
            raise ValueError('Unexpected question count')
    for i,a in enumerate(frames):
        for b in frames[i+1:]:
            if set(a.question_id)&set(b.question_id): raise ValueError('Question leakage')
    if pd.concat([train,val]).question_id.nunique()!=387: raise ValueError('Unexpected pool')

def encode_pair(tokenizer, question, citation, context, limit):
    """Token budget includes pair specials and an internal citation/context SEP.
    Keep the central context tokens; if necessary cut citation tail, never question.
    """
    def ids(s): return tokenizer.encode(s, add_special_tokens=False)
    q,c,x = map(ids,(question,citation,context))
    if not q or not c: raise ValueError('Empty question/citation tokens')
    overhead=tokenizer.num_special_tokens_to_add(pair=True)+1
    budget=limit-overhead-len(q)
    if budget<1: raise ValueError('Question leaves no citation budget')
    original=len(q)+len(c)+len(x)+overhead
    cut='none'
    if len(c)>budget:
        c=c[:budget]; x=[]; cut='citation'
    elif len(x)>budget-len(c):
        n=budget-len(c); start=(len(x)-n)//2; x=x[start:start+n]; cut='context'
    encoded=tokenizer.prepare_for_model(q, pair_ids=c+[tokenizer.sep_token_id]+x,
        add_special_tokens=True, truncation=False, return_attention_mask=True, return_token_type_ids=True)
    if len(encoded['input_ids'])>limit: raise ValueError('Token budget violated')
    return dict(encoded), {'original_tokens':original,'actual_tokens':len(encoded['input_ids']),'cut':cut}

def encode_rows(rows, tokenizer, preprocessor, limit):
    features=[]; audit=[]
    for row in rows.itertuples(index=False):
        before=[row.cleaned_question,row.cleaned_citation,row.cleaned_context]
        after=[preprocessor.preprocess(s) if s else '' for s in before]
        enc,info=encode_pair(tokenizer,*after,limit)
        features.append(dict(enc,labels=int(row.label)))
        audit.append({**{k:getattr(row,k) for k in KEY},**info,**{f'{k}_changed':a!=b for k,a,b in zip(['question','citation','context'],before,after)}})
    return features,pd.DataFrame(audit)

def select_setting(history):
    return history.sort_values(['val_macro_f1','learning_rate','epoch'],ascending=[False,True,True]).iloc[0]
