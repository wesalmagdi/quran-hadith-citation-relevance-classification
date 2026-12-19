import pandas as pd
import pytest
from src.phase2_arabert import encode_pair, select_setting
from src.member5_comparison import align
class Tokenizer:
    sep_token_id=102
    def encode(self,s,add_special_tokens=False): return [int(x) for x in s.split()]
    def num_special_tokens_to_add(self,pair=True): return 3
    def prepare_for_model(self,q,pair_ids,**kw): return {'input_ids':[101]+q+[102]+pair_ids+[102]}
@pytest.mark.parametrize('limit,cut',[(20,'none'),(9,'context'),(7,'citation')])
def test_budget(limit,cut):
    e,a=encode_pair(Tokenizer(),'1 2','3 4','5 6 7 8',limit)
    assert a['cut']==cut and len(e['input_ids'])<=limit
    assert e['input_ids'][:4]==[101,1,2,102]
    assert 3 in e['input_ids']
def test_empty():
    with pytest.raises(ValueError): encode_pair(Tokenizer(),'1','','',10)
def test_selection():
    h=pd.DataFrame({'learning_rate':[3e-5,2e-5,2e-5],'epoch':[1,2,1],'val_macro_f1':[.7,.7,.7]})
    assert select_setting(h).epoch==1

def test_alignment(tmp_path):
    g=pd.DataFrame({'question_id':['q1','q2'],'Response_ID':['r1','r2'],'Annotation_ID':['1','2']})
    p=tmp_path/'p.csv'; g.assign(prediction=[0,1]).iloc[::-1].to_csv(p,index=False)
    assert align(g,p).tolist()==[0,1]
    g.assign(prediction=[0,2]).to_csv(p,index=False)
    with pytest.raises(ValueError): align(g,p)
