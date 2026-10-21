import sys,json,tempfile,time,copy
from pathlib import Path
from types import SimpleNamespace
import numpy as np,pandas as pd
version=sys.argv[1]
import zipfile
_source=tempfile.TemporaryDirectory(prefix='frankenml_archive_probe_')
_archive=Path(__file__).resolve().parents[2]/'submissions'/f'frankenml_solution_{version}_flat.zip'
with zipfile.ZipFile(_archive) as _zip:
    for _name in _zip.namelist():
        if Path(_name).name != _name:
            raise ValueError('Expected flat audited archive')
        (Path(_source.name)/_name).write_bytes(_zip.read(_name))
sys.path.insert(0,_source.name)
from frankenml_engine import Engine
from frankenml_config import Config
from frankenml_metrics import score_predictions
with tempfile.TemporaryDirectory(prefix='frankenml_refit_probe_') as td:
 e=Engine.__new__(Engine);e.config=Config(seconds=60,max_models=3,llm=False);e.directory=Path(td)
 e.task=SimpleNamespace(X=pd.DataFrame({'x':np.arange(100)}),task_type='classification',metric='macro_f1',classes=list(range(10)),y=np.arange(100)%10,groups=None)
 e.train_idx=np.arange(80);e.valid_idx=np.arange(80,100);e.y_valid=np.arange(20)%10
 good=np.eye(10)[e.y_valid];bad=np.roll(good,1,axis=1);e.successes=[];members=[]
 for i,(family,cost,pred,weight) in enumerate([('catboost',100.,good,.7),('lightgbm',5.,bad,.3)]):
  c={'family':family,'params':{},'features':{},'target_transform':'none','class_weight_power':0.,'parent_id':None}
  r={'trial_id':f't{i}','candidate':c,'elapsed_seconds':cost,'actual_training_rows':80,'utility':1.-i,'score':1.-i,'best_iteration':20,'origin':'builtin','status':'ok'}
  e.successes.append((r,pred,pred.copy()));members.append({'trial_id':f't{i}','candidate':c,'weight':weight,'best_iteration':20,'trial_seconds':cost})
 e.records=[r for r,_,_ in e.successes];e.best_state={'members':members,'score':1.,'weights':np.array([.7,.3]),'postprocess':{'kind':'identity'}}
 state=copy.deepcopy(e.best_state);e.select=lambda **kwargs:copy.deepcopy(state)
 e.refit_records=[];e.refitted_models={};e.remaining=lambda:60.;writes=[];calls=[]
 e._write=lambda prediction,source,score=None,members=None:writes.append({'prediction':prediction,'score':score,'member_ids':[m['trial_id'] for m in members]})
 def worker(candidate,identifier,allowance,full):
  calls.append({'trial_id':identifier,'allowance':allowance})
  if identifier=='refit_t0':return {'trial_id':identifier,'status':'timeout'},None,None
  return {'trial_id':identifier,'status':'ok','best_iteration':20,'actual_training_rows':100,'actual_training_target_rows':100,'actual_validation_rows':0,'metadata':{'cooperative_deadline_reached':False},'training_completed':True},None,bad.copy()
 e.run_trial=worker;e.finalize()
 result={'version':version,'scope':'synthetic mocked model outputs and worker statuses; no training and no official test labels','available_seconds':60,'pre_refit_inner_macro_f1':1.,'model_costs':[100,5],'calls':calls,'published_member_ids':writes[-1]['member_ids'],'published_synthetic_macro_f1':score_predictions(e.y_valid,writes[-1]['prediction'],'macro_f1'),'published_recorded_inner_score':writes[-1]['score'],'final_state_member_ids':[m['trial_id'] for m in e.best_state['members']]}
 out=Path(__file__).resolve().parent;out.mkdir(exist_ok=True,parents=True);(out/f'classification_{version}_refit_probe.json').write_text(json.dumps(result,indent=2))
 print(json.dumps(result))
