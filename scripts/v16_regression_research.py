#!/usr/bin/env python3
"""Development-only regression ablations on already exposed chronological periods.
Every history feature is train-fitted and strictly past-only; no official test labels.
"""
from __future__ import annotations
import os
os.environ['OMP_NUM_THREADS']='4';os.environ['OPENBLAS_NUM_THREADS']='4';os.environ['MKL_NUM_THREADS']='4'
import argparse,copy,hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np,pandas as pd
from frankenml_data import load_task,make_split
from frankenml_search import initial_portfolio
from frankenml_hypotheses import temporal_history_hypotheses
from frankenml_features import FeatureBuilder
from research_regression_v9 import encode

def fit_model(a,y,b,yv,family,objective='regression',iterations=None):
 builder=FeatureBuilder({},family=family);aa=builder.fit_transform(a);bb=builder.transform(b)
 if family=='lightgbm':
  import lightgbm as lgb
  params=dict(n_estimators=iterations or 1500,learning_rate=.04,num_leaves=31,min_child_samples=30,colsample_bytree=.9,subsample=.85,subsample_freq=1,reg_alpha=.05,reg_lambda=3.,max_bin=255,n_jobs=4,random_state=20261022,verbosity=-1,deterministic=True,force_col_wise=True,metric='None',objective=objective)
  if objective=='fair':params['fair_c']=max(float(np.median(np.abs(y-np.median(y)))),1.)
  m=lgb.LGBMRegressor(**params);kw={} if iterations else dict(eval_set=[(bb,yv)],eval_metric='rmse',callbacks=[lgb.early_stopping(100,verbose=False),lgb.log_evaluation(0)])
  m.fit(aa,y,**kw);best=int(m.best_iteration_ or m.n_estimators_)
 else:
  from catboost import CatBoostRegressor
  params=dict(iterations=iterations or 1500,learning_rate=.055,depth=6,l2_leaf_reg=5.,border_count=128,random_seed=20261022,thread_count=4,allow_writing_files=False,verbose=False,loss_function='RMSE')
  m=CatBoostRegressor(**params);kw={} if iterations else dict(eval_set=(bb,yv),early_stopping_rounds=100,use_best_model=True)
  m.fit(aa,y,cat_features=builder.categorical_indices_,**kw);best=int(m.tree_count_)
 return m.predict(bb),best,params

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',default='experiments/v16_original/regression');ap.add_argument('--periods',default='3,4,5');args=ap.parse_args();out=ROOT/args.output;out.mkdir(parents=True,exist_ok=True)
 task=load_task(ROOT/'official/regression_task.md');_,_,split=make_split(task);tc=split['details']['column'];times=task.X[tc].to_numpy();results=[];record=[]
 # Fixed hypotheses, before measuring these new fits. Every evaluation below is development.
 specs=[('raw_all_lgb','raw','all','lightgbm','regression'),('raw_all_cat','raw','all','catboost','regression'),('raw_entity_lgb','raw','entity','lightgbm','regression'),('raw_entity_cat','raw','entity','catboost','regression'),('hist_fair','baseline','all','lightgbm','fair'),('hist_delta_fair','delta1','all','lightgbm','fair'),('hist_delta_cat','delta1','all','catboost','regression'),('hist_delta_entity_fair','delta1','entity','lightgbm','fair'),('hist_delta_entity_cat','delta1','entity','catboost','regression'),('warm_delta_fair','delta1','warm','lightgbm','fair'),('warm_delta_cat','delta1','warm','catboost','regression')]
 (out/'protocol.json').write_text(json.dumps(dict(status='development_only_already_exposed_periods',task_train_sha256=hashlib.sha256((ROOT/'official/regression/participants/train.csv').read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),specs=specs,periods=args.periods,seed=20261022,threads=4,selection='same-period early stopping: diagnostic, not independent evaluation'),indent=2))
 for period in map(int,args.periods.split(',')):
  X=task.X[times<period].reset_index(drop=True);V=task.X[times==period].reset_index(drop=True);y=task.y[times<period];yv=task.y[times==period];local=copy.copy(task);local.X=X;local.y=y
  recipes,evidence=temporal_history_hypotheses(local,split,initial_portfolio('regression','rmse'));cfg=next(c for c in recipes if c['changed_component']=='historical_residual')['features']['temporal_history'];encodes={k:encode(X,V,y,cfg,k) for k in ['baseline','delta1']};basea,baseb,oa,ob,_=encodes['baseline'];cold=baseb['__history_0_cold_start'].to_numpy().astype(bool);preds={}
  # Features varying within a period and entity-like group, rather than shared weather context.
  group_cols=[tc]+[c for c in X if X[c].dtype=='object' and 2<=X[c].nunique()<=20]
  eligible=[c for c in X.select_dtypes(include='number') if c not in group_cols and float(X.groupby(group_cols,dropna=False)[c].nunique().median())>=8]
  entity_cols=list(dict.fromkeys([c for c in X if X[c].dtype=='object']+eligible))
  for name,mode,subset,family,obj in specs:
   start=time.monotonic()
   if mode=='raw':a,b=X.copy(),V.copy();offa=np.zeros(len(a));offb=np.zeros(len(b));cols=[]
   else:a,b,offa,offb,cols=encodes[mode];a=a.copy();b=b.copy()
   if subset=='entity':
    kept=[c for c in a if c in entity_cols or c.startswith('__')];a=a[kept];b=b[kept]
   mask=np.ones(len(a),dtype=bool)
   if subset=='warm':mask=~a['__history_0_cold_start'].to_numpy().astype(bool)
   if subset=='warm':
    p_w,best,params=fit_model(a.loc[mask].reset_index(drop=True),(y-offa)[mask],b.loc[~cold].reset_index(drop=True),(yv-offb)[~cold],family,obj);p=preds['raw_entity_'+('lgb' if family=='lightgbm' else 'cat')].copy();p[~cold]=p_w+offb[~cold]
   else:p,best,params=fit_model(a.loc[mask].reset_index(drop=True),(y-offa)[mask],b,yv-offb,family,obj);p=p+offb
   preds[name]=p;np.save(out/f'p{period}_{name}.npy',p)
   slices={key:dict(n=int(m.sum()),rmse=float(np.mean((p[m]-yv[m])**2)**.5)) for key,m in [('all',np.ones(len(yv),bool)),('cold',cold),('warm',~cold)] if m.any()}
   r=dict(period=period,name=name,rmse=slices['all']['rmse'],slices=slices,iterations=best,seconds=time.monotonic()-start,params=params,features=list(a.columns),history=cfg if mode!='raw' else None,lag_columns=cols,entity_columns=entity_cols,train_rows=int(mask.sum()),validation_rows=len(b));results.append(r);(out/'results.json').write_text(json.dumps(results,indent=2));print(json.dumps({k:r[k] for k in ['period','name','rmse','slices','iterations','seconds']}),flush=True)
  for key in ['hist_fair','hist_delta_fair','hist_delta_cat','hist_delta_entity_fair','hist_delta_entity_cat']:
   for coldkey in ['raw_all_lgb','raw_all_cat','raw_entity_lgb','raw_entity_cat']:
    p=np.where(cold,preds[coldkey],preds[key]);r=dict(period=period,name=key+'__cold_'+coldkey,rmse=float(np.mean((p-yv)**2)**.5),type='posthoc_diagnostic_hard_gate');record.append(r)
  # No final model chosen automatically from these multi-ablation diagnostics.
  (out/'gates.json').write_text(json.dumps(record,indent=2))
if __name__=='__main__':main()
