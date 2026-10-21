#!/usr/bin/env python3
"""Development follow-up: row multiplicity and contradictory group treatment.
Only old exposed dev rows are scored; original held-out labels are not read.
"""
from __future__ import annotations
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='4'
import json,sys,time,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits
import lightgbm as lgb
from catboost import CatBoostClassifier
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from frankenml_features import FeatureBuilder
from v16_classification_development import macro,metrics
OUT=ROOT/'experiments/v16_original/classification/overlap';OLD=ROOT/'experiments/local_v9/classification_shift';SEED=20261102

def save(n,v):(OUT/n).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 raw=pd.read_csv(ROOT/'official/multiclass/participants/train.csv');y,classes=pd.factorize(raw.pop('attack_cat'),sort=True);x=raw.drop(columns='id');groups=pd.util.hash_pandas_object(x,index=False).to_numpy();split=dict(np.load(OLD/'split.npz'));tr,va=split['train'],split['valid'];count=np.bincount(y[tr],minlength=len(classes));prior=count/count.sum()
 t,g=next(StratifiedGroupKFold(n_splits=2,shuffle=True,random_state=20261101).split(x.iloc[va],y[va],groups[va]));positions={k:np.flatnonzero(np.isin(va,split[k])) for k in ['dev_random','dev_shift']};positions.update(valid=np.arange(len(va)),tune=t,gate=g)
 baseline=.8*np.load(OLD/'domain_conditional.npz')['prediction'][va]+.2*np.load(OLD/'baseline_et.npz')['prediction'][va];base_scores=metrics(y[va],baseline,positions)
 ratio=np.load(OLD/'domain.npz')['importance_ratio'][tr];dw=np.clip(ratio,.2,5);dw/=np.bincount(y[tr],weights=dw,minlength=len(classes))[y[tr]]/count[y[tr]]
 train_groups,unq=pd.factorize(groups[tr]);sz=np.bincount(train_groups);ct=pd.crosstab(train_groups,y[tr]).to_numpy();purity=ct.max(axis=1)/ct.sum(axis=1)
 specs=[dict(name='lgb_group_sqrt',family='lightgbm',group_power=.5),dict(name='lgb_group_inverse',family='lightgbm',group_power=1.),dict(name='lgb_purity',family='lightgbm',purity_power=1.),dict(name='et_group_sqrt_log',family='extra_trees',group_power=.5,log=True),dict(name='et_log',family='extra_trees',log=True),dict(name='cat_ova',family='catboost',loss='MultiClassOneVsAll'),dict(name='cat_multiclass',family='catboost',loss='MultiClass')]
 save('protocol.json',{'scope':'development previously exposed; no unseen claim','specs':specs,'baseline_scores':base_scores,'selection':'fixed snapshots and global prior exponent selected only on tune; gate diagnostic','seed':SEED,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'train_rows':len(tr),'valid_rows':len(va),'audit_used':False,'official_test_labels_used':False})
 rows=[];blends=[]
 for spec in specs:
  start=time.monotonic();name=spec['name'];path=OUT/(name+'.json')
  if path.exists():meta=json.loads(path.read_text());rows.append(meta);p=np.load(OUT/(name+'.npz'))['validation']
  else:
   family=spec['family'];builder=FeatureBuilder({'log_skew':True,'frequency':True} if spec.get('log') else {},family=family);xt=builder.fit_transform(x.iloc[tr]);xv=builder.transform(x.iloc[va]);w=(len(tr)/(len(classes)*count[y[tr]]))**.5
   if family=='lightgbm':w*=dw
   gw=sz[train_groups]**(-spec.get('group_power',0.))*purity[train_groups]**spec.get('purity_power',0.)
   gw/=np.bincount(y[tr],weights=gw,minlength=len(classes))[y[tr]]/count[y[tr]];w*=gw;w/=w.mean()
   if family=='lightgbm':
    model=lgb.LGBMClassifier(n_estimators=500,num_leaves=63,min_child_samples=35,reg_lambda=5,learning_rate=.04,colsample_bytree=.9,subsample=.85,subsample_freq=1,reg_alpha=.05,max_bin=255,n_jobs=4,random_state=SEED,verbosity=-1,deterministic=True,force_col_wise=True,objective='multiclass');steps=[15,30,60,120,250,500]
   elif family=='extra_trees':model=ExtraTreesClassifier(n_estimators=400,min_samples_leaf=2,max_features=.85,n_jobs=4,random_state=SEED);steps=[400]
   else:model=CatBoostClassifier(iterations=600,depth=7,learning_rate=.05,l2_leaf_reg=5,border_count=128,loss_function=spec['loss'],thread_count=4,random_seed=SEED,verbose=False,allow_writing_files=False);steps=[75,150,300,600]
   with threadpool_limits(limits=4):
    if family=='catboost':model.fit(xt,y[tr],sample_weight=w,cat_features=builder.categorical_indices_)
    else:model.fit(xt,y[tr],sample_weight=w)
    curve=[];best=None;p=None
    for step in steps:
     q=model.predict_proba(xv,**({'num_iteration':step} if family=='lightgbm' else {'ntree_end':step} if family=='catboost' else {}))
     for power in [-.25,0,.25]:
      z=q*prior[None,:]**(-power);z/=z.sum(axis=1,keepdims=True);item={'iterations':step,'prior_exponent':power,'scores':metrics(y[va],z,positions)};curve.append(item)
      if best is None or item['scores']['tune']>best['scores']['tune']:best=item;p=z
   meta={'name':name,'spec':spec,'seconds':time.monotonic()-start,'selected_on_tune':best,'curve':curve,'feature_count':xt.shape[1]};save(name+'.json',meta);np.savez_compressed(OUT/(name+'.npz'),validation=p);rows.append(meta)
   print(json.dumps({k:meta[k] for k in ['name','seconds','selected_on_tune','feature_count']}),flush=True)
  for alpha in [.1,.25,.5,.75,1.]:blends.append({'name':name,'weight':alpha,'scores':metrics(y[va],(1-alpha)*baseline+alpha*p,positions)})
 chosen=max(blends,key=lambda z:z['scores']['tune']);save('summary.json',{'baseline':base_scores,'selected_on_tune':chosen,'trials':rows,'blends':blends,'unseen_quality_claim':False});print(json.dumps({'baseline':base_scores,'selected_on_tune':chosen}),flush=True)
if __name__=='__main__':main()
