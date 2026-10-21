#!/usr/bin/env python3
"""Research-only physical flow features suggested by the supplied dictionary.
Dataset names/columns appear only in this experiment, never production code.
Uses existing exposed train/dev; no official test or old audit scoring.
"""
from __future__ import annotations
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='4'
import sys,json,time,hashlib
from pathlib import Path
import numpy as np,pandas as pd
import lightgbm as lgb
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from frankenml_features import FeatureBuilder
from v16_classification_development import macro,metrics
OUT=ROOT/'experiments/v16_original/classification/semantic_features';OLD=ROOT/'experiments/local_v9/classification_shift';SEED=20261031

def make_features(frame):
 z=frame.copy()
 for left,right in [('spkts','dpkts'),('sbytes','dbytes'),('sttl','dttl'),('sload','dload'),('sloss','dloss'),('sinpkt','dinpkt'),('sjit','djit'),('swin','dwin'),('smean','dmean'),('ct_srv_src','ct_srv_dst'),('ct_src_ltm','ct_dst_ltm'),('ct_src_dport_ltm','ct_dst_sport_ltm')]:
  a=frame[left].to_numpy(float);b=frame[right].to_numpy(float)
  z[left+'_'+right+'_asymmetry']=(a-b)/(np.abs(a)+np.abs(b)+1.)
  z[left+'_'+right+'_log_ratio']=np.log1p(np.maximum(a,0))-np.log1p(np.maximum(b,0))
  z[left+'_'+right+'_one_direction']=((a==0)^(b==0)).astype(int)
 for numerator,denominator in [('sloss','spkts'),('dloss','dpkts'),('response_body_len','dbytes'),('sbytes','spkts'),('dbytes','dpkts')]:z[numerator+'_per_'+denominator]=frame[numerator]/(frame[denominator].abs()+1.)
 for c in ['sttl','dttl','swin','dwin']:z[c+'_nominal']='v_'+frame[c].astype(str)
 return z

def save(n,d):(OUT/n).write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n')
def main():
 OUT.mkdir(parents=True,exist_ok=True);raw=pd.read_csv(ROOT/'official/multiclass/participants/train.csv');y,classes=pd.factorize(raw.pop('attack_cat'),sort=True);x=raw.drop(columns='id');groups=pd.util.hash_pandas_object(x,index=False).to_numpy();s=dict(np.load(OLD/'split.npz'));tr,va=s['train'],s['valid'];count=np.bincount(y[tr],minlength=len(classes));prior=count/count.sum();t,g=next(StratifiedGroupKFold(n_splits=2,shuffle=True,random_state=20261101).split(x.iloc[va],y[va],groups[va]));pos={k:np.flatnonzero(np.isin(va,s[k])) for k in ['dev_random','dev_shift']};pos.update(tune=t,gate=g,valid=np.arange(len(va)))
 baseline=.8*np.load(OLD/'domain_conditional.npz')['prediction'][va]+.2*np.load(OLD/'baseline_et.npz')['prediction'][va];base_scores=metrics(y[va],baseline,pos);ratio=np.load(OLD/'domain.npz')['importance_ratio'][tr];dw=np.clip(ratio,.2,5);dw/=np.bincount(y[tr],weights=dw,minlength=len(classes))[y[tr]]/count[y[tr]]
 specs=[{'name':'lgb_physical','family':'lightgbm','features':True},{'name':'lgb_physical_smallleaf','family':'lightgbm','features':True,'child':10},{'name':'et_physical_log','family':'extra_trees','features':True}]
 save('protocol.json',{'status':'exposed development only','specs':specs,'baseline_scores':base_scores,'feature_fit':'row_local_no_target_no_test','dictionary':'official/multiclass/participants/data_dictionary.csv','selection':'highest tune MacroF1; gate diagnostic only','seed':SEED,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
 xf=make_features(x);rows=[];blends=[]
 for spec in specs:
  st=time.monotonic();family=spec['family'];name=spec['name'];builder=FeatureBuilder({'log_skew':True,'frequency':True} if family=='extra_trees' else {},family=family);xt=builder.fit_transform(xf.iloc[tr]);xv=builder.transform(xf.iloc[va]);w=(len(tr)/(len(classes)*count[y[tr]]))**.5
  if family=='lightgbm':
   w*=dw;w/=w.mean();model=lgb.LGBMClassifier(n_estimators=500,num_leaves=63,min_child_samples=spec.get('child',35),reg_lambda=5,learning_rate=.04,colsample_bytree=.9,subsample=.85,subsample_freq=1,reg_alpha=.05,max_bin=255,n_jobs=4,random_state=SEED,verbosity=-1,deterministic=True,force_col_wise=True,objective='multiclass');steps=[15,30,60,120,250,500]
  else:model=ExtraTreesClassifier(n_estimators=400,min_samples_leaf=2,max_features=.85,n_jobs=4,random_state=SEED);steps=[400]
  with threadpool_limits(limits=4):
   model.fit(xt,y[tr],sample_weight=w);curve=[];best=None;pred=None
   for step in steps:
    p=model.predict_proba(xv,**({'num_iteration':step} if family=='lightgbm' else {}))
    for e in [-.25,0,.25]:
     q=p*prior[None,:]**(-e);q/=q.sum(axis=1,keepdims=True);r={'iterations':step,'prior_exponent':e,'scores':metrics(y[va],q,pos)};curve.append(r)
     if best is None or r['scores']['tune']>best['scores']['tune']:best=r;pred=q
  row={'name':name,'feature_count':xt.shape[1],'seconds':time.monotonic()-st,'selected_on_tune':best,'curve':curve};save(name+'.json',row);np.savez_compressed(OUT/(name+'.npz'),validation=pred);rows.append(row);print(json.dumps({k:row[k] for k in ['name','feature_count','seconds','selected_on_tune']}),flush=True)
  for alpha in [.1,.25,.5,.75,1.]:blends.append({'name':name,'weight':alpha,'scores':metrics(y[va],(1-alpha)*baseline+alpha*pred,pos)})
 chosen=max(blends,key=lambda r:r['scores']['tune']);save('summary.json',{'baseline':base_scores,'selected_on_tune':chosen,'trials':rows,'blends':blends,'unseen_quality_claim':False});print(json.dumps({'baseline':base_scores,'selected_on_tune':chosen}),flush=True)
if __name__=='__main__':main()
