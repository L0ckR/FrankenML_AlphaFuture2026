#!/usr/bin/env python3
"""Matched-seed semantic-feature ablation, fixed ensemble weight .25.
No selection: compare the candidate already chosen on tune against same-seed
log/frequency ExtraTrees without physical features, on exposed development.
"""
from __future__ import annotations
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='4'
import json,sys,time
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from frankenml_features import FeatureBuilder
from v16_classification_development import metrics,macro
P=ROOT/'experiments/v16_original/classification';D=P/'semantic_features';OLD=ROOT/'experiments/local_v9/classification_shift'
def main():
 raw=pd.read_csv(ROOT/'official/multiclass/participants/train.csv');y,classes=pd.factorize(raw.pop('attack_cat'),sort=True);x=raw.drop(columns='id');s=dict(np.load(OLD/'split.npz'));tr,va=s['train'],s['valid'];groups=pd.util.hash_pandas_object(x.iloc[va],index=False).to_numpy();t,g=next(StratifiedGroupKFold(n_splits=2,shuffle=True,random_state=20261101).split(x.iloc[va],y[va],groups));pos={k:np.flatnonzero(np.isin(va,s[k])) for k in ['dev_random','dev_shift']};pos.update(tune=t,gate=g,valid=np.arange(len(va)));counts=np.bincount(y[tr],minlength=len(classes));w=(len(tr)/(len(classes)*counts[y[tr]]))**.5
 st=time.monotonic();builder=FeatureBuilder({'log_skew':True,'frequency':True},family='extra_trees');xt=builder.fit_transform(x.iloc[tr]);xv=builder.transform(x.iloc[va]);model=ExtraTreesClassifier(n_estimators=400,min_samples_leaf=2,max_features=.85,n_jobs=4,random_state=20261031)
 with threadpool_limits(limits=4):model.fit(xt,y[tr],sample_weight=w);p=model.predict_proba(xv)
 np.savez_compressed(D/'et_log_matched_seed.npz',validation=p)
 base=np.load(P/'baseline.npz')['validation'];physical=np.load(D/'et_physical_log.npz')['validation'];control=.75*base+.25*p;candidate=.75*base+.25*physical
 out={'scope':'previously_exposed_development_matched_seed_ablation','selection_performed':False,'fixed_blend_weight':.25,'seed':20261031,'seconds':time.monotonic()-st,'feature_count':xt.shape[1],'single_control':metrics(y[va],p,pos),'baseline':metrics(y[va],base,pos),'log_only_blend':metrics(y[va],control,pos),'physical_blend':metrics(y[va],candidate,pos),'physical_minus_log':{k:macro(y[va][ix],candidate[ix])-macro(y[va][ix],control[ix]) for k,ix in pos.items()}}
 (D/'matched_seed_ablation.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
