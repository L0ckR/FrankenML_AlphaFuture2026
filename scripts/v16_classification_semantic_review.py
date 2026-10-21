#!/usr/bin/env python3
"""Post-selection uncertainty/error audit of the semantic-feature experiment.
This is descriptive development evidence, not an untouched evaluation.
"""
from __future__ import annotations
import json,sys,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import classification_report
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from v16_classification_development import macro
P=ROOT/'experiments/v16_original/classification';D=P/'semantic_features';OLD=ROOT/'experiments/local_v9/classification_shift'
def main():
 r=json.loads((D/'summary.json').read_text());selected=r['selected_on_tune'];raw=pd.read_csv(ROOT/'official/multiclass/participants/train.csv');y,classes=pd.factorize(raw.pop('attack_cat'),sort=True);s=dict(np.load(OLD/'split.npz'));va=s['valid'];x=raw.drop(columns='id').iloc[va];y=y[va];groups=pd.util.hash_pandas_object(x,index=False).to_numpy();t,g=next(StratifiedGroupKFold(n_splits=2,shuffle=True,random_state=20261101).split(x,y,groups))
 p=np.load(P/'baseline.npz')['validation'];new=np.load(D/(selected['name']+'.npz'))['validation'];q=(1-selected['weight'])*p+selected['weight']*new
 out={'scope':'previously_exposed_development_only; descriptive post-selection uncertainty','selection':selected,'old_audit_scored':False,'official_test_labels_used':False,'bootstrap_repetitions':1000,'bootstrap_seed':20261104,'per_class_gate_baseline':classification_report(y[g],p[g].argmax(1),target_names=list(classes),zero_division=0,output_dict=True),'per_class_gate_candidate':classification_report(y[g],q[g].argmax(1),target_names=list(classes),zero_division=0,output_dict=True),'frozen_summary_sha256':hashlib.sha256((D/'summary.json').read_bytes()).hexdigest()}
 for name,idx in [('gate',g),('all_development',np.arange(len(y)))]:
  u,gi=np.unique(groups[idx],return_inverse=True);rng=np.random.default_rng(20261104);diff=[]
  for _ in range(1000):
   counts=np.bincount(rng.integers(0,len(u),len(u)),minlength=len(u));sample=np.repeat(np.arange(len(idx)),counts[gi]);diff.append(macro(y[idx][sample],q[idx][sample])-macro(y[idx][sample],p[idx][sample]))
  out[name]={'baseline':macro(y[idx],p[idx]),'candidate':macro(y[idx],q[idx]),'difference':macro(y[idx],q[idx])-macro(y[idx],p[idx]),'paired_group_bootstrap_95':np.quantile(diff,[.025,.975]).tolist()}
 (D/'review.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if not k.startswith('per_class')}))
if __name__=='__main__':main()
