#!/usr/bin/env python3
"""One fit/accept experiment for class-specific decision costs on exposed dev.
Offsets are fitted exclusively on tune, serialized, and then evaluated once on
the group-disjoint gate. No old audit or official test labels are accessed.
"""
from __future__ import annotations
import hashlib,json,sys,time
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import classification_report
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from v16_classification_development import macro
OUT=ROOT/'experiments/v16_original/classification/costs';OLD=ROOT/'experiments/local_v9/classification_shift'

def save(n,d):(OUT/n).write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n')
def fit(y,p):
 k=p.shape[1];counts=np.bincount(y,minlength=k);offset=np.zeros(k);score=macro(y,p);trace=[]
 for iteration in range(3):
  changed=False
  for c in np.flatnonzero(counts>=20):
   best=score;chosen=offset[c]
   for value in np.linspace(-1.,1.,17):
    candidate=offset.copy();candidate[c]=value;value_score=macro(y,p*np.exp(candidate))
    if value_score>best+1e-5:best,chosen=value_score,value
   if chosen!=offset[c]:offset[c]=chosen;score=best;changed=True
  trace.append({'pass':iteration,'score':score,'offsets':offset.tolist()})
  if not changed:break
 shrink=counts/(counts+50.);offset*=shrink
 return {'kind':'class_log_offsets','offsets':offset.tolist(),'max_abs_before_shrink':1.,'min_tune_class_support':20,'shrinkage_pseudocount':50.,'tune_class_counts':counts.tolist(),'tune_baseline_macro_f1':macro(y,p),'tune_candidate_macro_f1':macro(y,p*np.exp(offset)),'trace':trace}
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 if (OUT/'gate.json').exists():raise SystemExit('Gate already revealed. No repeated fit/accept.')
 raw=pd.read_csv(ROOT/'official/multiclass/participants/train.csv');y,classes=pd.factorize(raw.pop('attack_cat'),sort=True);x=raw.drop(columns='id');s=dict(np.load(OLD/'split.npz'));va=s['valid'];groups=pd.util.hash_pandas_object(x.iloc[va],index=False).to_numpy();t,g=next(StratifiedGroupKFold(n_splits=2,shuffle=True,random_state=20261101).split(x.iloc[va],y[va],groups))
 p=.8*np.load(OLD/'domain_conditional.npz')['prediction'][va]+.2*np.load(OLD/'baseline_et.npz')['prediction'][va];y=y[va]
 frozen=fit(y[t],p[t]);frozen.update(scope='previously_exposed_development',classes=list(classes),fit_rows=len(t),gate_rows=len(g),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),gate_used_for_fit=False,acceptance_rule='gate_macro_f1_gain>.002 and paired_group_bootstrap_lower95>0',baseline='previously frozen v9 .8 domain_conditional + .2 ExtraTrees')
 save('frozen_offsets.json',frozen)
 # Only now evaluate gate, with serialized offsets.
 frozen=json.loads((OUT/'frozen_offsets.json').read_text());q=p*np.exp(frozen['offsets']);q/=q.sum(axis=1,keepdims=True)
 gain=macro(y[g],q[g])-macro(y[g],p[g]);ug,gi=np.unique(groups[g],return_inverse=True);rng=np.random.default_rng(20261102);diff=[]
 for _ in range(500):
  chosen=rng.integers(0,len(ug),len(ug));multiplicity=np.bincount(chosen,minlength=len(ug));rows=np.repeat(np.arange(len(g)),multiplicity[gi]);diff.append(macro(y[g][rows],q[g][rows])-macro(y[g][rows],p[g][rows]))
 ci=np.quantile(diff,[.025,.975]);report={'scope':'previously_exposed_development_only','baseline_gate_macro_f1':macro(y[g],p[g]),'candidate_gate_macro_f1':macro(y[g],q[g]),'gate_gain':gain,'paired_group_bootstrap_95':ci.tolist(),'accepted':bool(gain>.002 and ci[0]>0),'full_dev_baseline':macro(y,p),'full_dev_candidate':macro(y,q),'tune_gain':frozen['tune_candidate_macro_f1']-frozen['tune_baseline_macro_f1'],'official_test_labels_used':False,'old_audit_used':False,'per_class_gate_baseline':classification_report(y[g],p[g].argmax(1),target_names=list(classes),output_dict=True,zero_division=0),'per_class_gate_candidate':classification_report(y[g],q[g].argmax(1),target_names=list(classes),output_dict=True,zero_division=0),'frozen_offsets_sha256':hashlib.sha256((OUT/'frozen_offsets.json').read_bytes()).hexdigest()}
 save('gate.json',report);print(json.dumps({k:v for k,v in report.items() if not k.startswith('per_class')}))
if __name__=='__main__':main()
