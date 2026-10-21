#!/usr/bin/env python3
"""Original-task DEVELOPMENT probes. Old v9 splits are exposed; no unseen claim.

New hypothesis: metric-aware stopping can pick very early unstable multiclass
checkpoints. Compare fixed learning curves with prior/cost corrections selected
on one development half and checked on the other, not on previous audit rows.
No official test labels or external data are read.
"""
from __future__ import annotations
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='4'
import hashlib,json,sys,time
from pathlib import Path
import numpy as np,pandas as pd
import lightgbm as lgb
from sklearn.metrics import classification_report,confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from frankenml_features import FeatureBuilder
OUT=ROOT/'experiments/v16_original/classification'
OLD=ROOT/'experiments/local_v9/classification_shift'
SEED=20261031

def save(name,v):
    (OUT/name).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def macro(y,p):
    z=np.argmax(p,axis=1); k=p.shape[1]
    a=np.bincount(y,minlength=k);b=np.bincount(z,minlength=k)
    tp=np.bincount(y[z==y],minlength=k)
    return float(np.mean(2*tp/np.maximum(a+b,1)))
def metrics(y,p,idx):
    return {key:macro(y[rows],p[rows]) for key,rows in idx.items()}
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(ROOT/'official/multiclass/participants/train.csv')
    y,classes=pd.factorize(raw.pop('attack_cat'),sort=True);x=raw.drop(columns='id')
    groups=pd.util.hash_pandas_object(x,index=False).to_numpy()
    with np.load(OLD/'split.npz') as f: split={k:f[k] for k in f.files}
    tr,va=split['train'],split['valid'];count=np.bincount(y[tr],minlength=len(classes));prior=count/count.sum()
    t,g=next(StratifiedGroupKFold(n_splits=2,shuffle=True,random_state=20261101).split(x.iloc[va],y[va],groups[va]))
    positions={k:np.flatnonzero(np.isin(va,split[k])) for k in ['dev_random','dev_shift']}
    positions.update(valid=np.arange(len(va)),tune=t,gate=g)
    baseline=.8*np.load(OLD/'domain_conditional.npz')['prediction'][va]+.2*np.load(OLD/'baseline_et.npz')['prediction'][va]
    np.savez_compressed(OUT/'baseline.npz',validation=baseline)
    ratio=np.load(OLD/'domain.npz')['importance_ratio'][tr]
    dw=np.clip(ratio,.2,5);dw/=np.bincount(y[tr],weights=dw,minlength=len(classes))[y[tr]]/count[y[tr]]
    # All recipes fixed before these new fits. Audit splits deliberately unused.
    specs=[
      dict(name='lgb_p05_curve',power=.5,leaves=63,child=35,reg=5,domain=True,features={}),
      dict(name='lgb_p0_curve',power=0.,leaves=63,child=35,reg=5,domain=True,features={}),
      dict(name='lgb_p05_smallleaf',power=.5,leaves=127,child=5,reg=2,domain=True,features={}),
      dict(name='lgb_p05_largereg',power=.5,leaves=31,child=50,reg=20,domain=True,features={}),
      dict(name='lgb_p05_onehot',power=.5,leaves=63,child=20,reg=5,domain=True,features={},onehot=True),
      dict(name='lgb_p05_features',power=.5,leaves=63,child=35,reg=5,domain=True,features={'log_skew':True,'frequency':True,'category_interactions':True,'pairwise_numeric':True}),
    ]
    proto={'status':'development_all_splits_previously_exposed','train_rows':len(tr),'valid_rows':len(va),'audit_scored':False,'test_labels_read':False,'split_source':str(OLD/'split.npz'),'seed':SEED,'threads':4,'cpu_affinity':sorted(os.sched_getaffinity(0)),'candidate_specs':specs,'snapshots':[15,25,50,100,200,400,800],'calibration_exponents':[-.5,-.25,0,.25,.5],'selection_rule':'best macro-F1 on tune; gate is diagnostic only and not used to choose candidate','baseline_scores':metrics(y[va],baseline,positions),'class_counts':dict(zip(classes,count.tolist())),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    save('protocol.json',proto)
    # Empirical ambiguity among exact-feature groups. Upper bound is accuracy,
    # not macro-F1, and it is not an estimate of official test performance.
    tab=pd.crosstab(groups,y);conflict=tab.gt(0).sum(axis=1)>1
    diagnostic={'rows':len(x),'unique_feature_groups':len(tab),'duplicate_rows':len(x)-len(tab),'conflicting_groups':int(conflict.sum()),'conflicting_rows':int(tab.loc[conflict].sum().sum()),'empirical_exact_feature_accuracy_ceiling':float(tab.max(axis=1).sum()/len(x)),'class_counts':dict(zip(classes,np.bincount(y,minlength=len(classes)).tolist())),'baseline_classification_report':classification_report(y[va],baseline.argmax(1),target_names=list(classes),output_dict=True,zero_division=0),'baseline_confusion_matrix':confusion_matrix(y[va],baseline.argmax(1)).tolist()}
    save('diagnostics.json',diagnostic)
    rows=[]; predictions={}
    for spec in specs:
        start=time.monotonic();name=spec['name'];path=OUT/(name+'.json')
        if path.exists():
            meta=json.loads(path.read_text());predictions[name]=np.load(OUT/(name+'.npz'))['validation'];rows.append(meta);continue
        builder=FeatureBuilder(spec['features'],family='lightgbm');xt=builder.fit_transform(x.iloc[tr]);xv=builder.transform(x.iloc[va])
        w=(len(tr)/(len(classes)*count[y[tr]]))**spec['power']
        if spec['domain']:w*=dw
        w/=w.mean()
        params=dict(n_estimators=800,num_leaves=spec['leaves'],min_child_samples=spec['child'],reg_lambda=spec['reg'],learning_rate=.04,colsample_bytree=.9,subsample=.85,subsample_freq=1,reg_alpha=.05,max_bin=255,n_jobs=4,random_state=SEED,verbosity=-1,deterministic=True,force_col_wise=True,objective='multiclass')
        if spec.get('onehot'):params.update(max_cat_to_onehot=256,cat_smooth=0,cat_l2=0)
        model=lgb.LGBMClassifier(**params)
        with threadpool_limits(limits=4):
            model.fit(xt,y[tr],sample_weight=w)
            curve=[];best=None;bestp=None
            for step in proto['snapshots']:
                p=model.predict_proba(xv,num_iteration=step)
                for exponent in proto['calibration_exponents']:
                    q=p*prior[None,:]**(-exponent);q/=q.sum(axis=1,keepdims=True)
                    item={'iterations':step,'exponent':exponent,'scores':metrics(y[va],q,positions)}
                    curve.append(item)
                    if best is None or item['scores']['tune']>best['scores']['tune']:
                        best=item;bestp=q
        meta={'name':name,'spec':spec,'params':params,'seconds':time.monotonic()-start,'selected_on_tune':best,'curve':curve,'feature_count':xt.shape[1]}
        np.savez_compressed(OUT/(name+'.npz'),validation=bestp,raw_final=model.predict_proba(xv))
        save(name+'.json',meta);rows.append(meta);predictions[name]=bestp
        print(json.dumps({k:meta[k] for k in ['name','seconds','selected_on_tune','feature_count']}),flush=True)
    best=max(rows,key=lambda r:r['selected_on_tune']['scores']['tune'])
    blend=[]
    for name,p in predictions.items():
        for weight in [.1,.25,.5,.75,1.]:
            q=baseline*(1-weight)+p*weight
            blend.append({'candidate':name,'weight':weight,'scores':metrics(y[va],q,positions)})
    chosen=max(blend,key=lambda r:r['scores']['tune'])
    save('summary.json',{'status':'development_diagnostic','baseline':proto['baseline_scores'],'best_single_tune':best['name'],'selected_blend_on_tune':chosen,'trials':[{k:r[k] for k in ['name','seconds','selected_on_tune']} for r in rows],'blends':blend,'selection_did_not_use_audit':True,'unseen_quality_claim':False})
    print(json.dumps({'baseline':proto['baseline_scores'],'selected_blend_on_tune':chosen}),flush=True)
if __name__=='__main__':main()
