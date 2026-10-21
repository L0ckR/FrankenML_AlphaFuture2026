#!/usr/bin/env python3
"""Train-only chronological experiments; year 5 remains sealed during discovery.

Original test labels do not exist and are never used. Experiments are replayable
with this file and the supplied public train.csv. All features fit inside train.
"""
from __future__ import annotations
import argparse, copy, json, os, sys, time
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import pandas as pd
from frankenml_models import fit_predict
from frankenml_data import load_task,make_split
from frankenml_hypotheses import temporal_history_hypotheses
from frankenml_search import initial_portfolio
from frankenml_supervised_features import TemporalHistoryEncoder

OUT=ROOT/'experiments/local_v8/regression'

def rmse(y,p): return float(np.sqrt(np.mean((np.asarray(y)-np.asarray(p))**2)))

def additional_lag_features(train, valid, y, history_config, mode):
    """Probe target-free lagged covariates, selected by training correlations.

    The means in each entity-period are joined only to strictly later periods.
    Key discovery and lag ranking see training rows only.
    """
    enc=TemporalHistoryEncoder(history_config)
    a=enc.fit_transform(train,y); b=enc.transform(valid)
    timecol=history_config['time_column']
    numeric=[]
    for c in train.select_dtypes(include='number'):
        if c==timecol or train[c].nunique()<8: continue
        if any(c in group for group in enc.key_definitions_): continue
        score=pd.Series(train[c].to_numpy()).corr(pd.Series(y),method='spearman')
        if np.isfinite(score): numeric.append((abs(score),c))
    numeric.sort(reverse=True)
    chosen=[c for _,c in numeric[:(4 if mode=='lags4' else 8)]]
    for gi,cols in enumerate(enc.key_definitions_[:1]):
        hist=pd.DataFrame({'__key':enc._entity_key(train,cols),'__time':enc._time_values(train)})
        for c in chosen: hist[c]=train[c].to_numpy()
        hist=hist.groupby(['__key','__time'],dropna=False,observed=True,as_index=False)[chosen].mean().sort_values('__time')
        for raw,output in [(train,a),(valid,b)]:
            q=pd.DataFrame({'__key':enc._entity_key(raw,cols),'__time':enc._time_values(raw),'__row':np.arange(len(raw))}).sort_values('__time')
            old=pd.merge_asof(q,hist,on='__time',by='__key',allow_exact_matches=False,direction='backward').sort_values('__row')
            for c in chosen:
                output[f'__lag_{gi}_{c}']=old[c].to_numpy()
                output[f'__delta_{gi}_{c}']=raw[c].to_numpy()-old[c].to_numpy()
    return a,b,chosen

def main():
    global OUT
    ap=argparse.ArgumentParser();ap.add_argument('--phase',default='discovery',choices=['discovery','confirm']);ap.add_argument('--only',default='');ap.add_argument('--output',default=str(OUT));args=ap.parse_args()
    OUT=Path(args.output)
    OUT.mkdir(parents=True,exist_ok=True)
    task=load_task(ROOT/'official/regression_task.md')
    tr,va,info=make_split(task)
    timecol=info['details']['column']; times=np.asarray(task.X[timecol],float)
    if args.phase=='discovery':
        periods=np.unique(times); cutoff=periods[-2]
        tr=np.flatnonzero(times<cutoff);va=np.flatnonzero(times==cutoff)
    else: cutoff=times[va].min()
    X=task.X.iloc[tr].reset_index(drop=True);V=task.X.iloc[va].reset_index(drop=True);y=task.y[tr];yv=task.y[va]
    local=copy.copy(task);local.X=X;local.y=y
    candidates=initial_portfolio('regression','rmse')
    histories,evidence=temporal_history_hypotheses(local,info,candidates)
    print(json.dumps({'phase':args.phase,'cutoff':float(cutoff),'train':len(X),'valid':len(V),'history_discovery':evidence}),flush=True)
    base=candidates[0]
    specs=[('baseline_lgb',copy.deepcopy(base),None),('baseline_cat',copy.deepcopy(candidates[1]),None)]
    if histories:
        h=histories[0];specs+=[('history_lgb',copy.deepcopy(h),None),('history_cat',copy.deepcopy(histories[1]),None)]
        for smooth in [0,10]:
            c=copy.deepcopy(h);c['features']['temporal_history']['smoothing']=smooth;specs.append((f'history_smooth{smooth}',c,None))
        for leaves,minleaf in [(15,50),(63,20),(127,10)]:
            c=copy.deepcopy(h);c['params'].update(n_estimators=2400,num_leaves=leaves,min_child_samples=minleaf,learning_rate=.035,max_bin=255);specs.append((f'history_lgb{leaves}',c,None))
        for mode in ['lags4','lags8']:
            c=copy.deepcopy(h);c['params'].update(n_estimators=2400,num_leaves=31,min_child_samples=25,learning_rate=.035,max_bin=255);specs.append((mode,c,mode))
        for family,base_c in [('lgb',h),('cat',histories[1])]:
            for offset in ['last_mean','mean']:
                c=copy.deepcopy(base_c)
                specs.append((f'resid_{offset}_{family}',c,'resid_'+offset))
        original=h['features']['temporal_history']['keys'][0]
        counts=X.groupby(original,observed=True,dropna=False)[timecol].nunique()
        repeated=counts.index[counts>=2]
        refinements=[]
        for col in X.select_dtypes(include='number'):
            if col in original+[timecol] or X[col].nunique()<20: continue
            stability=float((X.groupby(original,observed=True,dropna=False)[col].nunique(dropna=False).reindex(repeated)<=1).mean())
            if stability>=.85:refinements.append((stability,col))
        refinements.sort(reverse=True)
        if refinements and len(original)<5:
            refined=original+[refinements[0][1]]
            for family,base_c in [('lgb',h),('cat',histories[1])]:
                for variant in ['refined','both']:
                    c=copy.deepcopy(base_c);c['features']['temporal_history']['keys']=[refined] if variant=='refined' else [original,refined]
                    specs.append((f'key_{variant}_{family}',c,None))
                    specs.append((f'resid_key_{variant}_{family}',copy.deepcopy(c),'resid_last_mean'))
        c=copy.deepcopy(h);c['target_transform']='log1p';specs.append(('history_log',c,None))
        c=copy.deepcopy(histories[1]);c['params'].update(iterations=2400,depth=8,learning_rate=.04);specs.append(('history_cat8',c,None))
    if args.only:specs=[r for r in specs if r[0] in args.only.split(',')]
    path=OUT/f'{args.phase}.json';results=json.loads(path.read_text()) if path.exists() else []
    done={r['name'] for r in results};preds={}
    for name,c,mode in specs:
        if name in done:
            p=OUT/f'{args.phase}_{name}.npy'
            if p.exists():preds[name]=np.load(p)
            continue
        start=time.monotonic();a,b=X,V;chosen=[]
        if args.phase=='confirm':
            previous=next(r for r in json.loads((OUT/'discovery.json').read_text()) if r['name']==name)
            c['params']['best_iteration']=previous['best_iteration']
        probe_candidate=copy.deepcopy(c)
        offset_train=np.zeros(len(X));offset_valid=np.zeros(len(V))
        if mode and mode.startswith('resid_'):
            enc=TemporalHistoryEncoder(c['features'].pop('temporal_history'));a=enc.fit_transform(X,y);b=enc.transform(V)
            col='__history_0_'+mode[len('resid_'):]
            offset_train=a[col].to_numpy();offset_valid=b[col].to_numpy()
        elif mode:
            a,b,chosen=additional_lag_features(X,V,y,c['features'].pop('temporal_history'),mode)
        result=fit_predict(a,y-offset_train,b,b,task_type='regression',metric='rmse',n_classes=0,candidate=c,seed=2026,threads=4,max_seconds=240,y_valid=yv-offset_valid if args.phase=='discovery' else None)
        pred=result['valid_pred']+offset_valid;preds[name]=pred
        rec={'name':name,'phase':args.phase,'score':rmse(yv,pred),'seconds':time.monotonic()-start,'best_iteration':result['best_iteration'],'candidate':probe_candidate,'probe_transformation':mode,'early_stopping_uses_validation':args.phase=='discovery','selected_lag_columns':chosen,'features':sorted(result['feature_importance'].items(),key=lambda r:-r[1])[:15],'train_rows':len(X),'valid_rows':len(V),'train_max_period':float(times[tr].max()),'valid_period':float(cutoff)}
        results.append(rec);path.write_text(json.dumps(results,indent=2));np.save(OUT/f'{args.phase}_{name}.npy',pred)
        print(json.dumps(rec),flush=True)
    if preds:
        best=min(preds,key=lambda k:rmse(yv,preds[k]));blends=[]
        for other,p in preds.items():
            if other==best:continue
            for weight in [.25,.5,.75]:
                blends.append({'a':best,'b':other,'a_weight':weight,'score':rmse(yv,weight*preds[best]+(1-weight)*p)})
        blends.sort(key=lambda r:r['score']);(OUT/f'{args.phase}_blends.json').write_text(json.dumps(blends,indent=2));print('BLENDS',json.dumps(blends[:8]),flush=True)
if __name__=='__main__': main()
