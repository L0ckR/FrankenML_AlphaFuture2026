#!/usr/bin/env python3
"""V9 regression probes; all historical labels strictly precede query periods."""
from __future__ import annotations
import argparse,copy,json,os,sys,time
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,pandas as pd
from frankenml_data import load_task,make_split
from frankenml_search import initial_portfolio
from frankenml_hypotheses import temporal_history_hypotheses
from frankenml_supervised_features import TemporalHistoryEncoder
from frankenml_models import fit_predict
OUT=ROOT/'experiments/local_v9/regression'

def encode(train,query,y,config,mode):
 enc=TemporalHistoryEncoder(config);a=enc.fit_transform(train,y);b=enc.transform(query)
 tc=config['time_column'];keys=config['keys'][0];anchor=keys[0]
 ta=enc._time_values(train);tq=enc._time_values(query)
 numeric=[]
 for c in train.select_dtypes(include='number'):
  if c in keys+[tc] or train[c].nunique()<8:continue
  corr=pd.Series(train[c].to_numpy()).corr(pd.Series(y),method='spearman')
  if np.isfinite(corr):numeric.append((abs(corr),str(c)))
 numeric.sort(key=lambda z:(-z[0],z[1]));cols=[c for _,c in numeric[:(1 if mode=='delta1' else 4)]]
 if mode=='baseline':return a,b,enc.prediction_baseline(a),enc.prediction_baseline(b),[]
 if mode.startswith('delta') or mode=='trend':
  hist=pd.DataFrame({'__key':enc._entity_key(train,keys),'__time':ta,'__target':y})
  for c in cols:hist[c]=train[c].to_numpy()
  hist=hist.groupby(['__key','__time'],dropna=False,observed=True,as_index=False)[['__target']+cols].mean().sort_values(['__key','__time'])
  hist['__older_target']=hist.groupby('__key')['__target'].shift(1)
  hist['__older_time']=hist.groupby('__key')['__time'].shift(1)
  hist['__old_time']=hist['__time'];hist=hist.sort_values('__time')
  for raw,encoded,tt in [(train,a,ta),(query,b,tq)]:
   q=pd.DataFrame({'__key':enc._entity_key(raw,keys),'__time':tt,'__row':np.arange(len(raw))}).sort_values('__time')
   old=pd.merge_asof(q,hist,on='__time',by='__key',allow_exact_matches=False,direction='backward').sort_values('__row')
   for c in cols:
    prev=old[c].to_numpy();now=raw[c].to_numpy();encoded['__prev_'+c]=prev;encoded['__diff_'+c]=now-prev
    scale=float(train[c].abs().median()) or 1
    encoded['__ratio_'+c]=(now-prev)/(np.abs(prev)+scale*.01)
    encoded['__lag_missing_'+c]=np.isnan(prev).astype(float)
   encoded['__time_since_previous']=tt-old['__old_time'].to_numpy()
   encoded['__target_previous_delta']=old['__target'].to_numpy()-old['__older_target'].to_numpy()
   encoded['__target_previous_slope']=(old['__target']-old['__older_target']).to_numpy()/(old['__old_time']-old['__older_time']).to_numpy()
  return a,b,enc.prediction_baseline(a),enc.prediction_baseline(b),cols
 if mode in ['forecast_delta','forecast_offset']:
  from frankenml_models import predict_bundle
  earliest=float(np.min(ta[np.isfinite(ta)]));period_models={}
  all_periods=np.unique(np.r_[ta,tq]);offsets=[]
  for raw,encoded,tt in [(train,a,ta),(query,b,tq)]:
   orig_offset=enc.prediction_baseline(encoded);forecast=np.zeros(len(raw));old_forecast=np.zeros(len(raw));known=np.zeros(len(raw),dtype=bool);available=np.zeros(len(raw),dtype=bool)
   for period in all_periods:
    rr=np.flatnonzero(tt==period);past=np.flatnonzero(ta<period)
    if not len(rr) or len(past)<50:continue
    available[rr]=True
    if period not in period_models:
     first={'family':'lightgbm','params':{'n_estimators':400,'num_leaves':15,'min_child_samples':40,'learning_rate':.04,'reg_lambda':5.},'features':{}}
     fit=fit_predict(train.iloc[past].reset_index(drop=True),y[past],None,raw.iloc[rr].reset_index(drop=True),task_type='regression',metric='rmse',n_classes=0,candidate=first,seed=2026,threads=4,max_seconds=90)
     period_models[period]=fit['model']
    model=period_models[period];forecast[rr]=predict_bundle(model,raw.iloc[rr].reset_index(drop=True));oldp=predict_bundle(model,train.iloc[past].reset_index(drop=True))
    hist=pd.DataFrame({'__key':enc._entity_key(train,keys).to_numpy()[past],'__time':ta[past],'__oldp':oldp})
    hist=hist.groupby(['__key','__time'],as_index=False)['__oldp'].mean().sort_values('__time').drop_duplicates('__key',keep='last').set_index('__key')['__oldp']
    vals=enc._entity_key(raw,keys).iloc[rr].map(hist).to_numpy();has=np.isfinite(vals);known[rr]=has;old_forecast[rr]=np.nan_to_num(vals)
   encoded['__forecast_now']=forecast;encoded['__forecast_prev']=old_forecast;encoded['__forecast_delta']=np.where(known,forecast-old_forecast,0);encoded['__forecast_history_residual']=np.where(known,orig_offset-old_forecast,0);encoded['__forecast_available']=available.astype(float)
   offset=orig_offset.copy()
   if mode=='forecast_offset':offset=np.where(known,orig_offset+forecast-old_forecast,forecast)
   offsets.append(offset)
  return a,b,*offsets,[]
 if mode.startswith('nearest'):
  threshold={'nearest001':.001,'nearest01':.01,'nearest1':.1}[mode]
  other=keys[1:];group=enc._entity_key(train,other)
  numerical=pd.to_numeric(train[anchor],errors='coerce').to_numpy(); transformed=np.sign(numerical)*np.log1p(np.abs(numerical))
  hist=pd.DataFrame({'__group':group,'__anchor':transformed,'__time':ta,'__target':y})
  for c in cols:hist[c]=train[c].to_numpy()
  hist=hist.dropna(subset=['__anchor','__time']).groupby(['__group','__anchor','__time'],dropna=False,observed=True,as_index=False)[['__target']+cols].mean()
  offsets=[]
  for raw,encoded,tt in [(train,a,ta),(query,b,tq)]:
   offset=enc.prediction_baseline(encoded);value=pd.to_numeric(raw[anchor],errors='coerce').to_numpy();value=np.sign(value)*np.log1p(np.abs(value));groups=enc._entity_key(raw,other).to_numpy()
   nearest=np.full(len(raw),np.nan);dist=np.full(len(raw),np.nan);lags={c:np.full(len(raw),np.nan) for c in cols}
   for period in np.unique(tt[np.isfinite(tt)]):
    source=hist[hist.__time<period].sort_values('__time').drop_duplicates(['__group','__anchor'],keep='last').copy()
    if not len(source):continue
    rows=np.flatnonzero((tt==period)&np.isfinite(value));q=pd.DataFrame({'__group':groups[rows],'__anchor':value[rows],'__row':rows}).sort_values('__anchor')
    source['__old_anchor']=source['__anchor'];matched=pd.merge_asof(q,source.sort_values('__anchor'),on='__anchor',by='__group',direction='nearest',tolerance=threshold).sort_values('__row')
    rr=matched['__row'].to_numpy();nearest[rr]=matched['__target'];dist[rr]=np.abs(matched['__anchor']-matched['__old_anchor'])
    for c in cols:lags[c][rr]=matched[c]
   found=np.isfinite(nearest);cold=encoded[enc.groups_[0].feature_names['cold_start']].to_numpy().astype(bool)
   offset[cold&found]=nearest[cold&found];encoded['__nearest_target']=nearest;encoded['__nearest_distance']=dist;encoded['__nearest_found']=found.astype(float)
   for c in cols:encoded['__nearest_prev_'+c]=lags[c];encoded['__nearest_diff_'+c]=raw[c].to_numpy()-lags[c]
   offsets.append(offset)
  return a,b,*offsets,cols
 raise ValueError(mode)

def custom_fit(a,ya,b,yb,c,weights=None,objective="regression",valid_scale=None):
 from frankenml_features import FeatureBuilder
 builder=FeatureBuilder(c.get('features',{}),family=c['family']);aa=builder.fit_transform(a);bb=builder.transform(b)
 if c['family']=='lightgbm':
  import lightgbm as lgb
  params=dict(n_estimators=1200,learning_rate=.04,num_leaves=31,min_child_samples=30,colsample_bytree=.9,subsample=.85,subsample_freq=1,reg_alpha=.05,reg_lambda=3.,max_bin=255)
  params.update(c['params']);params.update(n_jobs=4,random_state=2026,verbosity=-1,deterministic=True,force_col_wise=True,metric='None',objective=objective)
  if objective=='huber':params['alpha']=.9
  if objective=='fair':params['fair_c']=max(float(np.median(np.abs(ya-np.median(ya)))),1.)
  metric='rmse' if valid_scale is None else lambda truth,pred: ('raw_rmse',float(np.mean(((pred-truth)*valid_scale)**2)**.5),False)
  m=lgb.LGBMRegressor(**params);m.fit(aa,ya,sample_weight=weights,eval_set=[(bb,yb)],eval_metric=metric,callbacks=[lgb.early_stopping(75,verbose=False),lgb.log_evaluation(0)])
  best=m.best_iteration_
 else:
  from catboost import CatBoostRegressor
  params=dict(iterations=1200,depth=6,learning_rate=.06,l2_leaf_reg=5.,random_strength=.5);params.update(c['params'])
  params.update(random_seed=2026,thread_count=4,task_type='CPU',allow_writing_files=False,verbose=False,loss_function='RMSE',eval_metric='RMSE')
  m=CatBoostRegressor(**params);m.fit(aa,ya,sample_weight=weights,cat_features=builder.categorical_indices_,eval_set=(bb,yb),early_stopping_rounds=75,use_best_model=True)
  best=m.tree_count_
 return {'valid_pred':m.predict(bb),'best_iteration':best}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--cutoff',type=int,default=4);ap.add_argument('--only',default='');args=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True)
 task=load_task(ROOT/'official/regression_task.md');_,_,split=make_split(task);tc=split['details']['column'];times=task.X[tc].to_numpy();tr=times<args.cutoff;va=times==args.cutoff
 X=task.X[tr].reset_index(drop=True);V=task.X[va].reset_index(drop=True);y=task.y[tr];yv=task.y[va];local=copy.copy(task);local.X=X;local.y=y
 recipes,evidence=temporal_history_hypotheses(local,split,initial_portfolio('regression','rmse'));base={c['family']:c for c in recipes if c['changed_component']=='historical_residual'}
 path=OUT/f'period{args.cutoff}.json';results=json.loads(path.read_text()) if path.exists() else [];done={r['name'] for r in results}
 modes=['baseline','delta1','delta4','nearest001','nearest01','nearest1','huber','fair','recent1','recent2','history_balance','recent_history_balance','scale_half','scale_full','scale_fair','forecast_delta','forecast_offset','fair_delta1','fair_delta4']
 for mode in modes:
  for family in ['catboost','lightgbm']:
   name=mode+'_'+family
   if name in done or (args.only and name not in args.only.split(',')) or (mode in ['huber','fair','scale_half','scale_full','scale_fair','fair_delta1','fair_delta4'] and family!='lightgbm'):continue
   c=copy.deepcopy(base[family]);cfg=c['features'].pop('temporal_history');start=time.monotonic();enc_mode='baseline' if mode in ['huber','fair','recent1','recent2','history_balance','recent_history_balance','scale_half','scale_full','scale_fair'] else mode
   if mode.startswith('fair_delta'):enc_mode=mode[len('fair_'):]
   a,b,offa,offb,cols=encode(X,V,y,cfg,enc_mode)
   weights=None
   if mode.startswith('forecast_'):
    mask=a['__forecast_available'].to_numpy().astype(bool)
    a=a.loc[mask].reset_index(drop=True);fit_y=y[mask];offa=offa[mask]
   else:fit_y=y
   if mode.startswith('recent') or mode=='history_balance':
    weights=np.ones(len(X))
    if mode.startswith('recent'):
     half=2 if mode=='recent2' else 1;weights*=np.power(.5,(X[tc].max()-X[tc].to_numpy())/half)
    if 'history_balance' in mode:
     cold=a['__history_0_cold_start'].to_numpy().astype(bool);target_cold=b['__history_0_cold_start'].to_numpy().astype(bool)
     if cold.any() and (~cold).any():
      for value in [False,True]:weights[cold==value]*=max(float((target_cold==value).mean()),.02)/float((cold==value).mean())
    weights=np.clip(weights,.02,20);weights/=weights.mean()
   if mode.startswith('scale_'):
    power=.5 if mode=='scale_half' else 1.;level=max(float(np.median(np.abs(y))),1.)
    scalea=np.power(1+np.abs(offa)/level,power);scaleb=np.power(1+np.abs(offb)/level,power)
    o=custom_fit(a,(y-offa)/scalea,b,(yv-offb)/scaleb,c,objective='fair' if mode=='scale_fair' else 'regression',valid_scale=scaleb)
    o['valid_pred']*=scaleb
   elif weights is not None or mode in ['huber','fair','fair_delta1','fair_delta4']:
    o=custom_fit(a,y-offa,b,yv-offb,c,weights=weights,objective='fair' if mode.startswith('fair') else ('huber' if mode=='huber' else 'regression'))
   else:o=fit_predict(a,fit_y-offa,b,b,task_type='regression',metric='rmse',n_classes=0,candidate=c,seed=2026,threads=4,max_seconds=180,y_valid=yv-offb)
   pred=o['valid_pred']+offb;score=float(np.mean((pred-yv)**2)**.5);r={'name':name,'score':score,'cutoff':args.cutoff,'best_iteration':o['best_iteration'],'seconds':time.monotonic()-start,'lag_columns':cols,'history':cfg,'input_training_rows':len(X),'train_rows':len(a),'valid_rows':len(V)}
   results.append(r);path.write_text(json.dumps(results,indent=2));np.save(OUT/f'period{args.cutoff}_{name}.npy',pred);print(json.dumps(r),flush=True)
if __name__=='__main__':main()
