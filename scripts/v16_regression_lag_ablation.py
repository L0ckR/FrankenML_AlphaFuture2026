#!/usr/bin/env python3
"""Isolate past-only covariate and target trend contributions, then frozen refits.
All periods were exposed before v16; this remains development diagnostics.
"""
import argparse,copy,hashlib,json,sys,time
from pathlib import Path
from v16_regression_research import ROOT,fit_model
import numpy as np
from frankenml_data import load_task,make_split
from frankenml_hypotheses import temporal_history_hypotheses
from frankenml_search import initial_portfolio
from research_regression_v9 import encode

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',default='experiments/v16_original/regression/lag_ablation');args=ap.parse_args();out=ROOT/args.output;out.mkdir(parents=True,exist_ok=True)
 task=load_task(ROOT/'official/regression_task.md');_,_,split=make_split(task);tc=split['details']['column'];times=task.X[tc].to_numpy();results=[];selected={}
 specs=[(mode,fam,obj) for mode in ['baseline','covariate1','covariate4','trend','delta1'] for fam,obj in [('catboost','regression'),('lightgbm','fair')]]
 (out/'protocol.json').write_text(json.dumps(dict(scope='development_diagnostics',specs=specs,selection_period=4,confirmation_period=5,confirmation_early_stop=False,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
 for period in [4,3,5]:
  X=task.X[times<period].reset_index(drop=True);V=task.X[times==period].reset_index(drop=True);y=task.y[times<period];yv=task.y[times==period];local=copy.copy(task);local.X=X;local.y=y
  recipes,_=temporal_history_hypotheses(local,split,initial_portfolio('regression','rmse'));cfg=next(c for c in recipes if c['changed_component']=='historical_residual')['features']['temporal_history']
  encoded={k:encode(X,V,y,cfg,k) for k in ['baseline','delta1','delta4']}
  for mode,fam,obj in specs:
   st=time.monotonic();name=mode+'_'+fam;a,b,offa,offb,cols=encoded['baseline' if mode=='baseline' else ('delta4' if mode=='covariate4' else 'delta1')];a=a.copy();b=b.copy()
   if mode.startswith('covariate'):
    drop=[c for c in a if c.startswith('__target_previous') or c=='__time_since_previous'];a=a.drop(columns=drop);b=b.drop(columns=drop)
   elif mode=='trend':
    drop=[c for c in a if c.startswith(('__prev_','__diff_','__ratio_','__lag_missing_'))];a=a.drop(columns=drop);b=b.drop(columns=drop)
   it=selected.get(name) if period==5 else None
   p,best,params=fit_model(a,y-offa,b,yv-offb,fam,obj,iterations=it);p+=offb
   if period==4:selected[name]=best
   cold=b['__history_0_cold_start'].to_numpy().astype(bool)
   r=dict(name=name,period=period,rmse=float(np.mean((p-yv)**2)**.5),iterations=best,fixed_refit=period==5,slices={key:dict(n=int(m.sum()),rmse=float(np.mean((p[m]-yv[m])**2)**.5)) for key,m in [('cold',cold),('warm',~cold)]},params=params,history=cfg,lag_columns=cols,columns=list(a.columns),seconds=time.monotonic()-st)
   results.append(r);np.save(out/f'p{period}_{name}.npy',p);(out/'results.json').write_text(json.dumps(results,indent=2));print(json.dumps({k:r[k] for k in ['period','name','rmse','iterations','fixed_refit','slices']}),flush=True)
if __name__=='__main__':main()
