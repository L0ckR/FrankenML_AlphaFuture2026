from pathlib import Path
import copy,json,pickle,sys,time
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'src'))
from frankenml_models import fit_predict,predict_bundle
from frankenml_data import load_task
r=next((ROOT/'experiments/local_v8/benchmarks/v8_candidate/regression/task/frankenml_runs').iterdir())
candidate=json.loads((r/'trials/t015_c1bba1d6/candidate.json').read_text())
task=load_task(ROOT/'official/regression_task.md'); X=task.X;y=task.y;t=X.Year_Factor.to_numpy()
rows=[]
for cutoff in [3,4]:
 a=X[t<cutoff].reset_index(drop=True); b=X[t==cutoff].reset_index(drop=True);ya=y[t<cutoff];yb=y[t==cutoff]
 cats=list(a.select_dtypes(include=['category','object']).columns);novel=np.column_stack([~b[c].isin(a[c].unique()) for c in cats]).any(axis=1)
 for mode in ['both','interactions_only','frequency_only','neither']:
  c=copy.deepcopy(candidate);c['params']['iterations']=435
  c['features']['frequency']=mode in ['both','frequency_only'];c['features']['category_interactions']=mode in ['both','interactions_only']
  start=time.monotonic();out=fit_predict(a,ya,None,b,task_type='regression',metric='rmse',n_classes=0,candidate=c,seed=2026,threads=2,max_seconds=120)
  p=out['test_pred'];row={'cutoff':cutoff,'mode':mode,'n_train':len(a),'n_valid':len(b),'n_novel':int(novel.sum()),'rmse':float(np.mean((p-yb)**2)**.5),'rmse_novel':float(np.mean((p[novel]-yb[novel])**2)**.5),'rmse_known':float(np.mean((p[~novel]-yb[~novel])**2)**.5),'novel_pred_mean':float(p[novel].mean()),'novel_y_mean':float(yb[novel].mean()),'seconds':time.monotonic()-start}
  rows.append(row);print(json.dumps(row),flush=True)
  (ROOT/'experiments/local_v8/regression/frequency_ablation.json').write_text(json.dumps(rows,indent=2))
# Strictly read-only inference consistency and unknown-frequency attribution.
model=pickle.loads((r/'refits/refit_t015_c1bba1d6/model.pkl').read_bytes()); b=X[t==5].reset_index(drop=True);a=X[t<5].reset_index(drop=True)
p=predict_bundle(model,b);stored=np.load(r/'refits/refit_t015_c1bba1d6/predictions.npz')['test_pred'];print('PICKLE_PARITY',np.max(np.abs(p-stored)),flush=True)
enc=model.supervised_features.transform(b);z=model.features.transform(enc);off=model.supervised_features.prediction_baseline(enc)
novel=np.column_stack([~b[c].isin(a[c].unique()) for c in cats]).any(axis=1)
print('BASELINE_NOVEL_MEAN',off[novel].mean(), 'NONZERO',int((off[novel]!=0).sum()),flush=True)
from catboost import Pool
sample=z.loc[novel].iloc[:300]
shap=model.estimator.get_feature_importance(Pool(sample,cat_features=model.features.categorical_indices_),type='ShapValues')
means=shap[:,:-1].mean(axis=0);names=model.features.display_feature_names_
print('NOVEL_SHAP',sorted(zip(names,means.tolist()),key=lambda v:-abs(v[1]))[:20], 'EXPECTED',float(shap[:,-1].mean()),flush=True)
