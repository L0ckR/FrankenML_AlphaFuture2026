#!/usr/bin/env python3
"""Freeze two transfer cases without models or scores; refuse any overwrite.

Synthetic panel is a mechanism check, not SOTA evidence. Steel is downloaded
from the primary UCI archive. Evaluator labels stay outside agent task folders.
"""
from __future__ import annotations
import argparse,io,json,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
import prepare_v13_holdout as shared

ROOT=Path(__file__).resolve().parents[1]
SEED=20261025
NAMES=['synthetic_panel','steel_faults']
EXCLUDED=shared.EXCLUDED|set(shared.CASE_NAMES)|{'youtube_spam','mq2008_rank','cardio_anomaly','wine_red','druglib_text'}
STEEL_SHA='cb8eb9859198b63f053e443513036b401746fa517ef58bd17c846c6741c93919'


def save(base,name,x,y,train,test,metadata,source,statement,descriptions=None):
    if name in EXCLUDED:raise ValueError('Previously exposed case')
    record=shared.save(base,name,x,y,train,test,metadata,source,statement)
    case=Path(record['case_directory']);dictionary=case/'data/data_dictionary.csv'
    if descriptions:
        frame=pd.read_csv(dictionary)
        for column,(role,description) in descriptions.items():
            frame.loc[frame.feature==column,'role']=role
            frame.loc[frame.feature==column,'description']=description
        frame.to_csv(dictionary,index=False)
    metadata.update(preparation_script_sha256=shared.sha(__file__),generic_helper_script_sha256=shared.sha(shared.__file__))
    metadata['case_sha256']={str(p.relative_to(case)):shared.sha(p) for p in sorted((case/'data').glob('*.csv'))}
    (case/'metadata.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+'\n')
    return record


def synthetic(base):
    rng=np.random.default_rng(SEED)
    n=1000;periods=7
    # Fixed generative design before fitting anything; no noise/seed retries.
    birth=np.r_[rng.integers(1,7,800),np.full(200,7)]
    size=np.exp(rng.normal(5.,.65,n))
    sector=rng.integers(0,4,n);region=rng.integers(0,3,n)
    latent=rng.normal(0.,25.,n);trend=rng.normal(.8,1.8,n)
    load=rng.normal(0.,1.5,n)
    rows=[];targets=[]
    for period in range(1,periods+1):
        load=.75*load+rng.normal(0.,1.,n)
        pressure=2.+.2*sector+rng.normal(0.,.5,n)
        ambient=5.*np.sin(period*.7)+.8*region
        noise=rng.normal(0.,2.5,n)
        auxiliary=rng.normal(size=n)
        active=np.flatnonzero(birth<=period)
        target=100.+latent+trend*period+8.*load+2.*load**2+4.*pressure+.4*ambient+5.*sector+noise
        for i in active:
            rows.append([period,size[i],f'sector_{sector[i]}',f'region_{region[i]}',load[i],pressure[i],ambient[i],auxiliary[i]])
            targets.append(target[i])
    x=pd.DataFrame(rows,columns=['period','asset_size','sector','region','load_index','pressure','ambient','auxiliary_sensor'])
    y=np.asarray(targets);train=np.flatnonzero(x.period.to_numpy()<7);test=np.flatnonzero(x.period.to_numpy()==7)
    hashes=shared.feature_hash(x);assert not np.intersect1d(hashes[train],hashes[test]).size
    cold=~x.iloc[test].asset_size.isin(x.iloc[train].asset_size);assert int(cold.sum())==200
    meta={'title':'Repeated-asset temporal regression transfer check','task_type':'regression','metric':'rmse','target':'response','output_column':'response','output_kind':'values',
          'split':{'kind':'fixed_temporal_last_period','time_column':'period','train_periods':[1,2,3,4,5,6],'test_period':7,'seed':SEED,'labels_used_for_split':False,'seed_retries':0,'exact_feature_group_overlap':0,'cold_test_entities':200,'test_entities':1000,'entity_overlap_expected':True},
          'transforms':['Generate the preregistered panel once with seed20261025; keep all active observations','Entity identity is latent but stable numeric asset_size and categorical properties recur','No target-derived predictors and no precomputed lag columns'],
          'limitations':['Synthetic mechanism test designed to contain temporal entity structure; cannot demonstrate SOTA or real-world generalization','One frozen generator and one future period; no repeat over seeds','Entity overlap is intentional for known-entity forecasting;20% of test entities have no training history'],
          'generator':{'entities':1000,'periods':7,'birth_periods':'800 uniform integer1..6,200 at7','target':'100 + latent_entity + entity_trend*period + 8*load + 2*load**2 + 4*pressure + 0.4*ambient + 5*sector + Normal(0,2.5)','load_dynamics':'load_t=0.75*load_(t-1)+Normal(0,1)','no_parameter_selection':True}}
    source={'provider':'Locally generated synthetic mechanism benchmark','source_urls':[],'source_sha256':{'generator_script':shared.sha(__file__)},'source_files':[],'license':{'name':'Project-generated synthetic data; no external observations'},'is_synthetic':True}
    statement=('Task type: regression. Predict `response` for the next observation period from the supplied contemporaneous predictors. Primary metric: RMSE on the original scale. '
               '`period` is the chronological observation index. Repeated assets can be recognized through stable attributes; `row_id` only identifies rows. '
               'Validate chronologically on a later training period. Strictly earlier training observations may be used as history, never targets from the same or future period. '
               'Some prediction-time assets are new. Current load, pressure and ambient readings are available when predicting.')
    descriptions={'period':('time','Ordered observation period; validate on later periods'),
                  'asset_size':('feature','Stable numeric asset attribute; repeated assets retain the same value'),
                  'sector':('feature','Stable asset sector category'), 'region':('feature','Stable asset region category'),
                  'load_index':('feature','Contemporaneous numeric operating-load measurement available at prediction time'),
                  'pressure':('feature','Contemporaneous numeric pressure measurement available at prediction time'),
                  'ambient':('feature','Contemporaneous regional ambient measurement'),
                  'auxiliary_sensor':('feature','Additional contemporaneous numeric sensor observation')}
    return save(base,'synthetic_panel',x,y,train,test,meta,source,statement,descriptions)


def steel(base):
    page='https://archive.ics.uci.edu/dataset/198/steel+plates+faults'
    url='https://archive.ics.uci.edu/static/public/198/steel+plates+faults.zip'
    path=shared.fetch(url,base/'raw/steel_plates.zip',STEEL_SHA)
    with zipfile.ZipFile(path) as archive:
        names=[s.strip() for s in archive.read('Faults27x7_var').decode().splitlines() if s.strip()]
        frame=pd.read_csv(io.BytesIO(archive.read('Faults.NNA')),sep=r'\s+',header=None,names=names)
    assert frame.shape==(1941,34) and len(names)==34
    onehot=frame.iloc[:,27:].to_numpy();assert np.isin(onehot,[0,1]).all() and np.all(onehot.sum(axis=1)==1)
    labels=np.asarray(names[27:])[onehot.argmax(axis=1)];x=frame.iloc[:,:27].copy()
    groups=shared.feature_hash(x);train,test=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(x,groups=groups));train=np.sort(train);test=np.sort(test)
    assert not np.intersect1d(groups[train],groups[test]).size
    assert set(labels[test]).issubset(set(labels[train]))
    meta={'title':'Steel surface fault classification','task_type':'classification','metric':'macro_f1','target':'fault_type','output_column':'fault_type','output_kind':'labels','class_labels':sorted(np.unique(labels[train]).tolist()),
          'split':{'kind':'predictor_group_random','seed':SEED,'requested_test_group_fraction':.2,'labels_used_for_split':False,'seed_retries':0,'group_definition':'Exact27 predictor values, hash_pandas_object(index=False)','unique_split_groups':int(np.unique(groups).size),'exact_feature_group_overlap':0,'split_group_overlap':0},
          'transforms':['Preserve all27 original numeric predictors','Convert the seven mutually exclusive target indicator columns to one original fault name; exclude all target indicators from predictors','Keep exact predictor duplicate groups wholly within one partition; fixed seed without score-based retries'],
          'train_class_counts':pd.Series(labels[train]).value_counts().sort_index().to_dict(),
          'limitations':['Historical1941-row dataset; small rare-class test counts and only one split','No factory/batch/chronology keys are supplied, so duplicate-disjoint random validation is not prospective factory validation','Different labels/split/metric from Kaggle Playground synthetic versions; leaderboard scores are not comparable','Public source may have occurred in LLM pretraining']}
    source=shared.source_record(path,url,[page,'https://doi.org/10.24432/C5J88N'],{'name':'CC BY4.0','evidence_url':page,'url':'https://creativecommons.org/licenses/by/4.0/'},provider='UCI Machine Learning Repository',doi='10.24432/C5J88N',is_synthetic=False)
    statement=('Task type: multiclass classification. Predict the original `fault_type` label from27 numeric steel-surface measurements. '
               'The seven possible classes are Pastry, Z_Scratch, K_Scatch, Stains, Dirtiness, Bumps and Other_Faults. '
               'Primary metric: Macro-F1, the unweighted average of per-class F1 over all seven classes. Preserve the natural class imbalance. '
               'Return exactly one class name per test row; all target-indicator columns are absent from predictors.')
    return save(base,'steel_faults',x,labels,train,test,meta,source,statement)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output-root',type=Path,default=ROOT/'.local_setup/v16_transfer');ap.add_argument('--manifest',type=Path,default=ROOT/'experiments/v16_transfer/data_manifest.json');args=ap.parse_args()
    if args.manifest.exists() or any((args.output_root/'cases'/name).exists() for name in NAMES):raise FileExistsError('Refusing to overwrite frozen transfer inputs')
    records=[synthetic(args.output_root),steel(args.output_root)]
    manifest={'version':'v16_two_transfer_cases_v1','prepared_date':'2026-10-21','seed':SEED,'source_code_sha256':shared.sha(__file__),'generic_helper_sha256':shared.sha(shared.__file__),'excluded_prior_cases':sorted(EXCLUDED),'purpose':'Freeze one synthetic temporal mechanism check and one new public imbalanced multiclass case before final source freeze; no models or scores during preparation','cases':records}
    args.manifest.parent.mkdir(parents=True,exist_ok=True);args.manifest.write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'manifest':str(args.manifest),'sha256':shared.sha(args.manifest),'cases':[{'name':r['metadata']['name'],'train_rows':r['metadata']['train_rows'],'test_rows':r['metadata']['test_rows'],'metric':r['metadata']['metric']} for r in records]},indent=2))
if __name__=='__main__':main()
