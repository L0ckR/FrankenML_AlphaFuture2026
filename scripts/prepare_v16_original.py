#!/usr/bin/env python3
"""Repackage previously exposed original-task diagnostic splits; never fit/score.

Preserves original row identifiers, feature names, dictionary and task content.
Only input paths, row counts and diagnostic provenance are adapted. Evaluator
labels are outside agent case folders. These cases are NOT fresh holdouts.
"""
from __future__ import annotations
import argparse,hashlib,json,re,shutil,sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from benchmark_release import fixed_outer_split
from frankenml_data import load_task

CASES={
 'original_regression':{'task':'regression','subdir':'regression','split':'experiments/local_v10/benchmarks/v10_full72/regression/outer_split.npz'},
 'original_classification_shift':{'task':'classification','subdir':'multiclass','split':'experiments/local_v10/diagnostic_shift_benchmarks/v10_frozen_shift_1200/classification/outer_split.npz'},
}

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def prepare(base,name,spec):
    task_path=ROOT/'official'/f'{spec["task"]}_task.md'
    task=load_task(task_path)
    source=ROOT/'official'/spec['subdir']/'participants'
    train_idx,test_idx,split=fixed_outer_split(ROOT/spec['split'],len(task.train))
    case=base/'cases'/name;data=case/'data';data.mkdir(parents=True,exist_ok=False)
    evaluator=base/'evaluator';evaluator.mkdir(parents=True,exist_ok=True)
    train=task.train.iloc[train_idx].copy();test=task.train.iloc[test_idx].drop(columns=[task.target]).copy()
    train.to_csv(data/'train.csv',index=False);test.to_csv(data/'test.csv',index=False)
    sample=test[task.id_columns].copy();sample[task.target]=train[task.target].iloc[0];sample.to_csv(data/'sample_submission.csv',index=False)
    shutil.copy2(source/'data_dictionary.csv',data/'data_dictionary.csv')
    original=task_path.read_text(encoding='utf-8')
    adapted=original.replace(f'{spec["subdir"]}/participants/','data/')
    # Keep the original task description but correct counts for this exact replay.
    for before,after in [(len(task.train),len(train)),(len(task.test),len(test))]:
        adapted=adapted.replace(f'{before:,}'.replace(',',' '),f'{after:,}'.replace(',',' '))
    note=('Диагностический повтор на ранее раскрытом development-разбиении. '
          'Это не новый независимый holdout и не оценка баллов Boosters. '
          'Метки диагностического test отсутствуют во входах агента.\n\n')
    (case/'task.md').write_text(note+adapted,encoding='utf-8')
    truth=task.train.iloc[test_idx][task.target].to_numpy()
    if task.task_type=='classification':truth=truth.astype(str)
    assert len(task.id_columns)==1,'Transfer evaluator supports one original ID column'
    np.savez_compressed(evaluator/f'{name}.npz',y_true=truth,
        row_ids=test[task.id_columns[0]].astype(str).to_numpy(dtype=str),train_indices=train_idx,test_indices=test_idx)
    features=task.X
    groups=pd.util.hash_pandas_object(features,index=False).to_numpy(dtype=np.uint64)
    overlap=int(np.intersect1d(groups[train_idx],groups[test_idx]).size)
    split.update(audit_labels_previously_revealed=True,exact_feature_group_overlap=overlap,
                 split_fixed_before_this_preparation=True,no_new_split_or_seed_selection=True)
    if task.task_type=='classification':assert overlap==0,'Original classification diagnostic groups must remain disjoint'
    meta={'name':name,'title':task_path.read_text(encoding='utf-8').splitlines()[0].lstrip('# '),
        'task_type':task.task_type,'metric':task.metric,'target':task.target,'id_columns':list(task.id_columns),
        'data_dir':'data','output_column':task.target,'output_columns':list(task.id_columns)+[task.target],
        'output_kind':'labels' if task.task_type=='classification' else 'values','text_columns':[],
        'train_rows':len(train),'test_rows':len(test),'n_rows':len(task.train),'n_features':task.X.shape[1],
        'split':split,'evaluation_scope':'previously_exposed_original_task_development_diagnostic',
        'diagnostic':True,'independent_holdout':False,'fresh_holdout':False,'audit_labels_previously_revealed':True,
        'source_urls':[],'provider':'User-supplied original hackathon materials',
        'source_files':[{'path':str(source/'train.csv'),'sha256':sha(source/'train.csv')},
                        {'path':str(task_path),'sha256':sha(task_path)},
                        {'path':str(source/'data_dictionary.csv'),'sha256':sha(source/'data_dictionary.csv')},
                        {'path':str(ROOT/spec['split']),'sha256':sha(ROOT/spec['split'])}],
        'license':{'name':'User-supplied local benchmark material; no dataset redistribution'},
        'transforms':['Reuse exactly the earlier development train/holdout row indices','Preserve original row identifiers, predictors, target names and dictionary','Adapt task document input paths and row counts only, and add diagnostic disclosure','Remove target from agent test.csv; template target is a constant from training, never a holdout answer'],
        'limitations':['These original task partitions were exposed and used in prior development; do not call them fresh or independent','Diagnostic metric is not a Boosters score and cannot establish30+','No original official test labels or external training rows are used'],
        'source_accessed':'2026-10-21','preparation_script_sha256':sha(__file__),
        'generic_helper_script_sha256':sha(ROOT/'scripts/benchmark_release.py'),
        'outer_labels_visible_to_agent':False,'evaluator_labels_outside_task':True,
        'frozen_before_any_model_run':False,'frozen_before_current_v16_comparison':True,
        'split_fixed_before_agent_run':True,'no_seed_or_parameter_selection':True,
        'models_run_during_preparation':False,'external_data_in_submission':False,
        'comparable_published_score':None,'evaluator_path':str((evaluator/f'{name}.npz').resolve()),
        'evaluator_sha256':sha(evaluator/f'{name}.npz'),'task_sha256':sha(case/'task.md'),
        'case_sha256':{str(p.relative_to(case)):sha(p) for p in sorted(data.glob('*.csv'))}}
    if task.task_type=='classification':
        meta['class_labels']=sorted(train[task.target].astype(str).unique().tolist())
        assert set(truth).issubset(set(meta['class_labels']))
    (case/'metadata.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n')
    assert task.target not in test and not set(train[task.id_columns[0]].astype(str))&set(test[task.id_columns[0]].astype(str))
    return {'case_directory':str(case.resolve()),'metadata':meta}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output-root',type=Path,default=ROOT/'.local_setup/v16_original');ap.add_argument('--manifest',type=Path,default=ROOT/'experiments/v16_original/data_manifest.json');args=ap.parse_args()
    if args.manifest.exists() or any((args.output_root/'cases'/n).exists() for n in CASES):raise FileExistsError('Refusing to overwrite prepared diagnostic inputs')
    records=[prepare(args.output_root,name,spec) for name,spec in CASES.items()]
    manifest={'version':'v16_original_exposed_diagnostic_cases_v1','prepared_date':'2026-10-21','seed':None,
       'source_code_sha256':sha(__file__),'generic_helper_sha256':sha(ROOT/'scripts/benchmark_release.py'),
       'purpose':'Repeat original hackathon tasks on exact already-exposed development partitions; not fresh or independent validation',
       'evaluation_scope':'previously_exposed_original_task_development_diagnostic','diagnostic':True,
       'independent_holdout':False,'fresh_holdout':False,'audit_labels_previously_revealed':True,
       'models_run_during_preparation':False,'cases':records}
    args.manifest.parent.mkdir(parents=True,exist_ok=True);args.manifest.write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'manifest':str(args.manifest),'sha256':sha(args.manifest),'cases':[{'name':r['metadata']['name'],'train_rows':r['metadata']['train_rows'],'test_rows':r['metadata']['test_rows'],'id_columns':r['metadata']['id_columns'],'metric':r['metadata']['metric']} for r in records]},indent=2))
if __name__=='__main__':main()
