"""Exact archive execution admission: original TRAIN-only rejection and synthetic Gaussian lifecycle."""
from pathlib import Path
import argparse
import copy
import hashlib
import importlib.util
import json
import os
import pickle
import sys
import time
import traceback
import zipfile
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'experiments/v40_three_hour_20261024/comparison_three_hour/runs/s20261028/v40/original_classification_shift/task'
WORK=BASE/'frankenml_runs/20261024T204114_480e9032fb074506a13018eec8fe5e86'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def pin(path):return {'path':str(Path(path).resolve()),'sha256':sha(path)}
def dump(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def main(a):
    out=Path(a.output).resolve();out.mkdir(exist_ok=False)
    archive=Path(a.archive).resolve();assert sha(archive)==a.archive_sha256
    source=out/'exact_zip';source.mkdir()
    with zipfile.ZipFile(archive) as z:
        assert len(z.namelist())==57 and all(Path(n).name==n and n.endswith('.py') for n in z.namelist())
        z.extractall(source)
    hashes={p.name:sha(p) for p in sorted(source.glob('*.py'))}
    os.sched_setaffinity(0,{15})
    if os.getpriority(os.PRIO_PROCESS,0)<19:os.nice(19-os.getpriority(os.PRIO_PROCESS,0))
    for key in list(os.environ):
        if any(t in key.upper() for t in ('API_KEY','AUTHORIZATION','CREDENTIAL','TOKEN')):os.environ.pop(key,None)
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',FRANKEN_LLM_TOOLKIT='1')
    helper=ROOT/'versions/v37_structured_transport/scripts/real_fit_validation.py'
    spec=importlib.util.spec_from_file_location('prior_real_fit_helper',helper);prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
    sys.path.insert(0,str(source));network=prior.shared.deny_network_keep_local_asyncio()
    import numpy as np
    import pandas as pd
    from frankenml_preflight import worker_admission,AdmissionRejected,exact_oof_admission
    from frankenml_config import Config
    from frankenml_engine import Engine
    from frankenml_data import _metadata,_dtype,_CATEGORY_TYPES,_TEXT_TYPES
    from frankenml_llm import compact_experiment
    from frankenml_search import sanitize
    plan={'schema':'v41_rev3_execution_admission_actual_v1','candidate_sha256':sha(archive),'archive':pin(archive),
      'source_sha256':hashes,'script':pin(__file__),'helper':pin(helper),'actor':prior.process_identity(os.getpid()),
      'train':pin(BASE/'data/train.csv'),'dictionary':pin(BASE/'data/data_dictionary.csv'),'split':pin(WORK/'split.npz'),
      'captured_candidate':pin(WORK/'trials/t011_61d519bc/candidate.json'),'api_calls':0,'external_data_read':False,
      'cpu_pool':[15],'threads':1,'memory_mib':4096,'network':network,'predeclared_cases':[
      'captured_exact_training_preparation_no_estimator','captured_real_worker_rejection','small_gaussian_real_fit_refit_reload',
      'locked_t034_original_primary_and_full_refit_reload']}
    plan['locked_classification_candidate']=pin(WORK/'trials/t034_e8f9faea/candidate.json')
    temporal_fixture=out.parent/'materialized_exactzip_001/plan.json'
    oof_candidate=ROOT/'experiments/v40_three_hour_20261024/comparison_three_hour/runs/s20261028/v40/original_regression/task/frankenml_runs/20261024T204114_36c88d6c57d1440bb7907919b89e0625/trials/t053_b0ecdc94/candidate.json'
    plan['temporal_fixture']=pin(temporal_fixture);plan['captured_oof_candidate']=pin(oof_candidate)
    plan['predeclared_cases'].append('captured_oof_exact_required_training_plans')
    dump(out/'plan.json',plan);report={**plan,'status':'FAIL','cases':[]};start=time.monotonic()
    try:
        # The known OOF recipe worked on primary TRAIN but cannot supply two
        # OOF folds inside the first two mandatory earlier TRAIN windows.
        fixture=json.loads(temporal_fixture.read_text())
        for key in ('train','dictionary','split'):
            assert sha(fixture[key]['path'])==fixture[key]['sha256']
        regmeta=_metadata(pd.read_csv(fixture['dictionary']['path'],dtype=str,keep_default_na=False))
        regtypes={k:object for k,v in regmeta.items() if _dtype(v) in _CATEGORY_TYPES|_TEXT_TYPES and k!='id'}
        regframe=pd.read_csv(fixture['train']['path'],encoding='utf-8-sig',low_memory=False,dtype=regtypes,converters={'id':str})
        regX=regframe.drop(columns=['id','site_eui']);regy=regframe.site_eui.to_numpy(dtype=float)
        for col in regX:
            if _dtype(regmeta.get(col,{})) in _CATEGORY_TYPES:regX[col]=regX[col].astype('category')
        regsplit=np.load(fixture['split']['path'],allow_pickle=False)
        regevents=Path(fixture['split']['path']).parent/'events.jsonl'
        validation=next(json.loads(line)['validation'] for line in regevents.read_text().splitlines() if json.loads(line).get('event')=='task_loaded')
        from frankenml_validation import secondary_splits
        folds,_=secondary_splits(regX,regy,'regression',regsplit['train_idx'],regsplit['valid_idx'],validation,20261028,max_folds=2,groups=None,cv=False)
        assert [f['split_hash'] for f in folds]==[f['split_hash'] for f in fixture['folds']]
        oof=json.loads(oof_candidate.read_text());oof_rows=[]
        with patch('frankenml_models.fit_predict',side_effect=AssertionError('No OOF estimator fit')) as fit:
            primary_oof=exact_oof_admission(oof,regX.iloc[regsplit['train_idx']],regy[regsplit['train_idx']],task_type='regression',seed=20261028,time_column='Year_Factor',scope='primary_training')
            assert primary_oof['status']=='admitted'
            for index,fold in enumerate(folds):
                try:exact_oof_admission(oof,regX.iloc[fold['train_idx']],regy[fold['train_idx']],task_type='regression',seed=20261028,time_column='Year_Factor',scope='required_secondary_'+str(index))
                except AdmissionRejected as error:oof_rows.append({'split_hash':fold['split_hash'],**error.evidence})
                else:raise AssertionError('Incomplete mandatory OOF plan was admitted')
            fit.assert_not_called()
        dump(out/'captured_oof_no_estimator.json',{'status':'PASS','candidate':pin(oof_candidate),'primary':primary_oof,'required_secondary':oof_rows,'model_fit_calls':0,'quality_guards_changed':False})
        report['cases'].append({'name':'captured_oof_exact_required_training_plans','status':'PASS','evidence':pin(out/'captured_oof_no_estimator.json')})
        metadata=_metadata(pd.read_csv(BASE/'data/data_dictionary.csv',dtype=str,keep_default_na=False))
        dtypes={k:object for k,v in metadata.items() if _dtype(v) in _CATEGORY_TYPES|_TEXT_TYPES and k!='id'}
        frame=pd.read_csv(BASE/'data/train.csv',encoding='utf-8-sig',low_memory=False,dtype=dtypes,converters={'id':str})
        X=frame.drop(columns=['id','attack_cat']);y,classes=pd.factorize(frame.attack_cat,sort=True)
        for col in X:
            if _dtype(metadata.get(col,{})) in _CATEGORY_TYPES:X[col]=X[col].astype('category')
        split=np.load(WORK/'split.npz',allow_pickle=False);tr,va=split['train_idx'],split['valid_idx']
        candidate=json.loads((WORK/'trials/t011_61d519bc/candidate.json').read_text())
        assert len(tr)==47373
        req={'candidate':candidate,'task_type':'classification','seed':20261028,'max_seconds':45}
        payload={'X_train':X.iloc[tr].reset_index(drop=True),'y_train':y[tr],
                 'X_valid':X.iloc[va].reset_index(drop=True),'X_test':X.iloc[:1].copy()}
        with patch('sklearn.naive_bayes.GaussianNB.fit',side_effect=AssertionError('No estimator fit')) as fit:
            try:worker_admission(req,payload)
            except AdmissionRejected as error:admission=error.evidence
            else:raise AssertionError('Captured invalid recipe admitted')
            fit.assert_not_called()
        assert admission['encoded_features']==190 and admission['partitions'][0]['dense_cells']==9000870
        dump(out/'captured_no_estimator.json',{'status':'PASS','admission':admission,'estimator_fit_calls':0,
          'data_scope':'original TRAIN only; query rows also sampled from TRAIN'})
        report['cases'].append({'name':'captured_exact_training_preparation_no_estimator','status':'PASS','evidence':pin(out/'captured_no_estimator.json')})
        staging=out/'captured_engine';staging.mkdir();prior.shared.prepare_task(staging/'task','classification')
        config=Config(seconds=180,threads=1,memory_mb=4096,llm=False,llm_features=False,screening=False,
                      refit=False,ensemble=False,max_trials=1,trial_seconds=45,seed=20261028)
        with patch.object(Config,'from_env',return_value=config):engine=Engine(staging/'task/task.md',time.monotonic())
        engine.task.X=X;engine.task.y=y;engine.task.X_test=X.iloc[:1].copy();engine.task.classes=classes.tolist()
        engine.task.groups=None;engine.task.metric='macro_f1';engine.task.task_metadata={'text_columns':[]}
        engine.train_idx=tr;engine.valid_idx=va;engine.confirmation_idx=np.empty(0,dtype=np.int64)
        engine.y_valid=y[va];engine.split_hash=json.loads((WORK/'trials/t011_61d519bc/evidence.json').read_text())['split_hash']
        result,v,t=engine.run_trial(candidate,'t000_captured_gaussian',45)
        assert result['status']=='rejected',result.get('error')
        assert result['worker_started'] and result['preparation_completed'] and not result['training_started'] and not result['training_completed']
        assert v is None and t is None and not result.get('failure')
        case=Path(result['path']);assert not(case/'predictions.npz').exists() and not(case/'model.pkl').exists()
        assert compact_experiment(result)['error']==result['error']
        journal=[json.loads(line) for line in (engine.directory/'events.jsonl').read_text().splitlines()]
        assert any(r['event']=='trial_rejected' for r in journal) and not any(r['event']=='trial_failed' for r in journal)
        report['cases'].append({'name':'captured_real_worker_rejection','status':'PASS','evidence':pin(case/'evidence.json'),
          'result':pin(case/'result.json'),'execution':pin(case/'execution.json'),'request':pin(case/'request.json'),
          'worker_started':True,'training_started':False,'prediction_artifacts':False})
        result=prior.learner_case(out/'small_gaussian','small_gaussian','classification',{'family':'gaussian_nb','params':{'var_smoothing':1e-8},'features':{}})
        dump(out/'small_gaussian_lifecycle.json',result)
        report['cases'].append({'name':'small_gaussian_real_fit_refit_reload','status':'PASS','evidence':pin(out/'small_gaussian_lifecycle.json')})
        # Locked prior recipe, no search or separate confirmation scoring. Full
        # TRAIN refit includes the internal confirmation rows as training. Capacity comes
        # from this recipe's new measured primary fit, exactly as in Engine.
        locked=json.loads((WORK/'trials/t034_e8f9faea/candidate.json').read_text())
        engine.deadline=time.monotonic()+300
        primary,valid,pred=engine.run_trial(locked,'t001_locked_t034',140.)
        assert primary['status']=='ok' and primary['training_completed'],primary.get('error')
        assert primary['actual_training_rows']==len(tr) and primary['actual_validation_rows']==len(va)
        refit_candidate=copy.deepcopy(locked);refit_candidate['params']['n_estimators']=int(primary['best_iteration'])
        full,_,full_pred=engine.run_trial(sanitize(refit_candidate,refit=True),'refit_locked_t034',140.,full=True)
        assert full['status']=='ok' and full['training_completed'],full.get('error')
        assert full['actual_training_rows']==len(X) and full['actual_validation_rows']==0
        assert full['best_iteration']>=primary['best_iteration'] or full['metadata'].get('full_fit_natural_convergence') is True
        from frankenml_models import predict_bundle
        from frankenml_threads import safe_threadpool_limits
        with (Path(full['path'])/'model.pkl').open('rb') as stream:model=pickle.load(stream)
        with safe_threadpool_limits(limits=1):reloaded=predict_bundle(model,engine.task.X_test)
        np.testing.assert_array_equal(reloaded,full_pred)
        np.testing.assert_array_equal(np.load(Path(full['path'])/'predictions.npz',allow_pickle=False)['test_pred'],full_pred)
        report['cases'].append({'name':'locked_t034_original_primary_and_full_refit_reload','status':'PASS',
          'primary_macro_f1':primary['score'],'primary_best_iteration':primary['best_iteration'],
          'refit_actual_iterations':full['best_iteration'],'refit_training_rows':len(X),
          'primary_evidence':pin(Path(primary['path'])/'evidence.json'),'refit_evidence':pin(Path(full['path'])/'evidence.json'),
          'saved_reload_bitwise_equal':True,'separate_confirmation_scoring_or_selection':False,
          'full_train_refit_includes_internal_confirmation_rows':True,'full_train_refit_includes_internal_confirmation_targets_as_training':True,
          'external_holdout_labels_read':False,'external_goal_assessed':False,
          'scope':'locked original TRAIN-only execution regression check; no new search/selection/LLM call'})
        assert hashes=={p.name:sha(p) for p in sorted(source.glob('*.py'))}
        report.update(status='PASS',physical_model_fits=4,full_refits=2,rejected_preparation_workers=1)
    except Exception as error:report.update(error=str(error),error_type=type(error).__name__,traceback=traceback.format_exc());raise
    finally:
        report['wall_seconds']=time.monotonic()-start
        report['evidence_files']=[pin(out/'plan.json'),*[v for c in report['cases'] for k,v in c.items() if k in ('evidence','result','execution','request','primary_evidence','refit_evidence')]]
        dump(out/'summary.json',report)
    print(json.dumps({'status':report['status'],'summary':pin(out/'summary.json')}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',required=True);p.add_argument('--archive-sha256',required=True);p.add_argument('--output',required=True);main(p.parse_args())
