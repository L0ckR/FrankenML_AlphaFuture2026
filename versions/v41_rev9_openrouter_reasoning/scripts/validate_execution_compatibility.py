"""Six fresh, bounded exact-rev9 worker fits using pinned TRAIN-only fixtures.

No search, LLM call, test CSV, external prediction, or policy change. Historical
rev8 proofs remain explicitly historical. This narrow check is not a rerun of
their 33 fits. The validation actors must exit before `finalize` checks retirement.
"""
from pathlib import Path
import argparse, ast, copy, datetime, hashlib, json, os, pickle, resource
import shutil, signal, subprocess, sys, time, zipfile

ROOT = Path(__file__).resolve().parents[3]
ZIP = ROOT/'submissions/frankenml_solution_v41_rev9_openrouter_reasoning_candidate_flat.zip'
ZIP_SHA = '1ac820824b978dd40994eba2eae8435daf642466d9e82f30d360920c83e62f16'
OLD_ZIP = ROOT/'submissions/frankenml_solution_v41_rev8_temporal_admission_candidate_flat.zip'
OLD_SHA = 'cd505d5f49312aecacb42e94b33d4a73ddede34839b9289425aaa90b66cfa197'
OLD = ROOT/'versions/v41_rev8_temporal_admission/validation'
REG = OLD/'valid_lag_exactzip_001'
CLASS = ROOT/'versions/v41_semantic_admission/validation/rev4_actual_001/execution_admission_exactzip_001/captured_engine/task/frankenml_runs/20261024T233033_d126170866bd4eaf9436e2c6d2d07630'
FIXTURES = [
    ('regression_temporal_01', REG/'temporal_01_candidate', False),
    ('regression_temporal_02', REG/'temporal_02_candidate', False),
    ('regression_primary', REG/'primary_candidate', False),
    ('regression_full_refit', REG/'refit_full_train', True),
    ('classification_primary', CLASS/'trials/t001_locked_t034', False),
    ('classification_full_refit', CLASS/'refits/refit_locked_t034', True)]

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pin(p): return {'path':str(Path(p).resolve()),'sha256':sha(p)}
def write(p,x):
    with Path(p).open('x') as f: json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def identity(pid):
    try:
        text=Path('/proc',str(pid),'stat').read_text();a=text[text.rfind(')')+2:].split()
        return {'pid':pid,'start_ticks':a[19],'state':a[0],'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                'namespace':os.readlink(f'/proc/{pid}/ns/pid')}
    except (FileNotFoundError,ProcessLookupError):return None
def same(x):
    y=identity(x['pid'])
    return y is not None and all(y[k]==x[k] for k in ('pid','start_ticks','boot_id','namespace'))
def limits():
    os.sched_setaffinity(0,{15})
    resource.setrlimit(resource.RLIMIT_AS,(8192*1024**2,)*2)

def run(out):
    assert sha(ZIP)==ZIP_SHA and sha(OLD_ZIP)==OLD_SHA
    out.mkdir(parents=True,exist_ok=False)
    os.sched_setaffinity(0,{15})
    os.nice(max(0,19-os.getpriority(os.PRIO_PROCESS,0)))
    actor=identity(os.getpid());assert actor['namespace']=='pid:[4026532217]' and Path('/proc/1/comm').read_text().strip()=='systemd'
    for k in list(os.environ):
        if any(part in k.upper() for part in ('API_KEY','AUTHORIZATION','CREDENTIAL','TOKEN')):os.environ.pop(k,None)
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    source=out/'exact_zip';source.mkdir()
    with zipfile.ZipFile(ZIP) as z:
        assert len(z.namelist())==57 and all(Path(n).name==n and n.endswith('.py') for n in z.namelist())
        current={n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()};z.extractall(source)
    with zipfile.ZipFile(OLD_ZIP) as z:previous={n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}
    assert set(current)==set(previous)
    changed=sorted(n for n in current if current[n]!=previous[n]);assert changed==['frankenml_llm.py','frankenml_providers.py']
    oldproof=json.loads((OLD/'actual_summary.json').read_text());assert oldproof['status']=='PASS' and oldproof['physical_base_fits']==33
    retirement=ROOT/'experiments/v41_rev3_three_hour_20261024/observer_independent_retirement_001.json'
    previousret=json.loads(retirement.read_text())
    for row in previousret['observations']:
        assert not same(row['registered_identity']),row['registered_identity']
    reused=[OLD/'actual_summary.json',OLD/'process_retired.json',REG/'summary.json',REG/'plan.json',
        OLD/'matched_history_exactzip_001/summary.json',OLD/'wholeblend_exactzip_001/summary.json',
        ROOT/'versions/v41_semantic_admission/validation/rev4_actual_001/execution_admission_exactzip_001/summary.json']
    for p in reused:assert p.exists()
    equivalence={'schema':'v41_rev9_execution_equivalence_v1','status':'PASS','candidate_sha256':ZIP_SHA,'source_sha256':current,
        'source_actual_archive':pin(OLD_ZIP),'source_actual_source_sha256':previous,'identical_execution_modules':55,
        'changed_files':changed,'execution_equivalent':True,'quality_equivalent':False,'live_behavior_equivalent':False,
        'reason':'Only provider transport and LLM transport metadata differ from rev8; all other55 execution modules byte-identical. Historical33 fits are not relabelled as rev9.',
        'evidence_files':[pin(ZIP),pin(OLD_ZIP),*[pin(p) for p in reused],pin(ROOT/'experiments/qwen38_reasoning_research_20261025/validation/offline_contract_001/rev9_source_crosscheck.json')]}
    write(out/'execution_equivalence.json',equivalence)
    sys.path.insert(0,str(source))
    import numpy as np
    import pandas as pd
    from frankenml_data import _metadata,_dtype,_CATEGORY_TYPES,_TEXT_TYPES
    # Engine deliberately deletes its temporary inputs. Reconstruct only these
    # classification frames from the same pinned TRAIN/dictionary/split, using
    # the unchanged Engine._frames indexing and the prior validation encoding.
    class_plan=ROOT/'versions/v41_semantic_admission/validation/rev4_actual_001/execution_admission_exactzip_001/plan.json'
    cp=json.loads(class_plan.read_text())
    for key in ('train','dictionary','split'):assert sha(cp[key]['path'])==cp[key]['sha256']
    metadata=_metadata(pd.read_csv(cp['dictionary']['path'],dtype=str,keep_default_na=False))
    dtypes={k:object for k,v in metadata.items() if _dtype(v) in _CATEGORY_TYPES|_TEXT_TYPES and k!='id'}
    frame=pd.read_csv(cp['train']['path'],encoding='utf-8-sig',low_memory=False,dtype=dtypes,converters={'id':str})
    X=frame.drop(columns=['id','attack_cat']);y,classes=pd.factorize(frame.attack_cat,sort=True)
    for col in X:
        if _dtype(metadata.get(col,{})) in _CATEGORY_TYPES:X[col]=X[col].astype('category')
    with np.load(cp['split']['path'],allow_pickle=False) as split:tr,va=split['train_idx'],split['valid_idx']
    assert len(tr)==47373 and len(classes)==10
    inputs={n:p/'input.pkl' for n,p,full in FIXTURES if n.startswith('regression')}
    prepared=out/'prepared_classification_inputs';prepared.mkdir()
    for name,prior,full in FIXTURES:
        if not name.startswith('classification'):continue
        data={'X_train':X.copy() if full else X.iloc[tr].reset_index(drop=True),'y_train':y if full else y[tr],
              'X_valid':None if full else X.iloc[va].reset_index(drop=True),'y_valid':None if full else y[va],
              'X_test':X.iloc[:1].copy()}
        path=prepared/(name+'.pkl')
        with path.open('xb') as f:pickle.dump(data,f,protocol=pickle.HIGHEST_PROTOCOL)
        inputs[name]=path
    del data,frame,X,y
    plan={'schema':'v41_rev9_execution_validation_plan_v1','candidate_sha256':ZIP_SHA,'source_sha256':current,'actor':actor,
        'script':pin(__file__),'historical_retirement_rechecked':pin(retirement),'api_calls':0,'external_data_read':False,
        'cases':[{'name':n,'source_request':pin(p/'request.json'),'source_input':pin(inputs[n]),'refit':full} for n,p,full in FIXTURES],
        'classification_input_reconstruction':{'prior_plan':pin(class_plan),'source_files':[cp[k] for k in ('train','dictionary','split')],
            'frames_policy':'Unchanged Engine._frames raw no-code path; primary iloc/reset_index, full raw TRAIN copy, query first TRAIN row; factorize target sort=True.'},
        'cpu_pool':[15],'threads':1,'nice':19,'sampled_parent_plus_descendant_rss_limit_mib':8192,'worker_address_space_mib':8192,
        'worker_hard_limit_seconds':180,'suite_hard_limit_seconds':600,
        'request_changes_only':['work_dir','package_root','save_model=true for reload proof'],
        'scope':'Cached input fixtures contain only original task TRAIN rows. Full classification refit includes internal confirmation rows as training, with no separate confirmation scoring. No external labels/predictions or original test feature file is read.',
        'regression_candidate':'Previously locked valid-lag ELEVATION recipe, not selected by a new LLM. Both original temporal windows and primary are unchanged.',
        'classification_candidate':'Locked prior t034 recipe; no search/selection. Refit capacity must equal newly measured primary best_iteration.'}
    write(out/'plan.json',plan);planhash=sha(out/'plan.json')
    import psutil
    from frankenml_models import predict_bundle
    from frankenml_metrics import score_predictions
    from frankenml_stacking import _check_fit
    from frankenml_submission_state import fit_capacity_incomplete
    from frankenml_threads import safe_threadpool_limits
    rows=[];workers=[];start=time.monotonic();failure=None
    oldreports={r['name']:r for r in json.loads((REG/'summary.json').read_text())['cases']}
    try:
        for name, prior, full in FIXTURES:
            case=out/name;case.mkdir();shutil.copyfile(inputs[name],case/'input.pkl')
            request=json.loads((prior/'request.json').read_text());request.update(work_dir=str(case),package_root=str(source),save_model=True)
            assert request['threads']==1 and request['seed']==20261028
            if full:
                primary=next(r for r in rows if r['name']==('regression_primary' if name.startswith('regression') else 'classification_primary'))
                params=request['candidate']['params']
                assert params.get('best_iteration',params['n_estimators'])==primary['best_iteration']
            write(case/'request.json',request)
            env=os.environ.copy();env['PYTHONPATH']=str(source)
            (case/'tmp').mkdir();env.update(TMPDIR=str(case/'tmp'),TMP=str(case/'tmp'),TEMP=str(case/'tmp'))
            record={'name':name,'status':'FAIL','fit_completed':False,'full_refit_complete':False,
                'reload_prediction_equal':False,'finite_predictions':False,'source_request':pin(prior/'request.json'),
                'source_input':pin(inputs[name]),'request':pin(case/'request.json'),'refit':full,
                'validation_kind':'locked TRAIN-only exact-archive compatibility check','external_data_read':False}
            rows.append(record);tic=time.monotonic();owned=[]
            with (case/'stdout.log').open('w') as stdout,(case/'stderr.log').open('w') as stderr:
                proc=subprocess.Popen([sys.executable,'-B','-m','frankenml_worker',str(case/'request.json')],cwd=case,env=env,stdout=stdout,stderr=stderr,preexec_fn=limits)
                first=identity(proc.pid);assert first;owned.append(first);workers.append(first)
                write(case/'process_started.json',{'identity':first,'cpu_pool':[15],'threads':1})
                try:
                    while proc.poll() is None:
                        try:descendants=psutil.Process(proc.pid).children(recursive=True)
                        except psutil.NoSuchProcess:
                            if proc.poll() is not None:break
                            raise
                        for child in descendants:
                            found=identity(child.pid)
                            if found and not any(x['pid']==found['pid'] for x in owned):owned.append(found);workers.append(found)
                        rss=psutil.Process(os.getpid()).memory_info().rss
                        for item in owned:
                            if same(item):
                                try:rss+=psutil.Process(item['pid']).memory_info().rss
                                except psutil.NoSuchProcess:pass
                        if rss>8192*1024**2:raise RuntimeError('sampled_aggregate_memory_limit')
                        if time.monotonic()-tic>min(180,request['max_seconds']+30) or time.monotonic()-start>600:raise TimeoutError('bounded_validation_deadline')
                        time.sleep(.05)
                    code=proc.wait()
                finally:
                    for item in reversed(owned):
                        if same(item):os.kill(item['pid'],signal.SIGKILL)
                    proc.wait(timeout=10)
                    gone=all(not same(item) for item in owned)
                    write(case/'process_retired.json',{'identities':owned,'all_registered_owned_processes_absent':gone,'returncode':proc.returncode})
                    assert gone
            record.update(returncode=code,wall_seconds=time.monotonic()-tic)
            assert code==0,'Worker failure; preserve local stderr'
            result=json.loads((case/'result.json').read_text());assert not fit_capacity_incomplete(result['metadata'])
            assert all(result['isolation'].get(k) for k in ('sandboxed','filesystem_isolated','network_isolated'))
            with (case/'input.pkl').open('rb') as f:data=pickle.load(f)
            assert result['actual_training_rows']==len(data['y_train'])
            assert result['actual_validation_rows']==(0 if data['y_valid'] is None else len(data['y_valid']))
            with (case/'model.pkl').open('rb') as f:model=pickle.load(f)
            with np.load(case/'predictions.npz',allow_pickle=False) as saved:
                prediction=saved['test_pred']
                with safe_threadpool_limits(limits=1):reloaded=predict_bundle(model,data['X_test'])
                assert np.array_equal(prediction,reloaded) and np.isfinite(prediction).all()
                record.update(reload_prediction_equal=True,finite_predictions=True,prediction_sha256=hashlib.sha256(prediction.astype('<f8').tobytes()).hexdigest())
                if not full:
                    record['score']=float(score_predictions(data['y_valid'],saved['valid_pred'],request['metric'],request['n_classes']))
                    record['metric']=request['metric']
            if full:
                assert data['X_valid'] is None and result['actual_validation_rows']==0
                _check_fit({**result,'model':model},request['candidate'],len(data['y_train']))
                record['full_refit_complete']=True
            if name.startswith('regression'):
                old=oldreports[prior.name]
                assert record['prediction_sha256']==old['prediction_sha256']
                record['matches_pinned_rev8_prediction_hash']=True
                support=result['metadata']['history_support'];record['history_support']=support
                assert support['effective_baseline']==('none' if name=='regression_temporal_01' else 'last_mean')
            record.update(status='PASS',fit_completed=True,best_iteration=result['best_iteration'],
                training_rows=result['actual_training_rows'],validation_rows=result['actual_validation_rows'],
                fit_seconds=result['fit_seconds'],worker_elapsed_seconds=result['worker_elapsed_seconds'],
                actual_worker_isolation=result['isolation'],result=pin(case/'result.json'),saved_model=pin(case/'model.pkl'))
            write(case/'check.json',record)
            print(json.dumps({k:record.get(k) for k in ('name','status','score','metric','wall_seconds','best_iteration','full_refit_complete')}),flush=True)
            del data,model,prediction,reloaded
        assert sha(out/'plan.json')==planhash
        assert current=={p.name:sha(p) for p in source.glob('*.py')}
    except Exception as exc:
        failure={'error_type':type(exc).__name__,'reason':str(exc)}
    result={'schema':'v41_rev9_execution_validation_v1','status':'PASS' if failure is None and len(rows)==6 and all(r['status']=='PASS' for r in rows) else 'FAIL',
        'candidate_sha256':ZIP_SHA,'source_sha256':current,'actor':actor,'workers':workers,'cases':rows,
        'temporal_windows':sum(r['name'].startswith('regression_temporal') and r['fit_completed'] for r in rows),
        'primary_cases':sum(r['name'].endswith('_primary') and r['fit_completed'] for r in rows),
        'full_refits':sum(r['full_refit_complete'] for r in rows),'physical_base_fits':sum(r['fit_completed'] for r in rows),
        'wall_seconds':time.monotonic()-start,'api_calls':0,'external_data_read':False,
        'original_task_processes_modified':False,'new_model_selection_performed':False,'failure':failure,
        'separate_confirmation_scoring_or_selection':False,'full_train_refit_includes_internal_confirmation_targets_as_training':True,
        'external_goal_assessed':False,'scope':'Fresh functional TRAIN-only execution. Prior source-bound quality/admission proofs remain labelled rev8; no new independent quality result.',
        'evidence_files':[pin(out/'plan.json'),pin(out/'execution_equivalence.json'),*[pin(out/r['name']/'check.json') for r in rows if (out/r['name']/'check.json').exists()]]}
    write(out/'summary.json',result)
    print(json.dumps({'summary':pin(out/'summary.json'),'status':result['status'],'physical_base_fits':result['physical_base_fits']}),flush=True)
    return 0 if result['status']=='PASS' else 1

def finalize(out):
    d=json.loads((out/'summary.json').read_text());assert d['candidate_sha256']==ZIP_SHA
    identities=[d['actor'],*d['workers']];remaining=[x for x in identities if same(x)];assert not remaining,remaining
    write(out/'process_retired.json',{'schema':'v41_rev9_validation_retirement_v1','status':'PASS','candidate_sha256':ZIP_SHA,
        'source_summary':pin(out/'summary.json'),'summary_sha256':sha(out/'summary.json'),'identities':identities,'remaining':remaining,
        'all_owned_validation_workers_retired':True,'no_owned_validation_workers_remaining':True,
        'all_registered_validator_identities_retired':True,'original_task_processes_modified':False,
        'observed_host':identity(os.getpid()),'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
    print(json.dumps(pin(out/'process_retired.json')))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','finalize']);p.add_argument('--output',required=True);a=p.parse_args()
    if a.action=='run':raise SystemExit(run(Path(a.output).resolve()))
    finalize(Path(a.output).resolve())
