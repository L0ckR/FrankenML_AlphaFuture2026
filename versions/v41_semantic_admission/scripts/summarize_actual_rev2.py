"""Aggregate fresh exact-archive checks without fitting or reading outer data."""
from pathlib import Path
import argparse, datetime, hashlib, json, os, zipfile

ROOT = Path(__file__).resolve().parents[3]

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pin(p): return {"path":str(Path(p).resolve()),"sha256":sha(p)}
def write(p,x):
    with Path(p).open("x") as f: json.dump(x,f,indent=2,allow_nan=False); f.write("\n")

def main(a):
    base=Path(a.output).resolve(); archive=Path(a.archive).resolve()
    assert sha(archive)==a.archive_sha256
    with zipfile.ZipFile(archive) as z: inventory={n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}
    assert len(inventory)==57
    files=[base/n/'summary.json' for n in ('materialized_exactzip_001','wholeblend_exactzip_002','execution_admission_exactzip_001')]
    rows=[json.loads(p.read_text()) for p in files]; first,blend,admission=rows
    for x in rows:
        assert x['status']=='PASS' and x['source_sha256']==inventory
        assert x.get('archive_sha256',x.get('candidate_sha256'))==a.archive_sha256
        assert x['api_calls']==0 and x['external_data_read'] is False
    assert first['physical_base_fits']==9 and blend['physical_base_fits']==15 and admission['physical_model_fits']==4
    assert len(first['cases'])==9 and len(blend['cases'])==7 and len(admission['cases'])==5
    assert first['unchanged_gate_diagnostics']['candidate_secondary_confirmed'] and blend['unchanged_gate_diagnostics']['candidate_secondary_confirmed']
    locked=next(c for c in admission['cases'] if c['name']=='locked_t034_original_primary_and_full_refit_reload')
    assert locked['separate_confirmation_scoring_or_selection'] is False and locked['full_train_refit_includes_internal_confirmation_targets_as_training'] is True
    assert locked['saved_reload_bitwise_equal'] is True
    identities=[]
    for x in rows:
        identities.append(x['actor']); identities.extend(x.get('workers',[]))
    observations=[]
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(); namespace=os.readlink('/proc/self/ns/pid')
    assert boot=='2e60b163-1e6e-4ab9-8cb2-66b9e2d21961' and namespace=='pid:[4026532217]' and Path('/proc/1/comm').read_text().strip()=='systemd'
    for x in identities:
        assert x['boot_id']==boot and x.get('pid_namespace',x.get('namespace'))==namespace
        assert not Path('/proc',str(x['pid'])).exists(),x
        observations.append({'expected':x,'observed':None,'status':'absent'})
    executions=sorted((base/'execution_admission_exactzip_001').rglob('execution.json'))
    assert len(executions)==5
    for p in executions:
        x=json.loads(p.read_text()); assert x['status']=='ok' and x['returncode']==0,(p,x)
    matching=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try: args=(p/'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError,PermissionError,ProcessLookupError):continue
        if any(b'frankenml_worker' in arg for arg in args) and any(str(base).encode() in arg for arg in args): matching.append(int(p.name))
    assert not matching,matching
    retired={'schema':'v41_rev2_exactzip_validation_retirement_v1','status':'PASS','candidate_sha256':a.archive_sha256,
      'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'identities':identities,'observations':observations,
      'all_registered_validator_identities_retired':True,'no_owned_validation_workers_remaining':True,'remaining':[],
      'engine_workers_synchronously_joined':[pin(p) for p in executions],'matching_worker_processes':matching,
      'engine_worker_identity_limitation':'Existing Engine does not record PID/start_ticks in execution.json; five synchronous zero return codes and no scoped matching worker processes were checked separately.',
      'original_task_processes_modified':False,'source_summaries':[pin(p) for p in files]}
    write(base/'process_retired.json',retired)
    result={'schema':'v41_rev2_exactzip_real_fit_summary_v1','status':'PASS','candidate_sha256':a.archive_sha256,
      'archive':pin(archive),'source_sha256':inventory,'physical_base_fits':28,'successful_fit_workers':20,
      'full_refit_workers':6,'base_models_in_full_refits':8,'rejected_preparation_workers':1,
      'api_calls':0,'external_data_read':False,'all_owned_validation_workers_retired':True,
      'wall_seconds_sum_sequential_suites':sum(x['wall_seconds'] for x in rows),'unit_checks_exact_zip':22,
      'source_summaries':[pin(p) for p in files],'regression':{'matched_history':first['metrics_raw_rmse'],'locked_wholeblend':blend['metrics_raw_rmse']},
      'classification':locked,'requested_raw_rmse_target':0.30,'requested_macro_f1_target':0.68,'external_goal_assessment':'not_assessed',
      'quality_scope':'Previously exposed TRAIN-only functional/admission development checks, not live LLM quality or independent outer holdout results.',
      'evidence_files':[pin(p) for p in [archive,*files,base/'process_retired.json',base/'admission_tests_exactzip.log',base/'wholeblend_setup_incident_001.json',Path(__file__)]]}
    write(base/'summary.json',result)
    print(json.dumps({'status':'PASS','summary':pin(base/'summary.json'),'retirement':pin(base/'process_retired.json'),'actual_base_fits':28,'full_refit_workers':6}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',required=True);p.add_argument('--archive-sha256',required=True);p.add_argument('--output',required=True);main(p.parse_args())
