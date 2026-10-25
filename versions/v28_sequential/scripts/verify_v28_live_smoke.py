#!/usr/bin/env python3
"""One bounded live-provider synthetic entrypoint smoke; never a quality benchmark.

Only training labels are generated. Prediction-only rows have no target array.
The ZIP/source is immutable; all measurements belong to the explicit short-run
settings. This observer does not override Planner decisions or model recipes.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import selectors
import signal
import subprocess
import sys
import time
import urllib.parse
from verify_v28_sequential import read_archive, sha, write

MODEL = 'mimo-v2.6-flash'
SETTINGS = {'FRANKEN_SECONDS':'300','FRANKEN_THREADS':'1','FRANKEN_MEMORY_MB':'4096',
    'FRANKEN_SEED':'20261028','FRANKEN_POLICY':'portfolio','FRANKEN_BUDGET_MODE':'time',
    'FRANKEN_MAX_TRIALS':'8','FRANKEN_MAX_SECONDARY_FITS':'8','FRANKEN_TRIAL_SECONDS':'20',
    'FRANKEN_MAX_MODELS':'2','FRANKEN_LLM':'1','FRANKEN_LLM_LOOP':'adaptive',
    'FRANKEN_LLM_EXECUTION':'sync','FRANKEN_LLM_FEATURES':'0','FRANKEN_LLM_TOOLKIT':'1',
    'FRANKEN_LLM_MAX_CALLS':'8','FRANKEN_LLM_MAX_TOKENS':'64000','FRANKEN_REFIT':'1',
    'FRANKEN_SCREENING':'0','FRANKEN_LLM_CONTEXT_TOKENS':'65536',
    'FRANKEN_LLM_REPLY_RESERVE_TOKENS':'8192','FRANKEN_ENSEMBLE':'1'}


def read(path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).is_file() else default


def credentials(path):
    values=read(path)
    allowed={'OPENAI_API_KEY','OPENAI_BASE_URL','OPENAI_MODEL','FRANKEN_LLM_PROVIDER_HEADERS'}
    if not isinstance(values,dict) or set(values)-allowed or not all(isinstance(v,str) and '\n' not in v and '\r' not in v for v in values.values()):
        raise ValueError('Expected a private provider environment map')
    parsed=urllib.parse.urlsplit(values.get('OPENAI_BASE_URL',''))
    if (not values.get('OPENAI_API_KEY','').strip() or values.get('OPENAI_MODEL')!=MODEL
        or values.get('FRANKEN_LLM_PROVIDER_HEADERS')!='opencode_go'
        or parsed.scheme not in {'https','http'} or not parsed.hostname
        or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError('Private provider identity is not the predeclared MiMo route')
    return values, {'model':MODEL,'provider_headers':'opencode_go',
        'base_url_sha256':hashlib.sha256(values['OPENAI_BASE_URL'].strip().rstrip('/').encode()).hexdigest()}


def prepare_task(folder, kind):
    folder.mkdir()
    rng=random.Random(20261028); n=600; nt=37
    def features(i):
        return [f'row_{i:05d}',rng.uniform(-2.,2.),rng.uniform(-2.,2.),rng.gauss(0.,1.),'ABC'[i%3]]
    train=[]
    for i in range(n):
        x=features(i)
        latent=1.7*x[1]-.9*x[2]+.6*x[1]*x[2]+.25*(i%3)+rng.gauss(0.,.1)
        target=('low' if latent<-.8 else 'high' if latent>1.2 else 'middle') if kind=='multiclass' else latent
        train.append(x+[target])
    test=[features(n+i) for i in range(nt)]  # No test targets are generated.
    def output(name,header,rows):
        with (folder/name).open('w',newline='') as handle:
            writer=csv.writer(handle);writer.writerow(header);writer.writerows(rows)
    columns=['row_id','first_signal','second_signal','noise','category']
    output('train.csv',columns+['target'],train);output('test.csv',columns,test)
    output('sample_submission.csv',['row_id','target'],[[r[0],'low' if kind=='multiclass' else 0.] for r in test])
    output('data_dictionary.csv',['feature','role','dtype','description'],[
        ['row_id','id','string','Synthetic identifier; not a predictor'],
        *[[c,'feature','category' if c=='category' else 'numeric','Synthetic observed predictor'] for c in columns[1:]],
        ['target','target','category' if kind=='multiclass' else 'numeric','Training-only response']])
    task_type='classification' if kind=='multiclass' else 'regression'
    metric='macro_f1' if kind=='multiclass' else 'rmse'
    text=f'''Task type: {task_type}.
Primary metric: {metric}.
Inputs: train.csv, test.csv, data_dictionary.csv, sample_submission.csv.
Target column: target. Identifier: row_id.
This is a synthetic functional test. Train on the supplied training rows.
Predict target for every test row in the same order. Output: submission.csv.
No external data or downloads are allowed. The API is for model planning only.
'''
    (folder/'task.md').write_text(text)
    return {'kind':kind,'task_type':task_type,'metric':metric,'train_rows':n,'test_rows':nt,
        'seed':20261028,'test_targets_generated':False,'external_data':False,
        'input_sha256':{p.name:sha(p) for p in sorted(folder.iterdir()) if p.is_file()}}


def launch(package, task, env, key, seconds):
    started=time.monotonic(); path=task/'launch.log'; sel=selectors.DefaultSelector()
    proc=subprocess.Popen([sys.executable,'-u',str(package/'solution.py'),str(task/'task.md')],
        cwd=task,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True)
    sel.register(proc.stdout,selectors.EVENT_READ); pending=b''; killed=False
    with path.open('w') as out:
        def emit(data):
            text=data.decode('utf-8','replace').replace(key,'[REDACTED]')
            text=re.sub(r'(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]+',r'\1[REDACTED]',text)
            out.write(text);out.flush()
        while sel.get_map():
            if time.monotonic()-started>seconds+25 and proc.poll() is None:
                killed=True;os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=5)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL)
            for event,_ in sel.select(.25):
                block=os.read(event.fd,65536)
                if not block:
                    sel.unregister(event.fileobj);continue
                pending+=block
                while b'\n' in pending:
                    line,pending=pending.split(b'\n',1);emit(line+b'\n')
                if len(pending)>1048576:
                    # Retain a small boundary so a secret split between reads
                    # cannot escape replacement. Agent logs are line-oriented.
                    split=len(pending)-max(4096,len(key)*2);emit(pending[:split]);pending=pending[split:]
            if proc.poll() is not None and not sel.get_map():break
        if pending:emit(pending)
    sel.close();code=proc.wait(timeout=5)
    return {'returncode':code,'hard_timeout':killed,'wall_seconds':time.monotonic()-started,
            'log_sha256':sha(path),'entrypoint':'exact_archive/solution.py','actual_provider':True}


def summarize(task, package, launch_receipt):
    runtime=read(task/'frankenml_runtime.json',{});report=read(task/'frankenml_report.json',{})
    work=Path(report.get('run_directory',task/'missing_run'))
    if not work.is_relative_to(task):raise ValueError('Unexpected run directory')
    trials=read(work/'trials.json',[]);refits=read(work/'refits.json',[])
    events=[json.loads(x) for x in (work/'llm_events.jsonl').read_text().splitlines()] if (work/'llm_events.jsonl').is_file() else []
    requests={e['call']:e for e in events if e.get('event')=='request'}
    contexts={e['call']:e for e in events if e.get('event')=='request_context'}
    responses={e['call']:e for e in events if e.get('event')=='response' and e.get('status')=='ok'}
    spec=importlib.util.spec_from_file_location('v28_smoke_claim_verifier',package/'frankenml_research.py')
    verifier=importlib.util.module_from_spec(spec);spec.loader.exec_module(verifier)
    direct=[r for r in trials if r.get('origin')=='llm' and r.get('training_completed')]
    provenance=[];feedback=[]
    for row in direct:
        audit=row.get('evidence_audit') or row.get('candidate',{}).get('evidence_audit') or {}
        call=audit.get('call');request=requests.get(call,{});context=contexts.get(call,{}).get('payload',{})
        facts=context.get('observed_facts',[])
        replay=verifier.validate_evidence_claims(row['candidate'],facts,require=True)
        passed=bool(call in responses and request and audit.get('request_sha256')==request.get('request_sha256')
            and audit.get('observed_facts_sha256')==request.get('evidence_summary',{}).get('observed_facts_sha256')
            and replay.get('passed'))
        provenance.append({'trial_id':row['trial_id'],'call':call,'passed':passed,
            'claim_count':len(row['candidate'].get('evidence_claims',[])),'request_sha256':request.get('request_sha256')})
        for later,context_event in contexts.items():
            if call is not None and later>call and later in responses:
                delivered=context_event.get('payload',{}).get('observed_facts',[])
                if any(str(f.get('fact_id','')).startswith(row['trial_id']+':') for f in delivered):
                    feedback.append({'trial_id':row['trial_id'],'proposal_call':call,'later_call':later,
                                     'purpose':context_event.get('purpose'),'measured_facts_delivered':True})
    workers=[]
    for folder in ('trials','research_fits','refits','screen_fits'):
        for path in sorted((work/folder).glob('*/result.json')):
            result=read(path,{})
            workers.append({'purpose':folder,'trial_id':path.parent.name,'status':result.get('status'),
                'network_isolated':result.get('isolation',{}).get('network_isolated') is True})
    review=read(work/'llm_final_review.json',{})
    usage=report.get('llm_usage',{});sequence=report.get('sequential_search',{})
    csv_ok=False
    if (task/'submission.csv').is_file():
        with (task/'test.csv').open() as f:expected=[r['row_id'] for r in csv.DictReader(f)]
        with (task/'submission.csv').open() as f:
            reader=csv.DictReader(f);rows=list(reader);header=reader.fieldnames
        values_ok=all(r.get('target') in {'low','middle','high'} for r in rows) if report.get('task_type')=='classification' else all(math.isfinite(float(r.get('target','nan'))) for r in rows)
        csv_ok=header==['row_id','target'] and [r.get('row_id') for r in rows]==expected and values_ok
    checks={'entrypoint_exit_zero':launch_receipt['returncode']==0 and not launch_receipt['hard_timeout'],
        'sequential_controller':report.get('architecture')=='sequential_v28' and sequence.get('execution')=='sync'
            and sequence.get('concurrent_planning') is False and report.get('harness',{}).get('enabled') is False,
        'trained_csv_verified':runtime.get('submission_verified') is True and csv_ok,
        'full_refit':runtime.get('submission_provenance',{}).get('full_refit_complete') is True,
        'actual_live_response':usage.get('successful_calls',0)>0,
        'trained_llm_recipe':bool(direct),'fresh_trained_claim_provenance':bool(provenance) and all(r['passed'] for r in provenance),
        'later_measured_feedback':bool(feedback),'final_review_accepted':review.get('status')=='accepted',
        'workers_network_isolated':bool(workers) and all(r['network_isolated'] for r in workers),
        'bounded_resources':False}
    checks['bounded_resources']=(report.get('threads')==1 and report.get('budget_seconds',1000)<=300
        and report.get('trials_attempted',100)<=8 and usage.get('calls',100)<=8)
    return {'passed':all(checks.values()),'checks':checks,'scope':'functional live-provider smoke; no outer labels or quality comparison',
        'run_id':runtime.get('run_id'),'wall_seconds':launch_receipt['wall_seconds'],
        'primary_attempts':len(trials),'primary_successful':sum(r.get('status')=='ok' for r in trials),
        'llm_trained':len(direct),'http_attempts':usage.get('calls'),
        'http_successful':usage.get('http_successful_calls'),'parsed_successful':usage.get('successful_calls'),
        'provider_failures':[{'call':e.get('call'),'status':e.get('status'),'exception_type':e.get('exception_type'),
                             'purpose':e.get('purpose')} for e in events if e.get('event')=='response' and e.get('status')!='ok'],
        'trained_claim_checks':provenance,'later_feedback':feedback,'final_review_status':review.get('status'),
        'final_review_claims':len(review.get('evidence_audit',{}).get('checks',[])),
        'secondary_fit_budget':report.get('secondary_fit_budget'),
        'refits_attempted':report.get('refits_attempted'),'refits_successful':report.get('refits_successful'),
        'stop_reason':sequence.get('stop_reason'),'phase_counts':sequence.get('phase_counts'),
        'full_refit':checks['full_refit'],'submission_sha256':sha(task/'submission.csv') if (task/'submission.csv').is_file() else None,
        'worker_isolation':workers,'overlap_measurement':'Source and sequential controller verified; no extra timing instrumentation',
        'artifact_sha256':{str(p.relative_to(task)):sha(p) for p in sorted(task.rglob('*'))
            if p.is_file() and p.suffix in {'.json','.jsonl','.csv','.md','.log'}}}


def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--sha256',required=True)
    p.add_argument('--credentials',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--case',choices=['regression','multiclass'],default='multiclass');p.add_argument('--cpu',type=int,default=15)
    p.add_argument('--prepare-only',action='store_true');args=p.parse_args()
    files,structural=read_archive(args.archive,args.sha256)
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    package=output/'package';package.mkdir()
    for name,blob in files.items():(package/name).write_bytes(blob)
    task=output/'task';inputs=prepare_task(task,args.case)
    creds,provider=credentials(args.credentials)
    manifest={'archive_sha256':args.sha256,'verifier_sha256':sha(__file__),
        'structural_verifier_sha256':sha(Path(__file__).with_name('verify_v28_sequential.py')),
        'created_unix':time.time(),'structural':structural,'provider':provider,'settings':SETTINGS,
        'resources':{'cpus':[args.cpu],'nice':19},'inputs':inputs,'external_evaluation':False}
    write(output/'manifest.json',manifest)
    if args.prepare_only:
        print(json.dumps({'prepared':True,'manifest':str(output/'manifest.json'),'api_calls':0}));return 0
    env={k:os.environ[k] for k in ('PATH','LANG','LC_ALL','LD_LIBRARY_PATH','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','NO_PROXY','SSL_CERT_FILE','SSL_CERT_DIR') if k in os.environ}
    env.update(creds);env.update(SETTINGS)
    env.update(PYTHONPATH=str(package),PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',TMPDIR=str(task),
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    os.sched_setaffinity(0,{args.cpu});os.nice(max(0,19-os.getpriority(os.PRIO_PROCESS,0)))
    launch_receipt=launch(package,task,env,creds['OPENAI_API_KEY'],300)
    write(output/'launch_receipt.json',launch_receipt)
    try: receipt=summarize(task,package,launch_receipt)
    except Exception as exc:receipt={'passed':False,'failure_type':type(exc).__name__,'scope':'summary unavailable; raw run artifacts retained'}
    receipt.update(archive_sha256=args.sha256,manifest_sha256=sha(output/'manifest.json'),
        source_unchanged=all((package/name).read_bytes()==blob for name,blob in files.items()),
        archive_unchanged=sha(args.archive)==args.sha256,finished_unix=time.time())
    receipt['passed']=receipt['passed'] and receipt['source_unchanged'] and receipt['archive_unchanged']
    write(output/'verification.json',receipt)
    print(json.dumps({'passed':receipt['passed'],'receipt':str(output/'verification.json'),
        'http_attempts':receipt.get('http_attempts'),'llm_trained':receipt.get('llm_trained'),
        'final_review':receipt.get('final_review_status'),'checks':receipt.get('checks')}))
    return 0 if receipt['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
