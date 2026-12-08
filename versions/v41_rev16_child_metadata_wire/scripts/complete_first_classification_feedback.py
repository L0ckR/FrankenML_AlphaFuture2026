"""One first-ever missing classification feedback call; no regression retry or fits.

Frozen original summary/receipts and original helpers remain untouched. Preparation
reads only metadata and records exact dependencies. Root separately authorizes run.
"""
import argparse
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'versions/v41_rev16_child_metadata_wire'
ORIGINAL_PLAN=BASE/'validation/bounded_call_plan_001.json'
ORIGINAL_PLAN_SHA='0958955802cb88a7b557bbd5f2aff3196f28658d56174e1372acd41e6031aab4'
HELPER=BASE/'scripts/probe_child_metadata.py'
HELPER_SHA='e347fd96815fec578c643265e50e1dd3314bf6a047bcf77dc734096a1bd5d8ef'
RECORDER=BASE/'scripts/record_production_decision.py'
RECORDER_SHA='ad9a6ec4892f5e20fa3ec85a5716cfb576ed1ff1273691b9b8dd8a92006a8195'
DUPLICATE_REVIEW=BASE/'validation/independent_feedback_duplicate_review_001.json'
DUPLICATE_REVIEW_SHA='29ea7e7bee5f6eeb921e443421f02cb5fa3c5d3f13fbe464c752a8c293b4c388'
OUTPUT=BASE/'validation/bounded_repair_001/live_classification_feedback_supplement_001'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def pin(path):return {'path':str(Path(path).resolve()),'sha256':sha(path)}
def read(path):return json.loads(Path(path).read_text())
def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,ensure_ascii=False,allow_nan=False);stream.write('\n')
def checked(value):
    path=Path(value['path']).resolve()
    if sha(path)!=value['sha256']:raise ValueError('Pinned input changed: '+str(path))
    return path

def old_helper():
    if sha(ORIGINAL_PLAN)!=ORIGINAL_PLAN_SHA or sha(HELPER)!=HELPER_SHA or sha(RECORDER)!=RECORDER_SHA:
        raise ValueError('Frozen helper or original plan changed')
    spec=importlib.util.spec_from_file_location('_rev16_pinned_feedback_helper',HELPER)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def classify(row,gate):
    """Preserve old passed; report admission and novelty as distinct predicates."""
    transport=row.get('production_request_outcome')=='ok' and row.get('actual_live_calls')==1 and row.get('sdk_delegate_invocations')==1
    valid_stop=row.get('valid_stop') is True
    admission=transport and not row.get('error_type') and not row.get('pre_http_guard_error') and not row.get('additional_role_requested') and row.get('terminal_admission_failure') is None \
        and row.get('raw_rejections')==0 and row.get('max_batch_obeyed') is True \
        and row.get('parent_capabilities_source_bound') is True \
        and row.get('no_pending_duplicates') in (True,False) and row.get('no_measured_duplicates') in (True,False) \
        and (row.get('citations_bound') is True or valid_stop)
    numeric=gate.get('status')=='PASS' and gate.get('fresh_feedback_checked') is True
    return {'transport_passed':transport,'production_admission_passed':admission,
        'fresh_numeric_feedback_pre_http_gate_passed':numeric,
        'feedback_chain_confirmed':admission and numeric,
        'bounded_novelty_passed':row.get('no_pending_duplicates') is True and row.get('no_measured_duplicates') is True,
        'pending_duplicate':row.get('no_pending_duplicates') is False,
        'measured_duplicate':row.get('no_measured_duplicates') is False,
        'valid_stop':valid_stop,'original_recorder_passed':row.get('passed'),
        'followup_recipe_trained':False,'causal_use_of_feedback_established':False,
        'full_interpretation_of_delivered_feedback_established':False,'raw_receipt_modified':False}

def validate_original_regression(reg,gate):
    assessment=classify(reg,gate)
    if (reg.get('case')!='regression_measured_feedback' or reg.get('passed') is not False
        or reg.get('production_admission_passed') is not False or not assessment['feedback_chain_confirmed']
        or reg.get('no_pending_duplicates') is not True or reg.get('no_measured_duplicates') is not False
        or not reg.get('accepted') or reg.get('actions')):
        raise ValueError('Partial stop is not the reviewed ordinary measured duplicate')
    return assessment

def source_state(helper, duplicate_review):
    plan=helper.verify_plan(ORIGINAL_PLAN,125)
    if duplicate_review.get('sha256')!=DUPLICATE_REVIEW_SHA:raise ValueError('Wrong independent duplicate diagnosis hash')
    if checked(duplicate_review)!=DUPLICATE_REVIEW.resolve():raise ValueError('Wrong independent partial-feedback review')
    review=read(DUPLICATE_REVIEW)
    if review.get('schema')!='v41_rev16_independent_feedback_duplicate_review_v1' or review.get('status')!='PASS_DIAGNOSIS_RAW_FAILURE_PRESERVED' or review.get('classification_feedback_calls')!=0 or review.get('regression_feedback_calls')!=1:
        raise ValueError('Independent review does not authorize this missing-task scope')
    if review.get('candidate_sha256')!=plan['candidate_archive']['sha256'] or review.get('regression_transport_and_semantic_contract_passed') is not True \
        or review.get('production_semantic_rejections')!=0 or review.get('raw_receipts_modified') is not False:
        raise ValueError('Independent review does not confirm the exact ordinary-duplicate contract')
    if not review.get('evidence_files'):raise ValueError('Independent review has no source bindings')
    for evidence in review['evidence_files']:checked(evidence)
    proposals=Path(plan['outputs']['proposals']); feedback=Path(plan['outputs']['feedback']); training=Path(plan['outputs']['training'])
    ps=read(proposals/'summary.json');fs=read(feedback/'summary.json');ts=read(training/'summary.json');retired=read(training/'process_retired.json')
    if ps['status']!='PASS' or not ps['both_trainable'] or ps['actual_live_calls']!=2:raise ValueError('Unexpected proposal stage')
    if fs['status']!='FAIL' or fs['actual_live_calls']!=1 or len(fs['records'])!=1:raise ValueError('Unexpected partial feedback stage')
    reg=read(checked(fs['records'][0]))
    if reg['case']!='regression_measured_feedback' or reg.get('production_request_outcome')!='ok' \
        or reg.get('terminal_admission_failure') is not None or reg.get('raw_rejections')!=0 \
        or reg.get('citations_bound') is not True or reg.get('no_pending_duplicates') is not True \
        or reg.get('no_measured_duplicates') is not False or reg.get('error_type') is not None:
        raise ValueError('Partial stop is not the reviewed ordinary measured duplicate')
    reg_cell=checked(fs['records'][0]).parent
    reg_assessment=validate_original_regression(reg,read(reg_cell/'pre_http_delivery_gate.json'))
    if (feedback/'decision_01/classification_measured_feedback').exists():raise ValueError('Classification feedback already registered')
    if OUTPUT.exists():raise ValueError('Supplement output already registered; no retry')
    actors=[read(proposals/'started.json')['actor'],read(feedback/'started.json')['actor'],*retired['identities']]
    if any(helper.same(actor) for actor in actors):raise ValueError('Previous bounded actor or worker remains')
    if ts['status']!='PASS' or retired['status']!='PASS' or retired['remaining']:raise ValueError('Fresh fits incomplete')
    paths=[ORIGINAL_PLAN,HELPER,RECORDER,DUPLICATE_REVIEW,proposals/'summary.json',proposals/'started.json',feedback/'summary.json',feedback/'started.json',
        training/'summary.json',training/'process_retired.json',training/'classification_numeric_feedback.json',reg_cell/'pre_http_delivery_gate.json']
    for summary in (ps,fs):
        for key in ('records','selected_case_contexts'):
            for item in summary[key]:paths.append(checked(item))
    event_calls=0
    for summary in (ps,fs):
        for item in summary['records']:
            receipt=read(checked(item))
            if receipt.get('actual_live_calls')!=1 or receipt.get('production_request_outcome')!='ok':raise ValueError('Unexpected previous transport receipt')
            cell=checked(item).parent;events=cell/'planner/llm_events.jsonl';paths.append(events)
            rows=[json.loads(line) for line in events.read_text().splitlines() if line.strip()]
            request_count=sum(row.get('event')=='request' for row in rows)
            response_count=sum(row.get('event')=='response' for row in rows)
            if request_count!=1 or response_count!=1:raise ValueError('Unexpected physical call ledger')
            event_calls+=request_count
    if event_calls!=3 or event_calls+1>plan['resource_limits']['api_calls_total_max']:raise ValueError('Live call budget changed')
    cases=helper.feedback_cases(plan)
    selected=next(case for case in cases if case['task']['task_type']=='classification')
    if selected['id']!='classification_measured_feedback':raise ValueError('Wrong feedback task')
    # Read and check the pinned class worker result/check inside feedback_cases; never open labels or predictions.
    return plan,selected,{'evidence':[pin(p) for p in dict.fromkeys(paths)],'retired_identities':actors,
        'used_live_calls':event_calls,'max_total_live_calls':plan['resource_limits']['api_calls_total_max'],
        'original_feedback_FAIL_preserved':True,'classification_feedback_previously_executed':False,
        'regression_feedback_predicates':reg_assessment,
        'regression_interpretation_limitation':'Both temporal comparisons versus historical anchors were delivered. The free-text statement about absent secondary comparison is ambiguous because it may refer to a paired comparison against parent t007. Fresh score/rows were explicitly cited; complete understanding of the failed first window is not established. Preserve the literal response without labeling this an execution error.'}

def prepare(args):
    helper=old_helper()
    duplicate_review={'path':str(DUPLICATE_REVIEW.resolve()),'sha256':args.duplicate_review_sha256}
    old,case,state=source_state(helper, duplicate_review)
    output=Path(args.plan).resolve()
    if not output.is_relative_to(BASE/'validation'):raise ValueError('Plan outside rev16 validation')
    plan={'schema':'v41_rev16_missing_classification_feedback_plan_v1','status':'PREPARED_NOT_EXECUTED',
        'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'host':helper.host(),
        'helper':pin(__file__),'original_plan':pin(ORIGINAL_PLAN),'independent_duplicate_review':duplicate_review,'candidate_archive':old['candidate_archive'],
        'fixed_deadline_utc':old['fixed_deadline_utc'],'new_full_wave_authorized':False,'clock_extended':False,
        'output':str(OUTPUT),'selected_case':case,'selected_case_json_sha256':hashlib.sha256(json.dumps(case,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest(),
        'previous_state':state,'planned_live_calls':1,'resulting_total_live_calls':state['used_live_calls']+1,
        'retries':0,'regression_calls':0,'new_fits':0,'new_refits':0,'external_data_read':False,
        'scope':'First-ever classification reply to already completed fresh actual fit. The prior regression helper FAIL is preserved; no regression retry, model fit, outer evaluation or new full wave.',
        'regression_interpretation_limitation':state['regression_interpretation_limitation']}
    write(output,plan);print(json.dumps({'plan':pin(output),'status':plan['status']}))

def run(args):
    helper=old_helper();plan=read(args.plan)
    if plan['schema']!='v41_rev16_missing_classification_feedback_plan_v1' or plan['host']!=helper.host():raise ValueError('Wrong plan/host')
    if checked(plan['helper'])!=Path(__file__).resolve() or checked(plan['original_plan'])!=ORIGINAL_PLAN:raise ValueError('Wrong helper/plan')
    old,case,state=source_state(helper, plan['independent_duplicate_review'])
    if plan['previous_state']!=state or plan['selected_case']!=case or plan['fixed_deadline_utc']!=old['fixed_deadline_utc']:
        raise ValueError('Supplement source state changed')
    if plan['candidate_archive']!=old['candidate_archive'] or plan['output']!=str(OUTPUT) or plan['planned_live_calls']!=1 or plan['resulting_total_live_calls']!=4:
        raise ValueError('Supplement execution scope changed')
    checked(plan['candidate_archive'])
    for evidence in state['evidence']:checked(evidence)
    OUTPUT.mkdir(parents=True,exist_ok=False)
    write(OUTPUT/'started.json',{'plan':pin(args.plan),'candidate_archive':plan['candidate_archive'],'actor':helper.actor_identity(),
        'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'planned_cases':[case['id']],
        'planned_calls':1,'calls_used_before':3,'api_retries':0,'fits':0,'regression_calls':0,'external_data_read':False})
    source=OUTPUT/'source_snapshot';source.mkdir()
    with zipfile.ZipFile(checked(plan['candidate_archive'])) as archive:archive.extractall(source)
    sys.path.insert(0,str(source))
    env=read(args.credentials)
    if env.get('OPENAI_MODEL')!='mimo-v2.6-flash':raise ValueError('Unexpected model')
    recorder=helper.local_recorder();row=recorder.one(env,case,OUTPUT)
    gate_path=OUTPUT/case['id']/'pre_http_delivery_gate.json';gate=read(gate_path) if gate_path.exists() else {}
    predicates=classify(row,gate)
    summary={'schema':'v41_rev16_missing_classification_feedback_result_v1','status':'PASS_FEEDBACK_REPLY' if predicates['feedback_chain_confirmed'] else 'FAIL_FEEDBACK_REPLY',
        'plan':pin(args.plan),'candidate_archive':plan['candidate_archive'],'records':[pin(OUTPUT/case['id']/'receipt.json')],
        'actual_live_calls':row.get('actual_live_calls',0),'total_live_calls_including_prior':3+row.get('actual_live_calls',0),
        'original_feedback_summary':pin(Path(old['outputs']['feedback'])/'summary.json'), 'original_FAIL_modified':False,
        'predicates':predicates,'actual_http_seconds':[r.get('elapsed_seconds') for r in row.get('response_events',[])],
        'helper_wall_seconds':row['wall_seconds'],'api_retries':0,'new_fits':0,'regression_calls':0,'external_data_read':False,
        'scope':plan['scope']}
    write(OUTPUT/'summary.json',summary);print(json.dumps({'summary':pin(OUTPUT/'summary.json'),'status':summary['status']}))
    return 0 if predicates['feedback_chain_confirmed'] else 1

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','run']);parser.add_argument('--plan',required=True);parser.add_argument('--credentials');parser.add_argument('--duplicate-review-sha256');args=parser.parse_args()
    if args.action=='prepare':prepare(args)
    else:raise SystemExit(run(args))
