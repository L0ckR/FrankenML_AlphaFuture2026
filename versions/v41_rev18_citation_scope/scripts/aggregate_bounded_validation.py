"""Read completed mixed-provenance records; write root aggregate and retirement.
No API, model imports, TRAIN/outer arrays, constructors, signals or evaluations.
Absent/failed prerequisite stages are errors and produce no PASS reports.
"""
from pathlib import Path
import argparse, datetime, hashlib, json, os, statistics

BASE=Path(__file__).resolve().parents[1]

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pin(p): return {'path':str(Path(p).resolve()),'sha256':sha(p)}
def read(p): return json.loads(Path(p).read_text())
def checked(p):
    path=Path(p['path']).resolve(); assert sha(path)==p['sha256']; return path

def write(p,value):
    with Path(p).open('x') as f: json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False); f.write('\n')

def host(): return {'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'namespace':os.readlink('/proc/self/ns/pid')}
def same(identity):
    if any(identity[k]!=host()[k] for k in ('boot_id','namespace')): return False
    try: value=Path('/proc',str(identity['pid']),'stat').read_text()
    except FileNotFoundError: return False
    return value[value.rfind(')')+2:].split()[19]==str(identity['start_ticks'])

def identities_in(value):
    if isinstance(value,dict):
        if {'pid','start_ticks','boot_id','namespace'}<=set(value): return [value]
        return [row for child in value.values() for row in identities_in(child)]
    if isinstance(value,list): return [row for child in value for row in identities_in(child)]
    return []

def identity_key(value): return tuple(str(value[k]) for k in ('boot_id','namespace','pid','start_ticks'))

def require_stage(path,status,**bindings):
    value=read(path); assert value['status']==status
    for key,record in bindings.items(): assert value[key]==record
    for record in value.get('evidence_files',[]): checked(record)
    return value

def build_summary(component_path,training_review_path,feedback_review_path,extra_registrations=()):
    """Pure reads/current identity checks; does not write or construct models."""
    plan=read(component_path); assert plan['schema']=='v41_rev18_separate_component_plan_v1'
    bounded_path=checked(plan['original_bounded_plan']); bounded=read(bounded_path)
    assert plan['candidate_archive']==bounded['candidate_archive'] and plan['host']==host()
    assert plan['bounds']['cumulative_call_cap']==4 and plan['original_no_action_preserved']
    for record in (plan['helper'],plan['execution_helper'],plan['candidate_archive'],bounded['helper'],bounded['execution_helper']): checked(record)
    proposals_path=checked(plan['original_not_trainable_summary'])
    proposals=require_stage(proposals_path,'CONTRACT_PASS_NOT_TRAINABLE')
    assert proposals['actual_live_calls']==2 and proposals['both_trainable'] is False
    noaction_path=checked(plan['independent_noaction_review'])
    require_stage(noaction_path,'CONTRACT_PASS_NOT_TRAINABLE',live_summary=pin(proposals_path))
    admission_path=Path(plan['outputs']['admission'])/'summary.json'
    admission=require_stage(admission_path,'PASS_RECORDED_AND_FRESH_COMPONENT_ADMISSION',plan=pin(component_path),candidate_archive=plan['candidate_archive'])
    training_dir=Path(plan['outputs']['training']); training_path=training_dir/'summary.json'
    training=require_stage(training_path,'PASS',component_plan=pin(component_path))
    assert training['candidate_sha256']==plan['candidate_archive']['sha256'] and training['api_calls']==0
    retired_path=training_dir/'process_retired.json'; retired=require_stage(retired_path,'PASS',source_summary=pin(training_path))
    assert retired['remaining']==[] and retired['no_owned_validation_workers_remaining']
    training_review=require_stage(training_review_path,'PASS_COMPONENT_TRAINING_REVIEW',component_plan=pin(component_path),training_summary=pin(training_path))
    training_plan=read(training_dir/'plan.json')
    fit_review_path=checked(training_plan['independent_live_review'])
    require_stage(fit_review_path,'PASS_COMPONENT_FIT_PREREQUISITES',component_plan=pin(component_path),component_admission=pin(admission_path))
    feedback_dir=Path(plan['outputs']['feedback']); feedback_path=feedback_dir/'summary.json'
    feedback=require_stage(feedback_path,'PASS',component_plan=pin(component_path),candidate_archive=plan['candidate_archive'])
    assert feedback['actual_live_calls']==2 and feedback['previous_current_calls']==2 and feedback['cumulative_live_calls']==4
    assert feedback['fresh_classification_proposal_claimed'] is False
    feedback_review=require_stage(feedback_review_path,'PASS_BOUNDED_FEEDBACK_REVIEW',component_plan=pin(component_path),feedback_summary=pin(feedback_path))
    rows=training['cases']; names={'regression_temporal_01','regression_temporal_02','regression_primary','regression_full_refit','classification_primary','classification_full_refit'}
    assert len(rows)==6 and {r['name'] for r in rows}==names
    assert all(r['status']=='PASS' and r['fit_completed'] and r['reload_prediction_equal'] and r['finite_predictions'] for r in rows)
    assert training['physical_worker_fits']==6 and training['full_refit_workers']==2 and training['temporal_windows']==2
    assert sum(r['full_refit_complete'] for r in rows)==2
    stage_bindings={'initial_proposals':pin(proposals_path),'initial_noaction_review':pin(noaction_path),
        'component_plan':pin(component_path),'component_admission':pin(admission_path),'component_fit_review':pin(fit_review_path),'training_plan':pin(training_dir/'plan.json'),
        'training':pin(training_path),'training_retirement':pin(retired_path),'training_review':pin(training_review_path),
        'feedback':pin(feedback_path),'feedback_review':pin(feedback_review_path)}
    required=['source_validation_001.json','source_validation_002.json','independent_citation_scope_source_review_002.json','qualifier_author_validation_001.json',
        'independent_qualifier_review_001.json','bounded_helper_source_validation_001.json','component_helper_source_validation_001.json',
        'independent_bounded_stage_source_review_001.json','independent_prevalidation_host_identity_review_001.json',
        'fresh_runtime_verification_001.json','user_workflow_authorization_001.json']
    source_evidence=[pin(BASE/'validation'/name) for name in required]
    assert next(p for p in source_evidence if p['path'].endswith('/independent_qualifier_review_001.json'))['sha256']=='fbe30f3a52a6e40570cc15ba214aa8e27e4fc7ad3a1638a129165ad3be91bef0'
    receipts=[read(checked(p)) for p in proposals['records']+feedback['records']]
    assert len(receipts)==4 and all(r['actual_live_calls']==1 and r['sdk_delegate_invocations']==1 and r['raw_rejections']==0 and r['production_request_outcome']=='ok' and not r.get('error_type') and r.get('terminal_admission_failure') is None for r in receipts)
    assessments=[read(checked(p)) for p in feedback['assessments']]
    assert len(assessments)==2 and all(r['feedback_chain_confirmed'] and r['fresh_numeric_feedback_pre_http_gate_passed'] for r in assessments)
    http=[];wall=[];events=[]
    for receipt_record,r in zip(proposals['records']+feedback['records'],receipts):
        log=checked(receipt_record).parent/'planner/llm_events.jsonl'
        entries=list(map(json.loads,log.read_text().splitlines())); responses=[x for x in entries if x['event']=='response']; requests=[x for x in entries if x['event']=='request']
        assert len(responses)==len(requests)==1 and responses[0]['status']=='ok' and requests[0]['retry']==0
        http.append(responses[0]['elapsed_seconds']);wall.append(r['wall_seconds'])
        events.append({'case':r['case'],'HTTP_seconds':responses[0]['elapsed_seconds'],'request_utc_timestamp':requests[0]['time'],
            'response_utc_timestamp':responses[0]['time'],'completed_utc':r['completed_utc'],'receipt':receipt_record,'events':pin(log)})
    registration_paths=[Path(bounded['outputs']['proposals'])/'started.json',Path(plan['outputs']['admission'])/'started.json',
        training_dir/'actor_started.json',retired_path,feedback_dir/'started.json',*[Path(p) for p in extra_registrations]]
    registered={}
    for p in registration_paths:
        found=identities_in(read(p)); assert found,'Registration contains no identity'
        for identity in found: registered[identity_key(identity)]=identity
    identities=list(registered.values()); assert identities and not any(same(r) for r in identities)
    assert all({k:r[k] for k in host()}==host() for r in identities)
    now=datetime.datetime.now(datetime.timezone.utc).isoformat()
    retirement={'schema':'v41_rev18_root_bounded_retirement_v1','status':'PASS','created_utc':now,
        'candidate_sha256':plan['candidate_archive']['sha256'],'host':host(),'identities':identities,'identity_count':len(identities),
        'remaining':[],'no_owned_validation_workers_remaining':True,'full_wave_started':False,'signals_sent':0,'fits':0,'api_calls':0,
        'source_records':[pin(p) for p in registration_paths]}
    byname={r['name']:r for r in rows}; provenance=plan['component_provenance']
    assert provenance['regression']['fresh_current_proposal'] is True and provenance['classification']['fresh_current_proposal'] is False
    assert provenance['classification']['historical_trial_id']=='t012_dd676002' and provenance['classification']['historical_call']==9
    quality=training['quality_diagnostics']
    counts={'actual_live_calls':len(receipts),'proposal_calls':2,'feedback_calls':2,'fresh_trainable_proposals':1,
        'fresh_valid_noaction':1,'recorded_component_recipes':1,'physical_training_operations':6,'full_refits':2,'exact_reloads':6,
        'transport_errors':0,'semantic_rejections':0,'provider_retries':0,'post_feedback_novelty_failures':sum(r['ordinary_novelty_duplicate_only'] for r in assessments),
        'followup_recipes_trained':0,'retired_registered_identities':len(identities)}
    summary={'schema':'v41_rev18_bounded_functional_validation_v1','status':'PASS_BOUNDED_FUNCTIONAL_NOT_FULL_RUN','created_utc':now,
        'candidate':plan['candidate_archive'],'bounded_call_plan':pin(bounded_path),'component_plan':pin(component_path),
        'original_fresh_proposal_outcome':'CONTRACT_PASS_NOT_TRAINABLE','counts':counts,'per_task_provenance':provenance,
        'timing':{'HTTP_seconds_each':http,'HTTP_seconds_sum':sum(http),'HTTP_seconds_median':statistics.median(http),
            'wrapper_wall_seconds_each':wall,'wrapper_wall_seconds_sum':sum(wall),'fit_suite_wall_seconds':training['wall_seconds'],
            'per_case':[{'name':r['name'],'worker_wall_seconds':r['wall_seconds'],'fit_seconds':r['fit_seconds'],'refit':r['refit']} for r in rows]},
        'call_timing_records':events,
        'quality_diagnostics':{'regression_primary_raw_RMSE':byname['regression_primary']['score'],'classification_primary_macro_F1':byname['classification_primary']['score'],
            'temporal_windows':quality['pairs'],'all_window_nonworse':quality['all_window_nonworse_predicate'],
            'new_confirmation_scores':False,'outer_targets_assessed':False,'requested_targets':{'raw_RMSE':.30,'macro_F1':.68},
            'requested_targets_established':False,'selection_guards_modified':False},
        'feedback_scope':{'both_tasks_exact_fresh_score_and_utility_delivered':True,'regression_temporal_diagnostics_delivered':True,
            'fresh_regression_idea_fit_feedback_chain':True,'fresh_classification_idea_fit_feedback_chain':False,
            'classification_recorded_component_fit_feedback_chain':True,'causal_use_or_complete_understanding_proven':False,
            'followup_ideas_trained':False,'independent_review_cases':feedback_review['cases']},
        'stage_bindings':stage_bindings,'stage_evidence':[*stage_bindings.values(),*source_evidence,pin(__file__),*retirement['source_records']],
        'fixed_existing_deadline_utc':plan['fixed_deadline_utc'],'clock_extended':False,'full_three_hour_quality_validated':False,
        'outer_data_read':False,'frozen_prior_receipts_modified':False,'new_full_wave_started':False,
        'limitations':['Fresh classification response was valid no-action. Its component is the deterministic latest completed historical LLM recipe; this is not a fresh classification idea chain.',
            'Functional TRAIN-only checks with historical matched anchors; quality, target attainment and a full three-hour run are not established.',
            'Full TRAIN refits include internal confirmation rows as training, with no new confirmation scoring.',
            'Previously exposed development diagnostics, not independent holdout, SOTA or competition scores; no live OpenRouter/Qwen calls.']}
    return summary,retirement


def main(args):
    output=BASE/'validation/functional_validation_001.json'; retired=BASE/'validation/root_bounded_process_retirement_001.json'
    assert not output.exists() and not retired.exists()
    summary,retirement=build_summary(args.component_plan,args.training_review,args.feedback_review,args.extra_registration)
    write(retired,retirement); summary['root_retirement']=pin(retired);summary['stage_evidence'].append(pin(retired));write(output,summary)
    print(json.dumps({'summary':pin(output),'retirement':pin(retired),'status':summary['status']}))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--component-plan',required=True);parser.add_argument('--training-review',required=True)
    parser.add_argument('--feedback-review',required=True);parser.add_argument('--extra-registration',action='append',default=[])
    main(parser.parse_args())
