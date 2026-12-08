"""Source-only rev18 readiness; pending bounded proof pins fail closed.

Historical constructors and all prior clocks stay historical. No fit, provider
request, constructor, authorization, process signal or registration is created.
"""
import ast
import hashlib
import importlib.util
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/v41_rev13_three_hour_20261026'
PREVIOUS=ROOT/'experiments/v41_rev12_three_hour_20261025'
VALIDATION=ROOT/'versions/v41_rev18_citation_scope/validation'
CANDIDATE='eab3991f212c0cf759975c23f1dcaae6c7996002022baddb94d40b303502035e'
ARCHIVE=ROOT/'submissions/frankenml_solution_v41_rev18_citation_scope_candidate_flat.zip'
OLD_RUNNER_SHA='d8250855dd59eaa5bac8d59cc09ae61e9ffd4d230c41c438bf29ddd822aacc11'
PLAN_SHA='1b03656e0c179f9ce1a014f7162b92a8ce0598ab15450bddfc5ffb6df52d114c'
# These pins are filled only after the separately owned real bounded stages
# and independent review finish. Missing proof prevents readiness and freeze.
SOURCE_REVIEW_SHA='be51384b905def5a3d5fc02e73359c37b687f472802ff6ee2fa23870a46f2717'
FUNCTIONAL_SHA='84c374967ee84816b571b2edbc8d0d859cca01a362e95eef7164b2d4494c410b'
RETIREMENT_SHA='05b477806e6047682d9bc2d2559da3f0cd562178549841acb1b4c028f0eb99d6'
AGGREGATE_REVIEW_SHA='f142e84bb25a7d5c693526ab60f75dc2b4c1fd82eda01fc77604f7e0ae8051eb'
TRANSITION_SHA='6f9e6b5996d1f8e14f51899bb9aa1b96fdaadf92209564d0042a255cfa88736a'

def require(value,message):
    if not value:raise ValueError(message)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda:stream.read(1024**2),b''):h.update(b)
    return h.hexdigest()

def completed_pin(value):
    require(isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value),
        'Completed rev18 bounded/source evidence is pending; no freeze or launch')

def load(name,digest):
    completed_pin(digest);path=ROOT/'scripts'/name
    require(sha(path)==digest,'Pinned metadata helper changed')
    spec=importlib.util.spec_from_file_location('_rev13_'+path.stem,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def old_runner():return load('run_v41_rev12_comparison.py',OLD_RUNNER_SHA)
def host_helper():return load('v41_rev13_host_transition.py',TRANSITION_SHA)

def previous_plan():
    r=old_runner();path=PREVIOUS/'comparison_three_hour/comparison_plan.json'
    require(sha(path)==PLAN_SHA,'Canceled predecessor plan changed')
    return r.read(path)

def nested_records(value):
    if isinstance(value,dict):
        if {'path','sha256'}<=value.keys():yield {k:value[k] for k in ('path','sha256')}
        for child in value.values():yield from nested_records(child)
    elif isinstance(value,list):
        for child in value:yield from nested_records(child)

STAGE_KEYS=frozenset({'initial_proposals','initial_noaction_review','component_plan','component_admission','component_fit_review',
    'training','training_plan','training_retirement','training_review','feedback','feedback_review'})


def validate_component_stages(stages, records):
    """Actual rev18 branch: fresh regression, recorded classification, no retry."""
    p,pr=stages['initial_proposals'],stages['initial_noaction_review']
    require(p['schema']=='v41_rev18_feature_contract_live_contract_v1' and p['stage']=='proposals'
        and p['status']=='CONTRACT_PASS_NOT_TRAINABLE' and p['candidate_sha256']==CANDIDATE
        and p['actual_live_calls']==2 and p['both_trainable'] is False
        and p['all_production_accepted'] is True and p['raw_recorder_all_passed'] is True
        and p['raw_rejections']==0 and p['schema_rejections']==0 and p['errors']==[]
        and p['fits']==0 and p['quality_claim'] is False and len(p['records'])==2,
        'Preserve successful classification no-action and one fresh regression proposal')
    require(pr['schema']=='v41_rev18_independent_noaction_live_review_v1'
        and pr['status']=='CONTRACT_PASS_NOT_TRAINABLE' and pr['live_summary']==records['initial_proposals']
        and pr['actual_live_calls_reviewed']==2 and pr['both_trainable'] is False
        and pr['fresh_regression_proposal_confirmed'] is True and pr['fresh_classification_noaction_confirmed'] is True
        and pr['fresh_classification_proposal_claimed'] is False and pr['original_noaction_preserved'] is True
        and pr['training_gate_satisfied'] is False and pr['new_training_and_feedback_chain_established'] is False
        and pr['actor_retired'] is True and pr['fits']==pr['api_calls']==0 and pr['findings']==[],
        'Initial review must not manufacture a fresh classification candidate')
    plan,admission,review=stages['component_plan'],stages['component_admission'],stages['component_fit_review']
    require(plan['schema']=='v41_rev18_separate_component_plan_v1' and plan['candidate_archive']['sha256']==CANDIDATE
        and plan['original_not_trainable_summary']==records['initial_proposals']
        and plan['independent_noaction_review']==records['initial_noaction_review']
        and plan['new_full_wave_started'] is False and plan['clock_extended'] is False
        and plan['external_data_read'] is False and plan['original_no_action_preserved'] is True
        and plan['quality_claim'] is False,
        'Separate component scope must retain the original no-action and clock')
    provenance=plan['component_provenance'];require(set(provenance)=={'regression','classification'},'Both components required')
    for task,mode,fresh in (('regression','fresh_current_revision_decision',True),
                            ('classification','recorded_prior_revision_response_replay',False)):
        row=provenance[task];source=plan['component_sources'][task]
        require(row['mode']==source['mode']==mode and row['fresh_current_proposal'] is fresh
            and row['source_response_replayed_without_http'] is True
            and row['source_receipt']==source.get('receipt')
            and row['original_candidate_archive']==source['original_candidate_archive'],
            'Component origin changed: '+task)
    reg,cls=provenance['regression'],provenance['classification'];source=plan['component_sources']['classification']
    require(reg['original_candidate_archive']['sha256']==CANDIDATE and reg['source_receipt'] in p['records']
        and cls['original_candidate_archive']['sha256']=='1976ce96782f9aaa23268a1ecf65fabbd81a8e381e050e84159806035b93ed16'
        and cls['source_receipt'] is None and cls['historical_trial_id']==source['historical_trial_id']=='t012_dd676002'
        and cls['historical_call']==source['historical_call']==9
        and source['original_noaction_receipt'] in p['records'],
        'Recorded classification cannot be relabeled as a fresh rev18 proposal')
    require(admission['schema']=='v41_rev18_separate_component_admission_v1'
        and admission['status']=='PASS_RECORDED_AND_FRESH_COMPONENT_ADMISSION'
        and admission['plan']==records['component_plan'] and admission['candidate_archive']==plan['candidate_archive']
        and admission['regression_mode']=='fresh_current_revision_decision'
        and admission['classification_mode']=='recorded_prior_revision_response_replay'
        and admission['fresh_classification_proposal_claimed'] is False and admission['api_calls']==admission['fits']==0
        and admission['source_receipts']=={'regression':reg['source_receipt'],'classification':source['source']['logs']}
        and len(admission['checks'])==2 and {row['task'] for row in admission['checks']}==set(provenance)
        and all(row['saved_candidate_exact_equal'] is True and row['production_admission'] is True
            and row['citations_bound'] is True and row['partitions_match'] is True and row['api_calls']==0
            for row in admission['checks']),
        'Exact recorded responses must pass current-ZIP admission without another request')
    require(review['schema']=='v41_rev18_independent_component_fit_prerequisites_v1'
        and review['status']=='PASS_COMPONENT_FIT_PREREQUISITES'
        and review['component_plan']==records['component_plan'] and review['component_admission']==records['component_admission']
        and review['fits']==review['api_calls']==0 and review['findings']==[]
        and review['component_provenance']==provenance and review['original_noaction_summary_unchanged'] is True
        and review['fresh_classification_proposal_claimed'] is False and review['fresh_regression_proposal_preserved'] is True
        and review['mandatory_quality_and_execution_guards_unchanged'] is True and review['old_deadline_preserved'] is True,
        'Independent component execution gate must bind the exact plan and admission')
    training,tp=stages['training'],stages['training_plan']
    require(tp['schema']=='v41_rev18_recorded_component_execution_plan_v1'
        and tp['component_plan']==records['component_plan'] and tp['component_provenance']==provenance
        and tp['candidate_archive']==plan['candidate_archive'] and tp['component_admission']==records['component_admission']
        and tp['independent_live_review']==records['component_fit_review']
        and tp['component_source_receipts']==admission['source_receipts'],
        'Actual training plan must bind both exact component origins')
    cases=training['cases']
    require(training['schema']=='v41_rev18_recorded_component_execution_validation_v1'
        and training['status']=='PASS' and training['candidate_sha256']==CANDIDATE
        and training['component_plan']==records['component_plan'] and training['component_provenance']==provenance
        and training['physical_worker_fits']==6 and training['full_refit_workers']==2
        and training['temporal_windows']==2 and training['primary_cases']==2 and training['failure'] is None
        and training['api_calls']==0 and training['external_data_read'] is False and training['new_model_selection_performed'] is False
        and len(cases)==6 and {row['name'] for row in cases}=={'regression_temporal_01','regression_temporal_02',
            'regression_primary','regression_full_refit','classification_primary','classification_full_refit'}
        and all(row['status']=='PASS' and row['fit_completed'] is True and row['reload_prediction_equal'] is True
            and row['finite_predictions'] is True and row['returncode']==0 for row in cases)
        and sum(row['full_refit_complete'] is True for row in cases)==2,
        'Six real component operations and exact reloads must complete')
    quality=training['quality_diagnostics']
    require(quality['selection_guard_modified'] is False and quality['external_goal_assessed'] is False
        and quality['full_agent_selection_assessed'] is False and len(quality['pairs'])==2
        and quality['all_window_nonworse_predicate']==all(row['candidate_rmse']<=row['historical_anchor_rmse'] for row in quality['pairs']),
        'Functional completion cannot hide an adverse temporal window or claim full-agent quality')
    tr=stages['training_review'];retired=stages['training_retirement']
    require(retired['schema']=='v41_rev18_recorded_component_retirement_v1' and retired['status']=='PASS'
        and retired['source_summary']==records['training'] and retired['remaining']==[]
        and retired['no_owned_validation_workers_remaining'] is True and len(retired['identities'])==7,
        'All seven registered training actors must have terminal retirement proof')
    require(tr['schema']=='v41_rev18_independent_component_training_review_v1'
        and tr['status']=='PASS_COMPONENT_TRAINING_REVIEW' and tr['candidate_sha256']==CANDIDATE
        and tr['component_plan']==records['component_plan'] and tr['training_summary']==records['training']
        and tr['training_plan']==records['training_plan'] and tr['training_retirement']==records['training_retirement']
        and tr['physical_worker_fits']==6 and tr['full_refit_workers']==2 and tr['reload_checks']==6
        and tr['all_training_identities_retired'] is True and tr['retired_identity_count']==7
        and tr['component_provenance']==provenance and tr['quality_diagnostics']==quality
        and tr['initial_classification_noaction_preserved'] is True and tr['fresh_classification_proposal_claimed'] is False
        and tr['fresh_regression_idea_physically_trained'] is True and tr['full_run_or_target_quality_established'] is False
        and tr['fits']==tr['api_calls']==0 and tr['raw_receipts_modified'] is False and tr['findings']==[],
        'Independent training review must preserve origins, real refits and quality limits')
    return {'proposal_calls':2,'fresh_regression_candidates':1,'fresh_classification_candidates':0,
        'physical_training_operations':6,'full_refits':2,'exact_reloads':6}


def validate_feedback_stages(stages, records):
    feedback=stages['feedback'];provenance=stages['component_plan']['component_provenance']
    require(feedback['schema']=='v41_rev18_component_numeric_feedback_v1' and feedback['status']=='PASS'
        and feedback['component_plan']==records['component_plan'] and feedback['candidate_archive']['sha256']==CANDIDATE
        and feedback['actual_live_calls']==2 and feedback['previous_current_calls']==2 and feedback['cumulative_live_calls']==4
        and feedback['new_proposal_calls']==0 and feedback['component_provenance']==provenance
        and feedback['fits']==0 and feedback['external_data_read'] is False
        and feedback['fresh_classification_proposal_claimed'] is False and feedback['causal_feedback_use_claimed'] is False
        and len(feedback['records'])==len(feedback['assessments'])==2,
        'Two first numeric replies must retain mixed origins without additional proposals or fits')
    receipts,assessments=stages['feedback_receipts'],stages['feedback_assessments']
    require(len(receipts)==len(assessments)==2 and {row['case'] for row in receipts}==
        {'regression_measured_feedback','classification_measured_feedback'},'Both numeric reply receipts required')
    duplicates=0
    for receipt,assessment,record in zip(receipts,assessments,feedback['records']):
        task=receipt['case'].split('_')[0]
        require(receipt['production_request_outcome']=='ok' and receipt['actual_live_calls']==1
            and receipt['sdk_delegate_invocations']==1 and receipt['sdk_retries']==receipt['raw_rejections']==receipt['fits']==0
            and receipt['parent_capabilities_source_bound'] is True and receipt['max_batch_obeyed'] is True
            and (receipt['citations_bound'] is True or receipt.get('valid_stop') is True)
            and not receipt.get('error_type') and not receipt.get('pre_http_guard_error')
            and not receipt.get('additional_role_requested') and receipt['terminal_admission_failure'] is None,
            'Numeric reply cannot hide transport, semantic or citation errors')
        novelty=receipt['no_pending_duplicates'] is True and receipt['no_measured_duplicates'] is True
        require(type(receipt['no_pending_duplicates']) is bool and type(receipt['no_measured_duplicates']) is bool,
            'Exact follow-up novelty metadata required')
        ordinary_duplicate=(not novelty and receipt['passed'] is False and receipt['production_admission_passed'] is False
            and len(receipt['accepted'])==1 and not receipt['actions'] and not receipt.get('valid_stop'))
        raw_pass=receipt['passed'] is True and receipt['production_admission_passed'] is True and novelty
        require(raw_pass or ordinary_duplicate,'Only a successful reply or preserved ordinary novelty rejection is allowed')
        require(assessment['transport_passed'] is True and assessment['production_semantic_admission_passed'] is True
            and assessment['fresh_numeric_feedback_pre_http_gate_passed'] is True and assessment['feedback_chain_confirmed'] is True
            and assessment['ordinary_novelty_duplicate_only']==ordinary_duplicate and assessment['bounded_novelty_passed']==novelty
            and assessment['original_recorder_passed']==receipt['passed'] and assessment['raw_receipt_modified'] is False
            and assessment['followup_recipe_trained'] is False and assessment['causal_use_of_feedback_established'] is False
            and assessment['component_provenance']==provenance[task] and assessment['raw_receipt']==record,
            'Reply assessment must preserve exact raw outcome, numeric delivery and origin')
        duplicates+=int(ordinary_duplicate)
    require(feedback['raw_recorder_failures_preserved']==duplicates,'Raw ordinary novelty failures must remain visible')
    review=stages['feedback_review']
    require(review['schema']=='v41_rev18_independent_bounded_feedback_review_v1'
        and review['status']=='PASS_BOUNDED_FEEDBACK_REVIEW' and review['candidate_sha256']==CANDIDATE
        and review['component_plan']==records['component_plan'] and review['feedback_summary']==records['feedback']
        and review['training_summary']==records['training'] and review['training_retirement']==records['training_retirement']
        and review['both_reply_contracts_passed'] is True and review['exact_fresh_score_utility_delivered'] is True
        and review['both_regression_window_comparisons_delivered'] is True
        and review['actual_first_feedback_calls_reviewed']==2 and review['actual_cumulative_current_calls_reviewed']==4
        and review['original_noaction_preserved'] is True and review['fresh_regression_proposal_fit_feedback_confirmed'] is True
        and review['recorded_classification_component_fit_feedback_confirmed'] is True
        and review['fresh_classification_proposal_claimed'] is False and review['two_fresh_current_proposal_chains_confirmed'] is False
        and review['causal_feedback_use_or_complete_understanding_established'] is False
        and review['new_followup_recipes_trained']==0 and review['feedback_actor_retired'] is True
        and review['findings']==[] and review['fits']==review['api_calls']==0 and review['raw_receipts_modified'] is False,
        'Independent review must preserve mixed feedback provenance and causal-use limits')
    return {'actual_live_calls':4,'feedback_calls':2,'post_feedback_novelty_failures':duplicates}


def bounded_evidence():
    completed_pin(FUNCTIONAL_SHA);completed_pin(RETIREMENT_SHA);completed_pin(AGGREGATE_REVIEW_SHA)
    r=old_runner();path=VALIDATION/'functional_validation_001.json'
    require(sha(path)==FUNCTIONAL_SHA,'Exact bounded mixed-component proof changed')
    value=r.read(path)
    require(value['schema']=='v41_rev18_bounded_functional_validation_v1'
        and value['status']=='PASS_BOUNDED_FUNCTIONAL_NOT_FULL_RUN'
        and value['candidate']==r.file_record(ARCHIVE) and value['candidate']['sha256']==CANDIDATE
        and value['original_fresh_proposal_outcome']=='CONTRACT_PASS_NOT_TRAINABLE'
        and value['outer_data_read'] is False and value['full_three_hour_quality_validated'] is False
        and value['new_full_wave_started'] is False and value['clock_extended'] is False
        and value['frozen_prior_receipts_modified'] is False
        and value['fixed_existing_deadline_utc']=='2026-10-26T00:53:43.616599+00:00',
        'Mixed component proof cannot claim full quality, new clocks or two fresh proposals')
    records=value['stage_bindings'];require(set(records)==STAGE_KEYS,'All eleven actual component stages required')
    require(all(row in value['stage_evidence'] for row in records.values()),'Every stage pin must occur in the manifest')
    stages={key:r.read(r.check_file(row)) for key,row in records.items()}
    for target,key in (('feedback_receipts','records'),('feedback_assessments','assessments')):
        stages[target]=[r.read(r.check_file(row)) for row in stages['feedback'][key]]
    outcomes={**validate_component_stages(stages,records),**validate_feedback_stages(stages,records)}
    counts=value['counts']
    for key in ('actual_live_calls','proposal_calls','feedback_calls','physical_training_operations','full_refits','exact_reloads','post_feedback_novelty_failures'):
        require(type(counts[key]) is int and counts[key]==outcomes[key],'Actual component count changed: '+key)
    require(counts['actual_live_calls']==4 and counts['fresh_trainable_proposals']==1
        and counts['fresh_valid_noaction']==1 and counts['recorded_component_recipes']==1
        and type(counts['retired_registered_identities']) is int and counts['retired_registered_identities']>0,
        'Actual fresh versus recorded component counts must remain distinct')
    for key in ('transport_errors','semantic_rejections','provider_retries','followup_recipes_trained'):
        require(counts[key]==0,'Unexpected bounded error, retry or extra training: '+key)
    training=stages['training'];quality=training['quality_diagnostics'];byname={row['name']:row for row in training['cases']}
    expected_quality={'regression_primary_raw_RMSE':byname['regression_primary']['score'],
        'classification_primary_macro_F1':byname['classification_primary']['score'],
        'temporal_windows':quality['pairs'],'all_window_nonworse':quality['all_window_nonworse_predicate'],
        'new_confirmation_scores':False,'outer_targets_assessed':False,'requested_targets':{'raw_RMSE':.30,'macro_F1':.68},
        'requested_targets_established':False,'selection_guards_modified':False}
    scope=value['feedback_scope']
    require(value['per_task_provenance']==stages['component_plan']['component_provenance']
        and value['component_plan']==records['component_plan']
        and value['bounded_call_plan']==stages['component_plan']['original_bounded_plan']
        and value['quality_diagnostics']==expected_quality
        and scope['both_tasks_exact_fresh_score_and_utility_delivered'] is True
        and scope['regression_temporal_diagnostics_delivered'] is True
        and scope['fresh_regression_idea_fit_feedback_chain'] is True
        and scope['fresh_classification_idea_fit_feedback_chain'] is False
        and scope['classification_recorded_component_fit_feedback_chain'] is True
        and scope['causal_use_or_complete_understanding_proven'] is False and scope['followup_ideas_trained'] is False,
        'Root summary must preserve actual origins, temporal quality and limited feedback scope')
    retirement_record={'path':str((VALIDATION/'root_bounded_process_retirement_001.json').resolve()),'sha256':RETIREMENT_SHA}
    require(value['root_retirement']==retirement_record and retirement_record in value['stage_evidence'],
        'Final bounded retirement must be bound directly')
    review_path=VALIDATION/'independent_root_aggregate_review_001.json'
    require(sha(review_path)==AGGREGATE_REVIEW_SHA,'Independent final aggregate review changed')
    review=r.read(review_path)
    require(review['schema']=='v41_rev18_independent_root_aggregate_review_v1' and review['status']=='PASS_REVIEW'
        and review['candidate']==value['candidate'] and review['functional_validation']==r.file_record(path)
        and review['retirement']==retirement_record and review['findings']==[]
        and review['fits']==review['api_calls']==review['constructors']==0
        and review['exact_stage_bindings_verified'] is True and review['counts_timing_and_metrics_match_source_records'] is True
        and review['all_registered_actors_retired'] is True and review['retired_identity_count']==counts['retired_registered_identities']
        and review['fresh_classification_chain_not_claimed'] is True and review['original_noaction_preserved'] is True
        and review['first_window_quality_failure_preserved'] is True,
        'Independent final review must bind exact aggregate and retirement without new execution')
    evidence=list(nested_records(value))+list(nested_records(review))+[r.file_record(review_path)]
    for stage in stages.values():evidence.extend(nested_records(stage))
    proofs={}
    for row in evidence:
        if row['path'] in proofs:
            require(proofs[row['path']]==row['sha256'],'Conflicting evidence hashes for one immutable path')
        else:
            r.check_file(row);proofs[row['path']]=row['sha256']
    return value,proofs


def current_identity_present(identity,current):return host_helper().current_identity_present(identity,current)

def expected_machine_budget(current):
    h=host_helper();transition=h.expected_transition(current);r=old_runner()
    functional,proofs=bounded_evidence()
    retirement_path=VALIDATION/'root_bounded_process_retirement_001.json'
    require(sha(retirement_path)==RETIREMENT_SHA,'Bounded retirement proof changed')
    retired=r.read(retirement_path);rows=retired['identities']
    require(retired['status']=='PASS' and retired['candidate_sha256']==CANDIDATE
        and retired['host']=={'boot_id':current['boot_id'],'namespace':current['pid_namespace']}
        and retired['no_owned_validation_workers_remaining'] is True and retired['full_wave_started'] is False
        and retired['signals_sent']==retired['fits']==retired['api_calls']==0
        and retired['remaining']==[] and type(retired['identity_count']) is int
        and retired['identity_count']==len(rows)>0
        and functional['counts']['retired_registered_identities']==len(rows)
        and all(isinstance(row,dict) for row in rows),
        'Every current bounded actor and worker must be registered and retired')
    full=[{key:row[key] for key in ('pid','start_ticks','boot_id','namespace')} for row in rows]
    require(all(h.valid_identity(row,current) for row in full)
        and len(full)==len({h.identity_key(row) for row in full})
        and not any(current_identity_present(row,current) for row in full),'Current bounded identity remains alive or has invalid ownership')
    proof_files={**proofs,**h.PINS,str(retirement_path.resolve()):RETIREMENT_SHA,
        str((VALIDATION/'functional_validation_001.json').resolve()):FUNCTIONAL_SHA}
    return {'schema':'v41_rev13_machine_readiness_v1',**transition['original_clock'],
        'host_namespace':current,'historical_host_namespace':h.OLD_HOST,
        'historical_registered_identities':transition['historical_registered_identities'],
        'historical_machine_budget_file':transition['historical_machine_budget_file'],
        'historical_host_transition':transition['historical_host_transition'],
        'new_host_transition':transition,'registered_processes':[{key:row[key] for key in ('pid','start_ticks')} for row in full],
        'registered_current_host_identities':full,'retired_current_boot_count':len(full),
        'canceled_predecessor':transition['historical_protocol'],
        'canceled_predecessor_authorization':transition['last_used_authorization'],
        'canceled_predecessor_deadline_utc':transition['last_used_deadline_utc'],
        'prerequisite_files':[{'path':path,'sha256':digest} for path,digest in sorted(proof_files.items())],
        'new_wave_authorized_by_this_readiness':False,'new_fits':0,'new_api_calls':0,'new_constructors':0,
        'scope':'605 historical identities retain old kernels and current-host completed work; fresh bounded identities bind only the exact current host.'}

def validate_machine_budget(value,current):
    require(value==expected_machine_budget(current),'Current readiness, retirement or preserved clocks changed')
    return value


def constructor_equivalence():
    completed_pin(SOURCE_REVIEW_SHA)
    r=old_runner();previous=previous_plan();old=previous['archives']['v41'];new=r.file_record(ARCHIVE)
    require(new['sha256']==CANDIDATE,'Exact candidate archive required')
    r.check_file({k:old[k] for k in ('path','sha256')})
    review_path=VALIDATION/'independent_citation_scope_source_review_002.json'
    require(sha(review_path)==SOURCE_REVIEW_SHA,'Independent exact source review changed')
    review=r.read(review_path)
    require(review['status']=='PASS_REVIEW' and review['candidate']==new,'Reviewed source candidate differs')
    with zipfile.ZipFile(old['path']) as a,zipfile.ZipFile(new['path']) as b:
        names=a.namelist();require(names==b.namelist() and len(names)==58,'Exact flat source inventory required')
        changed=[name for name in names if a.read(name)!=b.read(name)]
        require(changed==['frankenml_llm.py'],'Only reviewed planner contract may differ')
        def init(source):
            tree=ast.parse(source)
            planner=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Planner')
            return ast.dump(next(n for n in planner.body if isinstance(n,ast.FunctionDef) and n.name=='__init__'),include_attributes=False)
        require(init(a.read('frankenml_llm.py'))==init(b.read('frankenml_llm.py')),'Planner constructor changed')
        sources={name:hashlib.sha256(b.read(name)).hexdigest() for name in names}
    require(review['source_sha256']==sources,'Source review inventory differs')
    # The previous runner validates its own reviewed rev13->rev14 bridge. Raw
    # rev13 contracts are reused verbatim, never relabeled as new constructors.
    r.validate_contracts(previous['contracts_file']['path'],previous['archives'],previous['cases'])
    r.validate_preparation(r.read(r.check_file(previous['preparation'])),previous['archives'],previous['prior'],previous['runtime_seal'])
    return {'schema':'v41_rev13_constructor_source_equivalence_v1','status':'PASS_SOURCE_EQUIVALENCE',
        'historical_archive':{k:old[k] for k in ('path','sha256')},'candidate_archive':new,
        'candidate_source_files':sources,'changed_modules':changed,'unchanged_modules':57,
        'planner_constructor_ast_identical':True,'historical_contracts':previous['contracts_file'],
        'historical_preparation':previous['preparation'],'previous_constructor_reuse':previous['constructor_reuse'],
        'runtime_seal':previous['runtime_seal'],'source_review':r.file_record(review_path),
        'scope':'Reuse original rev13 constructor partitions through pinned rev14, rev15, rev16, rev17 and rev18 source equivalence; no new constructor.',
        'new_constructors':0,'new_fits':0,'new_api_calls':0}

def validate_constructor_reuse(archives):
    r=old_runner();path=OUT/'constructor_reuse_001.json';value=r.read(path)
    require(value==constructor_equivalence(),'Constructor reuse proof changed')
    require(set(archives)=={'v41'} and archives['v41']['sha256']==CANDIDATE
        and archives['v41']['source_files']==value['candidate_source_files']
        and {k:archives['v41'][k] for k in ('path','sha256')}==value['candidate_archive'],
        'Constructor reuse must bind exact new archive')
    return value
