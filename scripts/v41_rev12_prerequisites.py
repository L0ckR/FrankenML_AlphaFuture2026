"""Source-only rev17 readiness; pending bounded proof pins fail closed.

Historical constructors and all prior clocks stay historical. No fit, provider
request, constructor, authorization, process signal or registration is created.
"""
import ast
import hashlib
import importlib.util
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/v41_rev12_three_hour_20261025'
PREVIOUS=ROOT/'experiments/v41_rev11_three_hour_20261025'
VALIDATION=ROOT/'versions/v41_rev17_empty_decision_wire/validation'
CANDIDATE='1976ce96782f9aaa23268a1ecf65fabbd81a8e381e050e84159806035b93ed16'
ARCHIVE=ROOT/'submissions/frankenml_solution_v41_rev17_empty_decision_wire_candidate_flat.zip'
OLD_RUNNER_SHA='366017f23ab222f4aefaa9c10cf22ee367cee74d5a3bb8ff60af81ef40ce9841'
PLAN_SHA='a65e6cde5f1a0845ec72dfa77eb8d86de549d777b008e61e11cd7e64f8609d01'
# These pins are filled only after the separately owned real bounded stages
# and independent review finish. Missing proof prevents readiness and freeze.
SOURCE_REVIEW_SHA='6780d72652ac3d298954a2c3869de0440b09550a8b708386cff5b059a344ed61'
FUNCTIONAL_SHA='226914e8da95cb34df265934a45a8a6b276106061443106426f4da304fdd80f1'
RETIREMENT_SHA='02151a7f503576ef0b6ae2290764ae81663c7d1f4084e1da46f0e7525d5b6ac1'
AGGREGATE_REVIEW_SHA='de3fa27d8e27480665c358c40b9fad4a24a1f5582e14e3a333b66a4bb37b3410'
TRANSITION_SHA='cbe8b3c78f4d086577a529d121804c271c8b68980cfb1e9b7f8cf252a3347e91'

def require(value,message):
    if not value:raise ValueError(message)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda:stream.read(1024**2),b''):h.update(b)
    return h.hexdigest()

def completed_pin(value):
    require(isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value),
        'Completed rev17 bounded/source evidence is pending; no freeze or launch')

def load(name,digest):
    completed_pin(digest);path=ROOT/'scripts'/name
    require(sha(path)==digest,'Pinned metadata helper changed')
    spec=importlib.util.spec_from_file_location('_rev11_'+path.stem,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def old_runner():return load('run_v41_rev11_comparison.py',OLD_RUNNER_SHA)
def host_helper():return load('v41_rev12_host_transition.py',TRANSITION_SHA)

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

def validate_component_stages(stages, records):
    """Validate actual mixed provenance without inventing a fresh reg recipe."""
    p,pr=stages['initial_proposals'],stages['initial_review']
    require(p['schema']=='v41_rev17_feature_contract_live_contract_v1' and p['stage']=='proposals'
        and p['status']=='CONTRACT_PASS_NOT_TRAINABLE' and p['candidate_sha256']==CANDIDATE
        and p['actual_live_calls']==2 and p['both_trainable'] is False
        and p['all_production_accepted'] is True and p['raw_recorder_all_passed'] is True
        and p['raw_rejections']==0 and p['schema_rejections']==0 and p['errors']==[]
        and p['fits']==0 and p['quality_claim'] is False and len(p['records'])==2,
        'Keep the successful no-action and one fresh classification proposal distinct')
    require(pr['schema']=='v41_rev17_independent_noaction_live_review_v1'
        and pr['status']=='CONTRACT_PASS_NOT_TRAINABLE' and pr['live_summary']==records['initial_proposals']
        and pr['actual_live_calls_reviewed']==2 and pr['both_trainable'] is False
        and pr['training_gate_satisfied'] is False and pr['new_training_and_feedback_chain_established'] is False
        and pr['fits']==pr['api_calls']==0 and pr['findings']==[],
        'Independent initial review must retain the untrainable regression branch')
    plan,admission,review=stages['component_plan'],stages['component_admission'],stages['component_review']
    require(plan['schema']=='v41_rev17_separate_component_plan_v1' and plan['candidate_archive']['sha256']==CANDIDATE
        and plan['original_not_trainable_summary']==records['initial_proposals']
        and plan['independent_noaction_review']==records['initial_review'],
        'Separate component scope must bind the original no-action outcome')
    provenance=plan['component_provenance'];require(set(provenance)=={'regression','classification'},'Both components required')
    for task,mode,fresh in (('regression','recorded_prior_revision_response_replay',False),
                            ('classification','fresh_current_revision_decision',True)):
        row=provenance[task];source=plan['component_sources'][task]
        require(row['mode']==source['mode']==mode and row['fresh_current_proposal'] is fresh
            and row['source_response_replayed_without_http'] is True
            and row['source_receipt']==source['receipt'] and row['original_candidate_archive']==source['original_candidate_archive'],
            'Component origin changed: '+task)
    require(provenance['regression']['original_candidate_archive']['sha256']==
        'ee64e493c9cc00bfccb29ca74badca07e2d0ecbbf604361b796bde42dfab5b0d'
        and provenance['classification']['original_candidate_archive']['sha256']==CANDIDATE
        and provenance['classification']['source_receipt'] in p['records']
        and provenance['regression']['source_receipt'] not in p['records'],
        'Historical regression cannot be relabeled as a fresh rev17 proposal')
    require(admission['schema']=='v41_rev17_separate_component_admission_v1'
        and admission['status']=='PASS_RECORDED_AND_FRESH_COMPONENT_ADMISSION'
        and admission['plan']==records['component_plan'] and admission['candidate_archive']==plan['candidate_archive']
        and admission['fresh_regression_proposal_claimed'] is False and admission['api_calls']==admission['fits']==0
        and admission['source_receipts']=={task:row['source_receipt'] for task,row in provenance.items()}
        and len(admission['checks'])==2 and {row['task'] for row in admission['checks']}==set(provenance)
        and all(row['saved_candidate_exact_equal'] is True and row['production_admission'] is True
            and row['citations_bound'] is True and row['partitions_match'] is True and row['api_calls']==0
            for row in admission['checks']),
        'Both exact recorded responses must pass offline current-ZIP admission without another request')
    require(review['schema']=='v41_rev17_independent_root_component_fit_prerequisites_v1'
        and review['status']=='PASS_COMPONENT_FIT_PREREQUISITES' and review['component_plan']==records['component_plan']
        and review['component_admission']==records['component_admission'] and review['findings']==[]
        and review['fits']==review['api_calls']==0 and review['mandatory_quality_and_execution_guards_unchanged'] is True
        and review['original_noaction_summary_unchanged'] is True and review['fresh_regression_proposal_claimed'] is False
        and review['old_deadline_preserved'] is True,
        'Independent component review must preserve origin and untrainable initial branch')
    training,tp,tr=stages['training'],stages['training_plan'],stages['training_review']
    require(tp['schema']=='v41_rev17_recorded_component_execution_plan_v1'
        and tp['component_plan']==records['component_plan'] and tp['component_provenance']==provenance
        and tp['candidate_archive']==plan['candidate_archive'] and tp['component_admission']==records['component_admission']
        and tp['independent_live_review']==records['component_review']
        and tp['component_source_receipts']==admission['source_receipts'], 'Actual training plan must bind both exact components')
    cases=training['cases']
    require(training['schema']=='v41_rev17_recorded_component_execution_validation_v1'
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
        'Six component operations including both windows and refits must complete with exact reloads')
    quality=training['quality_diagnostics']
    require(quality['selection_guard_modified'] is False and quality['external_goal_assessed'] is False
        and quality['full_agent_selection_assessed'] is False
        and quality['all_window_nonworse_predicate']==all(row['candidate_rmse']<=row['historical_anchor_rmse'] for row in quality['pairs']),
        'Functional completion cannot hide an adverse temporal window or claim full-agent quality')
    require(tr['schema']=='v41_rev17_independent_component_training_review_v1'
        and tr['status']=='PASS_COMPONENT_TRAINING_REVIEW' and tr['candidate_sha256']==CANDIDATE
        and tr['component_plan']==records['component_plan'] and tr['training_summary']==records['training']
        and tr['physical_worker_fits']==6 and tr['full_refit_workers']==2 and tr['reload_checks']==6
        and tr['all_7_training_actors_retired'] is True and tr['component_provenance']==provenance
        and tr['quality_diagnostics']==quality and tr['quality_or_full_agent_pass_claimed'] is False
        and tr['fits']==tr['api_calls']==0 and tr['raw_receipts_modified'] is False and tr['findings']==[],
        'Independent training review must attest exact operations and preserve quality limits')
    return {'proposal_calls':2,'fresh_trainable_regression_proposals':0,'fresh_trainable_classification_proposals':1,
        'physical_training_operations':6,'full_refits':2,'exact_reloads':6,
        'fresh_regression_llm_training_feedback_chain':False,'full_three_hour_quality_validated':False}


def validate_feedback_stages(stages, records):
    feedback,review=stages['feedback'],stages['feedback_review']
    provenance=stages['component_plan']['component_provenance']
    require(feedback['schema']=='v41_rev17_component_numeric_feedback_v1' and feedback['status']=='PASS'
        and feedback['component_plan']==records['component_plan'] and feedback['candidate_archive']['sha256']==CANDIDATE
        and feedback['actual_live_calls']==2 and feedback['previous_current_calls']==2 and feedback['cumulative_live_calls']==4
        and feedback['new_proposal_calls']==0 and feedback['raw_recorder_failures_preserved']==0
        and feedback['component_provenance']==provenance and feedback['fits']==0
        and feedback['external_data_read'] is False and feedback['fresh_regression_proposal_claimed'] is False
        and feedback['causal_feedback_use_claimed'] is False
        and len(feedback['records'])==len(feedback['assessments'])==2,
        'Exactly two first numeric replies retain mixed origins and no additional proposals/fits')
    receipts=stages['feedback_receipts'];assessments=stages['feedback_assessments']
    require(len(receipts)==len(assessments)==2 and {row['case'] for row in receipts}==
        {'regression_measured_feedback','classification_measured_feedback'},'Both separate reply receipts required')
    for receipt,assessment,record in zip(receipts,assessments,feedback['records']):
        task=receipt['case'].split('_')[0]
        require(receipt['passed'] is True and receipt['production_request_outcome']=='ok'
            and receipt['production_admission_passed'] is True and receipt['actual_live_calls']==1
            and receipt['sdk_retries']==receipt['raw_rejections']==receipt['fits']==0
            and receipt['citations_bound'] is True and receipt['no_pending_duplicates'] is True
            and receipt['no_measured_duplicates'] is True and receipt['terminal_admission_failure'] is None
            and receipt.get('error_type') is None,
            'Numeric reply cannot hide a transport, semantic, citation or duplicate failure')
        require(assessment['transport_passed'] is True and assessment['production_semantic_admission_passed'] is True
            and assessment['fresh_numeric_feedback_pre_http_gate_passed'] is True and assessment['feedback_chain_confirmed'] is True
            and assessment['original_recorder_passed'] is True and assessment['raw_receipt_modified'] is False
            and assessment['followup_recipe_trained'] is False and assessment['causal_use_of_feedback_established'] is False
            and assessment['component_provenance']==provenance[task] and assessment['raw_receipt']==record,
            'Feedback delivery and component origin must be exact; followup training and causal use are unproven')
    require(review['schema']=='v41_rev17_independent_component_feedback_review_v1'
        and review['status']=='PASS_COMPONENT_FEEDBACK_REVIEW' and review['candidate_sha256']==CANDIDATE
        and review['component_plan']==records['component_plan'] and review['feedback_summary']==records['feedback']
        and review['training_summary']==records['training'] and review['both_reply_contracts_passed'] is True
        and review['exact_fresh_score_utility_delivered'] is True and review['both_regression_window_comparisons_delivered'] is True
        and review['original_not_trainable_summary']==records['initial_proposals'] and review['original_noaction_preserved'] is True
        and review['fresh_regression_proposal_claimed'] is False
        and review['fresh_classification_proposal_fit_feedback_confirmed'] is True
        and review['recorded_regression_component_fit_feedback_confirmed'] is True
        and review['two_fresh_current_proposal_chains_confirmed'] is False
        and review['actual_first_feedback_calls_reviewed']==2 and review['actual_cumulative_current_calls_reviewed']==4
        and review['new_followup_recipes_trained']==0 and review['raw_receipts_modified'] is False
        and review['fits']==review['api_calls']==0 and review['feedback_actor_retired'] is True and review['findings']==[],
        'Independent feedback review cannot claim two fresh proposal chains or repair historical no-action')
    return {'actual_live_calls':4,'feedback_calls':2,'fresh_regression_proposal_claimed':False,
        'fresh_classification_proposal_fit_feedback_confirmed':True,
        'recorded_regression_component_fit_feedback_confirmed':True,'two_fresh_current_proposal_chains_confirmed':False}


STAGE_KEYS=frozenset({'initial_proposals','initial_review','component_plan','component_admission','component_review',
    'training','training_plan','training_review','feedback','feedback_review'})


def bounded_evidence():
    completed_pin(FUNCTIONAL_SHA);completed_pin(RETIREMENT_SHA);completed_pin(AGGREGATE_REVIEW_SHA)
    r=old_runner();path=VALIDATION/'functional_validation_001.json'
    require(sha(path)==FUNCTIONAL_SHA,'Exact bounded component proof changed')
    value=r.read(path)
    require(value['schema']=='v41_rev17_root_functional_validation_v1'
        and value['status']=='PASS_COMPONENT_FUNCTIONAL_NOT_FRESH_REGRESSION_CHAIN'
        and value['candidate']==r.file_record(ARCHIVE) and value['candidate']['sha256']==CANDIDATE
        and value['outer_data_read'] is False and value['quality_claim'] is False
        and value['full_three_hour_quality_validated'] is False and value['full_run_qualified'] is False
        and value['new_full_wave_authorized'] is False and value['clock_extended'] is False
        and value['frozen_prior_receipts_modified'] is False and value['original_noaction_status_preserved'] is True
        and value['fresh_regression_proposal_claimed'] is False,
        'Component evidence cannot claim a fresh regression proposal, full run or external quality')
    records=value['stage_bindings'];require(set(records)==STAGE_KEYS,'All ten actual component stages required')
    require(all(row in value['stage_evidence'] for row in records.values()),'Every stage pin must occur in the exact manifest')
    stages={key:r.read(r.check_file(row)) for key,row in records.items()}
    for target,key in (('feedback_receipts','records'),('feedback_assessments','assessments')):
        stages[target]=[r.read(r.check_file(row)) for row in stages['feedback'][key]]
    outcomes={**validate_component_stages(stages,records),**validate_feedback_stages(stages,records)}
    counts=value['counts']
    for key in ('actual_live_calls','proposal_calls','feedback_calls','physical_training_operations','full_refits','exact_reloads'):
        require(type(counts[key]) is int and counts[key]==outcomes[key],'Actual component count changed: '+key)
    require(counts['actual_live_calls']<=6 and counts['fresh_regression_candidates']==0
        and counts['fresh_classification_candidates']==1 and type(counts['retired_registered_identities']) is int
        and counts['retired_registered_identities']>0,'Fresh versus recorded component counts must remain explicit')
    for key in ('transport_errors','semantic_rejections','provider_retries','post_feedback_novelty_failures','followup_recipes_trained'):
        require(counts[key]==0,'Unexpected bounded error, retry or followup training: '+key)
    require(value['component_provenance']==stages['component_plan']['component_provenance']
        and value['new_component_plan']==records['component_plan']
        and value['bounded_call_plan']==stages['component_plan']['original_bounded_plan']
        and value['quality_diagnostics']==stages['training']['quality_diagnostics']
        and value['feedback']['fresh_regression_proposal_fit_feedback_confirmed'] is False
        and value['feedback']['classification_fresh_proposal_fit_feedback_confirmed'] is True
        and value['feedback']['regression_recorded_recipe_fit_feedback_confirmed'] is True
        and value['feedback']['causal_quality_improvement_established'] is False,
        'Root summary must retain the exact component origins, quality diagnostics and bounded feedback scope')
    review_path=VALIDATION/'independent_root_aggregate_review_001.json'
    require(sha(review_path)==AGGREGATE_REVIEW_SHA,'Independent final aggregate review changed')
    review=r.read(review_path)
    require(review['schema']=='v41_rev17_independent_root_aggregate_review_v1'
        and review['status']=='PASS_REVIEW' and review['candidate']==value['candidate']
        and review['functional_validation']==r.file_record(path)
        and review['retirement']=={'path':str((VALIDATION/'root_bounded_process_retirement_001.json').resolve()),'sha256':RETIREMENT_SHA}
        and review['exact_stage_bindings_verified'] is True and review['counts_timing_and_metrics_match_source_records'] is True
        and review['all_11_registered_actors_retired'] is True and review['fresh_regression_chain_not_claimed'] is True
        and review['original_noaction_not_trainable_preserved'] is True
        and review['first_window_quality_failure_preserved'] is True and review['classification_quality_decline_preserved'] is True
        and review['full_three_hour_quality_not_claimed'] is True and review['new_full_wave_authorized'] is False
        and review['findings']==[] and review['fits']==review['api_calls']==review['constructors']==0,
        'Independent final review must reconcile actual mixed scope, quality failures and retirement')
    evidence=list(nested_records(value))+list(nested_records(review))+[r.file_record(review_path)]
    for stage in stages.values():evidence.extend(nested_records(stage))
    for row in evidence:r.check_file(row)
    return value,{row['path']:row['sha256'] for row in evidence}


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
    return {'schema':'v41_rev12_machine_readiness_v1',**transition['original_clock'],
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
        'scope':'506 historical identities retain old kernels and current-host completed work; new bounded identities bind only the exact current host.'}

def validate_machine_budget(value,current):
    require(value==expected_machine_budget(current),'Current readiness, retirement or preserved clocks changed')
    return value


def constructor_equivalence():
    completed_pin(SOURCE_REVIEW_SHA)
    r=old_runner();previous=previous_plan();old=previous['archives']['v41'];new=r.file_record(ARCHIVE)
    require(new['sha256']==CANDIDATE,'Exact candidate archive required')
    r.check_file({k:old[k] for k in ('path','sha256')})
    review_path=VALIDATION/'independent_model_helper_source_review_001.json'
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
    return {'schema':'v41_rev12_constructor_source_equivalence_v1','status':'PASS_SOURCE_EQUIVALENCE',
        'historical_archive':{k:old[k] for k in ('path','sha256')},'candidate_archive':new,
        'candidate_source_files':sources,'changed_modules':changed,'unchanged_modules':57,
        'planner_constructor_ast_identical':True,'historical_contracts':previous['contracts_file'],
        'historical_preparation':previous['preparation'],'previous_constructor_reuse':previous['constructor_reuse'],
        'runtime_seal':previous['runtime_seal'],'source_review':r.file_record(review_path),
        'scope':'Reuse original rev13 constructor partitions through pinned rev14, rev15, rev16 and rev17 source equivalence; no new constructor.',
        'new_constructors':0,'new_fits':0,'new_api_calls':0}

def validate_constructor_reuse(archives):
    r=old_runner();path=OUT/'constructor_reuse_001.json';value=r.read(path)
    require(value==constructor_equivalence(),'Constructor reuse proof changed')
    require(set(archives)=={'v41'} and archives['v41']['sha256']==CANDIDATE
        and archives['v41']['source_files']==value['candidate_source_files']
        and {k:archives['v41'][k] for k in ('path','sha256')}==value['candidate_archive'],
        'Constructor reuse must bind exact new archive')
    return value
