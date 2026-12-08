"""Source-only rev16 readiness; pending bounded proof pins fail closed.

Historical constructors and all prior clocks stay historical. No fit, provider
request, constructor, authorization, process signal or registration is created.
"""
import ast
import hashlib
import importlib.util
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/v41_rev11_three_hour_20261025'
PREVIOUS=ROOT/'experiments/v41_rev10_three_hour_20261025'
VALIDATION=ROOT/'versions/v41_rev16_child_metadata_wire/validation'
CANDIDATE='ee64e493c9cc00bfccb29ca74badca07e2d0ecbbf604361b796bde42dfab5b0d'
ARCHIVE=ROOT/'submissions/frankenml_solution_v41_rev16_child_metadata_wire_candidate_flat.zip'
OLD_RUNNER_SHA='01207d08b255815550d70d4c0f9d221a96c62ab91be505f94ea9e73291dcdb8b'
PLAN_SHA='e09fca5de082ab6d8a208ef93c0f5ab497e81b7eef1c37bb560fabcc25d6799f'
# These pins are filled only after the separately owned real bounded stages
# and independent review finish. Missing proof prevents readiness and freeze.
SOURCE_REVIEW_SHA='23f5d2d257d268ba0b5aa3436c4577d3e0f8acf19a687396e800fc9a48ede84d'
FUNCTIONAL_SHA='8a37ac9cc1f8dc763d99987b5a7a87c7e449907a1435ab0f4c98a34e525a35ee'
RETIREMENT_SHA='58c186010952b05c935d225d8f668415547e445446f5f0460b33877a42f21356'
TRANSITION_SHA='cdce882d69f272380df9180b0c9818ad5c9d7e1e7f8dccca4c64d6d19bd7c86b'

def require(value,message):
    if not value:raise ValueError(message)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda:stream.read(1024**2),b''):h.update(b)
    return h.hexdigest()

def completed_pin(value):
    require(isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value),
        'Completed rev16 bounded/source evidence is pending; no freeze or launch')

def load(name,digest):
    completed_pin(digest);path=ROOT/'scripts'/name
    require(sha(path)==digest,'Pinned metadata helper changed')
    spec=importlib.util.spec_from_file_location('_rev11_'+path.stem,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def old_runner():return load('run_v41_rev10_comparison.py',OLD_RUNNER_SHA)
def host_helper():return load('v41_rev11_host_transition.py',TRANSITION_SHA)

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

STAGE_KEYS=frozenset({'initial_proposals','initial_review','training','training_plan','training_review',
    'regression_feedback_raw','regression_feedback_review','classification_feedback','classification_review'})

def validate_stage_values(stages,records):
    p,pr=stages['initial_proposals'],stages['initial_review']
    require(p['schema']=='v41_rev16_feature_contract_live_contract_v1' and p['stage']=='proposals'
        and p['status']=='PASS' and p['candidate_sha256']==CANDIDATE and p['both_trainable'] is True
        and p['all_production_accepted'] is True and p['no_pending_duplicates'] is True
        and p['raw_rejections']==0 and p['errors']==[] and 2<=p['actual_live_calls']<=4
        and len(p['records'])==2 and len(p['decision_records'])==p['actual_live_calls'],
        'Both free branches must produce a novel trainable recipe without a failed request')
    require(pr['schema']=='v41_rev16_independent_live_review_v1' and pr['status']=='PASS'
        and pr['candidate_sha256']==CANDIDATE and pr['live_contract']==records['initial_proposals']
        and pr['actual_saved_live_calls_reviewed']==p['actual_live_calls']
        and len(pr['cases'])==2 and {row['case'] for row in pr['cases']}==
            {'regression_failed_parent_context','classification_late_planner_context'}
        and all(row['status']=='PASS' and row['accepted_count']==1
            and row['citations_exact_delivered_facts'] is True for row in pr['cases']),
        'Both final recipes and all preceding free decisions need independent exact review')
    t,tp,tr=stages['training'],stages['training_plan'],stages['training_review'];cases=t['cases']
    require(tp['candidate_sha256']==CANDIDATE and tp['live_contract']==records['initial_proposals']
        and tp['independent_live_review']==records['initial_review'] and tp['accepted_live_receipts']==p['records'],
        'Training must bind the actual accepted and reviewed recipes')
    require(t['schema']=='v41_rev16_atomic_execution_validation_v1' and t['status']=='PASS'
        and t['candidate_sha256']==CANDIDATE and t['physical_worker_fits']==6 and t['full_refit_workers']==2
        and t['temporal_windows']==2 and t['primary_cases']==2 and t['failure'] is None
        and len(cases)==6 and {row['name'] for row in cases}=={'regression_temporal_01','regression_temporal_02',
            'regression_primary','regression_full_refit','classification_primary','classification_full_refit'}
        and all(row['status']=='PASS' and row['fit_completed'] is True and row['reload_prediction_equal'] is True
            and row['returncode']==0 for row in cases) and sum(row['full_refit_complete'] is True for row in cases)==2
        and t['quality_diagnostics']['selection_guard_modified'] is False,
        'Both windows, both primary fits and both full refits must finish and reload exactly')
    require(tr['status']=='PASS' and tr['candidate_sha256']==CANDIDATE and tr['training_summary']==records['training']
        and tr['physical_worker_fits']==6 and tr['full_refit_workers']==2 and tr['reload_checks']==6
        and tr['fits']==tr['api_calls']==0,'Independent training review must be metadata-only and exact')
    raw,receipt,review=stages['regression_feedback_raw'],stages['regression_receipt'],stages['regression_feedback_review']
    require(raw['schema']=='v41_rev16_feature_contract_live_contract_v1' and raw['stage']=='feedback'
        and raw['status']=='FAIL' and raw['candidate_sha256']==CANDIDATE and raw['actual_live_calls']==1
        and raw['all_production_accepted'] is False and raw['no_pending_duplicates'] is True
        and raw['raw_rejections']==0 and len(raw['records'])==1 and raw['fits']==0,
        'Original one-call regression novelty FAIL remains separate and unchanged')
    require(receipt['case']=='regression_measured_feedback' and receipt['passed'] is False
        and receipt['production_admission_passed'] is False and receipt['production_request_outcome']=='ok'
        and receipt['actual_live_calls']==1 and receipt['sdk_retries']==receipt['fits']==receipt['raw_rejections']==0
        and receipt['citations_bound'] is True and receipt['max_batch_obeyed'] is True
        and receipt['no_pending_duplicates'] is True and receipt['no_measured_duplicates'] is False
        and receipt.get('error_type') is None and receipt.get('additional_role_requested') is None
        and receipt['terminal_admission_failure'] is None and receipt['parent_capabilities_source_bound'] is True,
        'Only the exact measured-duplicate feedback outcome may be interpreted separately from raw novelty FAIL')
    require(review['schema']=='v41_rev16_independent_feedback_duplicate_review_v1'
        and review['status']=='PASS_DIAGNOSIS_RAW_FAILURE_PRESERVED' and review['candidate_sha256']==CANDIDATE
        and review['regression_feedback_calls']==1 and review['classification_feedback_calls']==0
        and review['regression_transport_and_semantic_contract_passed'] is True
        and review['exact_fresh_score_utility_delivered'] is True and review['both_temporal_windows_delivered'] is True
        and review['measured_duplicate']['exact_effective_config_equal'] is True
        and review['production_semantic_rejections']==0 and review['raw_recorder_status']=='FAIL'
        and review['raw_feedback_stage_status']=='FAIL' and review['raw_receipts_modified'] is False
        and review['fits']==review['api_calls']==0 and records['regression_feedback_raw'] in review['evidence_files']
        and raw['records'][0] in review['evidence_files'],
        'Independent exact measured-duplicate diagnosis must preserve raw failure and both delivered windows')
    cl,cr,clreceipt=stages['classification_feedback'],stages['classification_review'],stages['classification_receipt']
    require(cl['schema']=='v41_rev16_missing_classification_feedback_result_v1' and cl['status']=='PASS_FEEDBACK_REPLY'
        and cl['candidate_archive']['sha256']==CANDIDATE and cl['actual_live_calls']==1
        and cl['total_live_calls_including_prior']==p['actual_live_calls']+2
        and cl['original_feedback_summary']==records['regression_feedback_raw'] and cl['original_FAIL_modified'] is False
        and cl['api_retries']==cl['new_fits']==cl['regression_calls']==0 and len(cl['records'])==1
        and cl['predicates']['feedback_chain_confirmed'] is True
        and cl['predicates']['original_recorder_passed'] is clreceipt['passed']
        and cl['predicates']['followup_recipe_trained'] is False
        and clreceipt['case']=='classification_measured_feedback' and clreceipt['actual_live_calls']==1
        and clreceipt['fits']==0 and clreceipt['terminal_admission_failure'] is None,
        'Only the first classification reply is supplied, with original raw and novelty outcomes preserved')
    require(cr['schema']=='v41_rev16_independent_first_classification_feedback_review_v1'
        and cr['status']=='PASS_CLASSIFICATION_FEEDBACK' and cr['candidate_sha256']==CANDIDATE
        and cr['feedback_summary']==records['classification_feedback'] and cr['training_summary']==records['training']
        and cr['transport_passed'] is True and cr['production_admission_passed'] is True
        and cr['citations_exact_delivered_facts'] is True and cr['exact_fresh_score_utility_delivered'] is True
        and cr['first_classification_feedback_call'] is True and cr['classification_feedback_calls']==1
        and cr['total_live_calls']==p['actual_live_calls']+2 and cr['regression_retry_calls']==cr['new_fits']==0
        and cr['actual_training_review']==records['training_review']
        and cr['regression_feedback_review']==records['regression_feedback_review']
        and cr['original_feedback_FAIL_preserved'] is True and cr['followup_trained'] is False
        and cr['raw_receipts_modified'] is False and cr['fits']==cr['api_calls']==0,
        'Independent review must verify separate replies and exact fresh numeric delivery without adding calls')
    return {'initial_live_calls':p['actual_live_calls'],'feedback_live_calls':2,'live_calls':p['actual_live_calls']+2,
        'physical_fits':6,'full_refits':2,'exact_reloads':6,'successful_numeric_feedback_responses':2,
        'regression_raw_feedback_status':'FAIL','regression_measured_duplicate':True,
        'classification_original_recorder_passed':clreceipt['passed'],
        'post_feedback_recipes_trained':0,'full_run_qualified':False}


def bounded_evidence():
    completed_pin(FUNCTIONAL_SHA);completed_pin(RETIREMENT_SHA)
    r=old_runner();path=VALIDATION/'functional_validation_001.json'
    require(sha(path)==FUNCTIONAL_SHA,'Exact bounded functional proof changed')
    value=r.read(path)
    require(value['schema']=='v41_rev16_bounded_functional_validation_v1'
        and value['status']=='PASS_BOUNDED_FUNCTIONAL_NOT_FULL_RUN'
        and value['candidate']==r.file_record(ARCHIVE) and value['candidate']['sha256']==CANDIDATE
        and value['outer_data_read'] is False and value['full_three_hour_quality_validated'] is False
        and value['new_full_wave_authorized'] is False and value['clock_extended'] is False
        and value['frozen_prior_receipts_modified'] is False,
        'Bounded functional evidence must not claim full-wave or external quality success')
    records=value['stage_bindings'];require(set(records)==STAGE_KEYS,'Every stage-specific proof required')
    require(all(row in value['stage_evidence'] for row in records.values()),'Stage pins must occur in exact manifest')
    stages={key:r.read(r.check_file(row)) for key,row in records.items()}
    for role,summary in (('regression_receipt','regression_feedback_raw'),('classification_receipt','classification_feedback')):
        entries=stages[summary]['records'];require(len(entries)==1,'Exactly one separate feedback response required')
        stages[role]=r.read(r.check_file(entries[0]))
    outcomes=validate_stage_values(stages,records);counts=value['counts']
    require(type(counts['actual_live_calls']) is int and counts['actual_live_calls']==outcomes['live_calls']
        and 4<=counts['actual_live_calls']<=6 and counts['proposal_calls']==outcomes['initial_live_calls']
        and counts['feedback_calls']==2,'Actual provider count must match distinct stages')
    for key,expected in {'physical_training_operations':6,'full_refits':2,'exact_reloads':6,
        'transport_errors':0,'semantic_rejections':0,'provider_retries':0,'post_feedback_novelty_failures':1,
        'followup_recipes_trained':0}.items():
        require(counts.get(key)==expected,'Completed bounded contract differs: '+key)
    evidence=list(nested_records(value))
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
    return {'schema':'v41_rev11_machine_readiness_v1',**transition['original_clock'],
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
        'scope':'451 identities remain historical across two retired kernels; new bounded identities bind only the exact current host.'}

def validate_machine_budget(value,current):
    require(value==expected_machine_budget(current),'Current readiness, retirement or preserved clocks changed')
    return value


def constructor_equivalence():
    completed_pin(SOURCE_REVIEW_SHA)
    r=old_runner();previous=previous_plan();old=previous['archives']['v41'];new=r.file_record(ARCHIVE)
    require(new['sha256']==CANDIDATE,'Exact candidate archive required')
    r.check_file({k:old[k] for k in ('path','sha256')})
    review_path=VALIDATION/'independent_source_review_001.json'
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
    return {'schema':'v41_rev11_constructor_source_equivalence_v1','status':'PASS_SOURCE_EQUIVALENCE',
        'historical_archive':{k:old[k] for k in ('path','sha256')},'candidate_archive':new,
        'candidate_source_files':sources,'changed_modules':changed,'unchanged_modules':57,
        'planner_constructor_ast_identical':True,'historical_contracts':previous['contracts_file'],
        'historical_preparation':previous['preparation'],'previous_constructor_reuse':previous['constructor_reuse'],
        'runtime_seal':previous['runtime_seal'],'source_review':r.file_record(review_path),
        'scope':'Reuse original rev13 constructor partitions through pinned rev14, rev15 and rev16 source equivalence; no new constructor.',
        'new_constructors':0,'new_fits':0,'new_api_calls':0}

def validate_constructor_reuse(archives):
    r=old_runner();path=OUT/'constructor_reuse_001.json';value=r.read(path)
    require(value==constructor_equivalence(),'Constructor reuse proof changed')
    require(set(archives)=={'v41'} and archives['v41']['sha256']==CANDIDATE
        and archives['v41']['source_files']==value['candidate_source_files']
        and {k:archives['v41'][k] for k in ('path','sha256')}==value['candidate_archive'],
        'Constructor reuse must bind exact new archive')
    return value
