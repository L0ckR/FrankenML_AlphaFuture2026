"""Read-only rev15 readiness. Pending bounded proof pins fail closed.

Historical constructor receipts and the original clocks remain unchanged.
This module creates no authorization, process, model fit or provider request.
"""
import ast
import hashlib
import importlib.util
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/v41_rev10_three_hour_20261025'
PREVIOUS=ROOT/'experiments/v41_rev9_three_hour_20261025'
VALIDATION=ROOT/'versions/v41_rev15_inactive_slot_wire/validation'
CANDIDATE='0a07bf5a677d707b16e3cf3d59fff8dd5c5911d48bc6468cc724c2c33ae3e4da'
ARCHIVE=ROOT/'submissions/frankenml_solution_v41_rev15_inactive_slot_wire_candidate_flat.zip'
OLD_RUNNER_SHA='cf95cacc01594897559d78dc5ff203e1b294039b55ad24f69cced73277201036'
OLD_PREREQUISITES_SHA='bd12f95862353f627f0b0ae2968663f58f77c9eda9f849ee2b5c067c6e4790ea'
TRANSITION_SHA='3f5ad6839fc2da7aec5e93b12289a3b276d9e457283511897659e61c41d14e4b'
PLAN_SHA='7eca4362b47ca356e7eb66b7009fdcb3dd6886e65db9e93d80d8299debc69dbe'
CANCEL_SHA='35c197b736992965804f056dc57f1ce1e023e3cc82341f0afa2c5aa7979cb41b'
SOURCE_REVIEW_SHA='530b2dca910698f1212069cdfe65d92600cf9d7a62d288362bb06cbfbf01702b'
# Completed stage-specific proof retains the original feedback novelty FAIL.
FUNCTIONAL_SHA='b5a9f4a4088ec5daf314277783190e5e9e636c89bd6324399b0c0f249b691f68'
RETIREMENT_SHA='27691a4d9ac5c9224b022d5bc83e80904581b12bd0cc703bea09ccf1a32e4524'

def require(value,message):
    if not value:raise ValueError(message)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda:stream.read(1024**2),b''):h.update(b)
    return h.hexdigest()

def load(name,digest):
    path=ROOT/'scripts'/name
    require(sha(path)==digest,'Pinned metadata helper changed')
    spec=importlib.util.spec_from_file_location('_rev10_'+path.stem,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def old_runner():return load('run_v41_rev9_comparison.py',OLD_RUNNER_SHA)
def old_prerequisites():return load('v41_rev9_prerequisites.py',OLD_PREREQUISITES_SHA)
def host_helper():return load('v41_rev8_host_transition.py',TRANSITION_SHA)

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

def completed_pin(value):
    require(isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value),
        'Completed rev15 bounded evidence is pending; no freeze or launch')

STAGE_KEYS=frozenset({'initial_proposals','initial_review','training','training_plan',
    'regression_feedback_raw','regression_feedback_receipt','regression_feedback_review',
    'classification_feedback','classification_review'})

def validate_stage_values(stages,records):
    """Separate physical execution and delivery from post-feedback novelty.

    Inputs are independently hash-checked metadata, never rewritten receipts.
    A novel initial recipe is required before fit; a feedback-only duplicate
    proves neither novelty nor quality and is retained as its original FAIL.
    """
    p=stages['initial_proposals'];pr=stages['initial_review']
    require(p['stage']=='proposals' and p['status']=='PASS' and p['candidate_sha256']==CANDIDATE
        and p['actual_live_calls']==2 and p['both_trainable'] is True
        and p['all_production_accepted'] is True and p['no_pending_duplicates'] is True
        and p['raw_rejections']==0 and p['errors']==[],
        'Initial proposals must be novel and valid before training')
    initial=pr['cases']
    require(pr['status']=='PASS' and pr['candidate_sha256']==CANDIDATE
        and pr['live_contract']==records['initial_proposals']
        and len(initial)==2 and {row['case'] for row in initial}==
            {'regression_failed_parent_context','classification_late_planner_context'}
        and all(row['status']=='PASS' and row['current_strict_admission_passed'] is True
            and row['no_pending_duplicates'] is True and row['no_measured_duplicates'] is True
            and row['accepted_count']==1 and row['citations_exact_delivered_facts'] is True for row in initial),
        'Both initial recipes require independent novelty/admission review')
    training=stages['training'];tp=stages['training_plan'];cases=training['cases']
    require(tp['candidate_sha256']==CANDIDATE and tp['live_contract']==records['initial_proposals']
        and tp['independent_live_review']==records['initial_review']
        and tp['accepted_live_receipts']==p['records'],
        'Training plan must bind the already-reviewed novel proposals')
    require(training['status']=='PASS' and training['candidate_sha256']==CANDIDATE
        and training['physical_worker_fits']==6 and training['full_refit_workers']==2
        and training['temporal_windows']==2 and training['primary_cases']==2
        and training['failure'] is None and len(cases)==6
        and {row['name'] for row in cases}=={'regression_temporal_01','regression_temporal_02',
            'regression_primary','regression_full_refit','classification_primary','classification_full_refit'}
        and all(row['status']=='PASS' and row['fit_completed'] is True
            and row['reload_prediction_equal'] is True and row['returncode']==0 for row in cases)
        and sum(row['full_refit_complete'] is True for row in cases)==2
        and training['quality_diagnostics']['selection_guard_modified'] is False,
        'Both temporal fits, primary fits and full refit/reload must physically complete')
    raw=stages['regression_feedback_raw'];receipt=stages['regression_feedback_receipt']
    review=stages['regression_feedback_review']
    require(raw['stage']=='feedback' and raw['status']=='FAIL' and raw['actual_live_calls']==1
        and raw['candidate_sha256']==CANDIDATE and raw['all_production_accepted'] is False
        and raw['no_pending_duplicates'] is False and raw['records']==[records['regression_feedback_receipt']],
        'Original regression feedback novelty FAIL must remain visible and unchanged')
    responses=receipt['response_events']
    require(receipt['case']=='regression_measured_feedback' and receipt['passed'] is False
        and receipt['production_admission_passed'] is False
        and receipt['production_request_outcome']=='ok' and receipt['actual_live_calls']==1
        and receipt['sdk_retries']==0 and receipt['fits']==0 and receipt['raw_rejections']==0
        and receipt['citations_bound'] is True and receipt['max_batch_obeyed'] is True
        and receipt['no_pending_duplicates'] is False and receipt['no_measured_duplicates'] is True
        and receipt.get('error_type') is None and receipt.get('additional_role_requested') is None
        and receipt['terminal_admission_failure'] is None and len(responses)==1
        and responses[0]['status']=='ok' and responses[0]['terminal_request_failure'] is None,
        'Feedback-only exception is restricted to one ordinary pending duplicate, without retry or fit')
    require(review['status']=='PASS_DIAGNOSIS_RAW_FAILURE_PRESERVED'
        and review['candidate_sha256']==CANDIDATE and review['historical_raw_stage_status']=='FAIL'
        and review['transport_parser_citations_and_production_admission_passed'] is True
        and review['ordinary_pending_duplicate'] is True
        and review['semantic_failures']==0 and review['terminal_latch'] is None
        and review['exact_numeric_and_both_windows_delivered'] is True
        and review['regression_feedback_calls']==1 and review['classification_feedback_calls']==0
        and review['new_API_calls']==0 and review['fits']==0 and review['raw_receipts_modified'] is False
        and records['regression_feedback_raw'] in review['evidence_files']
        and records['regression_feedback_receipt'] in review['evidence_files'],
        'Independent exact delivery/admission diagnosis is required for the preserved novelty failure')
    cl=stages['classification_feedback'];cr=stages['classification_review'];pred=cl['predicates']
    class_receipt=stages['classification_receipt']
    require(cl['status']=='PASS_FEEDBACK_REPLY' and cl['candidate_archive']['sha256']==CANDIDATE
        and cl['actual_live_calls']==1 and cl['total_live_calls_including_prior']==4
        and cl['original_feedback_summary']==records['regression_feedback_raw']
        and cl['original_FAIL_modified'] is False and cl['api_retries']==cl['new_fits']==cl['regression_calls']==0
        and pred['transport_passed'] is True and pred['production_admission_passed'] is True
        and pred['fresh_numeric_feedback_pre_http_gate_passed'] is True and pred['feedback_chain_confirmed'] is True
        and pred['original_recorder_passed'] is class_receipt['passed']
        and pred['followup_recipe_trained'] is False and len(cl['records'])==1
        and class_receipt['case']=='classification_measured_feedback'
        and class_receipt['actual_live_calls']==1 and class_receipt['fits']==0
        and class_receipt['terminal_admission_failure'] is None,
        'Separate first classification numeric reply must preserve its own raw admission and novelty outcomes')
    independent_training=cr['actual_training_review']
    require(cr['schema']=='v41_rev15_independent_classification_feedback_review_v1'
        and cr['status']=='PASS_CLASSIFICATION_FEEDBACK' and cr['candidate_sha256']==CANDIDATE
        and all(cr[key] is True for key in ('transport_passed','production_admission_passed',
            'citations_exact_delivered_facts','exact_fresh_score_utility_delivered',
            'original_feedback_FAIL_preserved','first_classification_feedback_call'))
        and cr['classification_feedback_calls']==1 and cr['regression_retry_calls']==cr['new_fits']==0
        and cr['raw_receipts_modified'] is False and independent_training['status']=='PASS'
        and independent_training['physical_worker_fits']==6 and independent_training['full_refit_workers']==2
        and independent_training['reload_checks']==6 and cr['training_summary']==records['training']
        and records['classification_feedback'] in cr['evidence_files']
        and records['regression_feedback_review'] in cr['evidence_files'],
        'Classification supplement and physical training require independent source-bound review')
    return {'initial_novel_recipes':2,'physical_fits':6,'full_refits':2,'exact_reloads':6,
        'successful_numeric_feedback_responses':2,'live_calls':4,
        'regression_raw_feedback_status':'FAIL','regression_feedback_novelty':False,
        'regression_feedback_outcome':'ordinary_pending_duplicate',
        'classification_original_recorder_passed':class_receipt['passed'],
        'classification_novelty_passed':pred['bounded_novelty_passed'],
        'post_feedback_recipes_trained':0,'full_run_qualified':False}

def stage_evidence(value):
    r=old_runner();records=value['stage_evidence']
    require(isinstance(records,dict) and set(records)==STAGE_KEYS,'Exact stage-specific evidence required')
    require(all(row in value['evidence_files'] for row in records.values()),'Stage evidence must be in the sealed manifest')
    stages={key:r.read(r.check_file(row)) for key,row in records.items()}
    cl_records=stages['classification_feedback']['records']
    require(isinstance(cl_records,list) and len(cl_records)==1,'Exactly one classification reply receipt required')
    stages['classification_receipt']=r.read(r.check_file(cl_records[0]))
    return validate_stage_values(stages,records)

def bounded_evidence():
    completed_pin(FUNCTIONAL_SHA);completed_pin(RETIREMENT_SHA)
    r=old_runner();path=VALIDATION/'functional_validation_001.json'
    require(sha(path)==FUNCTIONAL_SHA,'Exact bounded functional proof changed')
    value=r.read(path)
    require(value['status']=='FUNCTIONAL_VALIDATION_COMPLETE_WITH_ORDINARY_DUPLICATE'
        and value['candidate']==r.file_record(ARCHIVE) and value['candidate']['sha256']==CANDIDATE
        and value['scope']['outer_data_read'] is False
        and value['scope']['full_three_hour_quality_validated'] is False
        and value['repair']['quality_selection_refit_splits_unchanged'] is True,
        'Functional evidence is not a full-wave or quality result')
    counts=value['validation']
    outcomes=stage_evidence(value)
    require(type(counts.get('new_live_MiMo_calls')) is int and counts['new_live_MiMo_calls']==outcomes['live_calls'],
        'Aggregate call count must match the distinct initial and feedback stages')
    for key,expected in {'actual_training_operations':6,'full_TRAIN_refits':2,
        'exact_model_reload_checks':6,'api_retries':0,'timeouts':0,'semantic_rejections':0,
        'mandatory_guards_preserved':19}.items():
        require(counts.get(key)==expected,'Completed bounded contract differs: '+key)
    evidence=list(nested_records(value))
    for record in value['evidence_files']:
        r.check_file(record)
        if Path(record['path']).suffix=='.json':evidence.extend(nested_records(r.read(record['path'])))
    for record in evidence:r.check_file(record)
    return value,{row['path']:row['sha256'] for row in evidence}

def constructor_equivalence():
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
    return {'schema':'v41_rev10_constructor_source_equivalence_v1','status':'PASS_SOURCE_EQUIVALENCE',
        'historical_archive':{k:old[k] for k in ('path','sha256')},'candidate_archive':new,
        'candidate_source_files':sources,'changed_modules':changed,'unchanged_modules':57,
        'planner_constructor_ast_identical':True,'historical_contracts':previous['contracts_file'],
        'historical_preparation':previous['preparation'],'previous_constructor_reuse':previous['constructor_reuse'],
        'runtime_seal':previous['runtime_seal'],'source_review':r.file_record(review_path),
        'scope':'Reuse original rev13 constructor partitions through pinned rev14 and rev15 source equivalence; no new constructor.',
        'new_constructors':0,'new_fits':0,'new_api_calls':0}

def validate_constructor_reuse(archives):
    r=old_runner();path=OUT/'constructor_reuse_001.json';value=r.read(path)
    require(value==constructor_equivalence(),'Constructor reuse proof changed')
    require(set(archives)=={'v41'} and archives['v41']['sha256']==CANDIDATE
        and archives['v41']['source_files']==value['candidate_source_files']
        and {k:archives['v41'][k] for k in ('path','sha256')}==value['candidate_archive'],
        'Constructor reuse must bind exact new archive')
    return value

def current_identity_present(identity,current):
    return old_prerequisites().current_identity_present(identity,current)

def retired_predecessor_evidence(current):
    r=old_runner();h=host_helper();h.assert_current(current);previous=previous_plan()
    inherited=r.read(r.check_file(previous['machine_budget_file']))
    require(inherited==previous['machine_budget'],'Exact reviewed predecessor readiness required')
    old_prerequisites().validate_machine_budget(inherited,current)
    require(len(inherited['historical_registered_identities'])==360
        and len(inherited['registered_current_host_identities'])==24,'Prior identity inventory changed')
    cancel_path=PREVIOUS/'independent_cancellation_identity_verified_001.json'
    require(sha(cancel_path)==CANCEL_SHA,'Canceled rev9 retirement proof changed')
    canceled=r.read(cancel_path)
    require(canceled['status']=='PASS_RETIRED' and canceled['checked_identity_count']==32
        and canceled['all_registered_identities_absent'] is True
        and canceled['protocol']==r.file_record(PREVIOUS/'comparison_three_hour/comparison_plan.json')
        and canceled['host_namespace']==current,'Canceled wave must retain its true retirement status')
    for row in canceled['evidence_files']:r.check_file(row)
    r.check_file(previous['user_extension']['record'])
    protocol=PREVIOUS/'comparison_three_hour'
    require(not any((protocol/n).exists() for n in ('all_phase_completed.json','evaluation_started.json','evaluation_completed.json','comparison.json')),
        'Canceled wave must not be completed or evaluated')
    rows=inherited['registered_current_host_identities']+[row['registered'] for row in canceled['observations']]
    full=[{k:row[k] for k in ('pid','start_ticks','boot_id','namespace')} for row in rows]
    require(len(full)==len({(row['boot_id'],row['namespace'],row['pid'],row['start_ticks']) for row in full})==56,
        'All24 inherited plus32 canceled identities required')
    require(not any(current_identity_present(row,current) for row in full),'Current registered predecessor process remains alive')
    evidence={row['path']:row['sha256'] for row in inherited['prerequisite_files']}
    for row in (*canceled['evidence_files'],previous['machine_budget_file'],previous['constructor_reuse'],previous['user_extension']['record'],r.file_record(cancel_path)):
        r.check_file(row);evidence[row['path']]=row['sha256']
    return previous,inherited,full,evidence

def expected_machine_budget(current):
    r=old_runner();h=host_helper();previous,inherited,full,evidence=retired_predecessor_evidence(current)
    functional,proofs=bounded_evidence();evidence.update(proofs)
    retirement_path=VALIDATION/'root_bounded_process_retirement_001.json'
    require(sha(retirement_path)==RETIREMENT_SHA,'Bounded retirement proof changed')
    retired=r.read(retirement_path);rows=retired['identities']
    require(retired['status']=='PASS' and retired['remaining']==[]
        and type(retired['identity_count']) is int and retired['identity_count']==len(rows)>0
        and functional['validation']['bound_process_identities_retired']==len(rows),
        'All bounded actors and workers must be retired')
    full=full+[{k:row[k] for k in ('pid','start_ticks','boot_id','namespace')} for row in rows]
    require(len(full)==len({(row['boot_id'],row['namespace'],row['pid'],row['start_ticks']) for row in full}),
        'Duplicate or incomplete bounded identity inventory')
    require(not any(current_identity_present(row,current) for row in full),'Current registered process remains alive')
    evidence.update({str(retirement_path.resolve()):RETIREMENT_SHA,
        str((VALIDATION/'functional_validation_001.json').resolve()):FUNCTIONAL_SHA})
    return {'schema':'v41_rev10_machine_readiness_v1',**{k:inherited[k] for k in h.CLOCK_KEYS},
        'host_namespace':current,'historical_host_namespace':h.OLD_HOST,
        'historical_registered_identities':inherited['historical_registered_identities'],
        'historical_machine_budget_file':inherited['historical_machine_budget_file'],
        'historical_host_transition':inherited['historical_host_transition'],
        'inherited_current_boot_count':24,'canceled_current_boot_count':32,'bounded_current_boot_count':len(rows),
        'registered_processes':[{k:row[k] for k in ('pid','start_ticks')} for row in full],
        'registered_current_host_identities':full,'retired_current_boot_count':len(full),
        'canceled_predecessor':r.file_record(PREVIOUS/'comparison_three_hour/comparison_plan.json'),
        'canceled_predecessor_authorization':previous['user_extension']['record'],
        'canceled_predecessor_deadline_utc':previous['user_extension']['effective_deadline_utc'],
        'prerequisite_files':[{'path':path,'sha256':digest} for path,digest in sorted(evidence.items())],
        'new_wave_authorized_by_this_readiness':False,'new_fits':0,'new_api_calls':0,'new_constructors':0,
        'scope':'Original clocks and retired-kernel evidence preserved; cumulative same-boot predecessor and bounded identities all checked.'}

def validate_machine_budget(value,current):
    require(value==expected_machine_budget(current),'Current readiness, retirement or preserved clocks changed')
    return value
