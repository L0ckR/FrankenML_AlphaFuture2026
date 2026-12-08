"""Read-only bridge for an unfulfilled wave that started no task runners."""
from __future__ import annotations
import importlib.util
import hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PREVIOUS=ROOT/'experiments/v41_rev13_three_hour_20261026'
PARENT_HELPER=ROOT/'scripts/v41_rev13_host_transition.py'
PARENT_HELPER_SHA='6f9e6b5996d1f8e14f51899bb9aa1b96fdaadf92209564d0042a255cfa88736a'
if hashlib.sha256(PARENT_HELPER.read_bytes()).hexdigest()!=PARENT_HELPER_SHA:raise ValueError('Historical host adapter changed')
spec=importlib.util.spec_from_file_location('_rev14_previous_host',PARENT_HELPER)
_prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(_prior)
require,sha,read,record,check=_prior.require,_prior.sha,_prior.read,_prior.record,_prior.check
host,valid_identity,identity_key=_prior.host,_prior.valid_identity,_prior.identity_key
current_identity_present,assert_current=_prior.current_identity_present,_prior.assert_current
FIRST_HOST,OLD_HOST,NEW_HOST=_prior.FIRST_HOST,_prior.NEW_HOST,_prior.NEW_HOST
CLOCK_KEYS=_prior.CLOCK_KEYS
PINS={**_prior.PINS,str(PARENT_HELPER):PARENT_HELPER_SHA,
    str(PREVIOUS/'comparison_three_hour/comparison_plan.json'):'349865e591d9c9979ec4919db6e773de5350757e924b3186646e5203b86f881f',
    str(PREVIOUS/'machine_readiness_final.json'):'54d77f94800fdda63cdbd29e63323d10a39066776fc979df9c017631b8efe8d0',
    str(PREVIOUS/'independent_launch_not_started_001.json'):'ed5c95772771a56f20a35d2cae6fd919061aed1960bb2bc28d42715f8267d121',
    str(PREVIOUS/'orchestration_startup_budget_incident_review_001.json'):'b9bccfc41298c7c766b9b9760b0589e65787d9c2327abde8f636d68796a8d8e2'}

def historical_evidence(current):
    assert_current(current)
    for path,digest in PINS.items():require(sha(path)==digest,'Historical proof changed')
    prior_transition=_prior.expected_transition(current)
    previous=read(PREVIOUS/'comparison_three_hour/comparison_plan.json')
    inherited=read(check(previous['machine_budget_file']))
    proof=read(PREVIOUS/'independent_launch_not_started_001.json')
    review=read(PREVIOUS/'orchestration_startup_budget_incident_review_001.json')
    require(previous['host_namespace']==inherited['host_namespace']==current
        and previous['machine_budget']==inherited and inherited['new_host_transition']==prior_transition,
        'Historical same-host readiness changed')
    for path,digest in previous['dependency_sha256'].items():require(sha(path)==digest,'Historical dependency changed')
    for item in inherited['prerequisite_files']:check(item)
    for item in (previous['constructor_reuse'],previous['contracts_file'],previous['preparation'],previous['user_extension']['record']):check(item)
    require(proof['status']=='CONFIRMED_NOT_STARTED_MACHINE_BUDGET' and proof['protocol']==record(PREVIOUS/'comparison_three_hour/comparison_plan.json')
        and proof['actual_runner_registration_count']==0 and proof['all_registered_processes_absent'] is True
        and proof['full_three_hour_attempts_completed'] is False and proof['raw_receipts_modified'] is False
        and proof['clock_changed'] is False and proof['external_data_read'] is False,
        'Original unfulfilled startup outcome must remain exact')
    require(review['status']=='CONFIRMED_STARTUP_BUDGET_FAILURE_NO_TASK_RUNNERS' and review['protocol']==proof['protocol']
        and review['authorization']==previous['user_extension']['record']
        and review['task_runner_registrations']==review['task_llm_calls']==review['task_training_operations']==review['task_refits']==0
        and review['full_three_hour_run_completed'] is False and review['outer_metrics_available'] is False
        and review['supervisor_and_watcher_retired'] is True
        and review['historical_and_current_frozen_receipts_modified'] is False,
        'Independent review must establish zero task runners, model calls and fits')
    for item in proof['evidence_files']+review['evidence_files']:check(item)
    observed=proof['independent_process_checks'];require(len(observed)==2 and {x['role'] for x in observed}=={'supervisor','watcher'},'Two old preflight identities required')
    rows=[{key:x['expected'][key] for key in ('pid','start_ticks','boot_id','namespace')} for x in observed]
    require(all(x['observed'] is None for x in observed) and all(valid_identity(x,current) for x in rows), 'Invalid preflight retirement')
    reviewed=[{key:x['identity'][key] for key in ('pid','start_ticks','boot_id','namespace')} for x in review['identity_checks']]
    require({identity_key(x) for x in rows}=={identity_key(x) for x in reviewed}
        and all(x['same_identity_exists'] is False for x in review['identity_checks']), 'Independent identity census differs')
    protocol=PREVIOUS/'comparison_three_hour';require(not list((protocol/'launch_records').glob('*.json')), 'Old task runner unexpectedly registered')
    receipts=list((protocol/'runs').glob('**/harness_receipt.json'));require(len(receipts)==2,'Two original not-started receipts required')
    for path in receipts:
        value=read(path);require(value['terminal_kind']=='not_started_machine_budget' and value['passed'] is False
            and value['prediction_path'] is None and value['outer_labels_opened'] is False, 'Old terminal status changed')
    require(not list((protocol/'runs').glob('**/attempt_started.json')) and not any((protocol/name).exists()
        for name in ('evaluation_started.json','evaluation_completed.json','comparison.json')), 'Unfulfilled wave must not be executed/evaluated')
    historical=inherited['historical_registered_identities'];bounded=inherited['registered_current_host_identities']
    require(historical==prior_transition['historical_registered_identities'] and len(historical)==605
        and len(bounded)==inherited['retired_current_boot_count']==10, 'Historical bounded census changed')
    inventory=historical+bounded+rows
    require(len(inventory)==len({identity_key(x) for x in inventory})==617,'Historical identity overlap or omission')
    require(not any(current_identity_present(x,current) for x in bounded+rows),'Prior process remains active')
    require({k:inherited[k] for k in CLOCK_KEYS}==prior_transition['original_clock'],'Original clocks changed')
    return previous,inherited,inventory


def expected_transition(current):
    previous,inherited,inventory=historical_evidence(current)
    return {'schema':'v41_rev14_host_transition_v1','status':'PASS_UNFULFILLED_PREFLIGHT_SAME_HOST',
        'old_host_namespace':OLD_HOST,'current_host_namespace':current,
        'historical_protocol':record(PREVIOUS/'comparison_three_hour/comparison_plan.json'),
        'historical_machine_budget_file':previous['machine_budget_file'],'historical_registered_identities':inventory,
        'historical_identity_count':617,'historical_host_transition':inherited['new_host_transition'],
        'original_clock':{k:inherited[k] for k in CLOCK_KEYS},'last_used_authorization':previous['user_extension']['record'],
        'last_used_deadline_utc':previous['user_extension']['effective_deadline_utc'],
        'unfulfilled_direct_authorization':{'startup_failure':record(PREVIOUS/'independent_launch_not_started_001.json'),
            'independent_review':record(PREVIOUS/'orchestration_startup_budget_incident_review_001.json'),
            'task_runners':0,'task_api_calls':0,'task_fits':0},
        'evidence_files':[{'path':p,'sha256':h} for p,h in sorted(PINS.items())],
        'prior_bounded_current_host_identities':10,'failed_preflight_current_host_identities':2,
        'no_new_wave_authorization':True,'fits':0,'api_calls':0,'constructors':0,'signals':0}
