"""Strict metadata-only retirement across the one independently proved WSL reboot.

No namespace/time monkeypatching and no signals to old numeric PIDs. Historical
identity inventories are evidence about the retired kernel, never current /proc
claims. A further reboot invalidates this adapter; it cannot auto-resume a wave.
"""
from __future__ import annotations
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OLD_ROOT=ROOT/'experiments/v41_rev7_three_hour_20261025'
NEW_ROOT=ROOT/'experiments/v41_rev8_three_hour_20261025'
OLD_HOST={'boot_id':'2e60b163-1e6e-4ab9-8cb2-66b9e2d21961','pid_namespace':'pid:[4026532217]','pid1_comm':'systemd'}
NEW_HOST={'boot_id':'5d6ef1bb-227e-49c8-9942-695b72d8f3d4','pid_namespace':'pid:[4026532218]','pid1_comm':'systemd'}
CANDIDATE='6513fe4e2b78b95da0e7140be57b6092a535e871a7093eb5628eb6d8d91fe179'
PINS={
 'comparison_three_hour/comparison_plan.json':'543d9ca61466e0992255dcd7078672856d2e2037511f7978410c492fb140218d',
 'interrupted_wave_summary_001.json':'153fb93f9c6c3bf12e0e22dc8b09372a445c469ec2a7c4cf6018eb3561e1a384',
 'independent_host_incarnation_review_001.json':'427e31912a623eba7af388ba7f1cb28dc828e846c947bc531882dba3caf88594',
 'host_shutdown_journal_001.json':'a532d37cb50f7a4a3567720ce074ecf250f3cf7fd86cf36e5634f15e48e56709',
 'independent_host_shutdown_supplement_review_001.json':'0093510d419b8b88a22981d410e2c3c5331c01c7eddfab5d375939725e1d4488',
 'machine_readiness_final.json':'507f1a0d80a797c081479420390def0d95a5e377d7db71ab7834d5b22450f5f4',
 'prelaunch_checks.json':'efd19189abbe04c20bcbd2798338fe1a8e1a67dc5e9db17896d34a8786cbf25b',
 'independent_final_manifest_review_001.json':'ef02f8ea048b18c7c5900847c4cae57e9bc79888e63ea6eb3049fbd5ec86a7c1',
}
CLOCK_KEYS=('machine_started_utc','deadline_utc','machine_clock_anchor','manual_phase_completed',
            'manual_wall_seconds','manual_budget_seconds','manual_cleanup_grace_seconds')

def require(value,message):
    if not value:raise ValueError(message)

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024**2),b''):digest.update(block)
    return digest.hexdigest()

def read(path):
    def pairs(items):
        result={}
        for key,value in items:
            require(key not in result,'Duplicate metadata key');result[key]=value
        return result
    return json.loads(Path(path).read_text(),object_pairs_hook=pairs,
        parse_constant=lambda value:(_ for _ in ()).throw(ValueError('Nonfinite metadata')))

def file_record(path):return {'path':str(Path(path).resolve()),'sha256':sha(path)}

def check(record):
    require(file_record(record['path'])=={k:record[k] for k in ('path','sha256')},'Historical sealed evidence changed')
    return Path(record['path'])

def host():
    return {'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        'pid_namespace':os.readlink('/proc/self/ns/pid'),'pid1_comm':Path('/proc/1/comm').read_text().strip()}

def assert_current(current):
    require(current==NEW_HOST and current!=OLD_HOST,'Exact new host boot/namespace required; no automatic restart')

def retired_by_kernel_change(identity,current):
    """Numeric PID reuse never turns a different kernel identity into this PID."""
    assert_current(current)
    require(identity.get('boot_id')==OLD_HOST['boot_id'] and identity.get('namespace')==OLD_HOST['pid_namespace'],
        'Historical identity must belong to proved retired kernel')
    require(type(identity.get('pid')) is int and identity['pid']>0 and str(identity.get('start_ticks','')).isdigit(),
        'Complete historical process identity required')
    return True

def historical_evidence():
    for relative,digest in PINS.items():
        require(sha(OLD_ROOT/relative)==digest,'Interrupted-wave evidence pin changed: '+relative)
    previous=read(OLD_ROOT/'comparison_three_hour/comparison_plan.json')
    interrupted=read(OLD_ROOT/'interrupted_wave_summary_001.json')
    incarnation=read(OLD_ROOT/'independent_host_incarnation_review_001.json')
    shutdown=read(OLD_ROOT/'independent_host_shutdown_supplement_review_001.json')
    require(previous['host_namespace']==OLD_HOST and previous['archives']['v41']['sha256']==CANDIDATE,
        'Exact historical plan host/archive required')
    require(interrupted.get('status')=='INFRASTRUCTURE_INTERRUPTED_NO_TERMINAL_RECEIPTS'
        and interrupted.get('terminal_receipt_count')==0 and interrupted.get('external_evaluation_performed') is False
        and interrupted.get('full_three_hour_search_completed') is False,'Interrupted state cannot be upgraded to completed')
    require(incarnation.get('status')=='CONFIRMED_INTERRUPTED_WITHOUT_TERMINAL_RECEIPTS'
        and incarnation.get('registered_host')==OLD_HOST
        and {key:incarnation['current_host'][key] for key in NEW_HOST}==NEW_HOST,
        'Independent host transition proof required')
    require(shutdown.get('status')=='PASS_INDEPENDENT_SYSTEM_SHUTDOWN_CONFIRMATION'
        and shutdown.get('records_exactly_match_root_evidence') is True
        and shutdown.get('preserved_prior_independent_report')==file_record(OLD_ROOT/'independent_host_incarnation_review_001.json'),
        'Independent exact shutdown supplement required')
    records=shutdown.get('independently_observed_records',[])
    require(any(row.get('boot_id')==OLD_HOST['boot_id'].replace('-','') and row.get('pid')==1
        and row.get('message')=='Shutting down.' and row.get('timestamp_utc')=='2026-10-25T15:13:53.600157+00:00'
        for row in records),'Exact old-kernel system shutdown record required')
    require(datetime.fromisoformat(incarnation['current_host']['kernel_boot_utc']).timestamp()
        > datetime.fromisoformat(interrupted['last_confirmed_system_shutdown_utc']).timestamp(),
        'New kernel must start after proved shutdown')
    # Hash-only historical data/evaluator checks do not open their contents.
    for path,digest in previous['dependency_sha256'].items():require(sha(path)==digest,'Historical dependency changed')
    for row in previous['machine_budget']['prerequisite_files']:check(row)
    for row in read(check(previous['preparatory_validation']))['evidence_files']:check(row)
    check(previous['machine_budget_file']);check(previous['contracts_file']);check(previous['preparation'])
    check(previous['user_extension']['record'])
    require(read(previous['machine_budget_file']['path'])==previous['machine_budget'],'Historical machine budget changed')
    roots=incarnation.get('registered_identity_observations',[])
    require(len(roots)==6 and {r.get('role') for r in roots}=={'watcher','supervisor','original_regression',
        'original_classification_shift','solution_child:original_regression','solution_child:original_classification_shift'},
        'All six interrupted roots must be bound')
    require(all(r.get('registered_boot_id')==OLD_HOST['boot_id'] and r.get('registered_namespace')==OLD_HOST['pid_namespace']
        and r.get('current_proc_entry_exists') is False for r in roots),'Interrupted root identity incomplete')
    for row in incarnation['evidence']:check(row)
    old_protocol=OLD_ROOT/'comparison_three_hour'
    require(not list((old_protocol/'runs').glob('**/harness_receipt.json'))
        and not any((old_protocol/name).exists() for name in ('all_phase_completed.json','evaluation_started.json','evaluation_completed.json')),
        'Interrupted wave has unexpected completion/evaluation marker')
    return previous,roots

def expected_transition(current):
    assert_current(current)
    previous,roots=historical_evidence()
    inventory=[{**row,'boot_id':OLD_HOST['boot_id'],'namespace':OLD_HOST['pid_namespace']}
               for row in previous['machine_budget']['registered_processes']]
    inventory.extend({'pid':r['registered_pid'],'start_ticks':r['registered_start_ticks'],
        'boot_id':r['registered_boot_id'],'namespace':r['registered_namespace']} for r in roots)
    require(len(inventory)==360 and all(retired_by_kernel_change(row,current) for row in inventory),
        'All354 historical plus6 interrupted root identities required')
    return {'schema':'v41_rev8_host_transition_v1','status':'PASS_RETIRED_KERNEL_TRANSITION',
        'candidate_sha256':CANDIDATE,'old_host_namespace':OLD_HOST,'current_host_namespace':NEW_HOST,
        'historical_protocol':file_record(OLD_ROOT/'comparison_three_hour/comparison_plan.json'),
        'historical_machine_budget_file':previous['machine_budget_file'],
        'historical_machine_budget':previous['machine_budget'],
        'interrupted_authorization':previous['user_extension']['record'],
        'interrupted_deadline_utc':previous['user_extension']['effective_deadline_utc'],
        'original_clock':{key:previous['machine_budget'][key] for key in CLOCK_KEYS},
        'historical_registered_identities':inventory,'historical_identity_count':360,
        'retirement_basis':'proved kernel shutdown and distinct exact new boot; no old numeric PID signalling',
        'current_host_registered_processes':[],
        'evidence_files':[{'path':str((OLD_ROOT/relative).resolve()),'sha256':digest} for relative,digest in sorted(PINS.items())],
        'fits':0,'api_calls':0,'signals':0,'launches':0,'evaluations':0,
        'external_labels_or_prediction_contents_read':False,'frozen_artifacts_modified':False,
        'old_series_completed':False,'new_wave_authorized_by_this_supplement':False}

def validate_transition(item,current):
    require(item==expected_transition(current),'Host transition supplement differs from exact historical/current evidence')
    return item

def expected_machine_budget(transition_path,current):
    path=Path(transition_path).resolve()
    require(path==NEW_ROOT/'host_transition_001.json','Only declared transition supplement allowed')
    value=validate_transition(read(path),current)
    return {'schema':'v41_rev8_machine_readiness_v1',**value['original_clock'],
        'host_namespace':current,'historical_host_namespace':OLD_HOST,
        'historical_machine_budget_file':value['historical_machine_budget_file'],
        'historical_registered_identities':value['historical_registered_identities'],
        'registered_processes':[], 'host_transition':file_record(path),
        'prerequisite_files':value['evidence_files'],
        'scope':'New host prerequisites; original clock and historical retired-kernel identities remain explicit',
        'new_wave_authorized_by_this_readiness':False}

def validate_machine_budget(item,current):
    require(item==expected_machine_budget(item['host_transition']['path'],current),
        'Current machine prerequisites or preserved history differ')
    return item
