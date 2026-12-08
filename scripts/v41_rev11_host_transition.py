"""Read-only second host transition after the already completed rev15 stop.

The reboot did not cause the recorded semantic fail-stop. Historical numeric
PIDs are never signalled or relabelled as current processes. A further reboot
invalidates this exact adapter. It creates no authorization or clock extension.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT / 'experiments/v41_rev10_three_hour_20261025'
VALIDATION = ROOT / 'versions/v41_rev16_child_metadata_wire/validation'
FIRST_HOST = {'boot_id':'2e60b163-1e6e-4ab9-8cb2-66b9e2d21961','pid_namespace':'pid:[4026532217]','pid1_comm':'systemd'}
OLD_HOST = {'boot_id':'5d6ef1bb-227e-49c8-9942-695b72d8f3d4','pid_namespace':'pid:[4026532218]','pid1_comm':'systemd'}
NEW_HOST = {'boot_id':'33efb4b9-4597-4cf8-b652-56cc149cdcc8','pid_namespace':'pid:[4026532218]','pid1_comm':'systemd'}
CLOCK_KEYS = ('machine_started_utc','deadline_utc','machine_clock_anchor','manual_phase_completed',
              'manual_wall_seconds','manual_budget_seconds','manual_cleanup_grace_seconds')
PINS = {
    str(PREVIOUS/'comparison_three_hour/comparison_plan.json'): 'e09fca5de082ab6d8a208ef93c0f5ab497e81b7eef1c37bb560fabcc25d6799f',
    str(PREVIOUS/'machine_readiness_final.json'): '0fd61a907b18132554f8e333beee1001713eaabd7822c8eb5cfe8800f410f1a5',
    str(PREVIOUS/'independent_cancellation_identity_verified_001.json'): 'f769abcfd9636db17b66b71380cca075874393b8b1433eb10b4bb83df7fb7473',
    str(PREVIOUS/'live_tracing/fail_stop_retired.json'): '5aa756e2ef2ea41dc340938b6034fde5ea8e66754e4c5377251316e3d7b45a1f',
    str(PREVIOUS/'independent_resumed_host_incarnation_001.json'): 'e2d99421dfa96947d7ab273ccf736acf39ea535f1d693ff294ec7069103b1ca9',
    str(VALIDATION/'resumed_runtime_verification_001.json'): '33fd68067ab2c7a44132a03636b4b445e0c8a429165bf71f9ae03ed4c031572d',
}

def require(value, message):
    if not value: raise ValueError(message)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024**2), b''): h.update(block)
    return h.hexdigest()

def read(path):
    def pairs(items):
        value = {}
        for key, item in items:
            require(key not in value, 'Duplicate metadata key'); value[key] = item
        return value
    return json.loads(Path(path).read_text(), object_pairs_hook=pairs,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Nonfinite metadata')))

def record(path): return {'path':str(Path(path).resolve()), 'sha256':sha(path)}

def check(value):
    require(record(value['path']) == {key:value[key] for key in ('path','sha256')}, 'Pinned metadata changed')
    return Path(value['path'])

def host():
    return {'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            'pid_namespace':os.readlink('/proc/self/ns/pid'), 'pid1_comm':Path('/proc/1/comm').read_text().strip()}

def assert_current(current):
    require(current == NEW_HOST, 'Exact current host required; no automatic resume across another reboot')

def valid_identity(row, expected):
    return (set(row) == {'pid','start_ticks','boot_id','namespace'} and type(row['pid']) is int and row['pid'] > 0
            and str(row['start_ticks']).isdigit() and int(row['start_ticks']) > 0
            and row['boot_id'] == expected['boot_id'] and row['namespace'] == expected['pid_namespace'])

def identity_key(row): return (row['boot_id'],row['namespace'],row['pid'],str(row['start_ticks']))

def current_identity_present(row, current):
    assert_current(current)
    require(valid_identity(row, current), 'Current process identity must bind the current boot and namespace')
    proc = Path('/proc') / str(row['pid'])
    try:
        namespace = os.readlink(proc/'ns/pid')
        stat = (proc/'stat').read_text().rsplit(')',1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return False
    return namespace == row['namespace'] and stat[19] == str(row['start_ticks'])

def historical_evidence(current):
    assert_current(current)
    for path, digest in PINS.items(): require(sha(path) == digest, 'Historical host proof changed')
    previous = read(PREVIOUS/'comparison_three_hour/comparison_plan.json')
    inherited = read(check(previous['machine_budget_file']))
    stopped = read(PREVIOUS/'independent_cancellation_identity_verified_001.json')
    retired = read(PREVIOUS/'live_tracing/fail_stop_retired.json')
    resumed = read(PREVIOUS/'independent_resumed_host_incarnation_001.json')
    runtime = read(VALIDATION/'resumed_runtime_verification_001.json')
    require(previous['host_namespace'] == inherited['host_namespace'] == OLD_HOST
            and inherited == previous['machine_budget'], 'Exact old-host readiness required')
    require(stopped['status'] == 'PASS_RETIRED' and stopped['host_namespace'] == OLD_HOST
            and stopped['owned_identity_count'] == 23 and stopped['watcher_identity_count'] == 1
            and stopped['total_identities_checked'] == len(stopped['checks']) == 24,
            'Historical fail-stop must remain a completed cancellation')
    require(retired['plan_sha256'] == PINS[str(PREVIOUS/'comparison_three_hour/comparison_plan.json')]
            and retired['host_namespace'] == OLD_HOST and retired['remaining'] == []
            and retired['all_owned_processes_retired'] is True
            and len(retired['owned_processes']) == 23, 'Exact owned retirement proof required')
    require(stopped['retirement_record'] == record(PREVIOUS/'live_tracing/fail_stop_retired.json'),
            'Independent retirement must bind exact owner proof')
    check(stopped['watcher_registration'])
    # The pinned watcher record additionally carries its observed state/ppid;
    # retain that raw proof, while process identity uses these exact four keys.
    canceled = [{key:row['identity'][key] for key in ('pid','start_ticks','boot_id','namespace')}
                for row in stopped['checks']]
    require(all(valid_identity(row, OLD_HOST) for row in canceled)
            and all(row['same_incarnation_present'] is False for row in stopped['checks']), 'Canceled identity inventory differs')
    require(resumed['status'] == 'HOST_INCARNATION_CHANGED_HISTORICAL_RETIREMENT_PRESERVED'
            and resumed['previous_host'] == OLD_HOST and resumed['current_host'] == current
            and resumed['historical_cancellation_had_already_completed'] is True
            and resumed['historical_retirement'] == record(PREVIOUS/'independent_cancellation_identity_verified_001.json')
            and resumed['historical_identity_count'] == len(resumed['checks']) == 24
            and {identity_key(row['historical_identity']) for row in resumed['checks']} == {identity_key(row) for row in canceled}
            and all(row['same_host_incarnation_present'] is False for row in resumed['checks']),
            'Independent new-host proof must preserve historical cancellation')
    require(runtime['status'] == 'PASS' and runtime['current_host'] == {
        'boot_id':current['boot_id'],'namespace':current['pid_namespace'],'pid1_comm':current['pid1_comm']}
        and runtime['runtime']['status'] == 'verified' and runtime['runtime']['file_count'] == 24712
        and {key:runtime['runtime'][key] for key in ('path','sha256')} == {key:previous['runtime_seal'][key] for key in ('path','sha256')}
        and runtime['runtime_modified'] is False and runtime['fits'] == runtime['api_calls'] == runtime['constructors'] == 0,
        'Exact current-host full runtime verification required')
    first, old = inherited['historical_registered_identities'], inherited['registered_current_host_identities']
    require(len(first) == 360 and all(valid_identity(row,FIRST_HOST) for row in first)
            and len(old) == 67 and all(valid_identity(row,OLD_HOST) for row in old), 'All historical inventories required')
    inventory = first + old + canceled
    require(len(inventory) == len({identity_key(row) for row in inventory}) == 451, 'Historical identity inventory overlaps or is incomplete')
    for entry in inherited['prerequisite_files']: check(entry)
    for path, digest in previous['dependency_sha256'].items(): require(sha(path)==digest, 'Historical dependency changed')
    for entry in (previous['constructor_reuse'],previous['contracts_file'],previous['preparation'],previous['user_extension']['record']): check(entry)
    require(resumed['last_used_authorization'] == previous['user_extension']['record']
            and resumed['last_fixed_deadline_utc'] == previous['user_extension']['effective_deadline_utc'], 'Historical authorization changed')
    protocol = PREVIOUS/'comparison_three_hour'
    require(not any((protocol/name).exists() for name in ('all_phase_completed.json','evaluation_started.json','evaluation_completed.json','comparison.json')),
            'Canceled predecessor must not be evaluated or completed')
    return previous, inherited, inventory

def expected_transition(current):
    previous, inherited, inventory = historical_evidence(current)
    return {'schema':'v41_rev11_host_transition_v1','status':'PASS_ALREADY_CANCELED_PRIOR_HOST',
        'old_host_namespace':OLD_HOST,'current_host_namespace':current,
        'historical_protocol':record(PREVIOUS/'comparison_three_hour/comparison_plan.json'),
        'historical_machine_budget_file':previous['machine_budget_file'],
        'historical_registered_identities':inventory,'historical_identity_count':451,
        'historical_host_transition':inherited['historical_host_transition'],
        'original_clock':{key:inherited[key] for key in CLOCK_KEYS},
        'last_used_authorization':previous['user_extension']['record'],
        'last_used_deadline_utc':previous['user_extension']['effective_deadline_utc'],
        'evidence_files':[{'path':path,'sha256':digest} for path,digest in sorted(PINS.items())],
        'no_new_wave_authorization':True,'fits':0,'api_calls':0,'constructors':0,'signals':0,
        'scope':'Prior semantic cancellation already completed. Two retired kernel inventories remain historical; only new bounded identities are current.'}
