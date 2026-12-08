"""Read-only same-host retirement bridge after the canceled rev16 wave.

Keep the two previous kernel inventories and clocks intact. The completed
rev16 bounded checks and canceled wave are retained as historical identities,
and every identity from the present kernel is checked again without signals.
This module cannot authorize a new wave or extend its clock.
"""
from __future__ import annotations
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT / 'experiments/v41_rev11_three_hour_20261025'
PARENT_HELPER = ROOT / 'scripts/v41_rev11_host_transition.py'
PARENT_HELPER_SHA = 'cdce882d69f272380df9180b0c9818ad5c9d7e1e7f8dccca4c64d6d19bd7c86b'
import hashlib
if hashlib.sha256(PARENT_HELPER.read_bytes()).hexdigest() != PARENT_HELPER_SHA:
    raise ValueError('Pinned historical host adapter changed')
_spec = importlib.util.spec_from_file_location('_rev12_previous_host', PARENT_HELPER)
_prior = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_prior)
require, sha, read, record, check = _prior.require, _prior.sha, _prior.read, _prior.record, _prior.check
host, valid_identity, identity_key = _prior.host, _prior.valid_identity, _prior.identity_key
current_identity_present, assert_current = _prior.current_identity_present, _prior.assert_current
FIRST_HOST, OLD_HOST, NEW_HOST = _prior.FIRST_HOST, _prior.NEW_HOST, _prior.NEW_HOST
CLOCK_KEYS = _prior.CLOCK_KEYS
PINS = {
    **_prior.PINS,
    str(PARENT_HELPER): PARENT_HELPER_SHA,
    str(PREVIOUS / 'comparison_three_hour/comparison_plan.json'): 'a65e6cde5f1a0845ec72dfa77eb8d86de549d777b008e61e11cd7e64f8609d01',
    str(PREVIOUS / 'machine_readiness_final.json'): 'efeb977d5dbc01ea9ed4081354372ac84d41804aea2d9fa3b4c6ed8ef781c5ac',
    str(PREVIOUS / 'independent_cancellation_identity_verified_001.json'): '63423bfe3e2563d9f89b34b39d552969ee7106cd48a2bd50a45ae571079686fb',
    str(PREVIOUS / 'live_tracing/fail_stop_retired.json'): '95bc08e19b3343b90dce8e5600c92b950962a026bb8d396eb25f08a94623e20a',
}


def historical_evidence(current):
    assert_current(current)
    for path, digest in PINS.items():
        require(sha(path) == digest, 'Historical host proof changed')
    prior_transition = _prior.expected_transition(current)
    previous = read(PREVIOUS / 'comparison_three_hour/comparison_plan.json')
    inherited = read(check(previous['machine_budget_file']))
    retired = read(PREVIOUS / 'live_tracing/fail_stop_retired.json')
    independent = read(PREVIOUS / 'independent_cancellation_identity_verified_001.json')
    require(previous['host_namespace'] == inherited['host_namespace'] == current
        and previous['machine_budget'] == inherited
        and inherited['new_host_transition'] == prior_transition,
        'Exact same-host readiness and historical transition required')
    for path, digest in previous['dependency_sha256'].items():
        require(sha(path) == digest, 'Historical dependency changed')
    for entry in inherited['prerequisite_files']:
        check(entry)
    for entry in (previous['constructor_reuse'], previous['contracts_file'], previous['preparation'],
                  previous['user_extension']['record']):
        check(entry)
    require(retired['plan_sha256'] == PINS[str(PREVIOUS / 'comparison_three_hour/comparison_plan.json')]
        and retired['host_namespace'] == current and retired['remaining'] == []
        and retired['all_owned_processes_retired'] is True
        and retired['receipts_modified'] is False and retired['external_data_read'] is False
        and len(retired['owned_processes']) == 42,
        'Exact rev16 watcher cancellation must remain retired')
    require(independent['status'] == 'PASS_OWNED_RETIREMENT_VERIFIED'
        and independent['protocol_sha256'] == retired['plan_sha256']
        and independent['host'] == {'boot_id': current['boot_id'], 'namespace': current['pid_namespace'],
                                    'pid1_comm': current['pid1_comm']}
        and independent['owned_count'] == 42 and independent['watcher_count'] == 1
        and independent['total_checked'] == len(independent['identity_checks']) == 43
        and independent['all_owned_processes_retired'] is True and independent['watcher_retired'] is True
        and independent['historical_receipts_modified'] is False
        and independent['fits'] == independent['api_calls'] == independent['process_signals'] == 0,
        'All43 canceled identities need independent retirement proof')
    for entry in independent['source_records']:
        path = ROOT / entry['path']
        require(sha(path) == entry['sha256'], 'Independent cancellation source changed')
    canceled = [row['identity'] for row in independent['identity_checks']]
    require(all(valid_identity(row, current) for row in canceled)
        and all(row['same_identity_exists'] is False for row in independent['identity_checks']),
        'Canceled identity inventory is not exact')
    owned = [{key: row[key] for key in ('pid', 'start_ticks', 'boot_id', 'namespace')}
             for row in retired['owned_processes']]
    require(len({identity_key(row) for row in owned}) == 42
        and {identity_key(row) for row in owned} <= {identity_key(row) for row in canceled},
        'Independent proof must include every owned worker')
    historical = inherited['historical_registered_identities']
    bounded = inherited['registered_current_host_identities']
    require(historical == prior_transition['historical_registered_identities'] and len(historical) == 451
        and len(bounded) == inherited['retired_current_boot_count'] == 12
        and all(valid_identity(row, current) for row in bounded),
        'Preserve all previous kernel and bounded inventories')
    current_history = bounded + canceled
    require(not any(current_identity_present(row, current) for row in current_history),
        'Previously retired current-host process is still present')
    inventory = historical + current_history
    require(len(inventory) == len({identity_key(row) for row in inventory}) == 506,
        'Historical/current retirement inventories overlap or are incomplete')
    require({key: inherited[key] for key in CLOCK_KEYS} == prior_transition['original_clock'],
        'Original clocks changed')
    protocol = PREVIOUS / 'comparison_three_hour'
    require(not any((protocol / name).exists() for name in ('all_phase_completed.json', 'evaluation_started.json',
                    'evaluation_completed.json', 'comparison.json')),
        'Canceled predecessor must not be evaluated or completed')
    return previous, inherited, inventory


def expected_transition(current):
    previous, inherited, inventory = historical_evidence(current)
    return {'schema': 'v41_rev12_host_transition_v1', 'status': 'PASS_CANCELED_SAME_HOST',
        'old_host_namespace': OLD_HOST, 'current_host_namespace': current,
        'historical_protocol': record(PREVIOUS / 'comparison_three_hour/comparison_plan.json'),
        'historical_machine_budget_file': previous['machine_budget_file'],
        'historical_registered_identities': inventory, 'historical_identity_count': 506,
        'historical_host_transition': inherited['new_host_transition'],
        'original_clock': {key: inherited[key] for key in CLOCK_KEYS},
        'last_used_authorization': previous['user_extension']['record'],
        'last_used_deadline_utc': previous['user_extension']['effective_deadline_utc'],
        'evidence_files': [{'path': path, 'sha256': digest} for path, digest in sorted(PINS.items())],
        'prior_bounded_current_host_identities': 12, 'canceled_current_host_identities': 43,
        'no_new_wave_authorization': True, 'fits': 0, 'api_calls': 0, 'constructors': 0, 'signals': 0,
        'scope': '451 retired identities from previous kernels plus12 bounded and43 canceled rev16 identities; current-host identities rechecked without signals.'}
