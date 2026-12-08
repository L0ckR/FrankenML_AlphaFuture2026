"""Read-only same-host retirement bridge after the canceled rev17 wave.

Keep the two previous kernel inventories and clocks intact. The completed
rev17 bounded checks and canceled wave are retained as historical identities,
and every identity from the present kernel is checked again without signals.
This module cannot authorize a new wave or extend its clock.
"""
from __future__ import annotations
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT / 'experiments/v41_rev12_three_hour_20261025'
PARENT_HELPER = ROOT / 'scripts/v41_rev12_host_transition.py'
PARENT_HELPER_SHA = 'cbe8b3c78f4d086577a529d121804c271c8b68980cfb1e9b7f8cf252a3347e91'
import hashlib
if hashlib.sha256(PARENT_HELPER.read_bytes()).hexdigest() != PARENT_HELPER_SHA:
    raise ValueError('Pinned historical host adapter changed')
_spec = importlib.util.spec_from_file_location('_rev13_previous_host', PARENT_HELPER)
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
    str(PREVIOUS / 'comparison_three_hour/comparison_plan.json'): '1b03656e0c179f9ce1a014f7162b92a8ce0598ab15450bddfc5ffb6df52d114c',
    str(PREVIOUS / 'machine_readiness_final.json'): 'ec5623df65146bf1cacaa90bb9fe871791d4b38b36ed2db279e25f6146131d46',
    str(PREVIOUS / 'independent_cancellation_identity_verified_001.json'): '7cb6f52461a651b867ef751711d3ce3d75727cbbd13798da0c8f1797fdb14ca8',
    str(PREVIOUS / 'live_tracing/fail_stop_retired.json'): '58e18f829ee32063c1318453875bcec6cd899bb63a469100d3715d59ce4e8815',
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
        and len(retired['owned_processes']) == 87,
        'Exact rev17 watcher cancellation must remain retired')
    require(independent['status'] == 'PASS_OWNED_RETIREMENT_VERIFIED'
        and independent['protocol_sha256'] == retired['plan_sha256']
        and independent['host'] == {'boot_id': current['boot_id'], 'namespace': current['pid_namespace'],
                                    'pid1_comm': current['pid1_comm']}
        and independent['owned_count'] == 87 and independent['watcher_count'] == 1
        and independent['total_checked'] == len(independent['identity_checks']) == 88
        and independent['all_owned_processes_retired'] is True and independent['watcher_retired'] is True
        and independent['historical_receipts_modified'] is False
        and independent['fits'] == independent['api_calls'] == independent['process_signals'] == 0,
        'All88 canceled identities need independent retirement proof')
    for entry in independent['source_records']:
        path = ROOT / entry['path']
        require(sha(path) == entry['sha256'], 'Independent cancellation source changed')
    canceled = [row['identity'] for row in independent['identity_checks']]
    require(all(valid_identity(row, current) for row in canceled)
        and all(row['same_identity_exists'] is False for row in independent['identity_checks']),
        'Canceled identity inventory is not exact')
    owned = [{key: row[key] for key in ('pid', 'start_ticks', 'boot_id', 'namespace')}
             for row in retired['owned_processes']]
    require(len({identity_key(row) for row in owned}) == 87
        and {identity_key(row) for row in owned} <= {identity_key(row) for row in canceled},
        'Independent proof must include every owned worker')
    historical = inherited['historical_registered_identities']
    bounded = inherited['registered_current_host_identities']
    require(historical == prior_transition['historical_registered_identities'] and len(historical) == 506
        and len(bounded) == inherited['retired_current_boot_count'] == 11
        and all(valid_identity(row, current) for row in bounded),
        'Preserve all previous kernel and bounded inventories')
    current_history = bounded + canceled
    require(not any(current_identity_present(row, current) for row in current_history),
        'Previously retired current-host process is still present')
    inventory = historical + current_history
    require(len(inventory) == len({identity_key(row) for row in inventory}) == 605,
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
    return {'schema': 'v41_rev13_host_transition_v1', 'status': 'PASS_CANCELED_SAME_HOST',
        'old_host_namespace': OLD_HOST, 'current_host_namespace': current,
        'historical_protocol': record(PREVIOUS / 'comparison_three_hour/comparison_plan.json'),
        'historical_machine_budget_file': previous['machine_budget_file'],
        'historical_registered_identities': inventory, 'historical_identity_count': 605,
        'historical_host_transition': inherited['new_host_transition'],
        'original_clock': {key: inherited[key] for key in CLOCK_KEYS},
        'last_used_authorization': previous['user_extension']['record'],
        'last_used_deadline_utc': previous['user_extension']['effective_deadline_utc'],
        'evidence_files': [{'path': path, 'sha256': digest} for path, digest in sorted(PINS.items())],
        'prior_bounded_current_host_identities': 11, 'canceled_current_host_identities': 88,
        'no_new_wave_authorization': True, 'fits': 0, 'api_calls': 0, 'constructors': 0, 'signals': 0,
        'scope': '506 previous identities plus11 bounded and88 canceled rev17 identities; current-host identities rechecked without signals.'}
