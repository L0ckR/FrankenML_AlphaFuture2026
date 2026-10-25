"""Seal fresh exact-archive temporal checks and actual process retirement."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'versions/v41_rev8_temporal_admission/validation'
ARCHIVE = ROOT / 'submissions/frankenml_solution_v41_rev8_temporal_admission_candidate_flat.zip'
SHA = 'cd505d5f49312aecacb42e94b33d4a73ddede34839b9289425aaa90b66cfa197'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pin(p): return {'path': str(Path(p).resolve()), 'sha256': sha(p)}
def load(p): return json.loads(Path(p).read_text())
def write(p, value):
    with Path(p).open('x') as f: json.dump(value, f, indent=2, allow_nan=False); f.write('\n')

assert sha(ARCHIVE) == SHA
with zipfile.ZipFile(ARCHIVE) as z:
    inventory = {name: hashlib.sha256(z.read(name)).hexdigest() for name in z.namelist()}
assert len(inventory) == 57
names = ('valid_lag_exactzip_001', 'matched_history_exactzip_001', 'wholeblend_exactzip_001')
paths = [BASE / name / 'summary.json' for name in names]
summaries = [load(p) for p in paths]
for summary, count in zip(summaries, (9, 9, 7)):
    assert summary['status'] == 'PASS' and len(summary['cases']) == count
    assert summary['archive_sha256'] == SHA and summary['source_sha256'] == inventory
    assert summary['api_calls'] == 0 and summary['external_data_read'] is False
    assert all(case['status'] == 'PASS' and case['fit_completed'] and case['reload_prediction_equal']
               and case['finite_predictions'] for case in summary['cases'])
    assert summary['unchanged_gate_diagnostics']['strict_original_policy_unchanged'] is True
    for case in summary['cases']:
        if case['name'].startswith('refit_'): assert case['full_refit_complete']
assert [s['physical_base_fits'] for s in summaries] == [9, 9, 15]
assert summaries[0]['graph_candidate_materialized'] is False
assert summaries[0]['base_recipe_materialized_by_production_graph'] is True

reproduced = []
for index, old_name in ((1, 'materialized_exactzip_001'), (2, 'wholeblend_exactzip_001')):
    old_path = ROOT / 'versions/v41_semantic_admission/validation/rev4_actual_001' / old_name / 'summary.json'
    previous = load(old_path)
    assert previous['archive_sha256'] == 'd7a6f26a5778494d8f59d1f7c20ba84483d2ee57e7fd4561962ea1b31c7595c4'
    old_cases = {case['name']: case for case in previous['cases']}
    for case in summaries[index]['cases']:
        prior = old_cases[case['name']]
        assert case.get('rmse') == prior.get('rmse')
        assert case['prediction_sha256'] == prior['prediction_sha256']
    reproduced.append({'new_summary': pin(paths[index]), 'prior_summary': pin(old_path),
        'all_case_prediction_hashes_identical': True, 'all_internal_rmse_identical': True})

boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
namespace = os.readlink('/proc/self/ns/pid')
assert boot == '2e60b163-1e6e-4ab9-8cb2-66b9e2d21961' and namespace == 'pid:[4026532217]'
assert Path('/proc/1/comm').read_text().strip() == 'systemd'
identities, observations = [], []
for summary in summaries:
    identities += [summary['actor'], *summary['workers']]
for identity in identities:
    assert identity['boot_id'] == boot and identity['pid_namespace'] == namespace
    assert not Path('/proc', str(identity['pid'])).exists(), identity
    observations.append({'expected': identity, 'status': 'absent', 'observed': None})
assert len(identities) == 28
retired = {'schema': 'v41_rev8_actual_validation_retirement_v1', 'status': 'PASS',
    'candidate_sha256': SHA, 'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'identities': identities, 'observations': observations, 'remaining': [],
    'no_owned_validation_workers_remaining': True, 'all_owned_validation_workers_retired': True,
    'original_task_processes_modified': False, 'source_summaries': [pin(p) for p in paths]}
write(BASE / 'process_retired.json', retired)

unit_log = BASE / 'unit_exactzip_001.log'
prior_log = BASE / 'prior_admission_tests_exactzip_001.log'
assert 'Ran 10 tests' in unit_log.read_text() and '\nOK\n' in unit_log.read_text()
assert 'Ran 22 tests' in prior_log.read_text() and '\nOK\n' in prior_log.read_text()
result = {'schema': 'v41_rev8_temporal_admission_actual_summary_v1', 'status': 'PASS',
    'candidate_sha256': SHA, 'source_sha256': inventory, 'archive': pin(ARCHIVE),
    'physical_base_fits': 33, 'successful_fit_workers': 25,
    'full_refit_workers': 7, 'base_models_in_full_refits': 9,
    'exact_archive_unit_checks': 32, 'api_calls': 0, 'external_data_read': False,
    'captured_invalid_recipe_rejected_before_worker': True,
    'valid_lag_two_windows_primary_and_full_refit_reload': True,
    'all_owned_validation_workers_retired': True,
    'source_summaries': [pin(p) for p in paths], 'process_retired': pin(BASE / 'process_retired.json'),
    'unchanged_controls': reproduced,
    'metrics': {name: summary['metrics_raw_rmse'] for name, summary in zip(names, summaries)},
    'unchanged_quality_gate_results': {name: summary['unchanged_gate_diagnostics']['candidate_secondary_confirmed']
                                     for name, summary in zip(names, summaries)},
    'wall_seconds_sum_sequential_suites': sum(s['wall_seconds'] for s in summaries),
    'requested_raw_rmse_target': .30, 'external_goal_assessment': 'not_assessed',
    'quality_scope': 'TRAIN-only previously exposed development diagnostics. Valid lag was manually predeclared from schema, not a freely selected LLM recipe; no causal improvement or external quality is established. Full TRAIN refits include internal validation rows as training and are not separately scored for selection.',
    'limits': ['Data-free structural contradictions are rejected early; numeric lag dtype, column existence and usable times still require actual training-frame checks.',
               'No fresh classification/Gaussian fitting in this temporal fix scope; no old exact-ZIP receipts were relabeled.'],
    'evidence_files': [pin(p) for p in [ARCHIVE, *paths, BASE / 'process_retired.json',
        BASE / 'pre_fit_retirement_001.json', unit_log, prior_log, Path(__file__)]]}
write(BASE / 'actual_summary.json', result)
print(json.dumps({'status': 'PASS', 'summary': pin(BASE / 'actual_summary.json'),
                  'retirement': pin(BASE / 'process_retired.json'), 'physical_fits': 33, 'full_refits': 7}))
