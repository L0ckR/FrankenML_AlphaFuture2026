"""Read-only independent actual-execution metadata review; no model or API calls."""
from pathlib import Path
import copy
import datetime
import hashlib
import json
import os
import zipfile
import numpy as np

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / 'validation/bounded_repair_001/actual_feature_contract_001'
EXPECTED = 'ee64e493c9cc00bfccb29ca74badca07e2d0ecbbf604361b796bde42dfab5b0d'
HOST = {'boot_id': '33efb4b9-4597-4cf8-b652-56cc149cdcc8', 'namespace': 'pid:[4026532218]'}


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def pin(path): return {'path': str(Path(path).resolve()), 'sha256': sha(path)}
def read(path): return json.loads(Path(path).read_text())
def checked(record):
    path = Path(record['path']); assert sha(path) == record['sha256'], 'Bound input changed: ' + str(path)
    return path
def array_sha(values): return hashlib.sha256(np.asarray(values, dtype='<i8').tobytes()).hexdigest()
def current():
    return {'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            'namespace': os.readlink('/proc/self/ns/pid')}
def observed_identity(expected):
    path = Path('/proc') / str(expected['pid'])
    try:
        raw = (path / 'stat').read_text(); values = raw[raw.rfind(')') + 2:].split()
        return {'pid': expected['pid'], 'start_ticks': values[19], 'state': values[0], **current(),
                'process_namespace': os.readlink(path / 'ns/pid')}
    except (FileNotFoundError, ProcessLookupError): return None


def main():
    assert current() == HOST
    plan = read(OUT / 'plan.json'); summary = read(OUT / 'summary.json'); retired = read(OUT / 'process_retired.json')
    assert plan['candidate_sha256'] == summary['candidate_sha256'] == retired['candidate_sha256'] == EXPECTED
    assert plan['schema'] == 'v41_rev16_atomic_execution_plan_v1' and summary['status'] == retired['status'] == 'PASS'
    assert summary['failure'] is None and summary['api_calls'] == 0 and summary['external_data_read'] is False
    assert retired['source_summary'] == pin(OUT / 'summary.json') and retired['summary_sha256'] == sha(OUT / 'summary.json')
    assert retired['remaining'] == [] and retired['no_owned_validation_workers_remaining'] is True
    assert summary['physical_worker_fits'] == 6 and summary['full_refit_workers'] == 2
    assert summary['temporal_windows'] == 2 and summary['primary_cases'] == 2
    assert summary['wall_seconds'] < plan['suite_hard_seconds'] == 600
    for key, value in {'cpu_pool': [15], 'threads': 1, 'nice': 19, 'worker_address_space_mib': 8192,
                       'sampled_aggregate_rss_limit_mib': 8192, 'worker_model_seconds': 150,
                       'worker_hard_seconds': 180, 'api_calls': 0, 'external_data_read': False}.items():
        assert plan[key] == value
    callplan = read(checked(plan['bounded_call_plan']))
    assert callplan['candidate_archive'] == plan['candidate_archive']
    assert plan['fixed_deadline_utc'] == callplan['fixed_deadline_utc'] == '2026-10-25T22:25:01.380106+00:00'
    assert callplan['clock_extended'] is False and callplan['new_full_wave_authorized'] is False
    archive = checked(plan['candidate_archive'])
    with zipfile.ZipFile(archive) as z:
        assert len(z.namelist()) == len(set(z.namelist())) == 58
        inventory = {n: hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}
    assert inventory == plan['source_sha256'] == summary['source_sha256']
    for key in ['script', 'live_contract', 'independent_live_review']: checked(plan[key])
    assert read(checked(plan['independent_live_review']))['status'] == 'PASS'
    sources = [checked(p) for p in plan['source_inputs']]
    historical_reg = read(sources[0]); historical_class = read(sources[4])
    for source in [historical_reg, historical_class]:
        for key in ['train', 'dictionary', 'split']: checked(source[key])
    accepted = {task: read(checked(rec)) for task, rec in plan['accepted_candidates'].items()}
    live_rows = [read(checked(r)) for r in plan['accepted_live_receipts']]
    assert len(live_rows) == 2
    for task in ['regression', 'classification']:
        row = next(r for r in live_rows if r['case'].startswith(task))
        assert row['accepted'] == [accepted[task]] and row['passed'] is True
        assert row['citations_bound'] is True and row['raw_rejections'] == 0
        assert row['no_pending_duplicates'] is True and row['no_measured_duplicates'] is True
    assert accepted['regression']['proposal_parent_diff']['changes'][0]['path'] == 'cleaning'
    assert len(accepted['regression']['proposal_parent_diff']['changes']) == 1
    assert accepted['regression']['cleaning']['method'] == 'iqr'
    assert accepted['regression']['cleaning']['action'] == 'downweight'
    assert accepted['regression']['features']['temporal_history'].get('include_target_trend', False) is False
    assert {c['path'] for c in accepted['classification']['proposal_parent_diff']['changes']} == {
        'features.fitted_transforms.groups', 'features.fitted_transforms.numeric'}
    fixtures = plan['fixtures']; assert len(fixtures) == 6
    names = ['regression_temporal_01', 'regression_temporal_02', 'regression_primary',
             'regression_full_refit', 'classification_primary', 'classification_full_refit']
    assert [f['name'] for f in fixtures] == names
    rows = []
    for fixture in fixtures:
        task, name, full = fixture['task'], fixture['name'], fixture['refit']; cell = OUT / name
        checked(fixture['input'])  # Hash only; no pickle/data or model deserialization.
        check = read(cell / 'check.json'); result = read(checked(check['result'])); request = read(checked(check['request']))
        assert check == next(r for r in summary['cases'] if r['name'] == name)
        assert check['status'] == 'PASS' and check['returncode'] == 0
        assert check['fit_completed'] and check['reload_prediction_equal'] and check['finite_predictions']
        assert check['full_refit_complete'] is full
        assert result['actual_training_rows'] == fixture['training_rows']
        assert result['actual_validation_rows'] == fixture['validation_rows']
        assert all(result['isolation'][k] for k in ['sandboxed', 'filesystem_isolated', 'network_isolated'])
        assert check['wall_seconds'] < 180 and check['fit_seconds'] >= 0
        assert request['package_root'] == str(OUT / 'exact_zip')
        assert request['seed'] == 20261028 and request['threads'] == 1 and request['max_seconds'] == 150.
        expected = copy.deepcopy(accepted[task])
        if full:
            primary = next(r for r in summary['cases'] if r['name'] == task + '_primary')
            expected['params']['n_estimators'] = primary['best_iteration']; expected.pop('effective_config')
            assert check['measured_refit_capacity'] == {'parameter': 'n_estimators', 'value': primary['best_iteration']}
            assert result['best_iteration'] == primary['best_iteration']
            assert fixture['validation_rows'] == 0 and fixture['valid_index_sha256'] is None
            assert fixture['train_index_sha256'] == array_sha(np.arange(fixture['training_rows']))
        assert request['candidate'] == expected
        if name.endswith('_primary'):
            prior = historical_reg if task == 'regression' else historical_class
            with np.load(prior['split']['path'], allow_pickle=False) as split:
                assert array_sha(split['train_idx']) == fixture['train_index_sha256']
                assert array_sha(split['valid_idx']) == fixture['valid_index_sha256']
                assert len(split['train_idx']) == fixture['training_rows'] and len(split['valid_idx']) == fixture['validation_rows']
            captured = callplan['inspection_fixtures'][task]
            for key in ['train_index_sha256', 'valid_index_sha256', 'training_rows', 'validation_rows']:
                assert fixture[key] == captured[key]
        if name.startswith('regression_temporal_'):
            historical = next(f for f in historical_reg['folds'] if f['fold_id'] == fixture['fold_id'])
            assert fixture['split_hash'] == historical['split_hash']
            assert fixture['training_rows'] == historical['n_train'] and fixture['validation_rows'] == historical['n_valid']
            assert historical['kind'] == 'temporal_expanding'
            assert historical['details']['train_time_max'] < historical['details']['valid_time_min']
        if task == 'regression':
            history = check['history_support']; cleaning = check['training_cleaning']
            assert history['validation_labels_used'] is False and history['query_rows_used'] is False
            assert history['recomputed_for_each_fit'] is True and history['training_rows'] == fixture['training_rows']
            assert cleaning['scope'] == 'supplied_training_rows_only' and cleaning['input_rows'] == fixture['training_rows']
            assert cleaning['detector_uses_target'] is False and cleaning['validation_or_test_rows_filtered'] is False
        checked(check['saved_model'])  # Hash only; reload checks were performed by the actual suite.
        start = read(cell / 'process_started.json'); retirement = read(cell / 'process_retired.json')
        assert start['identity'] in retirement['identities'] and retirement['remaining'] == [] and retirement['returncode'] == 0
        rows.append({'name': name, 'status': 'PASS', 'score': check.get('score'), 'best_iteration': check['best_iteration'],
            'fit_seconds': check['fit_seconds'], 'worker_elapsed_seconds': check['worker_elapsed_seconds'],
            'wall_seconds': check['wall_seconds'], 'refit': full, 'check': pin(cell / 'check.json'),
            'request_matches_fresh_accepted_recipe_or_exact_primary_capacity_refit': True,
            'recorded_reload_prediction_equal': True, 'new_independent_reload_performed': False})
    assert len(retired['identities']) == len(summary['workers']) + 1
    assert retired['identities'] == [summary['actor'], *summary['workers']]
    identity_reviews = []
    for expected in retired['identities']:
        assert {k: expected[k] for k in ['boot_id', 'namespace']} == HOST
        actual = observed_identity(expected)
        same = actual is not None and all(str(actual[k]) == str(expected[k]) for k in ['pid', 'start_ticks', 'boot_id', 'namespace'])
        assert not same
        identity_reviews.append({'registered': expected, 'observation': actual, 'same_identity_present': False})
    quality = summary['quality_diagnostics']; pairs = quality['pairs']
    assert len(pairs) == 2
    all_window = all(p['candidate_rmse'] <= p['historical_anchor_rmse'] + 1e-12 for p in pairs)
    assert quality['all_window_nonworse_predicate'] is all_window and all_window is False
    assert quality['selection_guard_modified'] is False
    report = {'schema': 'v41_rev16_independent_actual_training_metadata_review_v1', 'status': 'PASS',
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'candidate_sha256': EXPECTED,
        'plan': pin(OUT / 'plan.json'), 'summary': pin(OUT / 'summary.json'), 'retirement': pin(OUT / 'process_retired.json'),
        'review_script': pin(__file__), 'cases': rows, 'identity_reviews': identity_reviews,
        'actual_physical_worker_fits_reviewed': 6, 'full_refits_reviewed': 2, 'recorded_exact_reloads_reviewed': 6,
        'wall_seconds': summary['wall_seconds'], 'temporal_quality': quality,
        'regression_fresh_idea': 'IQR TRAIN-only downweight cleaning; inherited temporal history. Target-trend failure was offline replay only, not a fresh trained proposal.',
        'classification_fresh_idea': 'Add quantile_normal dload/dmean and proto group mean/count sload/smean; preserve inherited sload/smean quantile transforms.',
        'all_window_nonworse': all_window, 'promotion_allowed_for_regression_idea': False,
        'api_calls': 0, 'fits': 0, 'model_loads': 0, 'prediction_contents_read': False, 'outer_data_read': False,
        'scope': 'Independent read-only reconciliation of actual request/result/check metadata, hashes, split indices, preserved guards, refit capacity and live host retirement. Producer performed model reloads; this review does not rerun them or claim outer quality.'}
    target = BASE / 'validation/independent_actual_training_metadata_review_001.json'
    with target.open('x') as stream: json.dump(report, stream, ensure_ascii=False, indent=2); stream.write('\n')
    print(json.dumps(pin(target)))


if __name__ == '__main__': main()
