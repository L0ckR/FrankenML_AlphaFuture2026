"""Read-only split/hash reproduction from training features and internal metadata."""
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'experiments/v37_three_hour_20261024/preparation_002/source/v37'
TASK = ROOT / 'experiments/v37_three_hour_20261024/comparison_three_hour/runs/s20261028/v37/original_regression/task'
RUN = TASK / 'frankenml_runs/20261024T193348_670005cc05e340e195f5ae08e729c500'
CONSTRUCTOR = ROOT / 'experiments/v37_three_hour_20261024/preparation_002/contracts/s20261028/v37/original_regression'
ARCHIVE = ROOT / 'submissions/frankenml_solution_v37_structured_transport_candidate_flat.zip'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def main():
    os.sched_setaffinity(0, {15})
    os.nice(19)
    import numpy as np
    import pandas as pd
    assert digest(ARCHIVE) == '08fde29c40282d601238ac8984ffae0d2b18ecbfba072f4a6b77849cab68488c'
    source_names = ['frankenml_data.py', 'frankenml_validation.py', 'frankenml_engine.py',
                    'frankenml_secondary_budget.py', 'frankenml_worker.py']
    with zipfile.ZipFile(ARCHIVE) as archive:
        assert all(hashlib.sha256(archive.read(n)).hexdigest() == digest(SOURCE / n) for n in source_names)
    sys.path.insert(0, str(SOURCE))
    import frankenml_data as data_module
    import frankenml_validation as validation
    contract = read(CONSTRUCTOR / 'constructor.json')
    split = read(CONSTRUCTOR / 'split.json')
    meta = contract['canonical_metadata']
    dictionary = pd.read_csv(TASK / 'data/data_dictionary.csv', encoding='utf-8-sig',
                             dtype=str, keep_default_na=False)
    schema = data_module._metadata(dictionary)
    category = data_module._CATEGORY_TYPES
    text = data_module._TEXT_TYPES
    dtypes = {n: object for n, row in schema.items()
              if data_module._dtype(row) in category | text and n not in meta['id_columns']}
    train = pd.read_csv(TASK / 'data/train.csv', encoding='utf-8-sig', low_memory=False,
                        dtype=dtypes, converters={n: str for n in meta['id_columns']})
    assert digest(TASK / 'data/train.csv') == split['source_train_sha256']
    X = train.drop(columns=meta['id_columns'] + [meta['target']]).copy()
    for col in X.columns:
        if data_module._dtype(schema.get(col, {})) in category:
            X[col] = X[col].astype('category')
    assert X.shape == (35000, 62)
    tr = np.array(split['train_indices'], dtype=np.int64)
    va = np.array(split['valid_indices'], dtype=np.int64)
    conf = np.array(split['confirmation_indices'], dtype=np.int64)
    ex = np.array(split['excluded_indices'], dtype=np.int64)
    assert np.array_equal(np.sort(np.concatenate([tr, va, conf, ex])), np.arange(len(X)))
    primary_hash = hashlib.sha256(tr.tobytes() + va.tobytes() + conf.tobytes()).hexdigest()
    assert primary_hash == contract['common_split']['engine_split_hash']
    with np.load(RUN / 'split.npz', allow_pickle=False) as live:
        assert np.array_equal(live['train_idx'], tr)
        assert np.array_equal(live['valid_idx'], va)
        assert np.array_equal(live['confirmation_idx'], conf)
    raw_results = (RUN / 'research_results.json').read_bytes()
    results = json.loads(raw_results)
    research = next(r for r in results if r['trial_id'] == 'research_004')
    initial = next(r for r in results if r['trial_id'] == 'research_000')
    features = pd.util.hash_pandas_object(X.iloc[tr], index=False).to_numpy(dtype=np.uint64)
    components = pd.factorize(features, sort=False)[0].astype(np.int64)
    signature = hashlib.sha256(tr.tobytes() + features.tobytes() + components.tobytes()
                               + json.dumps([str(c) for c in X.columns]).encode()).hexdigest()
    assert signature == research['validation_plan']['source_signature']
    times = X['Year_Factor'].to_numpy(dtype=float)
    periods = np.unique(times[tr])
    assert np.array_equal(periods, [1., 2., 3.])
    fold_reports = []
    for index, period in enumerate(periods[-2:]):
        left = np.flatnonzero(times[tr] < period)
        right = np.flatnonzero(times[tr] == period)
        purge = np.isin(components[left], components[right])
        left = left[~purge]
        train_idx, valid_idx = tr[left], tr[right]
        fold_hash = hashlib.sha256(signature.encode() + train_idx.tobytes() + valid_idx.tobytes()).hexdigest()
        assert not np.intersect1d(train_idx, valid_idx).size
        assert not np.intersect1d(np.concatenate([train_idx, valid_idx]), va).size
        assert times[train_idx].max() < times[valid_idx].min()
        assert not np.intersect1d(features[left], features[right]).size
        evaluations = {}
        for side in ('candidate', 'baseline'):
            row = research['evaluations'][side][index]
            evidence_path = RUN / 'research_fits' / row['fit_trial_id'] / 'evidence.json'
            request_path = evidence_path.parent / 'request.json'
            evidence, request = read(evidence_path), read(request_path)
            assert row['split_hash'] == evidence['split_hash'] == fold_hash
            assert row['execution_identity']['split_hash'] == fold_hash
            assert canonical(row['execution_identity']) == row['execution_identity_sha256']
            assert evidence['actual_training_rows'] == evidence['actual_training_target_rows'] == len(train_idx)
            assert evidence['actual_validation_rows'] == evidence['actual_test_rows'] == len(valid_idx)
            assert request['seed'] == row['execution_identity']['seed'] == 20261028
            assert request['threads'] == row['execution_identity']['threads'] == 8
            assert request['max_seconds'] == row['execution_identity']['time_cap_seconds'] == 40.0
            source = {k: v for k, v in evidence.items() if k not in {
                'secondary_source_record_sha256', 'secondary_execution_identity', 'secondary_execution_identity_sha256'}}
            assert canonical(source) == row['source_record_sha256']
            if side == 'baseline':
                previous = initial['evaluations']['baseline'][index]
                assert all(previous[k] == row[k] for k in ('fit_trial_id', 'split_hash',
                    'execution_identity_sha256', 'source_record_sha256', 'score'))
            evaluations[side] = {'fit_trial_id': row['fit_trial_id'], 'cached_fit': row['cached_fit'],
                'split_hash': row['split_hash'], 'source_record_sha256': row['source_record_sha256'],
                'request_sha256': digest(request_path), 'evidence_sha256': digest(evidence_path),
                'input_pickle_retained': (evidence_path.parent / 'input.pkl').exists(),
                'request_has_raw_row_arrays': any(k in request for k in ('train_idx', 'valid_idx', 'train_indices', 'valid_indices'))}
        fold_reports.append({'fold_id': research['evaluations']['candidate'][index]['fold_id'],
            'split_hash': fold_hash, 'n_train': len(train_idx), 'n_valid': len(valid_idx),
            'train_periods': np.unique(times[train_idx]).tolist(),
            'valid_periods': np.unique(times[valid_idx]).tolist(), 'purged_duplicate_or_group_rows': int(purge.sum()),
            'train_global_indices_sha256': hashlib.sha256(train_idx.tobytes()).hexdigest(),
            'valid_global_indices_sha256': hashlib.sha256(valid_idx.tobytes()).hexdigest(),
            'row_and_feature_duplicate_overlap': 0, 'primary_validation_overlap': 0,
            'strict_temporal_order': True, 'evaluations': evaluations})
    folds, secondary_meta = validation.secondary_splits(X, None, 'regression', tr, va,
        contract['split_info'], 20261028, max_folds=2, groups=None, cv=False)
    assert secondary_meta == research['validation_plan']
    assert [r['split_hash'] for r in folds] == [r['split_hash'] for r in fold_reports]
    result = {'status': 'PASS', 'scope': 'Internal supplied-training split/source integrity; not outer quality',
        'archive_sha256': digest(ARCHIVE), 'source_sha256': {n: digest(SOURCE / n) for n in source_names},
        'training_csv_sha256': digest(TASK / 'data/train.csv'),
        'constructor_sha256': digest(CONSTRUCTOR / 'constructor.json'), 'primary_split_sha256': primary_hash,
        'research_results_snapshot_sha256': hashlib.sha256(raw_results).hexdigest(),
        'primary': {'train_rows': len(tr), 'valid_rows': len(va), 'confirmation_rows': len(conf),
            'excluded_rows': len(ex), 'train_periods': np.unique(times[tr]).tolist(),
            'valid_periods': np.unique(times[va]).tolist(), 'global_indices_match_live_split_npz': True},
        'independent_secondary_source_signature': signature, 'folds': fold_reports,
        'warmup_rows': secondary_meta['warmup_or_unvalidated_rows'],
        'source_findings': [
            'No global/local row remapping discrepancy: local component indices map once through train[left/right]; Engine uses global iloc and the same global target indices.',
            'Both sides use the same recreated fold hash, global row counts, seed, threads and 40-second ceiling; cached baseline points exactly to original research_000 evidence.',
            'First fold uses only period 1 (2117 rows), with no possible within-training strictly earlier history; period-2 validation can have warm entities. This is a representation-support mismatch to inspect, not a row leak.',
            'Primary temporal development is periods1..3 to4. The first secondary training set is only 9.60% of primary training; minimum two rows is the only general minimum fold-size guard.',
            'No independent confirmation exists for regression; primary training/validation are retained because allocating period4 to confirmation would lose too much training history.'
        ],
        'limitations': [
            'Worker request.json does not contain raw row arrays, and input.pkl is deleted after execution. Exact array transport cannot be independently replayed from retained bytes; proof here combines deterministic exact-source regeneration, matching fold hashes, worker row counts and bound evidence.',
            'Duplicate checks cover exact full-feature duplicates, not latent building identity; repeated buildings across periods are intentional historical predictors, not explicit split groups.',
            'No model fitting, API calls, external labels, test predictions or external comparisons were used.'
        ],
        'source_references': {
            'global_mapping_and_fold_hash': 'frankenml_validation.py:136,152,163,206,210',
            'temporal_windows_and_warmup': 'frankenml_validation.py:231,235,239,317',
            'global_feature_and_target_alignment': 'frankenml_engine.py:379,384,450,523',
            'paired_execution': 'frankenml_engine.py:1886,1933,1955,1961',
            'cached_source_identity': 'frankenml_secondary_budget.py:153,184,194',
            'worker_uses_engine_frames': 'frankenml_worker.py:36,48'}}
    output = Path(__file__).with_name('split_integrity_review.json')
    with output.open('x') as stream: json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps({'status': result['status'], 'output': str(output), 'sha256': digest(output),
                      'fold_rows': [[r['n_train'], r['n_valid']] for r in fold_reports]}))


if __name__ == '__main__': main()
