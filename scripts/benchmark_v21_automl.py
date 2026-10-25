#!/usr/bin/env python3
"""Isolated, fixed-split FLAML/LightAutoML controls; never evaluates outer labels.

The supervisor seals a request, owns a process-group deadline, and retains failed
runs. The child reads only task inputs and an explicitly supplied train-side
split JSON. No library may select another validation split during search.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import pickle
import signal
import subprocess
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[1]
VERSIONS = {'flaml': ('FLAML', '2.3.6'), 'lightautoml': ('lightautoml', '0.4.2')}
ESTIMATORS = {'flaml': ['lgbm', 'xgboost', 'rf', 'extra_tree', 'catboost'],
              'lightautoml': ['lgb', 'lgb_tuned', 'cb', 'cb_tuned']}
INPUT_FILES = ('metadata.json', 'task.md', 'data/train.csv', 'data/test.csv',
               'data/data_dictionary.csv', 'data/sample_submission.csv')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_new(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def _integer(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(name + ' must be an integer within the supported bounds')
    return value


def validate_request(raw):
    allowed = {'backend', 'case_directory', 'split_path', 'split_sha256', 'input_sha256',
               'seconds', 'threads', 'seed', 'memory_mb', 'cpus', 'deps_path',
               'estimators', 'require_full_refit', 'adapter_sha256', 'max_trials'}
    allowed.update({'shared_loader_archive', 'shared_loader_archive_sha256',
                    'input_contract_path', 'input_contract_sha256'})
    if not isinstance(raw, dict) or set(raw) - allowed:
        raise ValueError('Unknown benchmark request controls')
    result = dict(raw)
    if raw.get('backend') not in VERSIONS:
        raise ValueError('backend must be flaml or lightautoml')
    for key in ('case_directory', 'split_path', 'split_sha256'):
        if not isinstance(raw.get(key), str) or not raw[key]:
            raise ValueError('Missing ' + key)
    if not isinstance(raw.get('input_sha256'), dict) or set(raw['input_sha256']) != set(INPUT_FILES):
        raise ValueError('input_sha256 must seal exactly the supported task input files')
    for value in [raw['split_sha256'], *raw['input_sha256'].values()]:
        if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('Expected lowercase SHA256 digests')
    result['seconds'] = _integer(raw.get('seconds'), 2, 43200, 'seconds')
    result['threads'] = _integer(raw.get('threads'), 1, 8, 'threads')
    result['seed'] = _integer(raw.get('seed'), 0, 2**32 - 1, 'seed')
    result['memory_mb'] = _integer(raw.get('memory_mb', 26624), 512, 131072, 'memory_mb')
    result['max_trials'] = _integer(raw.get('max_trials', 1000), 1, 10000, 'max_trials')
    if raw['backend'] == 'flaml' and result['max_trials'] < 2:
        raise ValueError('FLAML needs at least two search iterations to produce the selected-recipe training log')
    result['require_full_refit'] = raw.get('require_full_refit', False)
    if type(result['require_full_refit']) is not bool:
        raise ValueError('require_full_refit must be Boolean')
    estimators = raw.get('estimators', ESTIMATORS[raw['backend']])
    if (not isinstance(estimators, list) or not estimators
            or any(type(x) is not str for x in estimators)
            or len(set(estimators)) != len(estimators)
            or set(estimators) - set(ESTIMATORS[raw['backend']])):
        raise ValueError('Unsupported estimator list; no automatic/NN/pretrained route')
    result['estimators'] = list(estimators)
    result['case_directory'] = str(Path(result['case_directory']).resolve())
    result['split_path'] = str(Path(result['split_path']).resolve())
    result['deps_path'] = str(Path(raw.get('deps_path', ROOT / '.local_setup/v21_deps')).resolve())
    shared = ('shared_loader_archive', 'shared_loader_archive_sha256', 'input_contract_path', 'input_contract_sha256')
    if any(key in raw for key in shared):
        if not all(isinstance(raw.get(key), str) and raw[key] for key in shared):
            raise ValueError('All pinned shared-loader archive/contract fields are required together')
        for key in ('shared_loader_archive_sha256', 'input_contract_sha256'):
            if len(raw[key]) != 64 or any(c not in '0123456789abcdef' for c in raw[key]):
                raise ValueError('Shared loader identities must be lowercase SHA256 digests')
        for key in ('shared_loader_archive', 'input_contract_path'):
            result[key] = str(Path(raw[key]).resolve())
    if raw.get('adapter_sha256') is not None and raw['adapter_sha256'] != sha(__file__):
        raise ValueError('Adapter differs from the frozen request')
    if 'cpus' in raw:
        if (not isinstance(raw['cpus'], list) or not raw['cpus']
                or any(type(x) is not int or x < 0 for x in raw['cpus'])
                or len(set(raw['cpus'])) != len(raw['cpus']) or len(raw['cpus']) < result['threads']):
            raise ValueError('cpus must be distinct CPU indices covering requested threads')
    return result


def verify_seals(request):
    case = Path(request['case_directory'])
    for relative, digest in request['input_sha256'].items():
        path = case / relative
        if path.resolve().is_relative_to(case) is False or sha(path) != digest:
            raise ValueError('Task input hash mismatch: ' + relative)
    if sha(request['split_path']) != request['split_sha256']:
        raise ValueError('Train-side split hash mismatch')
    if request.get('input_contract_path'):
        shared_contract(request)


def shared_contract(request):
    """Validate a locally prepared, trusted matrix bundle before unpickling it."""
    path = Path(request['input_contract_path'])
    if sha(path) != request['input_contract_sha256']:
        raise ValueError('Shared input contract hash mismatch')
    contract = read_json(path)
    if not isinstance(contract, dict) or contract.get('schema_version') != 1:
        raise ValueError('Unsupported shared loader contract')
    if (sha(request['shared_loader_archive']) != request['shared_loader_archive_sha256']
            or contract.get('source_archive_sha256') != request['shared_loader_archive_sha256']):
        raise ValueError('Shared loader archive identity mismatch')
    if contract.get('source_input_sha256') != request['input_sha256']:
        raise ValueError('Shared loader contract is not bound to these exact raw inputs')
    if contract.get('split_sha256') != request['split_sha256']:
        raise ValueError('Shared loader contract is not bound to this exact primary/confirmation split')
    if contract.get('outer_labels_read') is not False or contract.get('models_fitted') != 0 or contract.get('provider_calls') != 0:
        raise ValueError('Unexpected evidence scope in shared loader preparation')
    helper = Path(__file__).with_name('prepare_v21_comparison_inputs.py')
    if contract.get('preparer_sha256') != sha(helper):
        raise ValueError('Shared input preparer implementation changed after preparation')
    bundle = contract.get('matrix_bundle', {})
    bundle_path = Path(bundle.get('path', ''))
    if (bundle.get('format') != 'trusted_local_pandas_numpy_pickle_protocol5'
            or bundle_path.resolve().parent != path.resolve().parent
            or sha(bundle_path) != bundle.get('sha256')):
        raise ValueError('Trusted shared matrix bundle location or hash mismatch')
    return contract


def load_shared_inputs(request):
    import numpy as np
    contract = shared_contract(request)
    # Only a locally produced, hash-sealed plain pandas/numpy bundle is accepted.
    # Arbitrary external pickle files are not an input format for this adapter.
    with Path(contract['matrix_bundle']['path']).open('rb') as stream:
        data = pickle.load(stream)
    helper_path = Path(__file__).with_name('prepare_v21_comparison_inputs.py')
    spec = importlib.util.spec_from_file_location('_v21_shared_input_contract', helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    if not isinstance(data, dict) or helper.bundle_signature(data) != contract.get('matrix_signature'):
        raise ValueError('Shared matrix values, dtypes, category vocabulary, attrs, IDs or class order changed')
    metadata = data['metadata']
    if metadata != contract.get('canonical_metadata'):
        raise ValueError('Shared matrix metadata mismatch')
    raw_metadata = read_json(Path(request['case_directory'])/'metadata.json')
    if any(raw_metadata.get(key) != metadata.get(key) for key in ('task_type','metric','target','id_columns')):
        raise ValueError('Shared task identity differs from the prepared case')
    if (metadata['task_type'],metadata['metric']) not in {('classification','macro_f1'),('regression','rmse')}:
        raise ValueError('Unsupported shared task metric')
    split = read_json(request['split_path'])
    if split.get('source_train_sha256') != request['input_sha256']['data/train.csv']:
        raise ValueError('Shared split training-file identity mismatch')
    data['indices'] = validate_split(split, data['split_validation_frame'], metadata)
    if (len(data['X']) != len(data['y']) or len(data['X_test']) != len(data['sample'])
            or list(data['X'].columns) != list(data['X_test'].columns)
            or not data['sample'][metadata['id_columns']].equals(data['test_ids'])):
        raise ValueError('Shared matrix row/column/output alignment mismatch')
    if not np.isfinite(data['y']).all():
        raise ValueError('Shared training labels must be finite')
    if metadata['task_type'] == 'classification':
        if set(data['y'][data['indices']['train_indices']]) != set(range(len(data['classes']))):
            raise ValueError('Fixed fit partition lacks a declared class; no split/seed retry')
    data['shared_loader_evidence'] = {'archive_sha256': request['shared_loader_archive_sha256'],
        'input_contract_sha256': request['input_contract_sha256'],
        'matrix_bundle_sha256': contract['matrix_bundle']['sha256'],
        'engine_split_hash': contract['engine_split_hash'], 'exact_loader_matrix_verified': True,
        'scope': 'Before backend-specific fitted preprocessing; no CSV dtype re-inference'}
    return data


def validate_split(split, frame, metadata):
    """Validate explicit positions, whole groups and chronology without resplit."""
    import numpy as np
    import pandas as pd
    if not isinstance(split, dict) or split.get('schema_version') != 1:
        raise ValueError('Expected version1 train-side split JSON')
    allowed = {'schema_version', 'train_indices', 'valid_indices', 'confirmation_indices',
               'excluded_indices', 'source_train_sha256', 'seed', 'description'}
    if set(split) - allowed:
        raise ValueError('Unknown split fields (outer arrays are never accepted)')
    groups = {}
    for name in ('train_indices', 'valid_indices', 'confirmation_indices', 'excluded_indices'):
        values = split.get(name, [])
        if not isinstance(values, list) or any(type(x) is not int for x in values):
            raise ValueError('Split positions must be integer lists')
        if len(set(values)) != len(values) or any(x < 0 or x >= len(frame) for x in values):
            raise ValueError('Duplicate or out-of-range split positions')
        groups[name] = np.asarray(values, dtype=np.int64)
    if min(len(groups['train_indices']), len(groups['valid_indices'])) < 2:
        raise ValueError('Fixed train and valid partitions need at least two rows; no retry')
    combined = np.concatenate(list(groups.values()))
    if len(np.unique(combined)) != len(combined):
        raise ValueError('Split partitions overlap')
    if len(combined) != len(frame):
        raise ValueError('Account for every training-file row, including reserved/purged rows')
    fit, valid, confirmation = (groups[k] for k in ('train_indices', 'valid_indices', 'confirmation_indices'))
    column = metadata.get('group_column')
    if column:
        if column not in frame or frame[column].isna().any():
            raise ValueError('Declared split group is missing')
        left = set(frame.iloc[fit][column].astype(str))
        right = set(frame.iloc[valid][column].astype(str))
        sealed = set(frame.iloc[confirmation][column].astype(str))
        if left & right or left & sealed or right & sealed:
            raise ValueError('A complete declared group crosses split partitions')
    column = metadata.get('time_column')
    if column:
        if column not in frame:
            raise ValueError('Declared time column is missing')
        ordered = pd.to_numeric(frame[column], errors='coerce')
        if ordered.isna().any():
            ordered = pd.to_datetime(frame[column], errors='coerce', utc=True)
        if ordered.isna().any() or not ordered.iloc[fit].max() < ordered.iloc[valid].min():
            raise ValueError('Fixed primary split violates strict declared chronology')
        if len(confirmation) and not ordered.iloc[valid].max() < ordered.iloc[confirmation].min():
            raise ValueError('Confirmation must follow primary validation chronologically')
    return groups


def load_inputs(request):
    import numpy as np
    import pandas as pd
    verify_seals(request)
    if request.get('input_contract_path'):
        return load_shared_inputs(request)
    case = Path(request['case_directory'])
    meta = read_json(case / 'metadata.json')
    if (meta.get('task_type'), meta.get('metric')) not in {('classification', 'macro_f1'), ('regression', 'rmse')}:
        raise ValueError('This adapter supports declared MacroF1 classification or original-scale RMSE regression')
    target, ids = meta.get('target'), meta.get('id_columns')
    if not isinstance(target, str) or not isinstance(ids, list) or len(ids) != 1:
        raise ValueError('Expected one target and one output ID')
    dtype = {ids[0]: str}
    if meta['task_type'] == 'classification':
        dtype[target] = str
    train = pd.read_csv(case / 'data/train.csv', dtype=dtype)
    test = pd.read_csv(case / 'data/test.csv', dtype={ids[0]: str})
    sample = pd.read_csv(case / 'data/sample_submission.csv', dtype={ids[0]: str})
    if target not in train or target in test:
        raise ValueError('Target must be in train only')
    if sample.columns.tolist() != [ids[0], target] or not sample[ids].equals(test[ids]):
        raise ValueError('Output template/ID order mismatch')
    if train[ids[0]].duplicated().any() or test[ids[0]].duplicated().any() or set(train[ids[0]]) & set(test[ids[0]]):
        raise ValueError('Output IDs must be distinct')
    split = read_json(request['split_path'])
    if split.get('source_train_sha256') != request['input_sha256']['data/train.csv']:
        raise ValueError('Inner split was not sealed against this training file')
    indices = validate_split(split, train, meta)
    dictionary = pd.read_csv(case / 'data/data_dictionary.csv').fillna('')
    if not {'feature', 'role', 'dtype'}.issubset(dictionary):
        raise ValueError('Unsupported data dictionary')
    drop = set(ids + [target])
    drop.update(dictionary.loc[dictionary.role.isin(['id', 'group', 'target']), 'feature'].astype(str))
    if meta.get('group_column'):
        drop.add(meta['group_column'])
    columns = [c for c in train if c not in drop]
    if not columns or set(test.columns) != set(train.columns) - {target}:
        raise ValueError('Train/test predictor schema mismatch')
    X, X_test = train[columns].copy(), test[columns].copy()
    categorical = set(dictionary.loc[dictionary.dtype.isin(['category', 'string', 'text']), 'feature'])
    text_columns = list(meta.get('text_columns') or [])
    for column in columns:
        if column in categorical or not pd.api.types.is_numeric_dtype(X[column]):
            # A simple categorical representation, not an NLP/pretrained path.
            X[column] = X[column].astype(object).where(X[column].notna(), '__MISSING__').astype(str)
            X_test[column] = X_test[column].astype(object).where(X_test[column].notna(), '__MISSING__').astype(str)
    if meta['task_type'] == 'classification':
        classes = meta.get('class_labels')
        if not isinstance(classes, list) or len(classes) < 2 or len(set(classes)) != len(classes):
            raise ValueError('Explicit unique class vocabulary is required')
        mapping = {str(label): i for i, label in enumerate(classes)}
        mapped = train[target].astype(str).map(mapping)
        if mapped.isna().any():
            raise ValueError('Training labels are outside the declared vocabulary')
        y = mapped.to_numpy(dtype=np.int64)
        if set(y[indices['train_indices']]) != set(range(len(classes))):
            raise ValueError('Fixed fit partition lacks a declared class; no split/seed retry')
    else:
        classes = None
        y = pd.to_numeric(train[target], errors='raise').to_numpy(dtype=np.float64)
        if not np.isfinite(y).all():
            raise ValueError('Regression training labels must be finite')
    return {'X': X, 'y': y, 'X_test': X_test, 'indices': indices, 'metadata': meta,
            'classes': classes, 'sample': sample, 'text_columns': text_columns}


def exact_metric(y, prediction, metric, n_classes=None, *, probabilities=False):
    import numpy as np
    from sklearn.metrics import f1_score, mean_squared_error
    y, prediction = np.asarray(y), np.asarray(prediction)
    if not np.isfinite(prediction.astype(float)).all() or len(y) != len(prediction):
        raise ValueError('Nonfinite or misaligned predictions')
    if metric == 'rmse':
        if prediction.size != len(y):
            raise ValueError('Regression prediction must have one value per row')
        return float(np.sqrt(mean_squared_error(y, prediction.reshape(-1))))
    if metric != 'macro_f1' or type(n_classes) is not int or n_classes < 2:
        raise ValueError('Unsupported exact metric')
    if probabilities:
        if prediction.ndim == 1 or prediction.shape[1] == 1:
            if n_classes != 2:
                raise ValueError('Multiclass probabilities need every declared column')
            hard = (prediction.reshape(-1) >= .5).astype(int)
        elif prediction.ndim == 2 and prediction.shape[1] == n_classes:
            hard = prediction.argmax(axis=1)
        else:
            raise ValueError('Probability vocabulary/shape mismatch')
    else:
        hard = prediction.reshape(-1)
        if len(hard) != len(y) or not np.equal(hard, np.floor(hard)).all():
            raise ValueError('Classification prediction must be integer class indices')
    if (hard < 0).any() or (hard >= n_classes).any():
        raise ValueError('Prediction outside class vocabulary')
    return float(f1_score(y, hard, labels=list(range(n_classes)), average='macro', zero_division=0))


class FlamlMetric:
    def __init__(self, metric, n_classes):
        self.metric, self.n_classes, self.calls = metric, n_classes, 0

    def __call__(self, X_val, y_val, estimator, labels, X_train, y_train,
                 weight_val=None, weight_train=None, *args, **kwargs):
        self.calls += 1
        started = time.monotonic()
        prediction = estimator.predict(X_val)
        value = exact_metric(y_val, prediction, self.metric, self.n_classes)
        return (1. - value if self.metric == 'macro_f1' else value), {
            self.metric: value, 'pred_time': (time.monotonic() - started) / max(1, len(y_val))}


class LamaMetric:
    def __init__(self, metric, n_classes):
        self.metric, self.n_classes = metric, n_classes

    def __call__(self, y_true, y_pred, sample_weight=None):
        return exact_metric(y_true, y_pred, self.metric, self.n_classes,
                            probabilities=self.metric == 'macro_f1')


def remaining(deadline):
    result = deadline - time.monotonic()
    if result <= 0:
        raise TimeoutError('Shared import/search/refit/prediction deadline exhausted')
    return result


def select_flaml_record(path, estimator, best_loss, best_config):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    trials = [r for r in rows if 'record_id' in r]
    candidates = [r for r in trials if r.get('learner') == estimator
                  and math.isfinite(float(r.get('validation_loss', float('inf'))))
                  and abs(float(r['validation_loss']) - float(best_loss)) <= 1e-12
                  and r.get('config') == best_config]
    if not candidates:
        raise ValueError('No exact logged selected FLAML configuration; refit cannot guess')
    best = min(candidates, key=lambda r: (-r['sample_size'], r['record_id']))
    return best, len(trials)


@contextmanager
def observe_flaml_refit():
    """Observe the exact2.3.6 refit entry point; do not alter its arguments."""
    from flaml.automl import state
    original, observations = state.train_estimator, []
    def observed(*args, **kwargs):
        if args:
            raise RuntimeError('Unexpected FLAML refit interface; no guessed row counts')
        row = {'training_rows': len(kwargs['X_train']), 'target_rows': len(kwargs['y_train']),
               'estimator': kwargs['estimator_name'], 'config': kwargs['config_dic'], 'completed': False}
        observations.append(row)
        result = original(**kwargs)
        row['completed'] = True
        return result
    state.train_estimator = observed
    try:
        yield observations
    finally:
        state.train_estimator = original


def run_flaml(data, request, directory, deadline):
    from flaml import AutoML
    from flaml.automl.state import AutoMLState
    import numpy as np
    fit, valid = (data['indices'][k] for k in ('train_indices', 'valid_indices'))
    meta, X, y = data['metadata'], data['X'], data['y']
    metric = FlamlMetric(meta['metric'], len(data['classes']) if data['classes'] else None)
    log = directory / 'flaml_search.jsonl'
    automl = AutoML()
    search_budget = remaining(deadline) * .65
    automl.fit(X_train=X.iloc[fit].reset_index(drop=True), y_train=y[fit],
        X_val=X.iloc[valid].reset_index(drop=True), y_val=y[valid], task=meta['task_type'],
        metric=metric, eval_method='holdout', estimator_list=request['estimators'],
        time_budget=search_budget, max_iter=request['max_trials'], n_jobs=request['threads'],
        seed=request['seed'], sample=False, auto_augment=False, retrain_full=False,
        ensemble=False, hpo_method='cfo', n_concurrent_trials=1, use_ray=False, use_spark=False,
        log_file_name=str(log), log_type='all', verbose=0, mlflow_logging=False)
    remaining(deadline)
    valid_pred = np.asarray(automl.predict(X.iloc[valid]))
    value = exact_metric(y[valid], valid_pred, meta['metric'], metric.n_classes)
    selected, logged = select_flaml_record(log, automl.best_estimator, automl.best_loss, automl.best_config)
    record = {'backend': 'flaml', 'inner_metric': value, 'metric': meta['metric'],
        'metric_scope': 'fixed_primary_validation_only', 'search_budget_seconds': search_budget,
        'selected_estimator': automl.best_estimator, 'selected_config': automl.best_config,
        'selected_log_record_id': selected['record_id'], 'search_logged_trials': logged,
        'search_metric_calls': metric.calls, 'physical_model_fit_calls': None,
        'physical_model_fit_calls_reason': 'Library search log is not an audit of internal warm-start/callback fits',
        'search_training_rows': len(fit), 'validation_rows': len(valid), 'search_model_folds': 1,
        'confirmation_rows_used_during_search': 0, 'auto_augment': False, 'sample': False,
        'internal_validation_replacement': False, 'full_refit': False}
    write_new(directory / 'search_result.json', record)
    final = AutoML(seed=request['seed'], auto_augment=False)
    refit_started = time.monotonic()
    with observe_flaml_refit() as refits:
        final.retrain_from_log(str(log), X_train=X, y_train=y, task=meta['task_type'],
            train_full=True, record_id=selected['record_id'], time_budget=remaining(deadline),
            n_jobs=request['threads'], auto_augment=False, eval_method='holdout', split_type='uniform')
    remaining(deadline)
    if len(refits) != 1 or not refits[0]['completed'] or refits[0]['training_rows'] != len(X) or refits[0]['target_rows'] != len(y):
        raise RuntimeError('Full-data FLAML refit row contract was not observed')
    expected_refit_config = AutoMLState.sanitize(selected['config'])
    if refits[0]['estimator'] != selected['learner'] or refits[0]['config'] != expected_refit_config:
        raise RuntimeError('FLAML refit differs from the exact selected estimator/configuration')
    test_pred = np.asarray(final.predict(data['X_test']))
    record.update(full_refit=True, refit_invocations=len(refits), refit_training_rows=len(X),
        refit_seconds=time.monotonic() - refit_started, observed_refit=refits,
        refit_administrative_split='uniform_unused_for_selection_or_scoring; actual fit verified on all rows',
        refit_budget_semantics='record_id bypasses library timer; shared external hard deadline remains authoritative',
        final_prediction_model='exact_logged_configuration_refit_on_all_supplied_training_rows')
    return valid_pred, test_pred, record


def lama_settings(request, seconds):
    return {'timeout': max(1, int(seconds)), 'cpu_limit': request['threads'],
        'assembly': 'official_core_AutoML_one_level_restricted_trees_not_TabularAutoML_preset',
        'estimators': request['estimators'], 'nested_cv': False,
        'reader_params': {'cv': None, 'random_state': request['seed'], 'n_jobs': request['threads'],
                          'advanced_roles': False},
        'selection': False, 'model_folds': 1,
        'tuning_params': {'n_trials_per_tuned_algorithm': request['max_trials'],
                          'max_tuning_time': max(1, int(seconds))},
        'cb_params': {'default_params': {'task_type': 'CPU', 'random_seed': request['seed']}},
        'lgb_params': {'default_params': {'seed': request['seed']}}}


def run_lightautoml(data, request, directory, deadline):
    if request['require_full_refit']:
        raise ValueError('LightAutoML0.4.2 has no supported public full-data-refit adapter; refusing requested claim')
    # The preset eagerly imports TabICL. Use the official lower-level assembly
    # explicitly, without importing/stubbing the preset or downloading anything.
    from lightautoml.automl.base import AutoML
    from lightautoml.automl.blend import WeightedBlender
    from lightautoml.pipelines.ml.base import MLPipeline
    from lightautoml.reader.base import PandasToPandasReader
    from lightautoml.ml_algo.boost_lgbm import BoostLGBM
    from lightautoml.ml_algo.boost_cb import BoostCB
    from lightautoml.ml_algo.tuning.optuna import OptunaTuner
    from lightautoml.pipelines.features.lgb_pipeline import LGBSimpleFeatures
    from lightautoml.utils.timer import PipelineTimer
    from lightautoml.tasks import Task
    import numpy as np
    meta, X, y = data['metadata'], data['X'], data['y']
    count = len(data['classes']) if data['classes'] else None
    task_name = 'reg' if meta['task_type'] == 'regression' else 'binary' if count == 2 else 'multiclass'
    metric = LamaMetric(meta['metric'], count)
    task = Task(task_name, metric=metric, greater_is_better=meta['metric'] == 'macro_f1')
    settings = lama_settings(request, remaining(deadline) * .95)
    timer = PipelineTimer(timeout=settings['timeout'], mode=2, overhead=.05)
    models, tuners = [], []
    for name in request['estimators']:
        tuned = name.endswith('_tuned')
        task_timer = timer.get_task_timer(name, score=3. if tuned else 1.)
        if name.startswith('lgb'):
            model = BoostLGBM(default_params={'num_threads': request['threads'], 'random_state': request['seed'],
                'verbose_eval': 0}, timer=task_timer)
        else:
            model = BoostCB(default_params={'thread_count': request['threads'], 'random_seed': request['seed'],
                'task_type': 'CPU', 'verbose_eval': 0}, timer=task_timer)
        if tuned:
            model.set_prefix('Tuned')
            tuner = OptunaTuner(timeout=settings['timeout'], n_trials=request['max_trials'],
                                fit_on_holdout=True, random_state=request['seed'])
            tuners.append((name, tuner))
            models.append((model, tuner))
        else:
            models.append(model)
    pipeline = MLPipeline(models, force_calc=[True] + [False] * (len(models)-1),
                          features_pipeline=LGBSimpleFeatures())
    automl = AutoML(PandasToPandasReader(task=task, **settings['reader_params']), [[pipeline]],
                    timer=timer, blender=WeightedBlender(), skip_conn=False, debug=True)
    fit, valid = (data['indices'][k] for k in ('train_indices', 'valid_indices'))
    target = '__benchmark_target__'
    if target in X:
        raise ValueError('Reserved adapter target name conflicts with a predictor')
    train_frame, valid_frame = X.iloc[fit].copy(), X.iloc[valid].copy()
    train_frame[target], valid_frame[target] = y[fit], y[valid]
    roles = {'target': target}
    import pandas as pd
    categories = [c for c in X if X[c].dtype == object or isinstance(X[c].dtype, pd.CategoricalDtype)]
    if categories:
        roles['category'] = categories
    valid_pred = np.asarray(automl.fit_predict(train_frame, roles=roles, valid_data=valid_frame, verbose=0).data)
    remaining(deadline)
    value = exact_metric(y[valid], valid_pred, meta['metric'], count, probabilities=count is not None)
    if count:
        mapping = getattr(automl.reader, 'class_mapping', None)
        if mapping and any(int(key) != int(value) for key, value in mapping.items()):
            raise RuntimeError('LightAutoML changed declared encoded class order; do not guess probability alignment')
    test_pred = np.asarray(automl.predict(data['X_test']).data)
    models = automl.collect_model_stats()
    tuning = {name: [{'number': t.number, 'state': t.state.name,
                      'value': float(t.value) if t.value is not None and math.isfinite(float(t.value)) else None}
                     for t in tuner.study.trials] if tuner.study is not None else [] for name, tuner in tuners}
    record = {'backend': 'lightautoml', 'inner_metric': value, 'metric': meta['metric'],
        'metric_scope': 'fixed_primary_validation_only', 'settings': settings,
        'search_training_rows': len(fit), 'validation_rows': len(valid), 'search_model_folds': 1,
        'reader_generated_folds': None, 'advanced_roles': False, 'target_encoding': False,
        'feature_pipeline': 'LGBSimpleFeatures_train_only_ordinal_date_numeric',
        'retained_model_counts': models, 'retained_models': sum(models.values()),
        'observed_tuning_trials': tuning, 'search_trial_count': None, 'physical_model_fit_calls': None,
        'physical_model_fit_calls_reason': 'Retained model stats omit discarded HPO/early-stopped fits',
        'confirmation_rows_used_during_search': 0, 'internal_validation_replacement': False,
        'full_refit': False, 'refit_invocations': 0, 'refit_training_rows': None,
        'full_refit_limitation': 'No supported public locked-composition full-data refit in this adapter',
        'final_prediction_model': 'validation_selected_models_fitted_on_primary_training_partition_only'}
    if count:
        def hard(values):
            return (values.reshape(-1) >= .5).astype(int) if count == 2 and values.shape[1] == 1 else values.argmax(axis=1)
        return hard(valid_pred), hard(test_pred), record
    return valid_pred.reshape(-1), test_pred.reshape(-1), record


def install_no_network():
    def audit(event, args):
        if event in {'socket.connect', 'socket.connect_ex', 'socket.getaddrinfo', 'urllib.Request'}:
            raise PermissionError('Benchmark adapters forbid network/downloads')
    sys.addaudithook(audit)


def worker(request_path, output_dir, deadline):
    directory = Path(output_dir)
    request = validate_request(read_json(request_path))
    started = time.monotonic()
    result = {'status': 'failed', 'backend': request['backend'], 'outer_labels_read': False,
              'outer_metrics_computed': False, 'full_refit': False}
    stage = 'runtime_setup'
    try:
        import resource
        memory = request['memory_mb'] * 1024**2
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
        if request.get('cpus'):
            os.sched_setaffinity(0, request['cpus'])
        install_no_network()
        sys.path.insert(0, request['deps_path'])
        stage = 'input_validation'
        data = load_inputs(request)
        stage = 'dependency_import'
        package, expected = VERSIONS[request['backend']]
        version = importlib.metadata.version(package)
        if version != expected:
            raise RuntimeError(f'Expected exact {package}=={expected}, got{version}')
        result['package_version'] = version
        result['runtime_versions'] = {p: importlib.metadata.version(p) for p in
            ('numpy', 'pandas', 'scikit-learn', 'lightgbm', 'catboost', 'xgboost')}
        stage = 'search_refit_prediction'
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=request['threads']):
            backend = run_flaml if request['backend'] == 'flaml' else run_lightautoml
            valid_pred, test_pred, observed = backend(data, request, directory, deadline)
        remaining(deadline)
        stage = 'prediction_publication'
        import numpy as np
        if len(test_pred) != len(data['X_test']) or not np.isfinite(np.asarray(test_pred, dtype=float)).all():
            raise ValueError('Invalid test prediction shape/values')
        # No outer labels: only validate the output shape/vocabulary.
        submission = data['sample'].copy()
        if data['classes']:
            hard = np.asarray(test_pred).reshape(-1)
            if not np.equal(hard, np.floor(hard)).all() or (hard < 0).any() or (hard >= len(data['classes'])).any():
                raise ValueError('Invalid output class indices')
            output = np.asarray(data['classes'], dtype=str)[hard.astype(int)]
        else:
            output = np.asarray(test_pred).reshape(-1)
        submission[data['metadata']['target']] = output
        submission.to_csv(directory / 'submission.csv', index=False)
        np.savez_compressed(directory / 'predictions.npz', valid_pred=valid_pred, test_pred=test_pred)
        verify_seals(request)
        remaining(deadline)
        result.update(observed, status='ok', test_rows=len(test_pred),
            prediction_sha256=sha(directory / 'predictions.npz'), submission_sha256=sha(directory / 'submission.csv'),
            declared_text_columns=data['text_columns'], text_representation='categorical_values_no_NLP_or_pretrained_model',
            original_scale=True, predictions_sealed_until_external_comparison_barrier=True)
        result['shared_loader_evidence'] = data.get('shared_loader_evidence')
    except Exception as exc:
        result['failure'] = {'stage': stage, 'type': type(exc).__name__, 'message': str(exc)[:1200],
                             'frames': [{'file': Path(f.filename).name, 'line': f.lineno, 'function': f.name}
                                        for f in traceback.extract_tb(exc.__traceback__)[-8:]]}
    result['worker_wall_seconds'] = time.monotonic() - started
    write_new(directory / 'result.json', result)
    return 0 if result['status'] == 'ok' else 1


def run(request, output_dir):
    """Parent-callable supervisor; output is exclusive, failures never retried."""
    started = time.monotonic()
    request = validate_request(request)
    verify_seals(request)
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    deadline = started + request['seconds']
    request['adapter_sha256'] = sha(__file__)
    write_new(output / 'request.json', request)
    protocol = {'schema_version': 1, 'adapter_sha256': sha(__file__), 'request_sha256': sha(output / 'request.json'),
        'split_sha256': request['split_sha256'], 'input_sha256': request['input_sha256'],
        'budget_seconds': request['seconds'], 'threads': request['threads'], 'memory_mb': request['memory_mb'],
        'memory_enforcement': 'RLIMIT_AS_per_process_virtual_address_space_not_aggregate_process_tree_RSS',
        'backend': request['backend'], 'estimators': request['estimators'],
        'search_split_source': 'explicit_sealed_training_file_indices',
        'deadline_includes': ['imports', 'preprocessing', 'search', 'final_refit_if_supported', 'prediction', 'publication'],
        'outer_labels_available_to_adapter': False, 'outer_evaluation_implemented': False,
        'network_permitted': False, 'requirements_modified': False, 'attempt': 1}
    protocol['shared_loader_archive_sha256'] = request.get('shared_loader_archive_sha256')
    protocol['input_contract_sha256'] = request.get('input_contract_sha256')
    write_new(output / 'protocol.json', protocol)
    env = {k: v for k, v in os.environ.items() if k in {'PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH', 'TMPDIR'}}
    env.update(PYTHONHASHSEED=str(request['seed']), PYTHONNOUSERSITE='1',
        OMP_NUM_THREADS=str(request['threads']), OPENBLAS_NUM_THREADS=str(request['threads']),
        MKL_NUM_THREADS=str(request['threads']), NUMEXPR_NUM_THREADS=str(request['threads']),
        CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        MPLCONFIGDIR=str(output / 'mpl_cache'))
    timed_out = False
    with (output / 'worker.log').open('x') as stream:
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '_worker',
            '--request', str(output / 'request.json'), '--output-dir', str(output), '--deadline', str(deadline)],
            cwd=output, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=max(.001, deadline-time.monotonic()))
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=1.)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            code = 124
    elapsed = time.monotonic()-started
    result, result_read_error = None, None
    result_path = output / 'result.json'
    if result_path.is_file():
        try:
            result = read_json(result_path)
            if not isinstance(result, dict):
                raise ValueError('Child result must be a JSON object')
        except (OSError, ValueError) as exc:
            result, result_read_error = None, {'type': type(exc).__name__, 'message': str(exc)[:300]}
    checks = {'exit_zero': code == 0, 'deadline_not_exceeded': not timed_out,
              'child_success': isinstance(result, dict) and result.get('status') == 'ok',
              'source_unchanged': sha(__file__) == protocol['adapter_sha256']}
    try:
        verify_seals(request)
        checks['input_split_seals_valid'] = True
    except Exception:
        checks['input_split_seals_valid'] = False
    if checks['child_success']:
        checks['prediction_artifacts_match'] = all(isinstance(result.get(key), str)
            and (output / name).is_file() and sha(output / name) == result.get(key)
            for name, key in [('predictions.npz', 'prediction_sha256'), ('submission.csv', 'submission_sha256')])
        checks['requested_refit_satisfied'] = not request['require_full_refit'] or result.get('full_refit') is True
    receipt = {'schema_version': 1, 'completed': True, 'passed': all(checks.values()), 'checks': checks,
        'returncode': code, 'timed_out': timed_out, 'wall_seconds': elapsed, 'budget_seconds': request['seconds'],
        'termination_grace_seconds': 1, 'result_sha256': sha(result_path) if result_path.is_file() else None,
        'result_read_error': result_read_error,
        'memory_enforcement': protocol['memory_enforcement'],
        'protocol_sha256': sha(output / 'protocol.json'), 'outer_labels_read': False, 'outer_metrics': None,
        'failure_retained': not all(checks.values()), 'retry_or_fallback_backend': False}
    write_new(output / 'harness_receipt.json', receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run', '_worker'])
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--require-full-refit', action='store_true')
    parser.add_argument('--deadline', type=float)
    args = parser.parse_args()
    if args.command == '_worker':
        if args.deadline is None or not math.isfinite(args.deadline):
            raise ValueError('Trusted worker requires an absolute deadline')
        return worker(args.request, args.output_dir, args.deadline)
    request = read_json(args.request)
    if args.require_full_refit:
        request['require_full_refit'] = True
    receipt = run(request, args.output_dir)
    print(json.dumps({k: receipt[k] for k in ('passed', 'returncode', 'wall_seconds', 'timed_out')}))
    return 0 if receipt['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
