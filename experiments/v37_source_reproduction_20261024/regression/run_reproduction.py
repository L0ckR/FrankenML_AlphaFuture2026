#!/usr/bin/env python3
"""One bounded source-recipe study; explicit supplied files, no external evaluator.

Run only after the owning controller's V36 process barrier. This script never
starts itself, reads public targets, downloads packages or resumes a study.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import signal
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd
import adapter


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    def default(item):
        if hasattr(item, 'tolist'):
            return item.tolist()
        if isinstance(item, Path):
            return str(item)
        raise TypeError(type(item).__name__)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False, default=default) + '\n')


def rmse(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    if y.shape != pred.shape or not np.isfinite(pred).all():
        raise ValueError('Prediction shape or finiteness invalid')
    return float(np.sqrt(np.mean((y - pred) ** 2)))


def validate_request(request):
    for key in ('train_csv', 'test_features_csv', 'split_json', 'target', 'time_column',
                'expected_train_sha256', 'expected_split_sha256', 'expected_test_features_sha256'):
        if not request.get(key):
            raise ValueError('Missing explicit request field: ' + key)
    for path_key, hash_key in (('train_csv', 'expected_train_sha256'), ('split_json', 'expected_split_sha256'),
                               ('test_features_csv', 'expected_test_features_sha256')):
        if request.get(hash_key) and sha(request[path_key]) != request[hash_key]:
            raise ValueError('Input hash mismatch: ' + path_key)
    if request.get('execution_device', 'cuda') not in ('cuda', 'cpu'):
        raise ValueError('Unsupported execution device')
    if request.get('metric', 'rmse') != 'rmse':
        raise ValueError('This adapter measures raw RMSE only')


def partitions(split, nrows):
    result = {}
    for key in ('train_indices', 'valid_indices', 'confirmation_indices', 'excluded_indices'):
        values = split.get(key, [])
        if any(type(index) is not int for index in values):
            raise ValueError('Indices must be integers')
        array = np.asarray(values, dtype=np.int64)
        if len(np.unique(array)) != len(array) or np.any(array < 0) or np.any(array >= nrows):
            raise ValueError('Invalid partition indices')
        result[key] = array
    if not len(result['train_indices']) or not len(result['valid_indices']):
        raise ValueError('Fit and internal validation partitions are required')
    combined = np.concatenate(list(result.values()))
    if len(combined) != len(np.unique(combined)) or len(combined) != nrows:
        raise ValueError('Partitions must be disjoint and cover supplied training rows')
    return result


def worker(request_path, output):
    started = time.monotonic()
    output = Path(output)
    request = pickle.loads(Path(request_path).read_bytes())
    receipt = {'status': 'FAIL', 'model_fit_started': False, 'model_fit_completed': False,
               'refit': request['refit'], 'family': request['recipe']['family'],
               'recipe': request['recipe'], 'pid': os.getpid()}
    try:
        receipt['model_fit_started'] = True
        result = adapter.fit_predict(**request)
        (output / 'model.pkl').write_bytes(pickle.dumps(result.pop('model'), protocol=pickle.HIGHEST_PROTOCOL))
        reloaded = pickle.loads((output / 'model.pkl').read_bytes())
        queries = request['X_query'] if isinstance(request['X_query'], dict) else {'test': request['X_query']}
        expected = result['test_pred'] if isinstance(result['test_pred'], dict) else {'test': result['test_pred']}
        for name, frame in queries.items():
            np.testing.assert_allclose(adapter.predict_model(reloaded, frame), expected[name], rtol=1e-6, atol=1e-6)
        if result['valid_pred'] is not None:
            np.save(output / 'valid.npy', result.pop('valid_pred'), allow_pickle=False)
        predictions = result.pop('test_pred')
        if isinstance(predictions, dict):
            for name, values in predictions.items():
                if not name.replace('_', '').isalnum():
                    raise ValueError('Unsafe query name')
                np.save(output / (name + '.npy'), values, allow_pickle=False)
        else:
            np.save(output / 'test.npy', predictions, allow_pickle=False)
        receipt.update(status='PASS', model_fit_completed=True, serialized_predictions_verified=True, result=result,
                       model_sha256=sha(output / 'model.pkl'))
    except Exception as error:
        receipt.update(error=repr(error), traceback=traceback.format_exc())
    finally:
        receipt['wall_seconds'] = time.monotonic() - started
        write(output / 'receipt.json', receipt)
    return 0 if receipt['status'] == 'PASS' else 1


def run_child(output, arguments, cap):
    import psutil
    output.mkdir(exist_ok=False)
    input_path = output / 'input.pkl'
    input_path.write_bytes(pickle.dumps(arguments, protocol=pickle.HIGHEST_PROTOCOL))
    started = time.monotonic()
    env = {key: os.environ[key] for key in ('PATH', 'HOME', 'LANG', 'LC_ALL', 'TMPDIR', 'LD_LIBRARY_PATH',
        'CUDA_VISIBLE_DEVICES') if key in os.environ}
    env.update(OMP_NUM_THREADS=str(arguments['threads']), OPENBLAS_NUM_THREADS=str(arguments['threads']),
               MKL_NUM_THREADS=str(arguments['threads']), PYTHONDONTWRITEBYTECODE='1')
    reason, peak = None, 0
    with (output / 'worker.log').open('w') as log:
        process = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()), '--worker',
            str(input_path), '--output-dir', str(output)], env=env, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True)
        while process.poll() is None:
            if time.monotonic() - started >= cap:
                reason = 'hard_wall_deadline'
            try:
                owner = psutil.Process(process.pid)
                tree = [owner] + owner.children(recursive=True)
                rss = sum(item.memory_info().rss for item in tree if item.is_running())
                peak = max(peak, rss)
                if rss > 24576 * 1024 ** 2:
                    reason = 'aggregate_rss_limit'
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            if reason:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                break
            time.sleep(.25)
    input_path.unlink(missing_ok=True)
    receipt = json.loads((output / 'receipt.json').read_text()) if (output / 'receipt.json').exists() else {'status': 'FAIL'}
    observer = {'status': 'PASS' if process.returncode == 0 and receipt['status'] == 'PASS' and reason is None else 'FAIL',
        'returncode': process.returncode, 'termination_reason': reason,
        'wall_seconds': time.monotonic() - started, 'peak_aggregate_rss_mib': peak / 1024 ** 2,
        'cap_seconds': cap, 'receipt': str(output / 'receipt.json'),
        'receipt_sha256': sha(output / 'receipt.json') if (output / 'receipt.json').exists() else None,
        'runtime': sys.executable, 'workers_retired': process.poll() is not None}
    write(output / 'observer.json', observer)
    return observer, receipt


def study(args):
    request = json.loads(args.input_request.read_text())
    validate_request(request)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    # This single use marker prevents accidental reuse; never resume or retry.
    started, deadline = time.monotonic(), time.monotonic() + args.seconds
    write(output / 'started.json', {'input_request_sha256': sha(args.input_request), 'seconds': args.seconds,
        'seed': args.seed, 'threads': args.threads, 'pid': os.getpid(), 'started_unix': time.time(),
        'adapter_sha256': sha(Path(adapter.__file__)), 'controller_sha256': sha(__file__),
        'source_commit': adapter.SOURCE_COMMIT, 'no_external_label_read': True})
    result = {'status': 'FAIL', 'scope': 'manual_source_reproduction_development_diagnostic',
        'source_reported_rmse_reproduced': False, 'source_leaderboard_comparison_valid': False,
        'original_task_holdout_evaluated': False, 'external_labels_read': False,
        'primary': [], 'earlier': [], 'refits': [], 'fixed_weights': {r['name']: .25 for r in adapter.initial_candidates()}}
    try:
        train = pd.read_csv(request['train_csv'])
        query = pd.read_csv(request['test_features_csv'])
        target_name, time_column = request['target'], request['time_column']
        if target_name in query:
            raise ValueError('Query must not contain target')
        y = pd.to_numeric(train[target_name], errors='raise').to_numpy(float)
        if not np.isfinite(y).all():
            raise ValueError('Nonfinite training labels')
        X = train.drop(columns=[target_name])
        split = json.loads(Path(request['split_json']).read_text())
        if split.get('source_train_sha256') and split['source_train_sha256'] != request['expected_train_sha256']:
            raise ValueError('Split is bound to a different training file')
        indices = partitions(split, len(X))
        fit, valid = indices['train_indices'], indices['valid_indices']
        if len(indices['confirmation_indices']):
            raise ValueError('Regression controller expects no independent confirmation; do not silently consume one')
        if X[time_column].iloc[fit].max() >= X[time_column].iloc[valid].min():
            raise ValueError('Exact supplied split is not strictly chronological')
        recipes = adapter.initial_candidates()
        common = {'seed': args.seed, 'threads': args.threads, 'n_classes': None,
            'task_metadata': {'time_column': time_column, 'execution_device': request.get('execution_device', 'cuda'),
                'source_row_filters': request.get('source_row_filters', True), 'preprocessing_cache': str(output / 'preprocessing_cache')}}
        predictions, locked = {}, []
        for index, recipe in enumerate(recipes):
            cap = min(450. if index == 0 else 300., deadline - time.monotonic() - 1350.)
            if cap < 30:
                raise TimeoutError('Insufficient primary time after full-refit reserve')
            arguments = {**common, 'X_fit': X.iloc[fit], 'y_fit': y[fit], 'X_stop': X.iloc[valid],
                'y_stop': y[valid], 'X_query': query.iloc[:0], 'recipe': recipe, 'max_seconds': cap - 5, 'refit': False}
            directory = output / ('primary_' + recipe['name'])
            observation, receipt = run_child(directory, arguments, cap)
            result['primary'].append({'name': recipe['name'], **observation})
            if observation['status'] != 'PASS':
                raise RuntimeError('Source portfolio incomplete: ' + recipe['name'])
            predictions[recipe['name']] = np.load(directory / 'valid.npy', allow_pickle=False)
            result['primary'][-1]['dev_rmse'] = rmse(y[valid], predictions[recipe['name']])
            locked.append(adapter.lock_recipe_for_refit(recipe, receipt['result']))
            write(output / 'result.json', result)
        vote, weights = adapter.source_vote(predictions)
        result['dev_rmse'] = rmse(y[valid], vote)
        result['dev_rows'] = len(valid)
        result['dev_mean_component_rmse'] = float(np.mean([r['dev_rmse'] for r in result['primary']]))
        # Fixed source ensemble; no fitted weights and no replacement by a winner.
        write(output / 'locked_before_earlier_and_refit.json', {'recipes': locked, 'weights': weights,
            'split_sha256': sha(request['split_json']), 'dev_rmse': result['dev_rmse'],
            'selection': 'predeclared_source_four_family_equal_vote'})
        periods = sorted(pd.to_numeric(X.iloc[fit][time_column]).unique())
        earlier_fit = fit[pd.to_numeric(X.iloc[fit][time_column]).to_numpy() < periods[-1]]
        earlier_valid = fit[pd.to_numeric(X.iloc[fit][time_column]).to_numpy() == periods[-1]]
        earlier_predictions = {}
        if len(periods) >= 3 and deadline - time.monotonic() > 1950:
            for recipe in recipes:
                cap = min(150., deadline - time.monotonic() - 1350.)
                arguments = {**common, 'X_fit': X.iloc[earlier_fit], 'y_fit': y[earlier_fit],
                    'X_stop': X.iloc[earlier_valid], 'y_stop': y[earlier_valid], 'X_query': query.iloc[:0],
                    'recipe': recipe, 'max_seconds': cap - 5, 'refit': False}
                directory = output / ('earlier_' + recipe['name'])
                observation, _ = run_child(directory, arguments, cap)
                result['earlier'].append({'name': recipe['name'], **observation})
                if observation['status'] != 'PASS':
                    break
                earlier_predictions[recipe['name']] = np.load(directory / 'valid.npy', allow_pickle=False)
            if len(earlier_predictions) == 4:
                earlier_vote, _ = adapter.source_vote(earlier_predictions)
                result['earlier_rmse'] = rmse(y[earlier_valid], earlier_vote)
                result['earlier_scope'] = 'earlier reused development training period, not independent confirmation'
        else:
            result['earlier_unavailable'] = 'insufficient_periods_or_time_after_reserved_full_refits'
        final = {}
        refit_indices = np.sort(np.concatenate([fit, valid]))
        for index, recipe in enumerate(locked):
            remaining_models = len(locked) - index
            cap = min(450. if index == 0 else 250.,
                      (deadline - time.monotonic() - 20.) / remaining_models)
            if cap < 30:
                raise TimeoutError('Insufficient full-refit time')
            arguments = {**common, 'X_fit': X.iloc[refit_indices], 'y_fit': y[refit_indices],
                'X_stop': None, 'y_stop': None, 'X_query': query, 'recipe': recipe,
                'max_seconds': cap - 5, 'refit': True}
            directory = output / ('refit_' + recipe['name'])
            observation, receipt = run_child(directory, arguments, cap)
            result['refits'].append({'name': recipe['name'], **observation})
            if observation['status'] != 'PASS':
                raise RuntimeError('Whole source vote refit incomplete: ' + recipe['name'])
            final[recipe['name']] = np.load(directory / 'test.npy', allow_pickle=False)
        prediction, weights = adapter.source_vote(final)
        np.save(output / 'predictions.npy', prediction, allow_pickle=False)
        result.update(status='PASS', full_refit_complete=True, published_family_count=4,
            predictions_sha256=sha(output / 'predictions.npy'), prediction_rows=len(query),
            metric='raw_rmse', weights=weights, source_vote_available=True,
            source_capacity_policy='published fixed5000tree rounds; MLP source early stop then locked epochs full refit',
            no_quality_claim_from_internal_score=True)
    except Exception as error:
        result.update(error=repr(error), traceback=traceback.format_exc(), source_vote_available=False)
    finally:
        result['wall_seconds'] = time.monotonic() - started
        result['budget_seconds'] = args.seconds
        write(output / 'result.json', result)
    return 0 if result['status'] == 'PASS' else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-request', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--seconds', type=float, default=3300.)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--seed', type=int, default=20261028)
    parser.add_argument('--worker', type=Path)
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker, args.output_dir)
    if args.input_request is None or not 2700 <= args.seconds <= 3600 or not 1 <= args.threads <= 8:
        parser.error('Study requires explicit request,45–60minute budget and1–8threads')
    return study(args)


if __name__ == '__main__':
    raise SystemExit(main())
