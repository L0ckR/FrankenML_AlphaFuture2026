#!/usr/bin/env python3
"""One prospectively bounded source-architecture study, with no external scoring.

The top-level invocation starts only after the exact V36 metadata barrier. Child
stages do not retry. Search sees fit/valid; only a locked winner sees confirmation;
the final recipe is refit with locked iterations and predicts features-only rows.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import pickle
import resource
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

import source_adapter as adapter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CPU_PYTHON = Path('/home/lockr/.cache/frankenml_v29_validation_runtime_20261023/bin/python')
GPU_PYTHON = Path('/home/lockr/.cache/frankenml_manual_gpu_runtime_20261024/bin/python')
PROTOCOL = ROOT / 'experiments/v36_three_hour_20261024/comparison_three_hour/comparison_plan.json'
PROTOCOL_SHA = 'cf148c4a4ace943ae42d8c608c5aa75e8c17767a7fe9540f5530f1b2f1c30d7c'
RUNNER = ROOT / 'scripts/run_v36_comparison.py'
RUNNER_SHA = 'a0ccdad7cba297e22416b6480f329bdcdd835f8c5c3aa6ddd5f37772d88c9f44'
CASE = 'original_classification_shift'
FAMILIES = ('anchor_catboost', 'tabnet', 'cnn_bilstm')
require = adapter.require


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def read(path):
    def pairs(items):
        out = {}
        for key, value in items:
            require(key not in out, 'Duplicate JSON key')
            out[key] = value
        return out
    return json.loads(Path(path).read_text(), object_pairs_hook=pairs)


def safe_json(value):
    if isinstance(value, np.ndarray): return safe_json(value.tolist())
    if isinstance(value, np.generic): return safe_json(value.item())
    if isinstance(value, Path): return str(value)
    if isinstance(value, dict): return {str(k): safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [safe_json(v) for v in value]
    if isinstance(value, float): require(np.isfinite(value), 'Nonfinite metadata')
    return value


def write_new(path, value):
    with Path(path).open('x') as stream:
        json.dump(safe_json(value), stream, indent=2, allow_nan=False)
        stream.write('\n')


def utc(): return datetime.now(timezone.utc).isoformat()


def v36_barrier():
    """Use the source-bound CPU interpreter; never invoke any evaluator."""
    require(sha(PROTOCOL) == PROTOCOL_SHA and sha(RUNNER) == RUNNER_SHA, 'V36 source binding changed')
    code = """import importlib.util,json,sys
from pathlib import Path
p=Path(sys.argv[1]); s=importlib.util.spec_from_file_location('v36_metadata_barrier',p)
m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m)
plan,old,base=m.verify(Path(sys.argv[2]),full_runtime=True)
out=m.completed(Path(sys.argv[2]),plan,old,base)
print(json.dumps({'ready':True,'terminal_count':len(out),'plan_sha256':m.sha(sys.argv[2]),'external_metrics_read':False}))
"""
    result = subprocess.run([str(CPU_PYTHON), '-c', code, str(RUNNER), str(PROTOCOL)],
        capture_output=True, text=True, timeout=90, cwd=ROOT)
    # Failure text can contain source paths but no credentials are read by this gate.
    require(result.returncode == 0, 'V36 terminal/process/runtime barrier is not ready')
    value = json.loads(result.stdout.strip().splitlines()[-1])
    require(value == {'ready': True, 'terminal_count': 2, 'plan_sha256': PROTOCOL_SHA,
                      'external_metrics_read': False}, 'Unexpected barrier receipt')
    return value


def validate_request(request, seed):
    """Validate metadata and bytes, without parsing train or any external target."""
    require(seed == 20261028, 'This reproduction is bound to V36 seed 20261028')
    require(Path(request['v36_protocol']).resolve() == PROTOCOL and sha(PROTOCOL) == PROTOCOL_SHA,
            'Request names another V36 protocol')
    plan = read(PROTOCOL)
    case = plan['cases'][CASE]
    record = plan['contracts']['s20261028/v36/' + CASE]
    require(sha(record['path']) == record['sha256'], 'Constructor changed')
    constructor = read(record['path'])
    split_path = Path(record['path']).parent / 'split.json'
    require(Path(request['split_json']).resolve() == split_path, 'Split is not the exact V36 constructor')
    split = read(split_path)
    require(split['seed'] == seed and split['source_train_sha256'] == case['input_sha256']['data/train.csv'],
            'Split source or seed changed')
    require(Path(constructor['common_split']['path']).resolve() == split_path
        and sha(split_path) == constructor['common_split']['sha256'], 'Constructor split bytes changed')
    for key, source in [('train_csv', 'data/train.csv'), ('test_features_csv', 'data/test.csv')]:
        digest = sha(request[key])
        require(digest == request['expected_sha256'][key] == case['input_sha256'][source],
                'Input does not match frozen V36 case: ' + key)
    require(sha(split_path) == request['expected_sha256']['split_json'], 'Requested split digest differs')
    require(request['target'] == case['metadata']['target']
        and request['id_columns'] == case['metadata']['id_columns'], 'Target/identifier contract differs')
    return split, case['metadata']['class_labels']


def validate_study_source():
    plan = read(HERE / 'study_plan.json')
    require(plan['v36_protocol_sha256'] == PROTOCOL_SHA, 'Study names another V36 protocol')
    for relative, digest in plan['source_sha256'].items():
        require(sha(HERE / relative) == digest, 'Reproduction source changed: ' + relative)
    adapter.verified_vendor()
    return plan


def validate_partitions(frame, split):
    parts = [np.asarray(split[key], dtype=np.int64) for key in
             ('train_indices', 'valid_indices', 'confirmation_indices')]
    joined = np.concatenate(parts)
    require(all(len(p) > 0 for p in parts) and len(joined) == len(frame)
        and len(np.unique(joined)) == len(frame) and set(joined) == set(range(len(frame))),
        'Fit/valid/confirmation are not a complete disjoint partition')
    require(not split.get('excluded_indices'), 'Unexpected excluded rows')
    hashes = pd.util.hash_pandas_object(frame, index=False).to_numpy(np.uint64)
    groups = [set(hashes[p].tolist()) for p in parts]
    require(all(not groups[i].intersection(groups[j]) for i in range(3) for j in range(i)),
            'Duplicate feature groups cross a V36 partition')
    return parts


def load_inputs(request, seed, *, label_scope):
    split, classes = validate_request(request, seed)
    train = pd.read_csv(request['train_csv'])
    target = request['target']
    require(target in train, 'Missing training target column')
    frame = train.drop(columns=[target] + request['id_columns'])
    require('label' not in frame.columns, 'UNSW binary ground-truth label is not a predictor')
    parts = validate_partitions(frame, split)
    require(label_scope in ('development', 'confirmation', 'all'), 'Unknown label scope')
    allowed = np.concatenate(parts[:2]) if label_scope == 'development' else parts[2] if label_scope == 'confirmation' else np.arange(len(train))
    labels = train[target].iloc[allowed]
    require(not labels.isna().any() and set(labels.astype(str)).issubset(set(classes)), 'Selected label scope contains invalid targets')
    y = np.full(len(train), -1, dtype=np.int64)
    y[allowed] = labels.astype(str).map({v: i for i, v in enumerate(classes)}).to_numpy(np.int64)
    if label_scope in ('development', 'all'):
        require(set(y[parts[0]]) == set(range(len(classes))), 'Fit lacks a target class')
    return frame, y, parts, classes


class AnchorFeatures:
    def fit(self, frame):
        self.columns = list(frame.columns)
        self.categorical = [c for c in self.columns if not pd.api.types.is_numeric_dtype(frame[c])]
        self.medians = {c: float(pd.to_numeric(frame[c], errors='coerce').replace([np.inf, -np.inf], np.nan).median())
                        for c in self.columns if c not in self.categorical}
        self.medians = {c: v if np.isfinite(v) else 0. for c, v in self.medians.items()}
        return self
    def transform(self, frame):
        require(list(frame.columns) == self.columns, 'Anchor predictor schema changed')
        out = frame.copy()
        for c in self.columns:
            if c in self.categorical: out[c] = out[c].fillna('<missing>').astype(str)
            else: out[c] = pd.to_numeric(out[c], errors='coerce').replace([np.inf, -np.inf], np.nan).fillna(self.medians[c])
        return out


def fit_anchor(frame, y, valid_frame, valid_y, *, seed, threads, locked_epochs=None):
    from catboost import CatBoostClassifier
    prep = AnchorFeatures().fit(frame)
    parameters = dict(iterations=int(locked_epochs or 2000), depth=7, learning_rate=.04,
        l2_leaf_reg=5., loss_function='MultiClass', random_seed=seed, task_type='GPU',
        devices='0', thread_count=threads, allow_writing_files=False, verbose=False,
        cat_features=prep.categorical)
    full = locked_epochs is not None
    require((valid_frame is None and valid_y is None) if full else valid_frame is not None,
        'Anchor refit must not use validation')
    start = time.monotonic()
    model = CatBoostClassifier(**parameters)
    kwargs = {} if full else dict(eval_set=(prep.transform(valid_frame), valid_y), early_stopping_rounds=100, use_best_model=True)
    model.fit(prep.transform(frame), y, **kwargs)
    require(not full or model.tree_count_ == locked_epochs, 'Anchor full refit iterations differ')
    return {'family': 'anchor_catboost', 'pipeline': prep, 'model': model,
        'metadata': {'best_epoch': int(model.tree_count_), 'full_refit_completed': full,
            'wall_seconds': time.monotonic() - start, 'device': 'cuda', 'fixed_comparison_anchor': True}}


def bundle_save(bundle, directory):
    directory = Path(directory)
    if bundle['family'] != 'anchor_catboost': return adapter.save_model(bundle, directory)
    directory.mkdir(exist_ok=False)
    with (directory / 'pipeline.pkl').open('xb') as stream:
        pickle.dump({k: v for k, v in bundle.items() if k != 'model'}, stream, protocol=5)
    bundle['model'].save_model(str(directory / 'anchor.cbm'))


def bundle_load(directory):
    directory = Path(directory)
    if not (directory / 'anchor.cbm').exists(): return adapter.load_model(directory)
    from catboost import CatBoostClassifier
    with (directory / 'pipeline.pkl').open('rb') as stream: bundle = pickle.load(stream)
    bundle['model'] = CatBoostClassifier().load_model(str(directory / 'anchor.cbm'))
    return bundle


def predict(bundle, frame, n_classes):
    value = bundle['model'].predict_proba(bundle['pipeline'].transform(frame)) if bundle['family'] == 'anchor_catboost' else adapter.predict_model(bundle, frame)
    return adapter.check_probabilities(value, len(frame), n_classes)


def score(y, probability, classes):
    labels = np.arange(len(classes)); prediction = probability.argmax(axis=1)
    return {'macro_f1': float(f1_score(y, prediction, labels=labels, average='macro', zero_division=0)),
        'per_class': classification_report(y, prediction, labels=labels, target_names=classes, zero_division=0, output_dict=True),
        'confusion_matrix': confusion_matrix(y, prediction, labels=labels).tolist(),
        'rows': len(y), 'class_support': np.bincount(y, minlength=len(classes)).tolist()}


def row_id_sha(frame, id_columns):
    require(id_columns and all(c in frame for c in id_columns), 'Prediction identifiers missing')
    value = frame[id_columns].astype(str).values.tolist()
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def fit_dispatch(frame, y, valid_frame, valid_y, *, family, classes, seed, threads, seconds, locked_epochs=None):
    if family == 'anchor_catboost':
        return fit_anchor(frame, y, valid_frame, valid_y, seed=seed, threads=threads, locked_epochs=locked_epochs)
    return adapter.fit_model(frame, y, valid_frame, valid_y, family=family,
        n_classes=len(classes), seed=seed, threads=threads, seconds=seconds, device='cuda', locked_epochs=locked_epochs)


def worker(stage_path):
    spec = read(stage_path); output = Path(spec['output']); start = time.monotonic(); cpu_start = time.process_time()
    # The parent checks the full metadata barrier before any child. Bind its receipt.
    barrier = read(spec['barrier_receipt'])
    require(sha(spec['barrier_receipt']) == spec['barrier_sha256'] and barrier['ready'] is True
        and barrier['plan_sha256'] == PROTOCOL_SHA and barrier['terminal_count'] == 2,
        'Missing parent barrier proof')
    request = read(spec['input_request'])
    scope = {'search': 'development', 'confirmation': 'confirmation', 'refit': 'all'}
    require(spec['stage'] in scope, 'Unknown stage')
    # Verify irreversible stage prerequisites before encoding/scoring that label scope.
    if spec['stage'] == 'confirmation':
        require(sha(spec['lock_path']) == spec['lock_sha256'], 'Locked choice changed before confirmation access')
        locked = read(spec['lock_path'])
        require(locked['selected_family'] in FAMILIES and locked['anchor_family'] == 'anchor_catboost', 'Invalid locked choice')
    elif spec['stage'] == 'refit':
        require(sha(spec['confirmation_result']) == spec['confirmation_sha256'], 'Confirmation proof changed before refit')
        require(read(spec['confirmation_result'])['final_family'] in FAMILIES, 'Invalid confirmed family')
    frame, y, parts, classes = load_inputs(request, spec['seed'], label_scope=scope[spec['stage']])
    fit, valid, confirmation = parts
    if spec['stage'] == 'search':
        bundle = fit_dispatch(frame.iloc[fit], y[fit], frame.iloc[valid], y[valid],
            family=spec['family'], classes=classes, seed=spec['seed'], threads=spec['threads'], seconds=spec['seconds'])
        prediction = predict(bundle, frame.iloc[valid], len(classes))
        bundle_save(bundle, output / 'model')
        np.save(output / 'valid_probabilities.npy', prediction, allow_pickle=False)
        value = {'status': 'PASS', 'stage': 'search', 'family': spec['family'],
            'development': score(y[valid], prediction, classes), 'fit': bundle['metadata'],
            'confirmation_queried': False, 'model_dir': str(output / 'model')}
    elif spec['stage'] == 'confirmation':
        lock = read(spec['lock_path'])
        require(sha(spec['lock_path']) == spec['lock_sha256'], 'Locked choice changed')
        require(lock['selected_family'] in FAMILIES and lock['anchor_family'] == 'anchor_catboost', 'Unknown confirmation recipe')
        family = lock['selected_family']; values = {}
        for name in dict.fromkeys((family, 'anchor_catboost')):
            model_dir = Path(spec['study_output']) / name / 'model'
            value = predict(bundle_load(model_dir), frame.iloc[confirmation], len(classes))
            values[name] = score(y[confirmation], value, classes)
        gain = values[family]['macro_f1'] - values['anchor_catboost']['macro_f1']
        selected = family if gain >= 0 else 'anchor_catboost'
        value = {'status': 'PASS', 'stage': 'confirmation', 'locked_choice_sha256': spec['lock_sha256'],
            'compared_families': list(values), 'scores': values, 'paired_macro_f1_gain': gain,
            'final_family': selected, 'guard': 'locked_selected_nonworse_than_fixed_anchor_else_anchor',
            'single_confirmation_comparison': True, 'no_reselection_of_other_source_family': True}
    elif spec['stage'] == 'refit':
        confirmation_result = read(spec['confirmation_result'])
        require(sha(spec['confirmation_result']) == spec['confirmation_sha256'], 'Confirmation proof changed')
        family = confirmation_result['final_family']
        search_result = read(Path(spec['study_output']) / family / 'result.json')
        require(search_result['status'] == 'PASS' and search_result['family'] == family, 'Selected search fit missing')
        epochs = int(search_result['fit']['best_epoch'])
        bundle = fit_dispatch(frame, y, None, None, family=family, classes=classes,
            seed=spec['seed'], threads=spec['threads'], seconds=spec['seconds'], locked_epochs=epochs)
        require(bundle['metadata']['full_refit_completed'] is True, 'Refit did not complete locked recipe')
        test = pd.read_csv(request['test_features_csv'])
        require(request['target'] not in test, 'Test features unexpectedly contain a target')
        test_x = test.drop(columns=request['id_columns'])
        prediction = predict(bundle, test_x, len(classes))
        bundle_save(bundle, output / 'model')
        path = output / 'predictions.npy'; np.save(path, prediction, allow_pickle=False)
        value = {'status': 'PASS', 'stage': 'refit', 'family': family, 'fit': bundle['metadata'],
            'locked_epochs': epochs, 'trained_on_all_allowed_rows': len(frame),
            'output_kind': 'probabilities', 'classes': classes, 'prediction_path': str(path),
            'prediction_sha256': sha(path), 'prediction_rows': len(test), 'prediction_shape': list(prediction.shape),
            'test_row_id_sha256': row_id_sha(test, request['id_columns']),
            'test_row_id_hash_algorithm': 'sha256(UTF8 JSON compact ensure_ascii=false of stringified id-column row lists)',
            'external_labels_read': False, 'external_metrics_computed': False}
    else:
        raise ValueError('Unknown stage')
    value.update(wall_seconds=time.monotonic() - start, cpu_seconds=time.process_time() - cpu_start,
        peak_worker_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        timing_scope='worker body after module imports', completed_utc=utc())
    write_new(output / 'result.json', value)


def process_identity(pid):
    stat = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
    return {'pid': pid, 'start_ticks': int(stat[19]),
        'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        'pid_namespace': os.readlink(f'/proc/{pid}/ns/pid')}


def run_stage(spec, directory, *, timeout):
    directory.mkdir(exist_ok=False); spec['output'] = str(directory)
    path = directory / 'stage_request.json'; write_new(path, spec)
    with (directory / 'worker.log').open('x') as log:
        process = subprocess.Popen([str(GPU_PYTHON), str(Path(__file__).resolve()), '--stage-request', str(path)],
            stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        write_new(directory / 'launch.json', {'process': process_identity(process.pid),
            'stage_request_sha256': sha(path), 'started_utc': utc(), 'timeout_seconds': timeout})
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill(); process.wait(); code = -9
    result_path = directory / 'result.json'
    if code != 0 or not result_path.exists():
        if result_path.exists():
            value = read(result_path)
            require(value.get('status') == 'FAIL', 'Nonzero worker exit with a success artifact')
            return value
        value = {'status': 'FAIL', 'stage': spec['stage'], 'family': spec.get('family'),
            'returncode': code, 'error': 'stage_timeout' if code == -9 else 'stage_failed',
            'no_retry': True, 'completed_utc': utc()}
        if not result_path.exists(): write_new(result_path, value)
        return value
    return read(result_path)


def choose_lock(results):
    require(results.get('anchor_catboost', {}).get('status') == 'PASS', 'Fixed anchor did not complete')
    eligible = [name for name in FAMILIES if results.get(name, {}).get('status') == 'PASS']
    # Fixed order breaks exact ties in favour of the anchor, never a second confirmation.
    chosen = max(eligible, key=lambda name: results[name]['development']['macro_f1'])
    return {'selected_family': chosen, 'anchor_family': 'anchor_catboost',
        'rule': 'highest_development_macro_f1_fixed_family_order_ties',
        'development_scores': {name: results[name]['development']['macro_f1'] for name in eligible},
        'ineligible': [name for name in FAMILIES if name not in eligible],
        'confirmation_not_yet_scored': True, 'locked_utc': utc()}


def study(args):
    require(2700 <= args.seconds <= 10800 and 1 <= args.threads <= 8, 'Study budget must be 45 min–3 h / at most 8 threads')
    require(Path(sys.executable).resolve() == GPU_PYTHON.resolve() and Path(sys.prefix) == GPU_PYTHON.parent.parent,
            'Use the existing dedicated GPU runtime')
    start = time.monotonic(); deadline = start + args.seconds
    output = args.output_dir.resolve(); output.mkdir(parents=True, exist_ok=False)
    write_new(output / 'launch_intent.json', {'started_utc': utc(), 'seconds': args.seconds,
        'seed': args.seed, 'threads': args.threads, 'input_request_sha256': sha(args.input_request), 'no_retry': True})
    barrier = v36_barrier()
    barrier_path = output / 'v36_barrier.json'; write_new(barrier_path, barrier)
    request = read(args.input_request)
    _, classes = validate_request(request, args.seed)
    validate_study_source()
    write_new(output / 'classes.json', classes)
    common = {'input_request': str(args.input_request.resolve()), 'seed': args.seed, 'threads': args.threads,
        'barrier_receipt': str(barrier_path), 'barrier_sha256': sha(barrier_path), 'study_output': str(output)}
    results = {}
    for family, fraction in [('anchor_catboost', .06), ('tabnet', .25), ('cnn_bilstm', .25)]:
        budget = int(args.seconds * fraction)
        require(deadline - time.monotonic() > budget + args.seconds * .35, 'Insufficient reserved full-refit time')
        spec = dict(common, stage='search', family=family, seconds=max(1, budget - 20))
        results[family] = run_stage(spec, output / family, timeout=budget)
    lock_path = output / 'locked_choice.json'; write_new(lock_path, choose_lock(results))
    confirmation = run_stage(dict(common, stage='confirmation', lock_path=str(lock_path), lock_sha256=sha(lock_path)),
        output / 'confirmation', timeout=min(120, max(1, deadline - time.monotonic() - args.seconds * .32)))
    require(confirmation['status'] == 'PASS', 'Locked confirmation failed; no replacement evaluation')
    conf_path = output / 'confirmation/result.json'
    remaining = deadline - time.monotonic() - 20
    require(remaining > 60, 'No full-refit budget remains')
    final = run_stage(dict(common, stage='refit', seconds=remaining - 10,
        confirmation_result=str(conf_path), confirmation_sha256=sha(conf_path)), output / 'final_refit', timeout=remaining)
    require(final['status'] == 'PASS', 'Selected full refit failed; no prediction fallback')
    source_path = Path(final['prediction_path']); dest = output / 'predictions.npy'
    with source_path.open('rb') as inp, dest.open('xb') as out:
        while block := inp.read(1024 * 1024): out.write(block)
    require(sha(dest) == final['prediction_sha256'], 'Published prediction changed')
    result = dict(final, prediction_path=str(dest), status='PASS',
        classification='manual_development_diagnostic', paper_score_reproduced=False,
        source_architectures_attempted=['tabnet', 'cnn_bilstm'], fixed_anchor='anchor_catboost',
        source_architectures_completed=[name for name in ('tabnet', 'cnn_bilstm') if results[name]['status'] == 'PASS'],
        development={name: value.get('development') for name, value in results.items()},
        stage_status={name: value['status'] for name, value in results.items()}, confirmation=confirmation,
        elapsed_wall_seconds=time.monotonic() - start, requested_seconds=args.seconds,
        measured_worker_cpu_seconds=sum(value.get('cpu_seconds', 0.) for value in results.values())
            + confirmation.get('cpu_seconds', 0.) + final.get('cpu_seconds', 0.),
        v36_protocol_sha256=PROTOCOL_SHA, input_request_sha256=sha(args.input_request),
        source_provenance_sha256=sha(HERE / 'source_provenance.json'),
        study_plan_sha256=sha(HERE / 'study_plan.json'), completed_utc=utc())
    write_new(output / 'result.json', result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-request', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--seconds', type=int, default=10800)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--seed', type=int, default=20261028)
    parser.add_argument('--stage-request', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.stage_request:
            worker(args.stage_request)
        else:
            require(args.input_request is not None and args.output_dir is not None, 'Input request and output directory required')
            study(args)
    except Exception as exc:
        output = Path(read(args.stage_request)['output']) if args.stage_request else args.output_dir
        if output and output.exists() and not (output / 'result.json').exists():
            write_new(output / 'result.json', {'status': 'FAIL', 'error_type': type(exc).__name__,
                'error': str(exc)[:1000], 'no_retry': True, 'external_labels_read': False,
                'completed_utc': utc()})
        raise


if __name__ == '__main__': main()
