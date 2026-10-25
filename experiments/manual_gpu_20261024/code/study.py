#!/usr/bin/env python3
"""Independent GPU manual research, with identical supplied agent partitions.

Only candidate workers receive labels for fit/validation. Confirmation labels
are consulted once, after decision_locked.json; outer labels are evaluator-only.
This controller neither calls an LLM nor edits any agent implementation.
Hardware differs from the eight-CPU live agents: one low-priority CPU thread
plus one CUDA GPU. CPU-only reference families are recorded explicitly.
"""
from __future__ import annotations

import argparse
import copy
import ctypes
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import pickle
import signal
import socket
import subprocess
import sys
import time
import traceback


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False,
                  default=lambda v: v.item() if hasattr(v, 'item') else str(v))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def no_network():
    def denied(*args, **kwargs):
        raise RuntimeError('Network disabled in manual research')
    socket.socket.connect = denied
    socket.socket.connect_ex = denied
    socket.create_connection = denied


def module(path, source):
    path = Path(path)
    sys.path[:0] = [str(path.parent), str(source)]
    spec = importlib.util.spec_from_file_location('manual_research_adapter', path)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = obj
    spec.loader.exec_module(obj)
    return obj


def score(y, prediction, task_type):
    import numpy as np
    y = np.asarray(y)
    p = np.asarray(prediction)
    require(np.isfinite(p).all(), 'Nonfinite prediction')
    if task_type == 'regression':
        require(p.shape == y.shape, 'Regression prediction alignment')
        return float(np.sqrt(np.mean(np.square(p - y))))
    require(p.ndim == 2 and p.shape[0] == len(y), 'Class prediction alignment')
    require((p >= 0).all() and (p.sum(1) > 0).all(), 'Invalid probabilities')
    k = p.shape[1]
    hard = p.argmax(1)
    tp = np.bincount(y[hard == y], minlength=k)
    return float(np.mean(2 * tp / np.maximum(np.bincount(y, minlength=k) +
                                          np.bincount(hard, minlength=k), 1)))


def utility(value, task_type):
    return -value if task_type == 'regression' else value


def prediction_mix(records, weights, key='valid'):
    import numpy as np
    values = [np.asarray(records[i][key], dtype=float) * float(w) for i, w in weights.items()]
    return np.sum(values, axis=0)


def ensemble_search(records, y, task_type, max_members=4):
    """Score complete blends, including useful individually weak components.

    Weights are development-only. Caruana-style selection with replacement is
    bounded here by computation/time, not by component quality vetoes. A fixed
    equal family vote is included as the explicit WiDS-style hypothesis.
    """
    ordered = sorted(records, key=lambda k: utility(records[k]['score'], task_type), reverse=True)
    require(bool(ordered), 'No successful candidates')
    # Keep the best representatives per family plus the leading recipes. There
    # is no score threshold relative to the baseline for family representatives.
    by_family = {}
    for k in ordered:
        by_family.setdefault(records[k]['recipe']['family'], k)
    pool = list(dict.fromkeys(ordered[:8] + list(by_family.values())))
    best = {'weights': {ordered[0]: 1.}, 'score': records[ordered[0]]['score'], 'kind': 'single'}
    audits = []

    def consider(weights, kind):
        nonlocal best
        value = score(y, prediction_mix(records, weights), task_type)
        audits.append({'kind': kind, 'weights': weights, 'score': value})
        if utility(value, task_type) > utility(best['score'], task_type) + 1e-12:
            best = {'weights': dict(weights), 'score': value, 'kind': kind}
        return value

    # Explicit equal vote of four different model families, when available.
    desired = ('catboost', 'lightgbm', 'xgboost', 'mlp')
    if task_type == 'regression' and all(f in by_family for f in desired):
        consider({by_family[f]: .25 for f in desired}, 'fixed_four_family_vote')
    counts = {ordered[0]: 1}
    for step in range(1, 25):
        options = []
        for k in pool:
            if k not in counts and len(counts) >= max_members:
                continue
            candidate = dict(counts)
            candidate[k] = candidate.get(k, 0) + 1
            weights = {i: n / (step + 1) for i, n in candidate.items()}
            value = consider(weights, 'greedy_with_replacement')
            options.append((utility(value, task_type), k, candidate))
        if not options:
            break
        counts = max(options, key=lambda t: (t[0], t[1]))[2]
    best['audit'] = audits
    best['pool'] = pool
    return best


def child_setup(parent_pid):
    # Avoid orphan fits if the outer study supervisor terminates this process.
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)
    if os.getppid() != parent_pid:
        os.kill(os.getpid(), signal.SIGKILL)


def worker(request_path):
    started = time.monotonic()
    req = read(request_path)
    no_network()
    import numpy as np
    output = Path(req['output'])
    try:
        adapter = module(req['module'], req['source'])
        with Path(req['input']).open('rb') as f:
            data = pickle.load(f)
        require('y_confirmation' not in data and 'y_outer' not in data, 'Forbidden target in worker payload')
        result = adapter.fit_predict(
            data['X_fit'], data['y_fit'], data['X_stop'], data['y_stop'], data['X_query'],
            recipe=req['recipe'], n_classes=req['n_classes'], seed=req['seed'],
            threads=req['threads'], max_seconds=max(1., req['max_seconds'] - (time.monotonic() - started)),
            refit=req['refit'], task_metadata=data['task_metadata'])
        query = np.asarray(result['test_pred'], dtype=np.float64)
        valid = (np.asarray(result['valid_pred'], dtype=np.float64)
                 if result.get('valid_pred') is not None else np.empty(0))
        require(len(query) == len(data['X_query']) and np.isfinite(query).all(), 'Invalid query predictions')
        if data['X_stop'] is not None:
            score(data['y_stop'], valid, req['task_type'])
        if req['task_type'] == 'classification':
            require(query.shape == (len(data['X_query']), req['n_classes']) and
                    (query >= 0).all() and (query.sum(1) > 0).all(), 'Invalid global probability axis')
        meta = result.get('metadata', {})
        require(not meta.get('ignored_parameters') and not meta.get('ignored_params'), 'Silently ignored requested parameter')
        np.savez_compressed(output / 'predictions.npz', valid=valid, query=query)
        write_new(output / 'result.json', {'passed': True, 'metadata': meta,
                  'best_iteration': result.get('best_iteration'),
                  'wall_seconds': time.monotonic() - started})
        return 0
    except Exception as exc:
        write_new(output / 'result.json', {'passed': False, 'error_type': type(exc).__name__,
                  'error': str(exc)[-1800:], 'wall_seconds': time.monotonic() - started,
                  'traceback': traceback.format_exc()[-4500:]})
        return 1


def run_fit(root, plan, case_name, payload, recipe, number, seconds, refit=False):
    import numpy as np
    directory = root / ('refits' if refit else 'trials') / str(number).zfill(5)
    directory.mkdir(parents=True, exist_ok=False)
    req = {'module': plan['modules'][case_name], 'source': plan['source_path'],
           'input': str(payload), 'output': str(directory), 'recipe': recipe,
           'seed': plan['settings']['seed'], 'threads': plan['settings']['threads'],
           'n_classes': len(plan['cases'][case_name]['metadata'].get('class_labels') or []) or 1,
           'task_type': plan['cases'][case_name]['metadata']['task_type'],
           'max_seconds': seconds, 'refit': refit}
    path = directory / 'request.json'
    write_new(path, req)
    started = time.monotonic()
    parent_pid = os.getpid()
    with (directory / 'worker.log').open('xb') as f:
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--worker', str(path)],
                                   stdout=f, stderr=subprocess.STDOUT, start_new_session=True,
                                   preexec_fn=lambda: child_setup(parent_pid))
        timed_out = False
        try:
            code = process.wait(timeout=max(1., seconds))
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGKILL)
            code = process.wait()
    elapsed = time.monotonic() - started
    result = read(directory / 'result.json') if (directory / 'result.json').is_file() else {}
    passed = code == 0 and result.get('passed') is True and not timed_out
    receipt = {'passed': passed, 'returncode': code, 'hard_timeout': timed_out, 'wall_seconds': elapsed,
               'recipe': recipe, 'result': result, 'automatic_retry': False}
    write_new(directory / 'receipt.json', receipt)
    if not passed:
        return receipt, None
    with np.load(directory / 'predictions.npz', allow_pickle=False) as p:
        arrays = {key: p[key] for key in ('valid', 'query')}
    return receipt, arrays


def validate_partitions(split, total):
    import numpy as np
    parts = [np.asarray(split[name], dtype=np.int64) for name in
             ('train_indices', 'valid_indices', 'confirmation_indices', 'excluded_indices')]
    union = np.concatenate(parts)
    require(len(union) == total and len(np.unique(union)) == total and
            (union >= 0).all() and (union < total).all(), 'Partition overlap, omission or bounds')
    require(len(parts[0]) and len(parts[1]), 'Empty fit or validation')
    return parts


def diagnostics(y, p, task_type, class_labels=None):
    import numpy as np
    result = {'metric': score(y, p, task_type), 'rows': len(y)}
    if task_type == 'regression':
        residual = np.asarray(p) - y
        result.update(mae=float(np.abs(residual).mean()), bias=float(residual.mean()),
                      absolute_error_quantiles=np.quantile(np.abs(residual), [.5, .9, .95, .99]).tolist())
    else:
        from sklearn.metrics import classification_report, confusion_matrix, log_loss
        hard = p.argmax(1)
        labels = list(range(len(class_labels)))
        result.update(per_class=classification_report(y, hard, labels=labels, target_names=class_labels,
                                                     output_dict=True, zero_division=0),
                      confusion_matrix=confusion_matrix(y, hard, labels=labels).tolist(),
                      log_loss=float(log_loss(y, p, labels=labels)))
    return result


def reserve_seconds(records, decision, train_ratio):
    if not decision:
        return 650.
    cost = sum(records[k]['wall_seconds'] * train_ratio * 1.5 for k in decision['weights'])
    return max(650., cost + 180.)


def attempt(protocol, case_name):
    started = time.monotonic()
    plan = read(protocol)
    settings = plan['settings']
    deadline = started + settings['seconds']
    root = Path(protocol).parent / 'runs' / case_name
    root.mkdir(parents=True, exist_ok=True)
    require(not (root / 'started.json').exists(), 'Attempt already started; no retry')
    write_new(root / 'started.json', {'plan_sha256': sha(protocol), 'case': case_name,
              'started_unix': time.time(), 'budget_seconds': settings['seconds'], 'automatic_retry': False})
    no_network()
    prediction_path = None
    final_passed = False
    error = None
    try:
        import numpy as np
        import pandas as pd
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        adapter = module(plan['modules'][case_name], plan['source_path'])
        case = plan['cases'][case_name]
        meta = case['metadata']
        task_type = meta['task_type']
        labels = meta.get('class_labels')
        split_record = plan['splits'][case_name]
        require(sha(split_record['path']) == split_record['sha256'], 'Split seal differs')
        split = read(split_record['path'])
        data_dir = Path(case['path']) / 'data'
        for name, expected in case['input_sha256'].items():
            require(sha(Path(case['path']) / name) == expected, 'Input seal differs: ' + name)
        train = pd.read_csv(data_dir / 'train.csv')
        test = pd.read_csv(data_dir / 'test.csv')
        fit_idx, valid_idx, confirm_idx, excluded = validate_partitions(split, len(train))
        constructor = read(plan['constructors'][case_name]['path'])
        feature_columns = [c for c in train if c != meta['target'] and c not in meta['id_columns']]
        X = train[feature_columns]
        X_test = test[feature_columns]

        def target(indices):
            raw = train.iloc[indices][meta['target']]
            if task_type == 'classification':
                encoded = raw.map({v: i for i, v in enumerate(labels)})
                require(encoded.notna().all(), 'Unknown class label')
                return encoded.to_numpy(dtype=np.int64)
            return raw.to_numpy(dtype=float)

        y_fit, y_valid = target(fit_idx), target(valid_idx)
        task_metadata = {'task_type': task_type, 'metric': meta['metric'],
                         'time_column': meta.get('time_column'), 'split_info': constructor['split_info'],
                         'class_labels': labels, 'id_columns': meta['id_columns'],
                         'execution_device': plan.get('execution_device', 'cuda'),
                         'imputation_limits': {'trees': 8, 'iterations': 2, 'nearest_features': 6}}
        query = pd.concat([X.iloc[confirm_idx], X_test], ignore_index=True)
        payload = root / 'development.pkl'
        with payload.open('xb') as f:
            pickle.dump({'X_fit': X.iloc[fit_idx].reset_index(drop=True), 'y_fit': y_fit,
                         'X_stop': X.iloc[valid_idx].reset_index(drop=True), 'y_stop': y_valid,
                         'X_query': query, 'task_metadata': task_metadata}, f, protocol=5)
        initial = adapter.initial_candidates()
        require(bool(initial), 'Empty anchor portfolio')
        # Diverse CPU anchors remain informative, but sustained adaptive search
        # uses GPU-capable families to avoid competing with the active CPU suite.
        tune_families = (('catboost', 'xgboost', 'mlp') if task_type == 'regression'
                         else ('catboost', 'xgboost', 'tabm'))
        studies = {family: optuna.create_study(direction='maximize',
                   sampler=optuna.samplers.TPESampler(seed=settings['seed'] + i, n_startup_trials=3))
                   for i, family in enumerate(tune_families)}
        records, trial_log = {}, []
        seen = set()
        decision = None
        idx, search_idx = 0, 0
        baseline_id = None
        ratio = len(train) / len(fit_idx)
        while True:
            remaining = deadline - time.monotonic()
            reserve = reserve_seconds(records, decision, ratio)
            if remaining <= reserve + 25. or time.monotonic() - started >= settings['seconds'] * .78:
                break
            trial = None
            if idx < len(initial):
                recipe = copy.deepcopy(initial[idx])
            else:
                family = tune_families[search_idx % len(tune_families)]
                search_idx += 1
                trial = studies[family].ask()
                recipe = adapter.suggest_candidate(trial, family, settings['seed'])
            fingerprint = copy.deepcopy(recipe)
            fingerprint.pop('name', None)
            fingerprint.pop('seed', None)
            key = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
            if key in seen:
                if trial is not None:
                    studies[family].tell(trial, state=optuna.trial.TrialState.PRUNED)
                idx += 1
                continue
            seen.add(key)
            allowance = min(240. if recipe['family'] in ('mlp', 'tabm') else 180., remaining - reserve - 15.)
            rec, predictions = run_fit(root, plan, case_name, payload, recipe, idx, allowance)
            entry = {'number': idx, 'fingerprint': key, 'recipe': recipe, 'passed': rec['passed'],
                     'wall_seconds': rec['wall_seconds'], 'hard_timeout': rec['hard_timeout'],
                     'result': rec['result']}
            if predictions is not None:
                value = score(y_valid, predictions['valid'], task_type)
                trial_id = str(idx)
                records[trial_id] = {**predictions, 'recipe': recipe, 'score': value,
                                     'wall_seconds': rec['wall_seconds'], 'best_iteration': rec['result'].get('best_iteration')}
                entry.update(validation_score=value, prediction_sha256=sha(root / 'trials' / str(idx).zfill(5) / 'predictions.npz'))
                if idx == 0:
                    baseline_id = trial_id
                decision = ensemble_search(records, y_valid, task_type)
                if trial is not None:
                    studies[family].tell(trial, utility(value, task_type))
            elif trial is not None:
                studies[family].tell(trial, state=optuna.trial.TrialState.FAIL)
            trial_log.append(entry)
            with (root / 'progress.jsonl').open('a') as f:
                f.write(json.dumps({'trial': idx, 'family': recipe['family'], 'passed': rec['passed'],
                         'score': entry.get('validation_score'), 'best_ensemble_score': decision['score'] if decision else None,
                         'elapsed_seconds': time.monotonic() - started, 'remaining_seconds': deadline - time.monotonic()}, allow_nan=False) + '\n')
            idx += 1
        require(baseline_id is not None, 'Fixed reference failed; manual comparison cannot qualify')
        require(decision is not None, 'All research candidates failed')
        write_new(root / 'search.json', {'trials': trial_log, 'successful': len(records), 'attempted': len(trial_log),
                  'elapsed_seconds': time.monotonic() - started, 'llm_calls': 0,
                  'validation_adaptive': True, 'confirmation_labels_used': False,
                  'execution_device': plan.get('execution_device', 'cuda'),
                  'gpu_hpo_families': list(tune_families), 'resource_matched_to_agent': False,
                  'outer_labels_used': False, 'studies': {k: len(s.trials) for k, s in studies.items()}})
        # No model fitting or adaptive hypothesis selection after this lock.
        decision['baseline_id'] = baseline_id
        decision['baseline_score'] = records[baseline_id]['score']
        decision['validation_diagnostics'] = diagnostics(y_valid, prediction_mix(records, decision['weights']), task_type, labels)
        decision['member_recipes'] = {k: records[k]['recipe'] for k in decision['weights']}
        decision['elapsed_seconds'] = time.monotonic() - started
        decision['rule'] = 'best_complete_validation_blend_then_one_confirmation_comparison_with_fixed_first_reference'
        write_new(root / 'decision_locked.json', decision)
        selected_weights = dict(decision['weights'])
        if len(confirm_idx):
            y_confirmation = target(confirm_idx)
            proposed = prediction_mix(records, selected_weights, 'query')[:len(confirm_idx)]
            reference = records[baseline_id]['query'][:len(confirm_idx)]
            challenger_score = score(y_confirmation, proposed, task_type)
            reference_score = score(y_confirmation, reference, task_type)
            accepted = utility(challenger_score, task_type) >= utility(reference_score, task_type)
            write_new(root / 'confirmation.json', {'decision_sha256': sha(root / 'decision_locked.json'),
                      'challenger': diagnostics(y_confirmation, proposed, task_type, labels),
                      'reference': diagnostics(y_confirmation, reference, task_type, labels),
                      'accepted': accepted, 'rule': 'single_locked_challenger_must_not_degrade_reference_point_metric',
                      'statistical_significance_claimed': False, 'adaptive_reuse': False})
            if not accepted:
                selected_weights = {baseline_id: 1.}
        else:
            write_new(root / 'confirmation.json', {'available': False,
                      'reason': 'exact_agent_temporal_split_has_no_safe_reserved_confirmation',
                      'random_split_substituted': False})
        # Refit only the locked recipe(s), at their observed stopping iterations.
        refit_payload = root / 'refit.pkl'
        with refit_payload.open('xb') as f:
            pickle.dump({'X_fit': X.reset_index(drop=True), 'y_fit': target(np.arange(len(train))),
                         'X_stop': None, 'y_stop': None, 'X_query': X_test,
                         'task_metadata': task_metadata}, f, protocol=5)
        write_new(root / 'refit_plan.json', {'weights': selected_weights, 'decision_sha256': sha(root / 'decision_locked.json'),
                  'remaining_seconds': deadline - time.monotonic(), 'rounds': {k: records[k]['best_iteration'] for k in selected_weights}})
        refit_predictions = {}
        refit_results = []
        members = list(selected_weights)
        for i, k in enumerate(members):
            require(deadline - time.monotonic() > 10., 'No remaining full-refit budget')
            recipe = copy.deepcopy(records[k]['recipe'])
            rounds = records[k]['best_iteration']
            require(rounds is not None and int(rounds) > 0, 'Missing fixed refit iteration count')
            recipe.setdefault('params', {})['best_iteration'] = int(rounds)
            expected = [max(10., records[m]['wall_seconds'] * ratio * 1.5) for m in members[i:]]
            allowance = max(1., (deadline - time.monotonic() - 8.) * expected[0] / sum(expected))
            rec, pred = run_fit(root, plan, case_name, refit_payload, recipe, int(k), allowance, refit=True)
            refit_results.append({'member': k, **rec})
            require(pred is not None, 'Locked full refit failed; no automatic fallback or retry')
            refit_predictions[k] = pred['query']
        prediction = sum(refit_predictions[k] * selected_weights[k] for k in selected_weights)
        require(np.isfinite(prediction).all() and len(prediction) == len(test), 'Final prediction integrity')
        np.savez_compressed(root / 'final_predictions.npz', prediction=prediction,
                            row_ids=test[meta['id_columns'][0]].astype(str).to_numpy(dtype=str))
        submission = test[meta['id_columns']].copy()
        submission[meta['output_column']] = ([labels[i] for i in prediction.argmax(1)]
                                              if task_type == 'classification' else prediction)
        prediction_path = root / 'submission.csv'
        submission.to_csv(prediction_path, index=False)
        write_new(root / 'refit.json', {'results': refit_results, 'weights': selected_weights,
                  'elapsed_seconds': time.monotonic() - started, 'full_supplied_train_rows': len(train),
                  'outer_labels_used': False, 'prediction_sha256': sha(prediction_path)})
        final_passed = time.monotonic() - started <= settings['seconds']
        if not final_passed:
            error = 'Budget exceeded during publication'
    except Exception as exc:
        error = type(exc).__name__ + ': ' + str(exc)[-1800:]
        write_new(root / 'failure.json', {'error': error, 'traceback': traceback.format_exc()[-6000:],
                  'automatic_retry': False, 'outer_labels_used': False})
    finally:
        write_new(root / 'receipt.json', {'completed': True, 'passed': final_passed, 'error': error,
                  'case': case_name, 'plan_sha256': sha(protocol), 'wall_seconds': time.monotonic() - started,
                  'prediction_path': str(prediction_path) if prediction_path else None,
                  'prediction_sha256': sha(prediction_path) if prediction_path else None,
                  'internal_summary_path': str(root / 'search.json'), 'outer_labels_used': False,
                  'outer_labels_read': False, 'retry_or_fallback': False,
                  'automatic_retry': False, 'llm_calls': 0})
    return 0 if final_passed else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', type=Path)
    parser.add_argument('--protocol', type=Path)
    parser.add_argument('--case')
    args = parser.parse_args()
    raise SystemExit(worker(args.worker) if args.worker else attempt(args.protocol, args.case))
