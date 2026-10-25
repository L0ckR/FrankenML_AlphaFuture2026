#!/usr/bin/env python3
"""Time-budgeted manual research, with identical supplied agent partitions.

Only candidate workers receive labels for fit/validation. Confirmation labels
are consulted once, after decision_locked.json; outer labels are evaluator-only.
This controller neither calls an LLM nor edits any agent implementation.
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


def dump_payload(path, X_fit, y_fit, X_stop, y_stop, X_query, metadata):
    with Path(path).open('xb') as stream:
        pickle.dump(dict(X_fit=X_fit.reset_index(drop=True), y_fit=y_fit,
            X_stop=None if X_stop is None else X_stop.reset_index(drop=True), y_stop=y_stop,
            X_query=X_query.reset_index(drop=True), task_metadata=metadata), stream, protocol=5)


def locked_refit_recipe(record):
    recipe = copy.deepcopy(record['recipe'])
    rounds = record['best_iteration']
    require(rounds is not None and int(rounds) > 0, 'Missing measured fixed refit rounds')
    recipe.setdefault('params', {})['best_iteration'] = int(rounds)
    bias = record.get('metadata', {}).get('locked_decision_bias')
    if bias is not None:
        recipe['locked_decision_bias'] = copy.deepcopy(bias)
    return recipe


def task_attempt(protocol, case_name):
    """Finite prospective source study. No outer labels or LLM calls."""
    started = time.monotonic()
    plan = read(protocol)
    deadline = started + plan['settings']['seconds']
    root = Path(protocol).parent / 'runs' / case_name
    root.mkdir(parents=True, exist_ok=True)
    write_new(root / 'started.json', dict(plan_sha256=sha(protocol), case=case_name,
        started_unix=time.time(), budget_seconds=plan['settings']['seconds'], automatic_retry=False))
    passed, error, prediction_path = False, None, None
    try:
        no_network()
        import numpy as np
        import pandas as pd
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        adapter = module(plan['modules'][case_name], plan['source_path'])
        case = plan['cases'][case_name]
        meta, settings = case['metadata'], plan['settings']
        task_type, labels = meta['task_type'], meta.get('class_labels')
        for name, digest in case['input_sha256'].items():
            require(sha(Path(case['path']) / name) == digest, 'Input seal changed: ' + name)
        split_record = plan['splits'][case_name]
        require(sha(split_record['path']) == split_record['sha256'], 'Split bytes changed')
        train = pd.read_csv(Path(case['path']) / 'data/train.csv')
        test = pd.read_csv(Path(case['path']) / 'data/test.csv')
        fit_idx, valid_idx, confirm_idx, excluded = validate_partitions(read(split_record['path']), len(train))
        columns = [c for c in train if c != meta['target'] and c not in meta['id_columns']]
        X, X_test = train[columns], test[columns]
        def target(indices):
            raw = train.iloc[indices][meta['target']]
            if task_type == 'classification':
                raw = raw.map({v:i for i,v in enumerate(labels)})
                require(raw.notna().all(), 'Unknown target class')
                return raw.to_numpy(dtype=np.int64)
            return raw.to_numpy(dtype=float)
        y_fit, y_valid = target(fit_idx), target(valid_idx)
        constructor = read(plan['constructors'][case_name]['path'])
        metadata = dict(task_type=task_type, metric=meta['metric'], time_column=meta.get('time_column'),
            split_info=constructor['split_info'], class_labels=labels, id_columns=meta['id_columns'])
        query = pd.concat([X.iloc[confirm_idx], X_test], ignore_index=True)
        payload = root / 'development.pkl'
        dump_payload(payload, X.iloc[fit_idx], y_fit, X.iloc[valid_idx], y_valid, query, metadata)
        records, trial_log, seen = {}, [], set()
        neural_spent = 0.
        component_comparisons = []
        def fit_one(recipe, allowance=240., *, phase='primary', payload_path=payload, y_score=y_valid):
            nonlocal neural_spent
            number = len(trial_log)
            recipe = copy.deepcopy(recipe)
            fingerprint = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
            key = (phase, fingerprint)
            require(key not in seen, 'Duplicate exact recipe attempted in same phase')
            seen.add(key)
            if recipe.get('family') == 'tabm':
                allowance = min(allowance, 360. - neural_spent)
            allowance = min(allowance, deadline - time.monotonic() - 1200.)
            if allowance <= 15.:
                trial_log.append(dict(number=number,phase=phase,recipe=recipe,fingerprint=fingerprint,
                    passed=False,not_started=True,reason='protected_refit_reserve',wall_seconds=0.,
                    hard_timeout=False,result={},automatic_retry=False))
                return str(number),None
            rec, pred = run_fit(root, plan, case_name, payload_path, recipe, number, allowance)
            if recipe.get('family') == 'tabm':
                neural_spent += rec['wall_seconds']
            row = dict(number=number, phase=phase, recipe=recipe, fingerprint=fingerprint,
                passed=rec['passed'], wall_seconds=rec['wall_seconds'], hard_timeout=rec['hard_timeout'], result=rec['result'])
            identifier = str(number)
            if pred is not None:
                value = score(y_score, pred['valid'], task_type)
                row['validation_score'] = value
                record = dict(**pred, recipe=recipe, score=value, wall_seconds=rec['wall_seconds'],
                    best_iteration=rec['result'].get('best_iteration'), metadata=rec['result'].get('metadata', {}))
                if phase == 'primary':
                    records[identifier] = record
            else:
                record = None
            trial_log.append(row)
            with (root / 'progress.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(trial=number, phase=phase, name=recipe.get('name'),
                    family=recipe.get('family'), passed=rec['passed'], score=row.get('validation_score'),
                    elapsed_seconds=time.monotonic()-started), allow_nan=False) + '\n')
            return identifier, record
        initial = adapter.initial_candidates()
        require(initial, 'Empty finite source portfolio')
        for recipe in initial:
            fit_one(recipe, 240. if task_type == 'regression' else 180.)
        require('0' in records, 'Fixed first reference failed; no fallback or retry')
        if task_type == 'classification':
            families = ('lightgbm', 'lightgbm_ova', 'xgboost', 'catboost')
            studies = {family:optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(
                seed=settings['seed']+i, n_startup_trials=2)) for i,family in enumerate(families)}
            for i in range(10):
                if deadline-time.monotonic() < 2600.: break
                family = families[i % len(families)]
                trial = studies[family].ask()
                recipe = adapter.suggest_candidate(trial, family, settings['seed'])
                _, result = fit_one(recipe, 180.)
                if result is not None: studies[family].tell(trial, result['score'])
                else: studies[family].tell(trial, state=optuna.trial.TrialState.FAIL)
            # The baseline for the neural addition is locked before seeing its predictions.
            tree_records = {k:v for k,v in records.items() if v['recipe'].get('family') != 'tabm'}
            tree_mix = ensemble_search(tree_records, y_valid, task_type, max_members=3)
            write_new(root / 'tree_blend_locked.json', dict(weights=tree_mix['weights'], score=tree_mix['score'],
                confirmation_labels_used=False, outer_labels_used=False))
            best_tree = max(tree_records, key=lambda k:(tree_records[k]['score'], k))
            base_recipe = tree_records[best_tree]['recipe']
            bias_recipe = dict(name='grouped_oof_bias_on_locked_best_tree', family=base_recipe['family'],
                decision_rule='grouped_oof_bias', base_recipe=copy.deepcopy(base_recipe), params={})
            bias_id, bias_result = fit_one(bias_recipe, 650.)
            if bias_result is not None:
                component_comparisons.append(dict(kind='grouped_oof_bias',baseline_weights={best_tree:1.},
                    challenger_weights={bias_id:1.},primary_gain=bias_result['score']-tree_records[best_tree]['score']))
            neural_recipe = adapter.tabm_candidate()
            tabm_id, tabm_result = fit_one(neural_recipe, 340.)
            neural_comparison = dict(baseline_weights=tree_mix['weights'], baseline_score=tree_mix['score'],
                addition_weight=.1, tree_weights_unchanged_proportionally=True, tabm_trial_id=tabm_id,
                available=tabm_result is not None, confirmation_labels_used=False)
            if tabm_result is not None:
                p = .9*prediction_mix(tree_records, tree_mix['weights'])+.1*tabm_result['valid']
                neural_comparison.update(score=score(y_valid,p,task_type),
                    gain=score(y_valid,p,task_type)-tree_mix['score'])
                weights={k:.9*v for k,v in tree_mix['weights'].items()};weights[tabm_id]=.1
                component_comparisons.append(dict(kind='fixed_tabm_addition',baseline_weights=tree_mix['weights'],
                    challenger_weights=weights,primary_gain=neural_comparison['gain']))
            write_new(root / 'tabm_fixed_addition.json', neural_comparison)
        require(records, 'No completed primary recipes')
        decision = ensemble_search(records, y_valid, task_type, max_members=3)
        decision.update(baseline_id='0', baseline_score=records['0']['score'],
            member_recipes={k:records[k]['recipe'] for k in decision['weights']},
            validation_diagnostics=diagnostics(y_valid,prediction_mix(records,decision['weights']),task_type,labels),
            elapsed_seconds=time.monotonic()-started, confirmation_labels_used=False, outer_labels_used=False)
        write_new(root / 'decision_locked.json', decision)
        write_new(root / 'component_comparisons_locked.json',dict(comparisons=component_comparisons,
            used_to_select_final=False,confirmation_labels_used=False))
        selected_weights = dict(decision['weights'])
        if len(confirm_idx):
            y_confirmation = target(confirm_idx)
            challenger = prediction_mix(records,selected_weights,'query')[:len(confirm_idx)]
            reference = records['0']['query'][:len(confirm_idx)]
            accepted = utility(score(y_confirmation,challenger,task_type),task_type) >= utility(score(y_confirmation,reference,task_type),task_type)
            write_new(root / 'confirmation.json', dict(available=True, accepted=accepted,
                challenger=diagnostics(y_confirmation,challenger,task_type,labels),
                reference=diagnostics(y_confirmation,reference,task_type,labels),
                decision_sha256=sha(root/'decision_locked.json'), adaptive_reuse=False))
            proofs=[]
            for pair in component_comparisons:
                a=prediction_mix(records,pair['baseline_weights'],'query')[:len(confirm_idx)]
                b=prediction_mix(records,pair['challenger_weights'],'query')[:len(confirm_idx)]
                gain=score(y_confirmation,b,task_type)-score(y_confirmation,a,task_type)
                proofs.append(dict(**pair,confirmation_gain=gain,eligible_for_transfer=pair['primary_gain']>0 and gain>0))
            write_new(root/'component_confirmation.json',dict(comparisons=proofs,
                lock_sha256=sha(root/'component_comparisons_locked.json'),used_to_select_final=False,
                multiple_comparisons=True,statistical_significance_claimed=False,adaptive_reuse=False))
            if not accepted: selected_weights={'0':1.}
        else:
            write_new(root / 'confirmation.json', dict(available=False, reason='temporal_split_no_independent_confirmation', random_split_substituted=False))
        # Temporal source-block checks are locked from primary evidence before earlier-window labels are consulted.
        if task_type == 'regression':
            block_checks(root,plan,case_name,records,trial_log,fit_one,X,fit_idx,target,metadata,adapter)
        write_new(root / 'search.json', dict(trials=trial_log, successful=len(records), attempted=len(trial_log),
            elapsed_seconds=time.monotonic()-started, llm_calls=0, outer_labels_used=False,
            neural_spent_seconds=neural_spent, primary_adaptive=True))
        refit_payload=root/'refit.pkl'
        dump_payload(refit_payload,X,target(np.arange(len(train))),None,None,X_test,metadata)
        write_new(root/'refit_plan.json',dict(weights=selected_weights,decision_sha256=sha(root/'decision_locked.json'),
            rounds={k:records[k]['best_iteration'] for k in selected_weights}, full_supplied_train_rows=len(train)))
        outputs, refits = {}, []
        members=list(selected_weights)
        for i,k in enumerate(members):
            recipe=locked_refit_recipe(records[k])
            if hasattr(adapter,'lock_recipe_for_refit'):
                recipe=adapter.lock_recipe_for_refit(records[k]['recipe'],dict(best_iteration=records[k]['best_iteration'],metadata=records[k]['metadata']))
            costs=[max(10.,records[j]['wall_seconds']) for j in members[i:]]
            allowance=min(1200.,(deadline-time.monotonic()-15.)*costs[0]/sum(costs))
            if recipe.get('family')=='tabm': allowance=min(allowance,720.-neural_spent)
            require(allowance>10., 'Protected full refit cannot finish within budget')
            rec,pred=run_fit(root,plan,case_name,refit_payload,recipe,int(k),allowance,refit=True)
            if recipe.get('family')=='tabm': neural_spent+=rec['wall_seconds']
            refits.append(dict(member=k,**rec))
            require(pred is not None,'Locked refit failed; terminal, no retry')
            outputs[k]=pred['query']
        prediction=sum(outputs[k]*selected_weights[k] for k in selected_weights)
        require(np.isfinite(prediction).all() and len(prediction)==len(test),'Final prediction invalid')
        np.savez_compressed(root/'final_predictions.npz',prediction=prediction,row_ids=test[meta['id_columns'][0]].astype(str).to_numpy(dtype=str))
        submission=test[meta['id_columns']].copy()
        submission[meta['output_column']]=[labels[i] for i in prediction.argmax(1)] if task_type=='classification' else prediction
        prediction_path=root/'submission.csv'
        submission.to_csv(prediction_path,index=False)
        write_new(root/'refit.json',dict(results=refits,weights=selected_weights,neural_spent_seconds=neural_spent,
            prediction_sha256=sha(prediction_path),outer_labels_used=False,elapsed_seconds=time.monotonic()-started))
        require(neural_spent<=720.,'Neural budget exceeded')
        require(time.monotonic()<=deadline,'Task exceeded7200s total budget')
        passed=True
    except Exception as exc:
        error=type(exc).__name__+': '+str(exc)[-1800:]
        write_new(root/'failure.json',dict(error=error,traceback=traceback.format_exc()[-6000:],automatic_retry=False))
    finally:
        write_new(root/'receipt.json',dict(completed=True,passed=passed,error=error,case=case_name,
            plan_sha256=sha(protocol),wall_seconds=time.monotonic()-started,llm_calls=0,automatic_retry=False,
            outer_labels_read=False,prediction_path=str(prediction_path) if prediction_path else None,
            prediction_sha256=sha(prediction_path) if prediction_path else None))
    return 0 if passed else 1


def block_checks(root,plan,case_name,records,trial_log,fit_one,X,fit_idx,target,metadata,adapter):
    import numpy as np
    import pandas as pd
    time_column=metadata['time_column']
    require(time_column in X,'Missing temporal role')
    times=pd.to_numeric(X.iloc[fit_idx][time_column],errors='raise').to_numpy()
    unique=np.unique(times)
    require(len(unique)>=2,'No earlier chronological source-block check')
    train_idx=fit_idx[times<unique[-1]]
    valid_idx=fit_idx[times==unique[-1]]
    require(len(train_idx)>=100 and len(valid_idx)>=30,'Earlier window too small')
    path=root/'earlier_window.pkl'
    dump_payload(path,X.iloc[train_idx],target(train_idx),X.iloc[valid_idx],target(valid_idx),X.iloc[valid_idx],metadata)
    # Adapter maps recipe to its independently defined ablation block and same-family baseline.
    pairs=adapter.select_block_pairs({k:{'recipe':r['recipe'],'score':r['score']} for k,r in records.items()})
    write_new(root/'blocks_locked.json',dict(pairs=pairs,primary_only_selection=True,
        train_indices_sha256=hashlib.sha256(np.asarray(train_idx,dtype=np.int64).tobytes()).hexdigest(),
        valid_indices_sha256=hashlib.sha256(np.asarray(valid_idx,dtype=np.int64).tobytes()).hexdigest()))
    checked={}
    rows=[]
    for pair in pairs:
        for k in (pair['baseline_id'],pair['candidate_id']):
            if k not in checked:
                _, checked[k]=fit_one(records[k]['recipe'],240.,phase='earlier_temporal',payload_path=path,y_score=target(valid_idx))
        baseline,candidate=checked[pair['baseline_id']],checked[pair['candidate_id']]
        gain=baseline['score']-candidate['score'] if baseline and candidate else None
        rows.append(dict(**pair,earlier_gain=gain,eligible_for_transfer=gain is not None and gain>0 and pair['primary_gain']>0,
            available=baseline is not None and candidate is not None))
    write_new(root/'block_evidence.json',dict(pairs=rows,independent_confirmation=False,temporal_order_preserved=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',type=Path)
    parser.add_argument('--protocol',type=Path)
    parser.add_argument('--case')
    args=parser.parse_args()
    raise SystemExit(worker(args.worker) if args.worker else task_attempt(args.protocol,args.case))


