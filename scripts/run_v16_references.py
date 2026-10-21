#!/usr/bin/env python3
"""Independent numeric references added before outer scoring, after agent launch.

Only the preexisting v13 fixed recipes and fit/predict implementation are used.
No release or agent-model source is imported. Freeze, fit and score are separate.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import pickle
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_v13_supervised_reference as reference
import run_v16_transfer as agents

DEPENDENCIES = ('scripts/run_v16_references.py', 'scripts/run_v13_supervised_reference.py')
LIMITATIONS = [
    'Added after agent fitting began but before any outer labels were opened; this is a disclosed supplemental comparison, not an original preregistration.',
    'Five numeric recipes are inherited unchanged from v13; the fixed seed is 20261025. No score-based recipe, split, seed or parameter retries.',
    'An independently implemented diverse boosting/tree reference is a strong practical baseline, not a verified SOTA or Grandmaster solution.',
    'One training-only split selects one recipe by the declared metric. Boosting early stopping retains the inherited RMSE/log-loss rule; classification winner selection uses macro F1.',
    'Synthetic structure is a mechanism check; a public historical multiclass split is not prospective deployment evidence.',
    'No pretrained weights, extra training data, learned agent features, target history, or agent-model source are used by the reference.',
]


def now():
    return datetime.now(timezone.utc).isoformat()


def freeze(args):
    agent = agents.verify_protocol(args.agent_protocol)
    base = args.agent_protocol.resolve().parent
    if (base / 'evaluation_started.json').exists() or (base / 'comparison.json').exists():
        raise ValueError('Agent outer evaluation has already started')
    if len(agent['cases']) != 2 or any(c['metadata']['metric'] not in {'rmse', 'macro_f1'}
            or c['metadata'].get('diagnostic') or c['metadata'].get('audit_labels_previously_revealed')
            for c in agent['cases'].values()):
        raise ValueError('Exactly two unexposed supported transfer cases are required')
    if not (10 <= args.seconds <= 10620 and 1 <= args.threads <= 8 and args.seed == 20261025):
        raise ValueError('Invalid fixed reference budget or seed')
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / 'protocol.json'
    if path.exists():
        raise FileExistsError('Reference protocol cannot be replaced')
    protocol = {'schema_version': 1, 'purpose': 'v16_independent_numeric_reference_sidecar',
        'created_utc': now(), 'agent_protocol': str(args.agent_protocol.resolve()),
        'agent_protocol_sha256': agents.digest(args.agent_protocol), 'cases': agent['cases'],
        'agent_inputs_and_evaluators_sealed_by_protocol': True,
        'agent_runs_started_before_reference_freeze': bool(list(base.glob('runs/*/*/launch.json'))),
        'outer_labels_opened_before_reference_freeze': False,
        'dependency_sha256': {name: agents.digest(ROOT / name) for name in DEPENDENCIES},
        'recipes': reference.NUMERIC, 'recipe_origin': 'Preexisting run_v13_supervised_reference.NUMERIC',
        'settings': {'seconds': args.seconds, 'threads': args.threads, 'seed': args.seed},
        'inner_split_policy': 'Use last supplied training period for declared temporal cases; otherwise one exact-feature-group 80/20 split. Require every classification class on both sides; fail without retry if absent.',
        'time_allocation': '55% inner trials in fixed order, equal shares of remaining inner time; one full refit before 95% total deadline. Hard subprocess timeouts include worker startup.',
        'winner_rule': 'Single winner by macro F1 maximum or RMSE minimum; exact ties use fixed recipe order. Refit its selected tree count on all supplied training rows; no fallback on refit failure.',
        'barrier': 'All six agent completion receipts and both reference receipts plus immutable prediction hashes are required before any outer label arrays are opened.',
        'limitations': LIMITATIONS}
    agents.write_json(path, protocol)
    print(json.dumps({'protocol': str(path), 'sha256': agents.digest(path), 'labels_opened': False}))
    return 0


def verify(path):
    value = agents.read_json(path)
    if value.get('purpose') != 'v16_independent_numeric_reference_sidecar':
        raise ValueError('Invalid reference protocol')
    if agents.digest(value['agent_protocol']) != value['agent_protocol_sha256']:
        raise ValueError('Agent protocol changed')
    parent = agents.verify_protocol(value['agent_protocol'])
    if value['cases'] != parent['cases'] or value['recipes'] != reference.NUMERIC:
        raise ValueError('Reference inputs or recipes changed')
    if set(value['dependency_sha256']) != set(DEPENDENCIES) or any(
            agents.digest(ROOT / name) != sha for name, sha in value['dependency_sha256'].items()):
        raise ValueError('Reference code changed after freeze')
    return value, parent


def read_training_case(case):
    import numpy as np
    import pandas as pd
    meta, path = case['metadata'], Path(case['path'])
    train = pd.read_csv(path / 'data/train.csv', dtype={c: str for c in meta['id_columns']})
    test = pd.read_csv(path / 'data/test.csv', dtype={c: str for c in meta['id_columns']})
    if meta['target'] in test:
        raise ValueError('Outer target leaked into feature inputs')
    dictionary = pd.read_csv(path / 'data/data_dictionary.csv', dtype=str, keep_default_na=False)
    name_key = next(c for c in ('feature', 'column', 'name') if c in dictionary)
    dictionary = {r[name_key]: r for r in dictionary.to_dict('records')}
    columns = [c for c in train if c not in meta['id_columns'] + [meta['target']]]
    if any(dictionary.get(c, {}).get('dtype', '').lower() == 'text' for c in columns):
        raise ValueError('This frozen reference supports numeric/categorical data only')
    if meta['metric'] == 'macro_f1':
        classes = [str(c) for c in meta['class_labels']]
        if len(classes) != len(set(classes)) or set(train[meta['target']].astype(str)) != set(classes):
            raise ValueError('All declared classes must occur in training')
        mapping = {label: i for i, label in enumerate(classes)}
        y = train[meta['target']].astype(str).map(mapping).to_numpy(dtype=int)
    else:
        y = train[meta['target']].to_numpy(dtype=float)
        if not np.isfinite(y).all():
            raise ValueError('Nonfinite training targets')
    return meta, train, test, dictionary, columns, y


def inner_split(frame, y, meta, seed):
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import GroupShuffleSplit
    split = meta.get('split', {})
    column = split.get('time_column')
    groups = pd.util.hash_pandas_object(frame, index=False).to_numpy(dtype=np.uint64)
    if column:
        if column not in frame:
            raise ValueError('Declared temporal column missing')
        times = pd.to_numeric(frame[column], errors='raise').to_numpy(dtype=float)
        if not np.isfinite(times).all() or len(np.unique(times)) < 2:
            raise ValueError('A temporal reference needs at least two finite training periods')
        a, b = np.flatnonzero(times < times.max()), np.flatnonzero(times == times.max())
        kind = 'last_supplied_training_period'
    else:
        a, b = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed).split(frame, groups=groups))
        kind = 'exact_feature_group_80_20'
    if len(a) == 0 or len(b) == 0 or np.intersect1d(groups[a], groups[b]).size:
        raise ValueError('Empty or overlapping exact-feature split')
    if meta['metric'] == 'macro_f1' and any(len(np.unique(y[ix])) != len(meta['class_labels']) for ix in (a, b)):
        raise ValueError('Missing class in fixed inner split; no retry allowed')
    return a, b, {'kind': kind, 'train_rows': len(a), 'valid_rows': len(b), 'exact_feature_group_overlap': 0}


def values(prediction, meta):
    import numpy as np
    p = np.asarray(prediction)
    if not np.isfinite(p).all():
        raise ValueError('Nonfinite reference predictions')
    if meta['metric'] == 'macro_f1':
        if p.ndim != 2 or p.shape[1] != len(meta['class_labels']):
            raise ValueError('Classification probability shape mismatch')
        return np.asarray(meta['class_labels'], dtype=str)[p.argmax(axis=1)]
    if p.ndim != 1:
        raise ValueError('Regression prediction shape mismatch')
    return p


def worker(args):
    import numpy as np
    import pandas as pd
    from threadpoolctl import threadpool_limits
    protocol, _ = verify(args.protocol)
    case, settings = protocol['cases'][args.case], protocol['settings']
    meta, train, test, dictionary, columns, y = read_training_case(case)
    recipe = next(r for r in protocol['recipes'] if r['name'] == args.recipe)
    reference.SEED = settings['seed']
    output = args.output
    if args.stage == 'inner':
        with np.load(args.split_file, allow_pickle=False) as split:
            a, b = split['train'], split['valid']
        with threadpool_limits(limits=settings['threads']):
            bundle, report = reference.fit_recipe(train[columns].iloc[a], y[a], train[columns].iloc[b], y[b],
                meta, dictionary, [], recipe, settings['threads'], args.seconds)
            prediction = values(reference.predict(bundle, train[columns].iloc[b], meta), meta)
        score = agents.metric_values(meta, train[meta['target']].to_numpy()[b], prediction, train.iloc[a], train.iloc[b])[meta['metric']]
        report.update(inner_score=score, inner_metric=meta['metric'], complete=True,
                      actual_training_rows=len(a), actual_validation_rows=len(b))
    else:
        with threadpool_limits(limits=settings['threads']):
            bundle, report = reference.fit_recipe(train[columns], y, None, None, meta, dictionary, [], recipe,
                settings['threads'], args.seconds, trees=args.trees)
            raw = reference.predict(bundle, test[columns], meta)
            model_path = output / 'model.pkl'
            model_path.write_bytes(pickle.dumps(bundle, protocol=pickle.HIGHEST_PROTOCOL))
            replay = reference.predict(pickle.loads(model_path.read_bytes()), test[columns], meta)
        if not np.allclose(raw, replay, rtol=0., atol=1e-12):
            raise ValueError('Serialization prediction mismatch')
        prediction = values(raw, meta)
        submission = test[meta['id_columns']].copy()
        submission[meta['output_column']] = prediction
        submission.to_csv(output / 'submission.csv', index=False)
        agents.prediction_frame(output / 'submission.csv', case)
        report.update(complete=True, serialization_prediction_consistent=True,
            actual_training_rows=len(train), actual_test_rows=len(test), requested_selected_trees=args.trees,
            csv_sha256=agents.digest(output / 'submission.csv'))
    report.update(seed=settings['seed'], outer_labels_opened=False, release_model_imports=False)
    agents.write_json(output / 'fit.json', report)
    return 0


def launch(args, protocol, output, stage, recipe, seconds, split_file=None, trees=None):
    output.mkdir(parents=True)
    command = ['taskset', '-c', args.cpus, sys.executable, str(Path(__file__).resolve()), 'worker',
        '--protocol', str(args.protocol.resolve()), '--case', args.case, '--output', str(output),
        '--stage', stage, '--recipe', recipe['name'], '--seconds', str(seconds)]
    if split_file is not None:
        command += ['--split-file', str(split_file)]
    if trees is not None:
        command += ['--trees', str(trees)]
    env = {k: v for k, v in os.environ.items() if not k.startswith(('OPENAI_', 'FRANKEN_', 'ANTHROPIC_', 'OPENCODE_'))}
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[key] = str(protocol['settings']['threads'])
    started = time.monotonic()
    with (output / 'worker.log').open('x') as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
            code = 124
    fit = agents.read_json(output / 'fit.json')
    return {'recipe': recipe['name'], 'returncode': code, 'completed': code == 0 and fit.get('complete') is True,
            'fit': fit, 'wall_seconds': time.monotonic() - started, 'hard_timeout_seconds': seconds}


def refit_checks(full, case, selected_trees, path):
    fit = full.get('fit', {})
    return {'full_worker_complete': full.get('completed') is True,
        'full_refit_complete': fit.get('full_refit_complete') is True,
        'all_training_rows': fit.get('actual_training_rows') == case['metadata']['train_rows'],
        'all_test_rows': fit.get('actual_test_rows') == case['metadata']['test_rows'],
        'selected_tree_count_refitted': selected_trees is not None and fit.get('selected_trees') == selected_trees == fit.get('requested_selected_trees'),
        'serialization_consistent': fit.get('serialization_prediction_consistent') is True,
        'prediction_hash_matches': Path(path).is_file() and fit.get('csv_sha256') == agents.digest(path)}


def run(args):
    import numpy as np
    protocol, _ = verify(args.protocol)
    case, settings = protocol['cases'][args.case], protocol['settings']
    count = int(subprocess.check_output(['taskset', '-c', args.cpus, sys.executable, '-c', 'import os; print(len(os.sched_getaffinity(0)))']))
    if count != settings['threads']:
        raise ValueError('Affinity must equal frozen thread count')
    output = args.protocol.resolve().parent / 'runs' / args.case
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    trials, full, checks, selected, winner, failure = [], {}, {}, None, None, None
    agents.write_json(output / 'launch.json', {'started_utc': now(), 'protocol_sha256': agents.digest(args.protocol), 'cpus': args.cpus})
    try:
        meta, train, _, _, columns, y = read_training_case(case)
        a, b, info = inner_split(train[columns], y, meta, settings['seed'])
        split_file = output / 'inner_split.npz'
        np.savez_compressed(split_file, train=a, valid=b)
        agents.write_json(output / 'inner_split.json', {**info, 'sha256': agents.digest(split_file)})
        for index, recipe in enumerate(protocol['recipes']):
            budget = (started + .55 * settings['seconds'] - time.monotonic()) / (len(protocol['recipes']) - index)
            if budget < 2:
                trials.append({'recipe': recipe['name'], 'completed': False, 'error': 'No inner budget'})
            else:
                trials.append(launch(args, protocol, output / recipe['name'], 'inner', recipe, budget, split_file))
        good = [t for t in trials if t.get('completed') and math.isfinite(t['fit']['inner_score'])]
        if not good:
            raise ValueError('No inner candidate completed')
        chosen = (max if meta['metric'] == 'macro_f1' else min)(good, key=lambda t: t['fit']['inner_score'])
        winner, selected = chosen['recipe'], chosen['fit']['selected_trees']
        recipe = next(r for r in protocol['recipes'] if r['name'] == winner)
        agents.write_json(output / 'selection.json', {'recipe': recipe, 'selected_trees': selected,
            'inner_score': chosen['fit']['inner_score'], 'selected_before_full_refit': True, 'outer_labels_opened': False})
        budget = started + .95 * settings['seconds'] - time.monotonic()
        if budget < 2:
            raise TimeoutError('No final-refit budget remains')
        full = launch(args, protocol, output / 'full', 'full', recipe, budget, trees=selected)
        checks = refit_checks(full, case, selected, output / 'full/submission.csv')
        agents.prediction_frame(output / 'full/submission.csv', case)
        checks['csv_contract'] = True
        verify(args.protocol)
        checks['seals_unchanged'] = True
    except Exception as exc:
        failure = type(exc).__name__ + ': ' + str(exc)
    checks['run_completed_without_error'] = failure is None
    checks['wall_budget'] = time.monotonic() - started <= settings['seconds'] + 5
    csv = output / 'full/submission.csv'
    receipt = {'completed': True, 'completed_utc': now(), 'case': args.case,
        'protocol_sha256': agents.digest(args.protocol), 'outer_labels_opened': False,
        'submission_sha256': agents.digest(csv) if csv.is_file() else None}
    result = {**receipt, 'passed_pre_outer': all(checks.values()), 'checks': checks, 'winner': winner,
        'selected_trees': selected, 'trials': trials, 'full': full, 'failure': failure,
        'wall_seconds': time.monotonic() - started, 'release_model_imports': False}
    agents.write_json(output / 'prediction_freeze.json', receipt)
    agents.write_json(output / 'result.json', result)
    print(json.dumps({k: result[k] for k in ('case', 'passed_pre_outer', 'winner', 'wall_seconds', 'failure')}))
    return 0 if result['passed_pre_outer'] else 1


def completed_references(path, protocol):
    result = {}
    for name in protocol['cases']:
        root = Path(path).resolve().parent / 'runs' / name
        receipt, row = agents.read_json(root / 'prediction_freeze.json'), agents.read_json(root / 'result.json')
        expected = {'completed': True, 'case': name, 'protocol_sha256': agents.digest(path), 'outer_labels_opened': False}
        if any(receipt.get(k) != v or row.get(k) != v for k, v in expected.items()):
            raise ValueError('Every reference completion receipt is required: ' + name)
        csv = root / 'full/submission.csv'
        sha = receipt.get('submission_sha256')
        if row.get('submission_sha256') != sha or (sha and (not csv.is_file() or agents.digest(csv) != sha)) or (not sha and csv.exists()):
            raise ValueError('Reference prediction freeze mismatch: ' + name)
        result[name] = row
    return result


def evaluate(args):
    import numpy as np
    import pandas as pd
    protocol, parent = verify(args.protocol)
    reference_rows = completed_references(args.protocol, protocol)
    agent_rows = agents.completed_runs(Path(protocol['agent_protocol']), parent)
    root = args.protocol.resolve().parent
    with (root / 'evaluation_started.json').open('x') as lock:
        json.dump({'started_utc': now(), 'all_six_agents_and_two_references_completed': True}, lock)
    rows = []
    for name, case in protocol['cases'].items():
        meta = case['metadata']
        row = {'case': name, 'metric': meta['metric'], 'reference': {}, 'agents': {}}
        error = None
        try:
            train = pd.read_csv(Path(case['path']) / 'data/train.csv')
            with np.load(case['evaluator_path'], allow_pickle=False) as labels:
                truth, expected_ids = labels['y_true'], labels['row_ids'].astype(str)
        except Exception as exc:
            error = type(exc).__name__ + ': ' + str(exc)
        targets = [('reference', root / 'runs' / name / 'full/submission.csv', reference_rows[name])]
        targets += [(mode, Path(protocol['agent_protocol']).parent / 'runs' / mode / name / 'task/submission.csv', agent_rows[(name, mode)]) for mode in agents.MODES]
        for mode, path, result in targets:
            entry = {'passed_pre_outer': result['passed_pre_outer'], 'outer_metrics': {}, 'error': error}
            if error is None:
                try:
                    pred, test, _, outputs = agents.prediction_frame(path, case)
                    if not np.array_equal(test[meta['id_columns'][0]].astype(str), expected_ids):
                        raise ValueError('Evaluator row IDs mismatch')
                    entry['outer_metrics'] = agents.metric_values(meta, truth, pred[outputs].to_numpy(), train, test)
                except Exception as exc:
                    entry['error'] = type(exc).__name__ + ': ' + str(exc)
            entry['passed'] = entry['passed_pre_outer'] and entry['error'] is None
            if mode == 'reference':
                row['reference'] = entry
            else:
                row['agents'][mode] = entry
            agents.write_json(root / 'evaluation_progress.json', {'completed_cases': rows, 'current_case': row})
        metric, sign = meta['metric'], -1 if meta['metric'] == 'rmse' else 1
        baseline = row['reference']['outer_metrics'].get(metric)
        for entry in row['agents'].values():
            score = entry['outer_metrics'].get(metric)
            if score is not None and baseline is not None:
                entry['utility_gain_vs_reference'] = sign * (score - baseline)
        rows.append(row)
    passed = all(r['reference']['passed'] and all(v['passed'] for v in r['agents'].values()) for r in rows)
    agents.write_json(root / 'comparison.json', {'protocol_sha256': agents.digest(args.protocol), 'cases': rows,
        'passed': passed, 'independent_implementation': True, 'sota_claim': False, 'quality_gain_required': False,
        'all_six_agents_and_two_references_completed_before_labels': True, 'limitations': LIMITATIONS})
    print(json.dumps({'comparison': str(root / 'comparison.json'), 'passed': passed}))
    return 0 if passed else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('freeze')
    p.add_argument('--agent-protocol', type=Path, required=True)
    p.add_argument('--output-root', type=Path, required=True)
    p.add_argument('--seconds', type=int, default=900)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--seed', type=int, default=20261025)
    for name in ('run', 'evaluate', 'validate', 'worker'):
        p = sub.add_parser(name)
        p.add_argument('--protocol', type=Path, required=True)
        if name in ('run', 'worker'):
            p.add_argument('--case', required=True)
        if name == 'run':
            p.add_argument('--cpus', default='8-11')
        if name == 'worker':
            p.add_argument('--stage', choices=['inner', 'full'], required=True)
            p.add_argument('--output', type=Path, required=True)
            p.add_argument('--recipe', required=True)
            p.add_argument('--seconds', type=float, required=True)
            p.add_argument('--trees', type=int)
            p.add_argument('--split-file', type=Path)
    args = parser.parse_args(argv)
    if args.command == 'validate':
        verify(args.protocol)
        print(json.dumps({'valid': True, 'outer_labels_opened': False}))
        return 0
    return {'freeze': freeze, 'run': run, 'evaluate': evaluate, 'worker': worker}[args.command](args)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({'error': type(exc).__name__, 'message': str(exc)}), file=sys.stderr)
        raise SystemExit(2)
