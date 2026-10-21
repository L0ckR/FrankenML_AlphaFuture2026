#!/usr/bin/env python3
"""Run one frozen agent on a preregistered real-data case, then score externally."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import zipfile

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, log_loss, mean_squared_error,
                             ndcg_score, roc_auc_score, silhouette_score)
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def score_values(meta, truth, prediction, train, test):
    """The evaluator owns the original metric; it never silently clips predictions."""
    metric = meta['metric']
    values = np.asarray(prediction)
    if not np.isfinite(values.astype(float)).all():
        raise ValueError('Non-finite predictions')
    if metric == 'rmse':
        return {'rmse': float(np.sqrt(mean_squared_error(truth, values.reshape(-1))))}
    if metric == 'rmsle':
        if np.any(values < 0) or np.any(truth < 0):
            raise ValueError('RMSLE requires nonnegative targets and predictions; no evaluator clipping')
        return {'rmsle': float(np.sqrt(mean_squared_error(np.log1p(truth), np.log1p(values.reshape(-1)))))}
    if metric == 'roc_auc':
        binary = np.asarray(truth).astype(str) == str(meta['positive_class'])
        if meta['task_type'] == 'classification' and not ((values >= 0) & (values <= 1)).all():
            raise ValueError('Binary probabilities outside [0, 1]')
        return {'roc_auc': float(roc_auc_score(binary, values.reshape(-1))),
                'average_precision': float(average_precision_score(binary, values.reshape(-1)))}
    if metric == 'log_loss':
        if values.ndim != 2 or not ((values >= 0) & (values <= 1)).all():
            raise ValueError('Invalid class probability matrix')
        if not np.allclose(values.sum(axis=1), 1, atol=1e-5):
            raise ValueError('Class probabilities do not sum to one')
        classes = [str(c) for c in meta['class_labels']]
        if len(set(classes)) != len(classes) or values.shape[1] != len(classes):
            raise ValueError('Duplicate class labels or mismatched probability columns')
        # sklearn always interprets columns in sorted label order, even when
        # labels= is supplied. Predictions here follow the declared CSV order.
        ordered = sorted(classes)
        values = values[:, [classes.index(c) for c in ordered]]
        return {'log_loss': float(log_loss(np.asarray(truth).astype(str), values, labels=ordered))}
    if metric == 'silhouette':
        labels = values.reshape(-1).astype(float)
        if not np.equal(labels, np.floor(labels)).all():
            raise ValueError('Cluster labels must be integers')
        if meta.get('n_clusters') is not None and not ((labels >= 0) & (labels < meta['n_clusters'])).all():
            raise ValueError('Cluster labels outside declared range')
        columns = [c for c in test if c not in meta['id_columns']]
        a, b = train[columns].to_numpy(float), test[columns].to_numpy(float)
        if meta.get('evaluation_transform') == 'log1p_standardize_train':
            a, b = np.log1p(a), np.log1p(b)
        b = StandardScaler().fit(a).transform(b)
        return {'silhouette': float(silhouette_score(b, values.reshape(-1)))}
    if metric == 'ndcg_at_10':
        groups = test[meta['group_column']].to_numpy()
        gains = np.power(2., np.asarray(truth, dtype=float)) - 1
        scores = []
        for group in pd.unique(groups):
            rows = np.flatnonzero(groups == group)
            if len(rows) == 1 or not np.any(gains[rows] > 0):
                scores.append(1.)
            else:
                scores.append(float(ndcg_score(gains[rows][None, :], values.reshape(-1)[rows][None, :],
                                               k=10, ignore_ties=False)))
        if not scores:
            raise ValueError('No ranking queries with at least two documents')
        return {'ndcg_at_10': float(np.mean(scores)), 'evaluated_queries': len(scores),
                'ndcg_convention': 'gain=2**relevance-1, average ties, zero ideal and singleton queries score 1'}
    raise ValueError(f'Unsupported evaluator metric: {metric}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=Path, required=True)
    parser.add_argument('--archive', type=Path, default=ROOT/'submissions/frankenml_solution_v11_flat.zip')
    parser.add_argument('--output-root', type=Path, default=ROOT/'experiments/external_benchmark_20261021')
    parser.add_argument('--seconds', type=int, default=900)
    parser.add_argument('--trials', type=int, default=32)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--cpus', default='0-3')
    args = parser.parse_args()
    case = args.case.resolve()
    meta = read_json(case/'metadata.json')
    name = case.name
    output = args.output_root.resolve()
    run = output/'runs'/name
    task = run/'task'
    result_dir = output/'results'/name
    task.mkdir(parents=True, exist_ok=False)
    result_dir.mkdir(parents=True, exist_ok=False)
    shutil.copytree(case/'data', task/'data')
    shutil.copy2(case/'task.md', task/'task.md')
    with zipfile.ZipFile(args.archive) as archive:
        release = {n: archive.read(n) for n in archive.namelist()}
    for name_in_zip, contents in release.items():
        if Path(name_in_zip).name != name_in_zip or '\\' in name_in_zip:
            raise ValueError('Release is not flat')
        (task/name_in_zip).write_bytes(contents)
    protocol = {'case': name, 'metadata': meta, 'archive': str(args.archive.resolve()),
                'archive_sha256': digest(args.archive), 'runner_sha256': digest(__file__),
                'settings': {'seconds': args.seconds, 'trials': args.trials, 'threads': args.threads,
                             'memory_mb': 8192, 'cpus': args.cpus, 'llm': False, 'seed': 2026},
                'input_sha256': {str(p.relative_to(case)): digest(p) for p in sorted(case.rglob('*')) if p.is_file()},
                'test_labels_supplied_to_agent': False, 'frozen_before_agent_started': True}
    (result_dir/'protocol.json').write_text(json.dumps(protocol, indent=2))
    env = {k: v for k, v in os.environ.items() if not k.startswith('FRANKEN_')}
    env.update(FRANKEN_LLM='0', FRANKEN_SECONDS=str(args.seconds), FRANKEN_MAX_TRIALS=str(args.trials),
               FRANKEN_THREADS=str(args.threads), FRANKEN_MEMORY_MB='8192', FRANKEN_SEED='2026',
               OMP_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads))
    started = time.monotonic()
    with (run/'launch.log').open('w') as log:
        process = subprocess.Popen(['taskset', '-c', args.cpus, sys.executable, 'solution.py', 'task.md'],
                                   cwd=task, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=args.seconds + 45)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            code = 124
    runtime, report = read_json(task/'frankenml_runtime.json'), read_json(task/'frankenml_report.json')
    checks = {'exit_zero': code == 0, 'source_hashes_match_archive': all((task/n).read_bytes() == b for n,b in release.items()),
              'input_hashes_match_protocol': all(
                  (case/n).is_file() and digest(case/n) == expected
                  and (n == 'metadata.json' or ((task/n).is_file() and digest(task/n) == expected))
                  for n, expected in protocol['input_sha256'].items()),
              'submission_verified': runtime.get('submission_verified') is True,
              'full_refit_complete': runtime.get('submission_provenance', {}).get('full_refit_complete') is True,
              'requested_task_type_matches': report.get('task_type') == meta['task_type'],
              'requested_metric_matches': report.get('metric') == meta['metric']}
    scores, error, prior = {}, None, {}
    ids = meta['id_columns']
    train = pd.read_csv(case/'data/train.csv', dtype={c: str for c in ids})
    test = pd.read_csv(case/'data/test.csv', dtype={c: str for c in ids})
    sample = pd.read_csv(case/'data/sample_submission.csv', dtype={c: str for c in ids})
    target = meta.get('target')
    checks['test_target_absent'] = target not in test if target else True
    # Load evaluator labels only after the agent and its workers have exited.
    with np.load(case.parent.parent/'evaluator'/f'{name}.npz', allow_pickle=False) as labels:
        truth = labels['y_true']
        expected_ids = labels['row_ids'].astype(str)
    try:
        if not checks['input_hashes_match_protocol']:
            raise ValueError('Inputs changed after protocol was frozen; prediction score is not trusted')
        pred = pd.read_csv(task/'submission.csv', dtype={c: str for c in ids})
        checks['columns'] = pred.columns.tolist() == sample.columns.tolist()
        checks['row_count'] = len(pred) == len(test)
        checks['ids_and_order'] = pred[ids].equals(test[ids]) and np.array_equal(test[ids[0]].astype(str), expected_ids)
        if not all(checks[k] for k in ('columns', 'row_count', 'ids_and_order')):
            raise ValueError('Prediction schema or row order does not match the frozen task')
        outputs = [c for c in sample if c not in ids]
        if meta['metric'] == 'log_loss':
            outputs = [str(c) for c in meta['class_labels']]
        scores = score_values(meta, truth, pred[outputs].to_numpy(), train, test)
        checks['predictions_and_metric_valid'] = True
        shutil.copy2(task/'submission.csv', result_dir/'submission.csv')
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
        checks['predictions_and_metric_valid'] = False
    if target and meta['task_type'] in ('regression', 'classification'):
        if meta['metric'] == 'rmse':
            constant = np.full(len(test), train[target].mean())
        elif meta['metric'] == 'rmsle':
            constant = np.full(len(test), np.expm1(np.log1p(train[target]).mean()))
        elif meta['metric'] == 'roc_auc':
            constant = np.full(len(test), (train[target].astype(str) == str(meta['positive_class'])).mean())
        else:
            proportions = train[target].astype(str).value_counts(normalize=True)
            constant = np.tile([proportions.get(str(c), 0) for c in meta['class_labels']], (len(test), 1))
        prior = score_values(meta, truth, constant, train, test)
    result = {'case': name, 'task_dir': {'path': str(task)}, 'metadata': meta,
              'archive_sha256': protocol['archive_sha256'], 'returncode': code,
              'wall_seconds': round(time.monotonic()-started, 3), 'checks': checks,
              'passed': all(checks.values()), 'outer_metrics': scores, 'train_prior_metrics': prior,
              'evaluation_error': error, 'runtime': runtime, 'report': report,
              'llm_mode': 'disabled_no_organizer_credentials', 'platform_score': None}
    (result_dir/'result.json').write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps({k: result[k] for k in ('case','returncode','passed','outer_metrics','train_prior_metrics','evaluation_error','wall_seconds')}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
