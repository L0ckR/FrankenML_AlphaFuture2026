"""V20 task/metric and evidence adapter; never opens evaluator labels itself.

The caller enforces the all-attempt barrier before supplying outer truth.
No production agent module is imported to grade its outputs.
"""
from __future__ import annotations

import math

import v19_benchmark_adapter as evidence

TASK_METRICS = {('regression', 'rmse'), ('classification', 'macro_f1'),
    ('clustering', 'silhouette'), ('anomaly_detection', 'roc_auc'), ('ranking', 'ndcg_at_10')}


def validate_metadata(meta):
    if (meta.get('task_type'), meta.get('metric')) not in TASK_METRICS:
        raise ValueError('Unsupported preregistered V20 task/metric pair')
    if meta.get('id_columns') != ['row_id'] or not isinstance(meta.get('output_column'), str):
        raise ValueError('Exactly row_id and one declared prediction column are required')
    if meta['task_type'] == 'classification':
        labels = meta.get('class_labels')
        if not isinstance(labels, list) or len(labels) != 2 or len({str(v) for v in labels}) != 2:
            raise ValueError('The binary classification vocabulary must be explicit')
    if meta['task_type'] == 'clustering':
        if (type(meta.get('n_clusters')) is not int or meta['n_clusters'] < 2
                or meta.get('evaluation_transform') != 'standardize_train'):
            raise ValueError('Clustering requires a fixed count and train-standardized geometry')
    if meta['task_type'] == 'ranking' and not isinstance(meta.get('group_column'), str):
        raise ValueError('Ranking requires a declared query column')
    if meta['task_type'] in {'clustering', 'anomaly_detection'} and meta.get('target') is not None:
        raise ValueError('Unsupervised inputs must not declare an observed target')


def prediction_frame(path, case):
    """Only public inputs and predicted CSV; no evaluator deserialization."""
    from pathlib import Path
    import numpy as np
    import pandas as pd
    meta, source = case['metadata'], Path(case['path'])
    validate_metadata(meta)
    ids, output = ['row_id'], meta['output_column']
    test = pd.read_csv(source / 'data/test.csv', dtype={'row_id': str})
    sample = pd.read_csv(source / 'data/sample_submission.csv', dtype={'row_id': str})
    dtype = {'row_id': str, **({output: str} if meta['task_type'] == 'classification' else {})}
    pred = pd.read_csv(path, dtype=dtype)
    if (pred.columns.tolist() != ['row_id', output] or sample.columns.tolist() != ['row_id', output]
            or len(pred) != len(test) or not pred[ids].equals(test[ids]) or not sample[ids].equals(test[ids])
            or pred[ids].isna().any().any() or pred[ids].duplicated().any()
            or (meta.get('target') is not None and meta['target'] in test)):
        raise ValueError('Prediction schema, ID order or target-separation contract failed')
    if meta['task_type'] == 'classification':
        if pred[output].isna().any() or not pred[output].isin([str(v) for v in meta['class_labels']]).all():
            raise ValueError('Prediction labels are outside the frozen vocabulary')
    else:
        values = pred[output].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError('Predictions must be finite; no clipping or imputation')
        if meta['task_type'] == 'clustering' and (not np.equal(values, np.floor(values)).all()
                or not ((values >= 0) & (values < meta['n_clusters'])).all()):
            raise ValueError('Cluster IDs are outside the declared integer vocabulary')
    return pred, test, sample, [output]


def metric_values(meta, truth, prediction, train, test):
    """Score supplied, aligned truth only after the runner's complete barrier."""
    import numpy as np
    from sklearn.metrics import (f1_score, mean_squared_error, roc_auc_score,
        average_precision_score, silhouette_score, adjusted_rand_score)
    validate_metadata(meta)
    y, p = np.asarray(truth).reshape(-1), np.asarray(prediction).reshape(-1)
    if not len(y) or len(y) != len(p) or len(y) != len(test):
        raise ValueError('Nonempty aligned evaluator/prediction rows required')
    task = meta['task_type']
    if task == 'classification':
        labels = [str(v) for v in meta['class_labels']]
        if not set(y.astype(str)) <= set(labels) or not set(p.astype(str)) <= set(labels):
            raise ValueError('Truth/prediction vocabulary differs from the frozen contract')
        return {'macro_f1': float(f1_score(y.astype(str), p.astype(str), labels=labels,
                                         average='macro', zero_division=0))}
    p = p.astype(float)
    if not np.isfinite(p).all():
        raise ValueError('Nonfinite metric prediction')
    if task == 'regression':
        return {'rmse': float(math.sqrt(mean_squared_error(y.astype(float), p)))}
    if task == 'anomaly_detection':
        if set(y.tolist()) != {0, 1}:
            raise ValueError('Anomaly evaluator requires both fixed binary reference classes')
        return {'roc_auc': float(roc_auc_score(y, p)),
                'average_precision': float(average_precision_score(y, p))}
    if task == 'clustering':
        if (not np.equal(p, np.floor(p)).all() or not ((p >= 0) & (p < meta['n_clusters'])).all()
                or not 2 <= len(np.unique(p)) < len(p)):
            raise ValueError('Undefined silhouette or invalid cluster assignments')
        columns = [c for c in train if c not in {'row_id', meta.get('group_column')}]
        if columns != [c for c in test if c not in {'row_id', meta.get('group_column')}]:
            raise ValueError('Train/test clustering geometry differs')
        a, b = train[columns].to_numpy(float), test[columns].to_numpy(float)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError('Original clustering geometry must be finite')
        scale = a.std(axis=0); scale[scale == 0] = 1.
        geometry = (b - a.mean(axis=0)) / scale
        return {'silhouette': float(silhouette_score(geometry, p.astype(int), metric='euclidean')),
                'adjusted_rand_index': float(adjusted_rand_score(y, p.astype(int)))}
    groups = test[meta['group_column']]
    if groups.isna().any() or not np.isfinite(y.astype(float)).all() or np.any(y.astype(float) < 0):
        raise ValueError('Ranking requires complete queries and nonnegative finite relevance')
    from sklearn.metrics import ndcg_score
    values = []
    for group in groups.unique():
        rows = np.flatnonzero((groups == group).to_numpy())
        if len(rows) != 10 or set(y[rows].astype(float)) != set(range(10)):
            raise ValueError('Every SUSHI query must retain its ten original ranked items')
        # sklearn uses supplied gains; original relevance r has gain 2**r - 1.
        gain = np.exp2(y[rows].astype(float)) - 1.
        values.append(ndcg_score(gain[None, :], p[rows][None, :], k=10, ignore_ties=False))
    return {'ndcg_at_10': float(np.mean(values))}


def audit_research(trials, events, results, fits, mode):
    # Current secondary tools are supervised only, with RMSE/MacroF1 here.
    # Reuse immutable v19 verification including physical fit/cache origins.
    return evidence.audit_research(trials, events, results, fits, mode)


def audit_llm(report, trials, events, mode, eligible=True):
    """Keep evidence integrity strict; novel fits are measured outcomes.

    A valid decision to retain the automatic anchor is not an infrastructure
    failure. Provider activity/failure is separate from saved-output validity.
    """
    from run_v15_llm_benchmark import audit_llm as legacy
    result = legacy(report, trials, events, mode, eligible=eligible)
    if mode != 'adaptive':
        return result
    result['legacy_activity_gates'] = result['gates']
    requests = [e for e in events if e.get('event') == 'request']
    successful = [e for e in events if e.get('event') == 'response' and e.get('status') == 'ok']
    keys = [(e.get('call'), e.get('request_sha256')) for e in requests]
    identities_valid = (len(set(keys)) == len(keys)
        and all(type(call) is int and call > 0 and isinstance(sha, str) and len(sha) == 64 for call, sha in keys))
    result['gates'] = {
        'request_identity_unique_and_present': identities_valid,
        'successful_responses_bound_to_requests': all(
            (e.get('call'), e.get('request_sha256')) in keys and e.get('response_model') and e.get('response')
            for e in successful),
        'all_trained_fact_citations_match_exact_requests': all(r['passed'] for r in result['trained_claim_replay']),
        'feedback_outcomes_match_trials': not result['feedback_mismatches'],
        'prior_execution_failure_feedback_when_applicable': result['legacy_activity_gates']['prior_execution_failure_feedback_when_applicable']}
    usage = report.get('llm_usage') or {}
    result.update(passed=all(result['gates'].values()),
        treatment_received=bool(requests and usage.get('calls_attempted', 0) > 0),
        provider_success_observed=bool(result['real_responses']),
        provider_failures=[{'call': e.get('call'), 'status': e.get('status'), 'error': str(e.get('error', ''))[:300]}
            for e in events if e.get('event') == 'response' and e.get('status') != 'ok'],
        scope='Integrity is a technical gate; live provider receipt, novelty, research choices and quality remain separate outcomes.')
    return result
