"""Frozen v18 CSV/metric and research-evidence adapter; never loads outer labels.

The research audit below is an explicit copy of the sealed v16 auditor, adding
ROC AUC to paired scalar arithmetic. It preserves provenance, citation and
no-secondary-fit-reuse checks. The immutable old executor is not edited.
"""
from __future__ import annotations

import math
from pathlib import Path

METRIC_TASKS = {'rmse': 'regression', 'macro_f1': 'classification',
                'roc_auc': 'classification', 'adjusted_rand': 'clustering'}
PAIRED_METRICS = {'rmse': -1, 'macro_f1': 1, 'roc_auc': 1}


def validate_metadata(meta):
    metric = meta.get('metric')
    if metric not in METRIC_TASKS or meta.get('task_type') != METRIC_TASKS[metric]:
        raise ValueError('Unsupported task/metric pair in v18 contract')
    ids = meta.get('id_columns')
    if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids):
        raise ValueError('Distinct ID columns must be declared')
    if metric in {'macro_f1', 'roc_auc'}:
        labels = [str(v) for v in meta.get('class_labels', [])]
        if len(labels) < 2 or len(set(labels)) != len(labels):
            raise ValueError('Distinct classification labels must be declared')
        if metric == 'roc_auc' and (len(labels) != 2 or str(meta.get('positive_class')) not in labels):
            raise ValueError('ROC AUC requires two labels and an explicit positive class')
    if metric == 'adjusted_rand':
        count = meta.get('n_clusters')
        if isinstance(count, bool) or not isinstance(count, int) or count < 2:
            raise ValueError('Clustering requires a declared integer cluster count')


def prediction_frame(path, case):
    """Check only public task/sample/test and prediction bytes, never answers."""
    import numpy as np
    import pandas as pd
    meta, source = case['metadata'], Path(case['path'])
    validate_metadata(meta)
    ids = meta['id_columns']
    test = pd.read_csv(source / 'data/test.csv', dtype={c: str for c in ids})
    sample = pd.read_csv(source / 'data/sample_submission.csv', dtype={c: str for c in ids})
    dtype = {c: str for c in ids}
    outputs = [c for c in sample if c not in ids]
    if len(outputs) != 1 or (meta.get('output_column') and outputs != [meta['output_column']]):
        raise ValueError('Exactly the declared output column is required')
    if meta['metric'] == 'macro_f1':
        dtype[outputs[0]] = str
    pred = pd.read_csv(path, dtype=dtype)
    if (pred.columns.tolist() != sample.columns.tolist() or len(pred) != len(test)
            or not pred[ids].equals(test[ids]) or not sample[ids].equals(test[ids])
            or pred[ids].isna().any().any() or pred[ids].duplicated().any()
            or (meta.get('target') and meta['target'] in test)):
        raise ValueError('CSV schema, IDs/order, row count, or label-separation contract failed')
    if meta['metric'] == 'macro_f1':
        if pred[outputs[0]].isna().any() or not pred[outputs[0]].isin([str(v) for v in meta['class_labels']]).all():
            raise ValueError('Classification predictions contain missing or undeclared classes')
    else:
        values = pred[outputs].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite predictions')
        if meta['metric'] == 'roc_auc' and not ((values >= 0) & (values <= 1)).all():
            raise ValueError('Positive-class probabilities must be in [0, 1]; no clipping')
        if meta['metric'] == 'adjusted_rand' and (not np.equal(values, np.floor(values)).all()
                or not ((values >= 0) & (values < meta['n_clusters'])).all()):
            raise ValueError('Cluster predictions must be integers in the declared range')
    return pred, test, sample, outputs


def metric_values(meta, truth, prediction, train, test):
    """Compute declared metrics from caller-supplied answers after its barrier."""
    import numpy as np
    from sklearn.metrics import adjusted_rand_score
    import run_v16_transfer as legacy
    validate_metadata(meta)
    truth, values = np.asarray(truth).reshape(-1), np.asarray(prediction).reshape(-1)
    if len(truth) != len(values) or not len(truth):
        raise ValueError('Predictions and evaluator labels must be nonempty and aligned')
    if meta['metric'] == 'adjusted_rand':
        numeric = values.astype(float)
        if (not np.isfinite(numeric).all() or not np.equal(numeric, np.floor(numeric)).all()
                or not ((numeric >= 0) & (numeric < meta['n_clusters'])).all()):
            raise ValueError('Invalid cluster labels')
        return {'adjusted_rand': float(adjusted_rand_score(truth, numeric.astype(int)))}
    if meta['metric'] == 'roc_auc' and not set(truth.astype(str)) <= {str(c) for c in meta['class_labels']}:
        raise ValueError('Evaluator truth contains undeclared classes')
    return legacy.metric_values(meta, truth, prediction, train, test)


def audit_research(trials, events, results, fits, mode):
    """Independently bind visible tool facts to saved results and worker fits.

    This replays scalar arithmetic and recipe/split provenance, not model
    predictions or free-form reasoning. No evaluator labels are accessed.
    """
    errors, verified, cited, used_fits = [], [], [], set()

    def fail(reason, **details):
        errors.append({'reason': reason, **details})

    def indexed(rows, kind):
        out = {}
        for row in rows:
            key = row.get('trial_id') if isinstance(row, dict) else None
            if not isinstance(key, str) or not key or key in out:
                fail('invalid_or_duplicate_' + kind + '_id', trial_id=key)
            else:
                out[key] = row
        return out

    def same(a, b):
        if isinstance(a, bool) or isinstance(b, bool):
            return type(a) is type(b) and a == b
        if isinstance(a, (int, float)) or isinstance(b, (int, float)):
            return (isinstance(a, (int, float)) and isinstance(b, (int, float))
                    and math.isfinite(a) and math.isfinite(b)
                    and math.isclose(a, b, rel_tol=0., abs_tol=1e-10))
        return type(a) is type(b) and a == b

    trial_map, result_map, fit_map = indexed(trials, 'trial'), indexed(results, 'research'), indexed(fits, 'fit')
    seen = set()
    for result_id, result in result_map.items():
        start_errors = len(errors)
        cached = result.get('cached_from')
        if cached:
            source = result_map.get(cached)
            if not source or cached not in seen or cached not in verified or result.get('new_training_performed') is not False:
                fail('invalid_cached_result_origin', trial_id=result_id)
            elif any(result.get(k) != source.get(k) for k in (
                    'tool', 'action', 'status', 'score', 'utility', 'diagnostics', 'evaluations',
                    'validation_plan', 'experiment', 'parent', 'retrieved_trial_id')):
                fail('cached_result_changed', trial_id=result_id)
            seen.add(result_id)
            if len(errors) == start_errors:
                verified.append(result_id)
            continue
        seen.add(result_id)
        action, tool = result.get('action', {}), result.get('tool')
        if not isinstance(action, dict) or action.get('tool') != tool:
            fail('invalid_research_action_identity', trial_id=result_id)
            continue
        source = trial_map.get(action.get('trial_id'))
        if source is None:
            fail('unknown_recipe_trial', trial_id=result_id)
            continue
        if tool == 'inspect_trial':
            if result.get('status') == 'ok':
                if (result.get('retrieved_trial_id') != source['trial_id']
                        or result.get('new_training_performed') is not False
                        or any(not same(result.get(k), source.get(k)) for k in ('score', 'utility'))):
                    fail('inspection_outcome_mismatch', trial_id=result_id)
                experiment = result.get('experiment', {})
                if any(not same(experiment.get(k), source.get(k)) for k in ('trial_id', 'status', 'score', 'utility')):
                    fail('inspection_recipe_outcome_mismatch', trial_id=result_id)
        elif tool == 'validate_recipe_pair':
            baseline = trial_map.get(action.get('baseline_trial_id'))
            if (baseline is None or baseline is source or source.get('status') != 'ok'
                    or baseline.get('status') != 'ok'):
                fail('invalid_pair_recipe_origin', trial_id=result_id)
                continue
            evaluations = result.get('evaluations')
            if evaluations is None:
                if result.get('status') == 'ok' or result.get('diagnostics', {}).get('validation_audit'):
                    fail('missing_pair_evaluations', trial_id=result_id)
                if len(errors) == start_errors:
                    verified.append(result_id)
                continue
            sides = {}
            for side, recipe in (('candidate', source), ('baseline', baseline)):
                rows = evaluations.get(side, []) if isinstance(evaluations, dict) else []
                sides[side] = {}
                for row in rows:
                    fold = row.get('fold_id')
                    if not isinstance(fold, str) or fold in sides[side]:
                        fail('invalid_or_duplicate_fold', trial_id=result_id, side=side)
                        continue
                    sides[side][fold] = row
                    fit_id = row.get('fit_trial_id')
                    fit = fit_map.get(fit_id)
                    if fit is None:
                        if row.get('status') != 'unavailable' or row.get('score') is not None:
                            fail('missing_secondary_fit', trial_id=result_id, fit_trial_id=fit_id)
                        continue
                    if fit_id in used_fits:
                        fail('secondary_fit_reused', trial_id=result_id, fit_trial_id=fit_id)
                    used_fits.add(fit_id)
                    if (fit.get('purpose') != 'secondary_validation' or not row.get('split_hash')
                            or fit.get('split_hash') != row.get('split_hash')
                            or fit.get('candidate') != recipe.get('candidate')
                            or not recipe.get('semantic_fingerprint')
                            or fit.get('semantic_fingerprint') != recipe.get('semantic_fingerprint')
                            or any(not same(fit.get(k), row.get(k)) for k in ('status', 'score'))):
                        fail('secondary_fit_provenance_mismatch', trial_id=result_id, fit_trial_id=fit_id)
                    if row.get('status') == 'ok' and (fit.get('worker_started') is not True
                            or fit.get('training_completed') is not True):
                        fail('secondary_fit_training_unproven', trial_id=result_id, fit_trial_id=fit_id)
            if sides['candidate'].keys() != sides['baseline'].keys():
                fail('unpaired_fold_ids', trial_id=result_id)
                continue
            gains = []
            for fold, child in sides['candidate'].items():
                parent = sides['baseline'][fold]
                if child.get('split_hash') != parent.get('split_hash'):
                    fail('unpaired_fold_hash', trial_id=result_id, fold_id=fold)
                    continue
                if child.get('status') != 'ok' or parent.get('status') != 'ok':
                    continue
                metric = child.get('metric')
                if metric != parent.get('metric') or metric not in PAIRED_METRICS:
                    fail('unsupported_or_unpaired_metric', trial_id=result_id, fold_id=fold)
                    continue
                a, b = child.get('score'), parent.get('score')
                if (not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                            for v in (a, b))):
                    fail('invalid_pair_score', trial_id=result_id, fold_id=fold)
                    continue
                gains.append((a - b) * PAIRED_METRICS[metric])
            summary = result.get('diagnostics', {}).get('validation_audit', {})
            expected = {'paired_folds': len(gains),
                'mean_utility_gain': math.fsum(g / len(gains) for g in gains) if gains else None,
                'min_utility_gain': min(gains) if gains else None}
            if any(not same(summary.get(k), v) for k, v in expected.items()):
                fail('pair_summary_arithmetic_mismatch', trial_id=result_id)
            if (result.get('status') == 'ok') != bool(gains):
                fail('pair_availability_mismatch', trial_id=result_id)
        else:
            fail('unsupported_research_tool', trial_id=result_id)
        if len(errors) == start_errors:
            verified.append(result_id)
    for fit_id in set(fit_map) - used_fits:
        fail('unreferenced_secondary_fit', fit_trial_id=fit_id)

    for event in events:
        if event.get('event') != 'request':
            continue
        summary = event.get('evidence_summary', {})
        visible = indexed(summary.get('research_result_evidence', []), 'visible_research')
        for result_id, evidence in visible.items():
            saved = result_map.get(result_id)
            fields = ('tool', 'action', 'status', 'score', 'utility', 'cached_from', 'retrieved_trial_id')
            if saved is None or any(not same(evidence.get(k), saved.get(k)) for k in fields):
                fail('visible_result_identity_mismatch', call=event.get('call'), trial_id=result_id)
        for fact in summary.get('observed_facts', []):
            fact_id = fact.get('fact_id', '')
            result_id, _, field = fact_id.partition(':')
            if not result_id.startswith('research_'):
                continue
            saved = result_map.get(result_id)
            if result_id not in visible or saved is None:
                fail('research_fact_missing_provenance', call=event.get('call'), fact_id=fact_id)
                continue
            if field in {'status', 'score', 'utility'}:
                expected = saved.get(field)
            elif field in {'validation_audit.mean_utility_gain', 'validation_audit.min_utility_gain', 'validation_audit.paired_folds'}:
                expected = saved.get('diagnostics', {}).get('validation_audit', {}).get(field.split('.')[1])
            else:
                fail('unknown_research_fact', call=event.get('call'), fact_id=fact_id)
                continue
            if not same(fact.get('value'), expected) or result_id not in verified:
                fail('research_fact_source_mismatch', call=event.get('call'), fact_id=fact_id)
            else:
                cited.append({'call': event.get('call'), 'fact_id': fact_id})
    if mode != 'adaptive' and (results or fits):
        fail('offline_research_action')
    return {'passed': not errors, 'errors': errors, 'verified_result_ids': verified,
            'verified_visible_facts': cited, 'secondary_fit_count': len(fit_map),
            'scope': 'Saved tool results, exact recipe and worker split identities, and replayed paired arithmetic; no independent label access or causal reasoning verification.'}

