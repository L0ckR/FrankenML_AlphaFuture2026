"""Independent v19 evidence adapter. No agent imports or outer-label access.

Extends the v18 adapter for bounded inspections, exact code ablations and
explicitly proven secondary-fit reuse; no relaxed success/quality checks.
"""
from __future__ import annotations

import math
import copy
import hashlib
import json
from pathlib import Path

METRIC_TASKS = {'rmse': 'regression', 'macro_f1': 'classification',
                'roc_auc': 'classification', 'adjusted_rand': 'clustering'}
PAIRED_METRICS = {'rmse': -1, 'macro_f1': 1, 'roc_auc': 1}
_MISSING = object()


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _inspection_subset(delivered, saved):
    """Numerical reports can lose fields/list suffixes, never change values."""
    if not isinstance(delivered, dict) or not isinstance(saved, dict):
        return False
    allowed_added = {'details_truncated', 'omitted_features', 'omitted_statistics',
                     'histogram_omitted', 'omitted_slices'}
    if 'full_report_sha256' in delivered and delivered['full_report_sha256'] != _sha(saved):
        return False
    # Explicit unavailability carries no measured quantities to validate.
    if delivered.get('available') is False and 'full_report_sha256' in delivered:
        return set(delivered) <= {'available', 'reason', 'details_truncated', 'labels_used',
            'quality_estimated', 'full_report_sha256', 'requested_features', 'requested_feature_count', 'instruction'}
    def subset(a, b):
        if isinstance(a, dict):
            return isinstance(b, dict) and all(k in allowed_added or k == 'full_report_sha256'
                or (k in b and subset(v, b[k])) for k, v in a.items())
        if isinstance(a, list):
            return isinstance(b, list) and len(a) <= len(b) and all(subset(x, y) for x, y in zip(a, b))
        return type(a) is type(b) and a == b
    return subset(delivered, saved)


def _code_page_valid(page, record):
    source = (record.get('candidate') or {}).get('feature_code')
    if page.get('available') is False:
        return page.get('code') is None
    if not isinstance(source, str) or not isinstance(page.get('code'), str):
        return False
    start, end = page.get('start_offset'), page.get('end_offset')
    if any(not isinstance(v, int) or isinstance(v, bool) for v in (start, end)) or not 0 <= start <= end <= len(source):
        return False
    lines = source.splitlines(keepends=True)
    if ('source_characters' in page and page['source_characters'] != len(source)) or ('total_lines' in page and page['total_lines'] != len(lines)):
        return False
    if 'start_line' in page or 'start_column' in page:
        number, column = page.get('start_line'), page.get('start_column')
        if (not isinstance(number, int) or isinstance(number, bool) or not 1 <= number <= len(lines) + 1
                or not isinstance(column, int) or isinstance(column, bool) or column < 0
                or (number <= len(lines) and column > len(lines[number - 1]))
                or (number == len(lines) + 1 and column != 0)
                or sum(map(len, lines[:number - 1])) + column != start):
            return False
    text = page['code']
    if page.get('truncated') is not (end < len(source)):
        return False
    if end == len(source):
        if page.get('continuation') is not None:
            return False
    else:
        consumed, line_number = 0, 1
        for line in source.splitlines(keepends=True):
            if consumed + len(line) > end:
                break
            consumed += len(line); line_number += 1
        if page.get('continuation') != {'start_line': line_number, 'start_column': end - consumed}:
            return False
    return (text == source[start:end] and page.get('source_reconstructed') is False
        and page.get('source_sha256') == hashlib.sha256(source.encode()).hexdigest()
        and page.get('page_sha256') == hashlib.sha256(text.encode()).hexdigest())


def _acceptance(result):
    criterion = result.get('acceptance_criterion', (result.get('action') or {}).get('acceptance_criterion'))
    if criterion is None:
        return {'evaluation': 'not_structured', 'machine_evaluated': False}
    valid = (isinstance(criterion, dict) and set(criterion) == {'minimum_utility_gain', 'require_all_folds'}
        and isinstance(criterion['minimum_utility_gain'], (int, float))
        and not isinstance(criterion['minimum_utility_gain'], bool) and math.isfinite(criterion['minimum_utility_gain'])
        and isinstance(criterion['require_all_folds'], bool))
    if not valid:
        return {'evaluation': 'invalid_structured_criterion', 'machine_evaluated': False}
    audit = (result.get('diagnostics') or {}).get('validation_audit', {})
    folds = audit.get('folds', [])
    gains = [r.get('utility_gain') for r in folds]
    planned = (result.get('validation_plan') or {}).get('folds_created', len(folds))
    if (result.get('status') != 'ok' or not gains or audit.get('missing_or_failed_folds', 0)
            or audit.get('paired_folds') != len(folds) or planned != len(folds)
            or result.get('budget_stopped_before_fold') is not None
            or any(not isinstance(g, (int, float)) or isinstance(g, bool) or not math.isfinite(g) for g in gains)):
        return {'evaluation': 'insufficient_evidence', 'machine_evaluated': False}
    gain = min(gains) if criterion['require_all_folds'] else math.fsum(gains) / len(gains)
    return {'evaluation': 'passed' if gain > criterion['minimum_utility_gain'] else 'failed', 'machine_evaluated': True}


def _research_fact(record, field):
    if field in {'status', 'score', 'utility'}:
        return record.get(field, _MISSING)
    if field.startswith('validation_audit.'):
        audit = (record.get('diagnostics') or {}).get('validation_audit', record.get('validation_audit', {}))
        return audit.get(field.split('.', 1)[1], _MISSING)
    if field.startswith('acceptance.'):
        return _acceptance(record).get(field.split('.', 1)[1], _MISSING)
    if not field.startswith('inspection.'):
        return _MISSING
    inspection = record.get('inspection') or {}
    bits = field.split('.')[1:]
    if not bits:
        return _MISSING
    if inspection.get('kind') == 'error_inspection':
        if inspection.get('available') is not True:
            return _MISSING
        if len(bits) == 1 and bits[0] in {'baseline_loss', 'rows', 'minimum_support', 'columns_inspected', 'loss_name'}:
            return inspection.get(bits[0], _MISSING)
        if len(bits) == 3 and bits[0] == 'slice' and bits[1].isdigit():
            rows = inspection.get('slices', [])
            return rows[int(bits[1])].get(bits[2], _MISSING) if int(bits[1]) < len(rows) else _MISSING
        return _MISSING
    features = inspection.get('features', [])
    if not bits[0].isdigit() or int(bits[0]) >= len(features):
        return _MISSING
    feature = features[int(bits.pop(0))]
    if bits == ['feature']:
        return feature.get('feature', _MISSING)
    if bits and bits[0] == 'characters':
        feature = feature.get(bits.pop(0), {})
    if len(bits) != 2 or bits[0] not in {'train', 'validation', 'test'}:
        return _MISSING
    split, field = bits
    statistics = feature.get('splits', {}).get(split, {})
    if field == 'median':
        levels, values = feature.get('quantile_levels', []), statistics.get('quantiles', [])
        return values[levels.index(.5)] if .5 in levels and len(levels) == len(values) else _MISSING
    if field in {'rows', 'finite', 'missing', 'nonfinite_nonmissing', 'unique_in_sample'}:
        return statistics.get(field, _MISSING)
    shift = feature.get('shift', {}).get(split, {})
    return shift.get(field, _MISSING) if shift.get('available') is True else _MISSING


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
    execution_by_fit = {}
    for result_id, result in result_map.items():
        start_errors = len(errors)
        cached = result.get('cached_from')
        if cached:
            source = result_map.get(cached)
            if not source or cached not in seen or cached not in verified or result.get('new_training_performed') is not False:
                fail('invalid_cached_result_origin', trial_id=result_id)
            elif any(result.get(k) != source.get(k) for k in (
                    'tool', 'action', 'status', 'score', 'utility', 'diagnostics', 'evaluations',
                    'validation_plan', 'experiment', 'parent', 'retrieved_trial_id',
                    'inspection', 'representation', 'generated_code', 'acceptance_criterion',
                    'baseline_record_id', 'baseline_recipe', 'candidate_recipe')):
                fail('cached_result_changed', trial_id=result_id)
            if 'actual_model_fits' in result and (result['actual_model_fits'] != 0
                    or result.get('evaluations_describe_cached_source_action') is not True):
                fail('cached_result_claims_new_fits', trial_id=result_id)
            if 'reused_model_fits' in result and result['reused_model_fits'] != sum(
                    row.get('status') == 'ok' for rows in (source or {}).get('evaluations', {}).values() for row in rows):
                fail('cached_result_wrong_reuse_count', trial_id=result_id)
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
        if source is None and not (tool == 'inspect_data' and action.get('trial_id') is None):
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
                if 'generated_code' in result and not _code_page_valid(result['generated_code'], source):
                    fail('saved_code_page_changed', trial_id=result_id)
        elif tool in {'validate_recipe_pair', 'ablate_feature_code'}:
            baseline = trial_map.get(action.get('baseline_trial_id'))
            if tool == 'ablate_feature_code':
                expected = copy.deepcopy(source.get('candidate', {}))
                code = expected.pop('feature_code', None)
                expected.pop('feature_code_sha256', None)
                expected.pop('feature_request', None)
                if (not code or result.get('baseline_recipe') != expected
                        or result.get('candidate_recipe') != source.get('candidate')
                        or result.get('candidate_record_sha256') != _sha(source)
                        or result.get('baseline_source_kind') != 'generated_code_removed_from_locked_candidate'):
                    fail('invalid_code_ablation_origin', trial_id=result_id)
                baseline = {'trial_id': result.get('baseline_record_id'), 'candidate': expected,
                            'elapsed_seconds': source.get('elapsed_seconds', 0)}
                if not baseline['trial_id'] or result.get('baseline_record_sha256') != _sha(baseline):
                    fail('invalid_code_ablation_baseline_hash', trial_id=result_id)
                baseline.update(status='ok', effective_config={k: v for k, v in source.get('effective_config', {}).items()
                                                                 if k != 'feature_code_sha256'})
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
                    reused = fit_id in used_fits
                    identity = row.get('execution_identity')
                    if not isinstance(identity, dict) or row.get('execution_identity_sha256') != _sha(identity):
                        fail('missing_or_corrupt_execution_identity', trial_id=result_id, fit_trial_id=fit_id)
                    elif (identity.get('split_hash') != row.get('split_hash')
                            or identity.get('time_cap_seconds') != row.get('time_cap_seconds')
                            or identity.get('recipe') != fit.get('effective_config')
                            or any(identity.get(k) != fit.get('execution_settings', {}).get(k)
                                   for k in ('seed', 'threads', 'memory_mb', 'time_cap_seconds'))):
                        fail('execution_identity_disagrees_with_fold', trial_id=result_id, fit_trial_id=fit_id)
                    if row.get('cached_fit') is True:
                        if (not reused or fit.get('status') != 'ok' or not isinstance(identity, dict)
                                or identity != execution_by_fit.get(fit_id)):
                            fail('unproven_secondary_fit_reuse', trial_id=result_id, fit_trial_id=fit_id)
                    elif reused:
                        fail('unmarked_secondary_fit_reuse', trial_id=result_id, fit_trial_id=fit_id)
                    else:
                        execution_by_fit[fit_id] = identity
                    used_fits.add(fit_id)
                    if (fit.get('purpose') != 'secondary_validation' or not row.get('split_hash')
                            or fit.get('split_hash') != row.get('split_hash')
                            or (fit.get('candidate') != recipe.get('candidate')
                                and fit.get('effective_config') != recipe.get('effective_config'))
                            or (tool != 'ablate_feature_code' and (not recipe.get('semantic_fingerprint')
                                or fit.get('semantic_fingerprint') != recipe.get('semantic_fingerprint')))
                            or (tool == 'ablate_feature_code' and fit.get('effective_config') != recipe.get('effective_config'))
                            or any(not same(fit.get(k), row.get(k)) for k in ('status', 'score'))):
                        fail('secondary_fit_provenance_mismatch', trial_id=result_id, fit_trial_id=fit_id)
                    if row.get('status') == 'ok' and (fit.get('worker_started') is not True
                            or fit.get('training_completed') is not True):
                        fail('secondary_fit_training_unproven', trial_id=result_id, fit_trial_id=fit_id)
            if sides['candidate'].keys() != sides['baseline'].keys():
                fail('unpaired_fold_ids', trial_id=result_id)
                continue
            gains = []
            expected_folds = {}
            for fold, child in sides['candidate'].items():
                parent = sides['baseline'][fold]
                expected_folds[fold] = {'fold_id': fold, 'split_hash': child.get('split_hash'),
                    'candidate_status': child.get('status'), 'parent_status': parent.get('status'), 'utility_gain': None}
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
                expected_folds[fold].update(candidate_score=a, parent_score=b, utility_gain=gains[-1])
            summary = result.get('diagnostics', {}).get('validation_audit', {})
            delivered_folds = summary.get('folds', [])
            fold_ids = [row.get('fold_id') for row in delivered_folds]
            if len(fold_ids) != len(set(fold_ids)) or set(fold_ids) != set(expected_folds):
                fail('diagnostic_fold_ids_mismatch', trial_id=result_id)
            for row in delivered_folds:
                expected_row = expected_folds.get(row.get('fold_id'), {})
                if any(not same(row.get(key), value) for key, value in expected_row.items()):
                    fail('diagnostic_fold_values_mismatch', trial_id=result_id, fold_id=row.get('fold_id'))
            expected = {'paired_folds': len(gains),
                'mean_utility_gain': math.fsum(g / len(gains) for g in gains) if gains else None,
                'min_utility_gain': min(gains) if gains else None}
            if any(not same(summary.get(k), v) for k, v in expected.items()):
                fail('pair_summary_arithmetic_mismatch', trial_id=result_id)
            if (result.get('status') == 'ok') != bool(gains):
                fail('pair_availability_mismatch', trial_id=result_id)
            planned = (result.get('validation_plan') or {}).get('folds_created')
            if planned is not None and any(len(rows) != planned for rows in sides.values()):
                fail('unrepresented_planned_fold', trial_id=result_id)
            rows = [row for side in evaluations.values() for row in side]
            count = sum(row.get('fit_trial_id') in fit_map and row.get('cached_fit') is not True for row in rows)
            reused_count = sum(row.get('cached_fit') is True for row in rows)
            if (result.get('actual_model_fits') != count or result.get('reused_model_fits') != reused_count
                    or result.get('new_training_performed') is not bool(count)):
                fail('secondary_fit_counts_mismatch', trial_id=result_id)
        elif tool in {'inspect_data', 'inspect_errors'}:
            if result.get('status') == 'ok':
                columns = action.get('columns')
                inspection = result.get('inspection', {})
                if (not isinstance(columns, list) or not 1 <= len(columns) <= 3 or len(set(columns)) != len(columns)
                        or result.get('new_training_performed') is not False
                        or result.get('model_training_performed') is not False
                        or result.get('retrieved_trial_id') != (source['trial_id'] if source else None)):
                    fail('invalid_inspection_contract', trial_id=result_id)
                if tool == 'inspect_data':
                    if inspection.get('labels_used') is not False or inspection.get('quality_estimated') is not False:
                        fail('distribution_claims_labels_or_quality', trial_id=result_id)
                    if [r.get('feature') for r in inspection.get('features', [])] != columns:
                        fail('distribution_requested_columns_mismatch', trial_id=result_id)
                elif (source.get('status') != 'ok' or inspection.get('kind') != 'error_inspection'
                        or inspection.get('requested_columns') != columns
                        or inspection.get('labels_used') != 'primary_inner_validation_only'
                        or inspection.get('independent_confirmation') is not False):
                    fail('error_inspection_scope_mismatch', trial_id=result_id)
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
        memory_rows = (summary.get('research_memory') or {}).get('negative_secondary_comparisons', [])
        memory = indexed(memory_rows, 'memory_research')
        for result_id, evidence in visible.items():
            saved = result_map.get(result_id)
            if saved is None:
                fail('visible_result_identity_mismatch', call=event.get('call'), trial_id=result_id)
                continue
            # Optional delivered fields may be omitted under pressure, never changed.
            for field in ('tool', 'action', 'status', 'score', 'utility', 'cached_from', 'retrieved_trial_id',
                          'acceptance_criterion', 'baseline_record_id', 'candidate_record_sha256', 'baseline_record_sha256'):
                if field in evidence and not same(evidence[field], saved.get(field)):
                    fail('visible_result_identity_mismatch', call=event.get('call'), trial_id=result_id, field=field)
            if 'inspection' in evidence and not _inspection_subset(evidence['inspection'], saved.get('inspection', {})):
                fail('visible_inspection_changed', call=event.get('call'), trial_id=result_id)
            if 'representation' in evidence:
                expected_representation = copy.deepcopy(saved.get('representation') or {})
                metadata = expected_representation.get('fitted_transform_metadata')
                if metadata:
                    expected_representation['fitted_transform_metadata_sha256'] = hashlib.sha256(
                        json.dumps(metadata, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()
                if any(k not in expected_representation or not same(v, expected_representation[k])
                       for k, v in evidence['representation'].items()):
                    fail('visible_representation_changed', call=event.get('call'), trial_id=result_id)
            if 'generated_code' in evidence:
                source = trial_map.get((saved.get('action') or {}).get('trial_id'), {})
                if not _code_page_valid(evidence['generated_code'], source):
                    fail('visible_code_page_changed', call=event.get('call'), trial_id=result_id)
        for result_id, evidence in memory.items():
            saved = result_map.get(result_id)
            if saved is None or (evidence.get('result_sha256') != _sha(saved)
                    and not ('result_sha256' not in evidence and evidence.get('summary_only') is True)):
                fail('memory_source_hash_mismatch', call=event.get('call'), trial_id=result_id)
            elif any(not same(evidence.get(field), saved.get('diagnostics', {}).get('validation_audit', {}).get(field))
                     for field in ('mean_utility_gain', 'min_utility_gain', 'paired_folds') if field in evidence):
                fail('memory_summary_changed', call=event.get('call'), trial_id=result_id)
            if saved is not None:
                expected_identity = {'candidate_trial_id': (saved.get('action') or {}).get('trial_id'),
                    'baseline_trial_id': saved.get('baseline_record_id', saved.get('baseline_trial_id', (saved.get('action') or {}).get('baseline_trial_id'))),
                    'baseline_source_kind': saved.get('baseline_source_kind', 'primary_trial_reference')}
                if any(field in evidence and evidence[field] != value for field, value in expected_identity.items()):
                    fail('memory_recipe_identity_changed', call=event.get('call'), trial_id=result_id)
                expected_acceptance = _acceptance(saved)
                if any(key in evidence.get('acceptance', {}) and evidence['acceptance'][key] != value
                       for key, value in expected_acceptance.items()):
                    fail('memory_acceptance_changed', call=event.get('call'), trial_id=result_id)
        for fact in summary.get('observed_facts', []):
            fact_id = fact.get('fact_id', '')
            result_id, _, field = fact_id.partition(':')
            if not result_id.startswith('research_'):
                continue
            saved = result_map.get(result_id)
            if saved is None or (result_id not in visible and result_id not in memory):
                fail('research_fact_missing_provenance', call=event.get('call'), fact_id=fact_id)
                continue
            expected = _research_fact(saved, field)
            delivered = _research_fact(visible.get(result_id, {}), field)
            if field.startswith('validation_audit.') and result_id in memory:
                delivered = memory[result_id].get(field.split('.')[1])
            if field.startswith('acceptance.') and result_id in memory:
                delivered = (memory[result_id].get('acceptance') or {}).get(field.split('.')[1])
            if (expected is _MISSING or delivered is _MISSING or not same(fact.get('value'), expected)
                    or not same(fact.get('value'), delivered) or result_id not in verified):
                fail('research_fact_source_mismatch', call=event.get('call'), fact_id=fact_id)
            else:
                cited.append({'call': event.get('call'), 'fact_id': fact_id})
    if mode != 'adaptive' and (results or fits):
        fail('offline_research_action')
    return {'passed': not errors, 'errors': errors, 'verified_result_ids': verified,
            'verified_visible_facts': cited, 'secondary_fit_count': len(fit_map),
            'scope': 'Saved tool results, exact recipe and worker split identities, and replayed paired arithmetic; no independent label access or causal reasoning verification.'}

