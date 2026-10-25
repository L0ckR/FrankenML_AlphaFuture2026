"""Opt-in, training-only row cleaning with explicit conservative fallbacks.

Outlier scores use X only. Class labels may veto a proposed intervention, never
fit its detector or choose a different set of rows. Positions are iloc indices;
the caller must apply them to every aligned training array before preprocessing.
No inference transformation, validation filtering or persistent model is needed.
"""
from __future__ import annotations

import hashlib
import json
import math
from numbers import Integral, Real
import time

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_datetime64_any_dtype, is_numeric_dtype
from sklearn.ensemble import IsolationForest


MAX_COLUMNS = 40
MAX_NUMERIC_COLUMNS = 32
MAX_CATEGORICAL_COLUMNS = 8
MAX_CATEGORY_KEYS = 128
MAX_SCORE_ROWS = 100_000
MAX_FIT_ROWS = 10_000
_METHODS = {'none', 'iqr', 'mad', 'isolation_forest'}


def _number(value, name, low, high, *, low_open=False, high_open=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(name + ' must be a real number, not boolean')
    value = float(value)
    if not math.isfinite(value) or value < low or value > high or (low_open and value == low) or (high_open and value == high):
        raise ValueError(name + ' is outside its finite supported interval')
    return value


def _integer(value, name, low, high):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or not low <= value <= high:
        raise ValueError(name + ' must be an integer in the supported interval')
    return int(value)


def _names(value, name, maximum=MAX_COLUMNS):
    if (not isinstance(value, list) or not 1 <= len(value) <= maximum
            or any(not isinstance(v, str) or not v or len(v) > 512 for v in value)
            or len(set(value)) != len(value)):
        raise ValueError(name + ' must contain distinct nonempty column names')
    return sorted(value)


def normalize_cleaning_config(config):
    """Strict canonical, JSON-native identity; absence means no row cleaning."""
    if config is None or config == {}:
        return {'method': 'none'}
    if not isinstance(config, dict):
        raise ValueError('cleaning must be an object or null')
    method = config.get('method', 'none')
    if not isinstance(method, str) or method not in _METHODS:
        raise ValueError('Unsupported cleaning method')
    if method == 'none':
        if set(config) != {'method'}:
            raise ValueError('Disabled cleaning accepts only method=none')
        return {'method': 'none'}
    allowed = {'method', 'action', 'columns', 'max_fraction', 'min_rows', 'min_per_class'}
    if config.get('action', 'downweight') == 'downweight':
        allowed.add('downweight_factor')
    allowed |= {'threshold'} if method in {'iqr', 'mad'} else {'score_threshold', 'n_estimators', 'max_samples', 'max_fit_rows'}
    if set(config) - allowed:
        raise ValueError('Unknown or inactive cleaning controls: ' + ', '.join(sorted(map(str, set(config) - allowed))))
    action = config.get('action', 'downweight')
    if not isinstance(action, str) or action not in {'drop', 'downweight'}:
        raise ValueError('cleaning action must be drop or downweight')
    columns = config.get('columns', 'auto')
    if not isinstance(columns, str) or columns != 'auto':
        columns = _names(columns, 'columns')
    result = {'method': method, 'action': action, 'columns': columns,
        'max_fraction': _number(config.get('max_fraction', .05), 'max_fraction', 0., .10, low_open=True),
        'min_rows': _integer(config.get('min_rows', 20), 'min_rows', 2, MAX_SCORE_ROWS),
        'min_per_class': _integer(config.get('min_per_class', 2), 'min_per_class', 1, 1000)}
    if action == 'downweight':
        result['downweight_factor'] = _number(config.get('downweight_factor', .25), 'downweight_factor', 0., 1., low_open=True, high_open=True)
    if method in {'iqr', 'mad'}:
        result['threshold'] = _number(config.get('threshold', 3. if method == 'iqr' else 4.5), 'threshold', 1., 20.)
    else:
        result.update(score_threshold=_number(config.get('score_threshold', .5), 'score_threshold', 0., 1., low_open=True, high_open=True),
            n_estimators=_integer(config.get('n_estimators', 64), 'n_estimators', 16, 256),
            max_samples=_integer(config.get('max_samples', 256), 'max_samples', 16, 2048),
            max_fit_rows=_integer(config.get('max_fit_rows', MAX_FIT_ROWS), 'max_fit_rows', 32, MAX_FIT_ROWS))
    return result


def _hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=True, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _array_hash(value, dtype):
    return hashlib.sha256(np.asarray(value, dtype=dtype).tobytes(order='C')).hexdigest()


class _NonfiniteFeature(ValueError):
    pass


def _category(value):
    if value is None or value is pd.NA or value is pd.NaT:
        return ('missing',)
    if isinstance(value, (bool, np.bool_)):
        raise ValueError('Boolean categorical values are unsupported cleaning predictors')
    if isinstance(value, str):
        if len(value) > 4096:
            raise ValueError('Cleaning categorical values exceed the bounded string length')
        return ('str', value)
    if isinstance(value, Integral):
        return ('int', int(value))
    if isinstance(value, Real):
        value = float(value)
        if math.isnan(value):
            return ('missing',)
        if not math.isfinite(value):
            raise _NonfiniteFeature('Infinite categorical feature values are unsupported')
        return ('float', value)
    raise ValueError('Unsupported categorical feature value type')


def _kind(series):
    if is_bool_dtype(series.dtype) or is_complex_dtype(series.dtype) or is_datetime64_any_dtype(series.dtype):
        return 'unsupported'
    if is_numeric_dtype(series.dtype):
        return 'numeric'
    if (isinstance(series.dtype, pd.CategoricalDtype) or pd.api.types.is_object_dtype(series.dtype)
            or pd.api.types.is_string_dtype(series.dtype)):
        return 'categorical'
    return 'unsupported'


class _Expired(Exception):
    pass


def _representation(X, columns, auto, metadata, check_time):
    arrays, descriptors = [], []
    counts = {'numeric': 0, 'categorical': 0}
    skipped = []
    for name in columns:
        check_time()
        kind = _kind(X[name])
        if kind == 'unsupported':
            if auto:
                skipped.append({'column': name, 'reason': 'unsupported_dtype'})
                continue
            raise ValueError('Unsupported cleaning column dtype: ' + name)
        cap = MAX_NUMERIC_COLUMNS if kind == 'numeric' else MAX_CATEGORICAL_COLUMNS
        if counts[kind] >= cap:
            if auto:
                skipped.append({'column': name, 'reason': 'type_column_cap'})
                continue
            raise ValueError('Too many ' + kind + ' cleaning columns')
        if kind == 'numeric':
            values = X[name].to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
            if np.isinf(values).any():
                raise ValueError('Infinite numeric feature values are unsupported: ' + name)
            finite = values[np.isfinite(values)]
            if not len(finite):
                skipped.append({'column': name, 'reason': 'all_missing'})
                continue
            # Scale before quantiles/differences so finite +/-1e308 inputs do
            # not overflow. This affine scaling is fitted on training X only.
            magnitude = max(1., float(np.max(np.abs(finite))))
            values /= magnitude
            median = float(np.nanmedian(values))
            missing = np.isnan(values)
            values[missing] = median
            descriptor = {'column': name, 'kind': kind, 'missing_rows': int(missing.sum()),
                'imputation': 'training_median', 'median_scaled': median, 'magnitude_scale': magnitude}
        else:
            try:
                keys = [_category(v) for v in X[name].array]
            except _NonfiniteFeature:
                raise
            except ValueError:
                if auto:
                    skipped.append({'column': name, 'reason': 'unsupported_categorical_values'})
                    continue
                raise
            frequency = {}
            for key in keys:
                frequency[key] = frequency.get(key, 0) + 1
                if len(frequency) > MAX_CATEGORY_KEYS:
                    break
            if len(frequency) > MAX_CATEGORY_KEYS:
                if auto:
                    skipped.append({'column': name, 'reason': 'categorical_cardinality_cap'})
                    continue
                raise ValueError('Cleaning categorical cardinality exceeds its cap: ' + name)
            # Frequency rarity has no arbitrary category ordering and never
            # reads y. Missing is an explicit category, distinct from strings.
            values = np.asarray([-math.log(frequency[key] / len(keys)) for key in keys], dtype=np.float64)
            descriptor = {'column': name, 'kind': kind, 'encoding': 'training_negative_log_frequency',
                'category_keys': len(frequency), 'missing_rows': frequency.get(('missing',), 0),
                'frequency_state_sha256': _hash(sorted([(list(k), v) for k, v in frequency.items()], key=lambda r: _hash(r[0])))}
        counts[kind] += 1
        if np.ptp(values) == 0:
            skipped.append({'column': name, 'reason': 'constant_after_training_preprocessing'})
            continue
        arrays.append(values)
        descriptors.append(descriptor)
    metadata.update(selected_columns=[r['column'] for r in descriptors], representation=descriptors,
        skipped_columns=skipped[:12], skipped_columns_count=len(skipped), skipped_columns_sha256=_hash(skipped))
    return np.column_stack(arrays) if arrays else np.empty((len(X), 0), dtype=np.float64)


def _robust_scores(matrix, config, metadata):
    scores = np.zeros(len(matrix), dtype=np.float64)
    scales = []
    for index, descriptor in enumerate(metadata['representation']):
        values = matrix[:, index]
        median = float(np.median(values))
        if config['method'] == 'iqr':
            q1, q3 = map(float, np.quantile(values, [.25, .75]))
            scale = q3 - q1
            deviation = np.maximum(np.maximum(q1 - values, values - q3), 0.)
            stat = {'q1': q1, 'q3': q3, 'scale': scale}
        else:
            deviation = np.abs(values - median)
            scale = 1.4826 * float(np.median(deviation))
            stat = {'median': median, 'normal_consistent_mad': scale}
        if scale == 0:
            local = np.where(deviation > 0, 1_000_000., 0.)
            stat['zero_scale_policy'] = 'all_noncentral_deviations_share_fixed_severity_1000000'
        else:
            with np.errstate(over='ignore', divide='ignore', invalid='raise'):
                local = np.minimum(deviation / scale, 1_000_000.)
        scores = np.maximum(scores, local)
        scales.append({'column': descriptor['column'], **stat})
    metadata['robust_training_statistics'] = scales
    return scores, config['threshold']


def clean_training_rows(X, y, config, *, task_type, seed=2026, eligible_columns=None,
                        deadline=None, max_seconds=15.):
    """Return kept iloc positions, positive aligned weights and JSON metadata.

    No supplied frame/target is mutated. No y-based detector fit is performed.
    Selection ties use original row position, never y. Cap is floor(n*fraction),
    without filling a quota when fewer rows exceed the X-only threshold.

    ``eligible_columns`` lets the caller enforce selected/drop feature settings
    before any cleaner uses a column. Omitted means all supplied predictors.
    Class labels can only veto the complete proposed change. The caller applies
    kept positions to X, y and groups and multiplies these weights with existing
    class/domain weights; validation/test inputs are intentionally not accepted.
    """
    started = time.monotonic()
    clean = normalize_cleaning_config(config)
    if task_type not in {'regression', 'classification'}:
        raise ValueError('Row cleaning supports supervised regression/classification only')
    seed = _integer(seed, 'seed', 0, 2**32 - 1)
    seconds = _number(max_seconds, 'max_seconds', 0., 60., low_open=True)
    end = started + seconds
    if deadline is not None:
        end = min(end, _number(deadline, 'deadline', 0., float('inf')))
    if not isinstance(X, pd.DataFrame):
        raise ValueError('Cleaning expects a training DataFrame')
    target = np.asarray(y)
    if target.ndim != 1 or len(target) != len(X):
        raise ValueError('Training target must align positionally with X')
    if not len(X):
        raise ValueError('Empty training rows are unsupported')
    all_positions = np.arange(len(X), dtype=np.int64)
    metadata = {'schema_version': 1, 'config': clean, 'scope': 'supplied_training_rows_only',
        'detector_uses_target': False,
        'target_used_only_for_class_retention_guard': clean['method'] != 'none' and task_type == 'classification',
        'input_rows': len(X), 'method': clean['method'], 'seed': seed, 'actual_detector_fits': 0,
        'detector_instances': 0, 'detector_fit_count_semantics': 'physical_sklearn_fit_calls_in_warm_start_chunks',
        'fit_rows': 0, 'scored_rows': 0, 'selected_columns': [],
        'tie_policy': 'descending_X_only_score_then_ascending_original_position',
        'input_frames_mutated': False, 'validation_or_test_rows_filtered': False}
    def finish(kept, weights, status, reason=None, affected=0):
        metadata.update(status=status, reason=reason, kept_rows=len(kept), affected_rows=int(affected),
            removed_rows=int(len(X) - len(kept)), elapsed_seconds=max(0., time.monotonic() - started),
            retained_positions_sha256=_array_hash(kept, '<i8'), weights_sha256=_array_hash(weights, '<f8'))
        if len(json.dumps(metadata, allow_nan=False)) > 16000:
            metadata['details_truncated'] = True
            for key in ('representation', 'robust_training_statistics', 'skipped_columns', 'selected_columns'):
                rows = metadata.get(key)
                if isinstance(rows, list) and len(rows) > 4:
                    metadata[key + '_sha256'] = _hash(rows)
                    metadata[key + '_omitted'] = len(rows) - 4
                    metadata[key] = rows[:4]
            if isinstance(clean.get('columns'), list) and len(clean['columns']) > 4:
                metadata['config_sha256'] = _hash(clean)
                metadata['config'] = {**clean, 'columns': clean['columns'][:4],
                    'columns_omitted_from_metadata': len(clean['columns']) - 4}
        json.dumps(metadata, allow_nan=False)
        return kept, weights, metadata
    def unchanged(reason, status='guard_fallback'):
        return finish(all_positions, np.ones(len(X), dtype=np.float64), status, reason)
    def check_time():
        if time.monotonic() >= end:
            raise _Expired()
    if clean['method'] == 'none':
        # The disabled hook must not impose new feature/label restrictions on
        # legacy estimators. Active-only validation starts below this return.
        return unchanged('cleaning_disabled', 'disabled')
    if (not X.columns.is_unique
            or any(not isinstance(c, str) or not c or len(c) > 512 for c in X.columns)):
        raise ValueError('Cleaning expects unique nonempty string predictor columns')
    if pd.isna(target).any():
        raise ValueError('Training targets must not contain missing values')
    if target.dtype.kind in {'b', 'c'}:
        raise ValueError('Boolean/complex training targets are unsupported')
    if task_type == 'regression':
        if target.dtype.kind not in 'iuf' or not np.isfinite(target).all():
            raise ValueError('Regression targets must be finite real numbers')
    else:
        # Typed scalar keys support string labels without fitting on them.
        labels = [_category(v) for v in target]
        codes, _ = pd.factorize(pd.Series(labels, dtype=object), sort=False)
        class_counts = np.bincount(codes)
    if eligible_columns is None:
        eligible = sorted(X.columns)
    elif isinstance(eligible_columns, list) and not eligible_columns:
        eligible = []
    else:
        eligible = _names(eligible_columns, 'eligible_columns', maximum=max(1, len(X.columns)))
        if set(eligible) - set(X.columns):
            raise ValueError('Unknown eligible cleaning columns')
    auto = clean['columns'] == 'auto'
    columns = eligible if auto else clean['columns']
    if set(columns) - set(eligible):
        raise ValueError('Requested cleaning columns are unknown or excluded by predictor selection')
    if len(X) > MAX_SCORE_ROWS:
        return unchanged('training_row_resource_cap')
    maximum_affected = int(math.floor(len(X) * clean['max_fraction']))
    metadata['maximum_affected_rows'] = maximum_affected
    if len(X) < clean['min_rows'] or maximum_affected == 0:
        return unchanged('insufficient_training_rows_or_zero_integer_cap')
    try:
        check_time()
        matrix = _representation(X, columns, auto, metadata, check_time)
        if not matrix.shape[1]:
            return unchanged('no_informative_supported_predictors', 'noop')
        check_time()
        if clean['method'] in {'iqr', 'mad'}:
            scores, threshold = _robust_scores(matrix, clean, metadata)
            metadata['fit_rows'] = len(X)
        else:
            fit_rows = min(len(X), clean['max_fit_rows'])
            fit_positions = (np.sort(np.random.default_rng(seed).choice(len(X), fit_rows, replace=False))
                             if fit_rows < len(X) else all_positions)
            metadata.update(fit_rows=fit_rows, detector_fit_positions_sha256=_array_hash(fit_positions, '<i8'))
            detector = IsolationForest(n_estimators=16, max_samples=min(clean['max_samples'], fit_rows),
                random_state=seed, n_jobs=1, contamination='auto', warm_start=True)
            metadata['detector_instances'] = 1
            fitted = 0
            while fitted < clean['n_estimators']:
                check_time()
                fitted = min(clean['n_estimators'], fitted + 16)
                detector.set_params(n_estimators=fitted)
                detector.fit(matrix[fit_positions])
                metadata['actual_detector_fits'] += 1
                metadata['actual_trees'] = fitted
            chunks = []
            for first in range(0, len(X), 4096):
                check_time()
                chunks.append(-detector.score_samples(matrix[first:first + 4096]))
            scores, threshold = np.concatenate(chunks), clean['score_threshold']
        check_time()
    except _Expired:
        return unchanged('cleaning_time_budget')
    if not np.isfinite(scores).all():
        return unchanged('nonfinite_detector_scores')
    flagged = np.flatnonzero(scores > threshold)
    order = np.lexsort((flagged, -scores[flagged]))
    affected = flagged[order[:maximum_affected]]
    metadata.update(scored_rows=len(X), score_threshold=float(threshold), flagged_rows=int(len(flagged)),
        cap_applied=bool(len(flagged) > maximum_affected), proposed_affected_rows=int(len(affected)),
        proposed_positions_sha256=_array_hash(np.sort(affected), '<i8'),
        score_quantiles=[float(v) for v in np.quantile(scores, [0., .5, .9, .99, 1.])])
    if not len(affected):
        return unchanged('no_rows_exceed_training_threshold', 'noop')
    retained = np.ones(len(X), dtype=bool)
    retained[affected] = False
    if task_type == 'classification':
        untouched_counts = np.bincount(codes[retained], minlength=len(class_counts))
        metadata['class_guard'] = {'class_count': int(len(class_counts)), 'minimum_original_class_rows': int(class_counts.min()),
            'minimum_untouched_class_rows': int(untouched_counts.min()), 'required_min_per_class': clean['min_per_class'],
            'policy': 'veto_entire_change_if_any_class_loses_required_untouched_rows'}
        if np.any(untouched_counts < clean['min_per_class']):
            return unchanged('class_retention_guard')
    if clean['action'] == 'drop':
        kept = all_positions[retained]
        if len(kept) < clean['min_rows']:
            return unchanged('minimum_retained_rows_guard')
        return finish(kept, np.ones(len(kept), dtype=np.float64), 'applied', affected=len(affected))
    weights = np.ones(len(X), dtype=np.float64)
    weights[affected] = clean['downweight_factor']
    return finish(all_positions, weights, 'applied', affected=len(affected))
