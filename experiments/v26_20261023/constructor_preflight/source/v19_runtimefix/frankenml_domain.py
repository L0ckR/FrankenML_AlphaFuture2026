"""Bounded transductive importance weights; destination labels never enter here."""
from __future__ import annotations

import time
import numpy as np
import pandas as pd

from frankenml_features import FeatureBuilder


def _domain_folds(frame, numeric_columns, seed):
    """Hash shared canonical types so concat promotion cannot change folds."""
    canonical = pd.DataFrame(index=frame.index)
    for column in frame:
        if column in numeric_columns:
            canonical[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
        else:
            canonical[column] = frame[column].astype("string")
    hashes = pd.util.hash_pandas_object(canonical, index=False).to_numpy(dtype=np.uint64)
    return ((hashes ^ np.uint64(int(seed) % (2 ** 64))) % np.uint64(3)).astype(np.int8)


class _Deadline:
    order = 35
    before_iteration = False

    def __init__(self, deadline):
        self.deadline = deadline

    def __call__(self, env):
        if time.monotonic() >= self.deadline:
            from lightgbm.callback import EarlyStopException
            raise EarlyStopException(env.iteration, env.evaluation_result_list)


def conditional_domain_weights(X_train, y_train, X_test, *, source_extra=None,
                               seed=2026, threads=4, max_seconds=45.,
                               max_source_rows=100000, max_target_rows=50000):
    """Estimate target/source density ratios, then preserve each class's mass.

    Only dataset membership supervises the three domain classifiers. Optional
    extra source features may contain the ordinary validation partition; its
    labels are neither accepted nor used. Equal-feature groups always use the
    same out-of-fold domain model, including rows outside the bounded sample.
    """
    started = time.monotonic()
    n = len(X_train)
    identity = np.ones(n, dtype=float)
    metadata = {"requested": True, "applied": False, "method": "conditional_domain",
                "source_training_rows": n, "target_rows": len(X_test),
                "extra_source_feature_rows": len(source_extra) if source_extra is not None else 0,
                "validation_labels_used": False, "target_labels_used": False}

    def skip(reason, **details):
        return identity, {**metadata, **details, "reason": reason, "seconds": time.monotonic() - started}

    if n < 800 or len(X_test) < 200:
        return skip("insufficient_rows")
    if max_seconds < 3.:
        return skip("insufficient_time_budget")
    y = np.asarray(y_train, dtype=int)
    if len(y) != n or len(np.unique(y)) < 2:
        return skip("insufficient_classes")
    columns = [c for c in X_train.columns if c in X_test.columns
               and (source_extra is None or c in source_extra.columns)]
    if not columns:
        return skip("no_shared_features")
    rng = np.random.default_rng(seed)
    if len(columns) > 256:
        columns = [columns[i] for i in sorted(rng.choice(len(columns), 256, replace=False))]
    total_source = n + (len(source_extra) if source_extra is not None else 0)
    source_indices = np.sort(rng.choice(total_source, min(total_source, max_source_rows), replace=False))
    target_indices = np.sort(rng.choice(len(X_test), min(len(X_test), max_target_rows), replace=False))
    pieces = [X_train.iloc[source_indices[source_indices < n]][columns]]
    if source_extra is not None:
        pieces.append(source_extra.iloc[source_indices[source_indices >= n] - n][columns])
    source = pd.concat(pieces, ignore_index=True)
    target = X_test.iloc[target_indices][columns]
    combined = pd.concat([source, target], ignore_index=True)
    domain_y = np.r_[np.zeros(len(source), dtype=int), np.ones(len(target), dtype=int)]
    numeric_columns = set(combined.select_dtypes(include="number").columns)
    combined_fold = _domain_folds(combined, numeric_columns, seed)
    training_fold = _domain_folds(X_train[columns], numeric_columns, seed)
    source_ratio = np.full(n, np.nan)
    oof = np.full(len(combined), np.nan)
    deadline = started + min(float(max_seconds), 120.)
    fold_records = []
    try:
        import lightgbm as lgb
        from sklearn.metrics import roc_auc_score
        from frankenml_threads import safe_threadpool_limits as threadpool_limits
        with threadpool_limits(limits=max(1, min(8, int(threads)))):
            for fold in range(3):
                if time.monotonic() >= deadline - .25:
                    return skip("domain_deadline", folds=fold_records)
                fit = np.flatnonzero(combined_fold != fold)
                held = np.flatnonzero(combined_fold == fold)
                fit_counts = np.bincount(domain_y[fit], minlength=2)
                if len(held) < 50 or min(fit_counts) < 50 or len(np.unique(domain_y[held])) < 2:
                    return skip("insufficient_domain_groups")
                builder = FeatureBuilder({}, family="lightgbm")
                fit_features = builder.fit_transform(combined.iloc[fit])
                held_features = builder.transform(combined.iloc[held])
                fold_deadline = time.monotonic() + max(.1, (deadline - time.monotonic()) / (3 - fold)) * .85
                model = lgb.LGBMClassifier(n_estimators=500, num_leaves=31, min_child_samples=100,
                                          learning_rate=.05, reg_lambda=5., colsample_bytree=.85,
                                          objective="binary", metric="None", verbosity=-1,
                                          n_jobs=max(1, min(8, int(threads))), deterministic=True,
                                          force_col_wise=True, random_state=seed + fold)
                model.fit(fit_features, domain_y[fit], eval_set=[(held_features, domain_y[held])],
                          eval_metric="auc", callbacks=[lgb.log_evaluation(0), lgb.early_stopping(50, verbose=False),
                                                         _Deadline(fold_deadline)])
                oof[held] = model.predict_proba(held_features)[:, 1]
                query = np.flatnonzero(training_fold == fold)
                for offset in range(0, len(query), 8192):
                    if time.monotonic() >= deadline:
                        return skip("domain_prediction_deadline", folds=fold_records)
                    rows = query[offset:offset + 8192]
                    probability = np.clip(model.predict_proba(builder.transform(X_train.iloc[rows][columns]))[:, 1], .005, .995)
                    source_ratio[rows] = probability / (1. - probability) * fit_counts[0] / fit_counts[1]
                fold_records.append({"fold": fold, "iterations": int(model.best_iteration_ or model.n_estimators_),
                                     "source_fit_rows": int(fit_counts[0]), "target_fit_rows": int(fit_counts[1])})
        if not np.isfinite(source_ratio).all() or not np.isfinite(oof).all():
            return skip("incomplete_domain_predictions", folds=fold_records)
        auc = float(roc_auc_score(domain_y, oof))
        metadata.update(domain_oof_auc=auc, folds=fold_records,
                        sampled_source_rows=len(source), sampled_target_rows=len(target), feature_count=len(columns))
        if auc < .60:
            return skip("weak_domain_signal")
        weights = np.clip(source_ratio, .2, 5.)
        _, encoded = np.unique(y, return_inverse=True)
        counts = np.bincount(encoded)
        means = np.bincount(encoded, weights=weights) / counts
        weights /= means[encoded]
        effective = float(weights.sum() ** 2 / np.sum(weights ** 2))
        if not np.isfinite(weights).all() or effective < .15 * n:
            return skip("insufficient_effective_sample", effective_rows=effective)
        return weights, {**metadata, "applied": True, "reason": "domain_signal_and_support_passed",
                         "effective_rows": effective, "effective_fraction": effective / n,
                         "ratio_clip": [.2, 5.], "class_weight_means": (np.bincount(encoded, weights=weights) / counts).tolist(),
                         "weight_quantiles": np.quantile(weights, [0., .1, .5, .9, 1.]).tolist(),
                         "seconds": time.monotonic() - started}
    except (ValueError, TypeError, RuntimeError, OSError, ImportError) as exc:
        return skip("domain_fit_failed", error=f"{type(exc).__name__}: {exc}"[:300])
