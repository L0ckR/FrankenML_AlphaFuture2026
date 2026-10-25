"""Atomic, bounded supervised blends and cross-fitted stacking.

This trusted worker module never executes feature code. The engine materializes
member views before packing them. Ordinary train-fitted feature builders and
cleaning are fitted again inside every OOF fold. No primary-validation labels
enter any base or meta fit. The outer worker owns the hard process deadline.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
import math
import time
import warnings

import numpy as np
import pandas as pd

_VIEWS_KEY = "_ensemble_views"
_VIEW_VERSION = 1
MAX_META_CELLS = 10_000_000
META_MAX_ITER = 1000


def _frame(frame):
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("An ensemble view must be a DataFrame")
    if not frame.columns.is_unique or any(not isinstance(c, str) for c in frame.columns):
        raise ValueError("Ensemble views require unique string column names")
    if _VIEWS_KEY in frame.attrs:
        raise ValueError("Nested packed ensemble views are not allowed")


def pack_ensemble_views(raw: pd.DataFrame, memberframes) -> pd.DataFrame:
    """Pack equally indexed views without losing dtypes or original attrs.

    Member order is the canonical recipe order supplied by the trusted engine.
    Internal names are positional, so user names cannot collide. The metadata
    contains schemas and original attrs, never feature values or Python code.
    """
    frames = list(memberframes)
    if not 2 <= len(frames) <= 5:
        raise ValueError("An ensemble requires 2..5 member views")
    pieces, specs = [], []
    for index, frame in enumerate([raw, *frames]):
        _frame(frame)
        if not frame.index.equals(raw.index):
            raise ValueError("Ensemble view indices/order must exactly match raw rows")
        names = [f"__ensemble_{index}_{column}" for column in range(frame.shape[1])]
        piece = frame.copy(deep=False)
        piece.columns = names
        piece.attrs = {}
        pieces.append(piece)
        specs.append({"columns": list(frame.columns), "packed_columns": names,
                      "attrs": copy.deepcopy(frame.attrs)})
    packed = pd.concat(pieces, axis=1)
    packed.attrs = {_VIEWS_KEY: {"version": _VIEW_VERSION, "views": specs}}
    return packed


def unpack_ensemble_views(packed: pd.DataFrame):
    """Restore raw and member frames; reject corrupt or ambiguous transport."""
    if not isinstance(packed, pd.DataFrame) or not packed.columns.is_unique:
        raise ValueError("Invalid packed ensemble DataFrame")
    transport = packed.attrs.get(_VIEWS_KEY)
    if not isinstance(transport, dict) or transport.get("version") != _VIEW_VERSION:
        raise ValueError("Missing or unsupported ensemble view metadata")
    specs = transport.get("views")
    if not isinstance(specs, list) or not 3 <= len(specs) <= 6:
        raise ValueError("Invalid ensemble view count")
    expected, restored = [], []
    for index, spec in enumerate(specs):
        if not isinstance(spec, dict):
            raise ValueError("Invalid ensemble view schema")
        columns, names, attrs = spec.get("columns"), spec.get("packed_columns"), spec.get("attrs")
        if (not isinstance(columns, list) or any(not isinstance(c, str) for c in columns)
                or len(set(columns)) != len(columns) or not isinstance(attrs, dict)
                or _VIEWS_KEY in attrs
                or names != [f"__ensemble_{index}_{c}" for c in range(len(columns))]):
            raise ValueError("Invalid ensemble view column mapping")
        expected.extend(names)
        if any(name not in packed.columns for name in names):
            raise ValueError("Packed ensemble view columns are missing")
        view = packed.loc[:, names].copy(deep=False)
        view.columns = columns
        view.attrs = copy.deepcopy(attrs)
        restored.append(view)
    if list(packed.columns) != expected:
        raise ValueError("Packed ensemble column order/schema changed")
    return restored[0], restored[1:]


def _schema(raw, members):
    return [list(frame.columns) for frame in [raw, *members]]


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _prediction(value, rows, task_type, n_classes):
    pred = np.asarray(value, dtype=np.float64)
    expected = (rows, n_classes) if task_type == "classification" else (rows,)
    if pred.shape != expected or not np.isfinite(pred).all():
        raise ValueError("Incomplete or nonfinite ensemble base prediction")
    if task_type == "classification":
        if np.any(pred < 0) or np.any(pred > 1 + 1e-8) or not np.allclose(pred.sum(axis=1), 1., atol=1e-7, rtol=1e-7):
            raise ValueError("Ensemble classifier scores must be aligned probabilities")
    return pred


def _meta_features(predictions, task_type):
    return np.column_stack(predictions) if task_type == "regression" else np.concatenate(predictions, axis=1)


@dataclass
class EnsembleBundle:
    method: str
    bases: list
    weights: np.ndarray | None
    meta: object | None
    task_type: str
    n_classes: int
    view_schema: list
    recipe_hash: str
    family: str = "llm_ensemble"

    def predict(self, X):
        from frankenml_models import predict_bundle
        raw, members = unpack_ensemble_views(X)
        if _schema(raw, members) != self.view_schema or len(members) != len(self.bases):
            raise ValueError("Prediction ensemble views do not match trained schema/order")
        if not len(X):
            return np.zeros((0, self.n_classes)) if self.task_type == "classification" else np.zeros(0)
        predictions = [_prediction(predict_bundle(model, view), len(X), self.task_type, self.n_classes)
                       for model, view in zip(self.bases, members)]
        return self.combine(predictions)

    def combine(self, predictions):
        if not len(predictions[0]):
            return np.zeros((0, self.n_classes)) if self.task_type == "classification" else np.zeros(0)
        if self.method == "blend":
            prediction = sum(weight * pred for weight, pred in zip(self.weights, predictions))
        else:
            values = _meta_features(predictions, self.task_type)
            if self.task_type == "classification":
                local = np.asarray(self.meta.predict_proba(values), dtype=float)
                prediction = np.zeros((len(values), self.n_classes), dtype=float)
                prediction[:, np.asarray(self.meta.classes_, dtype=np.int64)] = local
            else:
                prediction = np.asarray(self.meta.predict(values), dtype=float).reshape(-1)
        return _prediction(prediction, len(predictions[0]), self.task_type, self.n_classes)


def _requested_iterations(recipe):
    family, params = recipe["family"], recipe.get("params", {})
    defaults = {"catboost": 600, "lightgbm": 1200, "xgboost": 1000, "extra_trees": 256, "histgb": 400,
                "tabm": 1000}
    if family not in defaults:
        return None
    if "best_iteration" in params:
        return int(params["best_iteration"])
    if family == "tabm":
        return int(params.get("max_epochs", defaults[family]))
    keys = ("iterations", "n_estimators") if family == "catboost" else (("max_iter", "n_estimators") if family == "histgb" else ("iterations", "n_estimators"))
    # Non-CatBoost boosting aliases use iterations first in _boosting_count.
    if family not in {"catboost", "histgb"}:
        keys = ("n_estimators", "iterations")
    return int(next((params[key] for key in keys if key in params), defaults[family]))


def _check_fit(result, recipe, train_rows):
    if not isinstance(result, dict) or result.get("model") is None:
        raise ValueError("Ensemble base did not return a fitted bundle")
    metadata = result.get("metadata", {})
    if metadata.get("training_input_rows") != train_rows:
        raise ValueError("Ensemble base training-row provenance mismatch")
    if metadata.get("cooperative_deadline_reached") is not False:
        raise TimeoutError("Ensemble base exhausted its cooperative fit allocation")
    requested = _requested_iterations(recipe)
    if requested is not None:
        actual = result.get("best_iteration")
        natural = recipe["family"] == "lightgbm" and metadata.get("full_fit_natural_convergence") is True
        constant = (metadata.get("constant_features_fallback") is True or
                    (recipe["family"] == "tabm" and
                     metadata.get("tabm", {}).get("model") == "constant_single_training_class" and
                     metadata.get("tabm", {}).get("neural_model_trained") is False))
        if not constant and (not isinstance(actual, (int, np.integer)) or actual < 1 or (actual < requested and not natural)):
            raise ValueError("Ensemble base did not complete its fixed iteration capacity")
    if recipe["family"] == "tabm" and not constant:
        state = metadata.get("tabm", {})
        if not (state.get("full_refit") is True and state.get("validation_labels_used") is False
                and state.get("epochs_completed") == requested
                and state.get("fixed_epochs_requested") == requested
                and state.get("stop_reason") == "fixed_epochs_completed"):
            raise ValueError("Ensemble TabM base must complete fixed epochs without validation labels")
    if metadata.get("classical", {}).get("convergence_warnings", 0):
        raise ValueError("Ensemble classical base did not converge")
    if metadata.get("text_solver", {}).get("converged") is False:
        raise ValueError("Ensemble text base did not converge")
    if metadata.get("linear_solver", {}).get("converged") is False:
        raise ValueError("Ensemble linear base did not converge")
    return metadata


def _indices(value, n):
    idx = np.asarray(value)
    if idx.ndim != 1 or idx.dtype.kind not in "iu" or not len(idx) or np.any(idx < 0) or np.any(idx >= n) or len(np.unique(idx)) != len(idx):
        raise ValueError("Invalid OOF local row indices")
    return idx.astype(np.int64, copy=False)


def _validated_plan(raw, y, task_type, seed, folds, groups, time_column):
    from frankenml_oof import make_oof_plan, validate_oof_plan
    plan, metadata = make_oof_plan(raw, y, task_type, seed, folds=folds, groups=groups, time_column=time_column)
    validate_oof_plan(plan, metadata)
    if metadata.get("available") is not True or not 2 <= len(plan) <= folds:
        raise ValueError("OOF plan unavailable: " + str(metadata.get("reason") or "fewer than two complete folds")[:240])
    visits = np.zeros(len(raw), dtype=np.int8)
    for fold in plan:
        tr, va = _indices(fold["train_idx"], len(raw)), _indices(fold["valid_idx"], len(raw))
        if len(np.intersect1d(tr, va)) or np.any(visits[va]):
            raise ValueError("OOF plan overlaps training/heldout or repeats heldout rows")
        if task_type == "classification" and not np.array_equal(np.unique(y[tr]), np.unique(y)):
            raise ValueError("OOF training fold is missing a global training class")
        visits[va] += 1
    covered = np.flatnonzero(visits)
    if (not len(covered) or metadata.get("covered_rows") != len(covered)
            or list(metadata.get("covered_indices", [])) != covered.tolist()
            or (metadata.get("complete_oof") is True and len(covered) != len(raw))
            or (len(covered) != len(raw) and metadata.get("temporal_conditional") is not True)):
        raise ValueError("OOF coverage metadata is inconsistent")
    if task_type == "classification" and not np.array_equal(np.unique(y[covered]), np.unique(y)):
        raise ValueError("Covered OOF rows cannot train all observed classes")
    return plan, metadata, covered


def fit_predict_ensemble(X_train, y_train, X_valid, X_test, *, task_type, metric,
                         n_classes, candidate, seed, threads, max_seconds,
                         y_valid=None, groups_train=None, groups_valid=None,
                         task_metadata=None):
    """Train an all-or-nothing ensemble; heldout labels never reach base fits."""
    from frankenml_candidates import normalize_ensemble_spec
    from frankenml_models import fit_predict
    from frankenml_threads import safe_threadpool_limits
    from sklearn.exceptions import ConvergenceWarning
    started = time.monotonic()
    if task_type not in {"classification", "regression"}:
        raise ValueError("LLM ensembles support classification/regression only")
    if isinstance(max_seconds, bool) or not isinstance(max_seconds, (int, float)) or not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("Ensemble max_seconds must be finite and positive")
    deadline = started + float(max_seconds)
    spec = normalize_ensemble_spec(candidate.get("ensemble"), task_type=task_type,
                                   allow_materialized_code=True)
    if [member.get("trial_id") for member in candidate["ensemble"]["members"]] != [member["trial_id"] for member in spec["members"]]:
        raise ValueError("Ensemble views require canonical member recipe order before packing")
    raw, train_views = unpack_ensemble_views(X_train)
    test_raw, test_views = unpack_ensemble_views(X_test)
    schema = _schema(raw, train_views)
    if len(train_views) != len(spec["members"]) or _schema(test_raw, test_views) != schema:
        raise ValueError("Member recipes and packed views do not match")
    valid_views = None
    if X_valid is not None:
        valid_raw, valid_views = unpack_ensemble_views(X_valid)
        if _schema(valid_raw, valid_views) != schema:
            raise ValueError("Validation ensemble view schema mismatch")
    y = np.asarray(y_train)
    if y.ndim != 1 or y.dtype.kind == "c" or len(y) != len(raw) or len(y) < 2 or not np.isfinite(y.astype(float)).all():
        raise ValueError("Ensemble training targets must be finite and row-aligned")
    if task_type == "classification":
        if isinstance(n_classes, bool) or not isinstance(n_classes, (int, np.integer)) or n_classes < 2 or np.any(y != y.astype(np.int64)) or y.min() < 0 or y.max() >= n_classes or len(np.unique(y)) < 2:
            raise ValueError("Ensemble classification needs at least two integer-indexed classes")
        y = y.astype(np.int64)
    else:
        y = y.astype(np.float64)
    if groups_train is not None:
        groups_train = np.asarray(groups_train)
        if groups_train.ndim != 1 or len(groups_train) != len(raw):
            raise ValueError("Training groups must be row-aligned")
    if groups_valid is not None and (X_valid is None or len(groups_valid) != len(X_valid)):
        raise ValueError("Validation groups must be row-aligned")
    # Deliberately do not inspect y_valid values: outer labels must not select
    # iterations, transform targets, or influence the OOF/meta training data.
    if y_valid is not None and (X_valid is None or len(y_valid) != len(X_valid)):
        raise ValueError("Validation labels are not aligned")
    method = spec["method"]
    oof_blend = method == "blend" and spec.get("weight_mode", "fixed") == "oof"
    uses_oof = method == "stack" or oof_blend
    count = len(train_views)
    width = n_classes if task_type == "classification" else 1
    if len(raw) * count * width > MAX_META_CELLS:
        raise ValueError("Ensemble OOF/meta memory cell bound exceeded")
    plan, plan_metadata, covered = [], None, None
    if uses_oof:
        plan, plan_metadata, covered = _validated_plan(raw, y, task_type, seed, spec["folds"], groups_train,
            (task_metadata or {}).get("_ensemble_time_column"))
    total_base_calls = count * (1 + len(plan))
    remaining_base_calls = total_base_calls
    fit_records = []
    meta_reserve = min(5., max(1., float(max_seconds) * .1)) if uses_oof else 0.
    meta_pending = uses_oof
    threads = max(1, min(8, int(threads)))

    def fit_one(member_index, tr, va, test, target, *, phase, fold_index=None, split_hash=None, groups=None):
        nonlocal remaining_base_calls
        available = deadline - time.monotonic() - (meta_reserve if meta_pending else 0.)
        allocation = available / remaining_base_calls
        if allocation < 1.:
            raise TimeoutError("Ensemble budget cannot complete every remaining base fit")
        recipe = copy.deepcopy(spec["members"][member_index]["recipe"])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            result = fit_predict(tr, target, va, test, task_type=task_type, metric=metric,
                n_classes=n_classes, candidate=recipe, seed=seed, threads=threads,
                max_seconds=allocation, y_valid=None, groups_train=groups, groups_valid=None,
                task_metadata=task_metadata)
        if any(issubclass(w.category, ConvergenceWarning) for w in caught):
            raise ValueError("Ensemble base convergence was incomplete")
        metadata = _check_fit(result, recipe, len(tr))
        if task_type == "classification" and not np.array_equal(metadata.get("classes_seen"), np.unique(target)):
            raise ValueError("Ensemble base global class provenance mismatch")
        if time.monotonic() >= deadline:
            raise TimeoutError("Ensemble total deadline expired during a base fit")
        _prediction(result["test_pred"], len(test), task_type, n_classes)
        if va is not None:
            _prediction(result["valid_pred"], len(va), task_type, n_classes)
        fit_records.append({"phase": phase, "member_index": member_index,
            "trial_id": spec["members"][member_index]["trial_id"], "family": recipe["family"],
            "fold_index": fold_index, "split_hash": split_hash, "training_rows": len(tr),
            "effective_training_rows": metadata.get("training_effective_rows"),
            "validation_rows": len(va) if va is not None else 0, "validation_labels_used": False,
            "best_iteration": result.get("best_iteration"), "fit_seconds": float(result["fit_seconds"]),
            "allocated_seconds": allocation, "fit_capacity_complete": True,
            "reported_internal_base_fits": metadata.get("classical", {}).get("base_model_fits", 1)})
        remaining_base_calls -= 1
        return result

    meta = None
    meta_iterations = 0
    weights = np.asarray(spec["weights"], dtype=float) if method == "blend" else None
    oof_fit_score = None
    if uses_oof:
        oof = np.full((len(raw), count * width), np.nan, dtype=np.float64)
        for fold in plan:
            tr, va = fold["train_idx"], fold["valid_idx"]
            for member_index, view in enumerate(train_views):
                result = fit_one(member_index, view.iloc[tr], view.iloc[va], view.iloc[va], y[tr],
                    phase="oof", fold_index=fold["fold_index"], split_hash=fold["split_hash"],
                    groups=groups_train[tr] if groups_train is not None else None)
                prediction = result["valid_pred"]
                oof[va, member_index * width:(member_index + 1) * width] = np.asarray(prediction).reshape(len(va), width)
                del result
        if not np.isfinite(oof[covered]).all():
            raise ValueError("OOF meta matrix has missing or nonfinite cells")
        if deadline - time.monotonic() <= meta_reserve + remaining_base_calls:
            raise TimeoutError("Ensemble cannot reserve complete meta and final base fitting")
        if oof_blend:
            from frankenml_ensemble import incremental_ensemble
            member_predictions = [oof[covered, index * width:(index + 1) * width] for index in range(count)]
            if task_type == "regression":
                member_predictions = [values[:, 0] for values in member_predictions]
            optimized = incremental_ensemble(y[covered], member_predictions, metric,
                max_models=count, initial_weights=weights.copy())
            weights = np.asarray(optimized["weights"], dtype=float)
            if (weights.shape != (count,) or not np.isfinite(weights).all() or np.any(weights < 0)
                    or not np.isclose(weights.sum(), 1., atol=1e-10, rtol=0)):
                raise ValueError("OOF blend optimizer returned invalid convex weights")
            weights /= weights.sum()
            oof_fit_score = float(optimized["score"])
            if not math.isfinite(oof_fit_score) or time.monotonic() >= deadline:
                raise ValueError("OOF blend optimization did not complete within its bounds")
        else:
            from sklearn.linear_model import LogisticRegression, Ridge
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            if task_type == "classification":
                meta_estimator = LogisticRegression(C=spec["meta"]["C"], solver="lbfgs", max_iter=META_MAX_ITER,
                                                    tol=1e-6, random_state=seed, n_jobs=threads)
            else:
                meta_estimator = Ridge(alpha=spec["meta"]["alpha"], solver="lsqr", max_iter=META_MAX_ITER, tol=1e-6)
            meta = make_pipeline(StandardScaler(), meta_estimator)
            with safe_threadpool_limits(limits=threads), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                meta.fit(oof[covered], y[covered])
            if any(issubclass(w.category, ConvergenceWarning) for w in caught):
                raise ValueError("Stacking meta model did not converge")
            iterations = getattr(meta_estimator, "n_iter_", None)
            meta_iterations = int(np.max(iterations)) if iterations is not None else 1
            if meta_iterations >= META_MAX_ITER or not np.isfinite(meta_estimator.coef_).all() or time.monotonic() >= deadline:
                raise ValueError("Stacking meta fit did not complete within its bounds")
        meta_pending = False
        del oof
    bundles, validation, predictions = [], [], []
    for member_index, view in enumerate(train_views):
        result = fit_one(member_index, view, valid_views[member_index] if valid_views is not None else None,
                         test_views[member_index], y, phase="full_base", groups=groups_train)
        bundles.append(result["model"])
        predictions.append(result["test_pred"])
        if valid_views is not None:
            validation.append(result["valid_pred"])
    bundle = EnsembleBundle(method, bundles, weights,
                            meta, task_type, n_classes, schema, _digest(spec))
    test_pred = bundle.combine(predictions)
    valid_pred = bundle.combine(validation) if valid_views is not None else None
    if time.monotonic() >= deadline or remaining_base_calls:
        raise TimeoutError("Incomplete ensemble cannot be published")
    metadata = {"family": "llm_ensemble", "method": method, "ensemble_recipe_sha256": bundle.recipe_hash,
        "view_schema_sha256": _digest(schema), "training_input_rows": len(raw),
        "training_effective_rows": len(raw), "member_count": count,
        "actual_base_fits": len(fit_records), "actual_oof_base_fits": count * len(plan),
        "base_fit_count_scope": "base fit_predict calls; internal detector/solver operations are separate",
        "actual_full_base_fits": count, "actual_meta_fits": int(meta is not None),
        "weight_mode": spec.get("weight_mode", "fixed") if method == "blend" else None,
        "actual_weight_optimizations": int(oof_blend),
        "weight_training_rows": len(covered) if oof_blend else 0,
        "learned_weights": weights.tolist() if oof_blend else None,
        "initial_weights": spec.get("weights"), "oof_fit_score": oof_fit_score,
        "oof_fit_score_scope": "adaptive_training_oof_not_independent_validation" if oof_blend else None,
        "base_fit_records": fit_records, "oof_plan": plan_metadata,
        "oof_fold_count": len(plan), "oof_plan_hash": plan_metadata.get("plan_hash") if plan_metadata else None,
        "oof_coverage_fraction": plan_metadata.get("coverage_fraction") if plan_metadata else None,
        "oof_complete": plan_metadata.get("complete_oof") if plan_metadata else None,
        "oof_temporal_conditional": plan_metadata.get("temporal_conditional") if plan_metadata else None,
        "oof_rows": len(covered) if covered is not None else 0,
        "meta_training_rows": len(covered) if meta is not None else 0,
        "meta_kind": spec.get("meta", {}).get("kind"), "meta_iterations": meta_iterations,
        "meta_preprocessing": "standard_scaler_fit_on_covered_oof_rows_only" if meta is not None else None,
        "meta_training_scope": "covered_training_oof_rows_only" if meta is not None else None,
        "oof_validation_labels_used_for_base_fit": False, "primary_validation_labels_used_for_fit": False,
        "partial_publication_allowed": False, "fit_capacity_complete": True,
        "selection_metric": metric, "selection_scale": "original_target", "threads": threads,
        "cooperative_deadline_reached": False, "requested_max_seconds": float(max_seconds),
        "total_seconds": time.monotonic() - started, "hard_deadline_owner": "isolated_worker"}
    return {"valid_pred": valid_pred, "test_pred": test_pred, "model": bundle,
            "best_iteration": max(1, meta_iterations), "feature_importance": {},
            "fit_seconds": time.monotonic() - started, "metadata": metadata}
