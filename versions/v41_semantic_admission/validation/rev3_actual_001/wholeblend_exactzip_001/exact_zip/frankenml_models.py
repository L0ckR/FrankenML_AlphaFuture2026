"""Independent, resource-aware tabular learners behind one prediction contract.

No generated Python is executed here.  Model families and constructor options
are explicit allowlists; the surrounding worker owns process isolation and the
hard deadline.  The callbacks below cooperate with that deadline and preserve a
usable model when the allotted training time expires normally.
"""

from __future__ import annotations

from dataclasses import dataclass
import copy
import math
import re
import time
import warnings
from typing import Any

import numpy as np
import pandas as pd

from frankenml_features import FeatureBuilder
from frankenml_classical import CLASSICAL_PARAMS, normalize_classical_params
from frankenml_threads import safe_threadpool_limits
from frankenml_tabm import TABM_PARAMS, normalize_tabm_params


_ALLOWED = {
    "catboost": {
        "iterations", "n_estimators", "depth", "learning_rate", "l2_leaf_reg",
        "random_strength", "bagging_temperature", "border_count", "rsm",
        "bootstrap_type", "subsample", "min_data_in_leaf", "grow_policy",
        "max_leaves", "one_hot_max_size", "leaf_estimation_iterations",
        "model_size_reg", "early_stopping_rounds", "best_iteration",
    },
    "lightgbm": {
        "n_estimators", "iterations", "num_leaves", "max_depth", "learning_rate",
        "min_child_samples", "min_child_weight", "subsample", "subsample_freq",
        "colsample_bytree", "reg_alpha", "reg_lambda", "min_split_gain", "max_bin",
        "cat_smooth", "cat_l2", "max_cat_threshold", "max_cat_to_onehot",
        "extra_trees", "path_smooth", "min_data_in_bin", "linear_tree",
        "early_stopping_rounds", "best_iteration", "residual_loss", "objective",
    },
    "xgboost": {
        "n_estimators", "iterations", "max_depth", "learning_rate", "min_child_weight",
        "subsample", "colsample_bytree", "colsample_bylevel", "reg_alpha", "reg_lambda",
        "gamma", "max_bin", "grow_policy", "max_leaves", "max_cat_to_onehot",
        "max_cat_threshold", "early_stopping_rounds", "best_iteration",
    },
    "extra_trees": {
        "n_estimators", "max_depth", "min_samples_leaf", "min_samples_split",
        "max_features", "bootstrap", "max_samples", "criterion", "best_iteration",
    },
    "linear": {"C", "alpha", "max_iter", "tol", "solver", "penalty", "l1_ratio"},
    "text_linear": {"C", "alpha", "max_iter", "tol", "best_iteration"},
    "histgb": {
        "max_iter", "n_estimators", "learning_rate", "max_leaf_nodes", "max_depth",
        "min_samples_leaf", "l2_regularization", "max_bins", "max_features",
        "early_stopping_rounds", "best_iteration",
    },
}
_ALLOWED.update(CLASSICAL_PARAMS)
_ALLOWED["tabm"] = set(TABM_PARAMS)
_HIGHER_IS_BETTER = {"r2", "macro_f1", "f1", "weighted_f1", "accuracy", "balanced_accuracy", "roc_auc", "pr_auc"}


def _bounded_number(value: Any, lower: float, upper: float, integer: bool = False) -> int | float:
    result = float(value)
    if not np.isfinite(result):
        raise ValueError("Model parameters must be finite")
    result = min(upper, max(lower, result))
    # min/max return an input object, so an integer endpoint can otherwise turn
    # a valid float fraction (1.0) into a count (1), or fail strict validation.
    return int(result) if integer else float(result)


def _count_or_fraction(value: Any, name: str, count_lower: int, count_upper: int,
                       fraction_lower: float, fraction_upper: float = 1.,
                       allow_one: bool = True) -> int | float:
    """Keep sklearn's count/fraction union semantics through normalization."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer count or a float fraction")
    if isinstance(value, (int, np.integer)):
        return _bounded_number(value, count_lower, count_upper, integer=True)
    if not isinstance(value, (float, np.floating)):
        raise ValueError(f"{name} must be an integer count or a float fraction")
    number = float(value)
    if not np.isfinite(number) or not 0 < number <= 1 or (not allow_one and number == 1):
        raise ValueError(f"{name} float fractions must be in (0, {'1]' if allow_one else '1)'}")
    return _bounded_number(number, fraction_lower, fraction_upper)


def _clean_parameters(family: str, provided: dict, task_type: str | None = None) -> tuple[dict, list[str]]:
    if family == "tabm":
        return normalize_tabm_params(provided)
    if family in CLASSICAL_PARAMS:
        return normalize_classical_params(family, provided, task_type)
    if not isinstance(provided, dict):
        raise ValueError("candidate.params must be a dictionary")
    ignored = [str(key) for key in provided if key not in _ALLOWED[family]]
    result = {key: value for key, value in provided.items() if key in _ALLOWED[family]}
    if family == "lightgbm" and "objective" in result:
        if (not isinstance(result["objective"], str)
                or result["objective"] not in {"multiclass", "multiclassova"}):
            raise ValueError("LightGBM objective must be multiclass or multiclassova")
        if task_type not in {None, "classification"}:
            raise ValueError("Explicit LightGBM classification objectives require classification")
    integer_bounds = {
        "iterations": (1, 6000), "n_estimators": (1, 6000), "best_iteration": (1, 6000),
        "depth": (2, 10), "num_leaves": (4, 1024), "min_child_samples": (1, 10000),
        "min_data_in_leaf": (1, 10000), "border_count": (16, 255), "max_bin": (16, 512),
        "max_bins": (16, 255), "max_leaves": (4, 1024), "max_leaf_nodes": (4, 255),
        "one_hot_max_size": (2, 255), "max_cat_to_onehot": (1, 255),
        "max_cat_threshold": (4, 256), "leaf_estimation_iterations": (1, 20),
        "early_stopping_rounds": (10, 500), "max_iter": (1, 6000),
        "subsample_freq": (0, 20), "min_data_in_bin": (1, 1000),
    }
    float_bounds = {
        "learning_rate": (0.003, 0.5), "l2_leaf_reg": (0, 1000), "reg_alpha": (0, 1000),
        "reg_lambda": (0, 1000), "l2_regularization": (0, 1000), "random_strength": (0, 100),
        "bagging_temperature": (0, 100), "rsm": (0.1, 1), "subsample": (0.1, 1),
        "colsample_bytree": (0.1, 1), "colsample_bylevel": (0.1, 1),
        "min_child_weight": (0, 1000), "min_split_gain": (0, 1000), "gamma": (0, 1000),
        "cat_smooth": (0, 1000), "cat_l2": (0, 1000), "path_smooth": (0, 1000),
        "model_size_reg": (0, 100), "C": (1.0e-5, 1.0e5), "alpha": (1.0e-6, 1.0e6),
        "tol": (1.0e-8, 0.1), "l1_ratio": (0, 1),
    }
    for key, value in list(result.items()):
        if key in integer_bounds:
            result[key] = _bounded_number(value, *integer_bounds[key], integer=True)
        elif key in float_bounds:
            result[key] = _bounded_number(value, *float_bounds[key])
        elif key == "max_depth":
            if value is None or float(value) <= 0:
                result[key] = -1 if family == "lightgbm" else None
            else:
                result[key] = _bounded_number(value, 2, 32 if family == "extra_trees" else 12, integer=True)
        elif key in {"min_samples_leaf", "min_samples_split"}:
            if family == "histgb":
                number = float(value)
                if isinstance(value, (bool, np.bool_)) or not np.isfinite(number) or not number.is_integer():
                    raise ValueError("HistGB min_samples_leaf must be an integer count")
                result[key] = _bounded_number(number, 1, 10000, integer=True)
            else:
                leaf = key == "min_samples_leaf"
                result[key] = _count_or_fraction(value, key, 1 if leaf else 2, 10000,
                                                1.0e-5, .5 if leaf else 1., allow_one=not leaf)
        elif key == "max_features":
            if family == "histgb":
                if (isinstance(value, (bool, np.bool_))
                        or not isinstance(value, (int, float, np.integer, np.floating))
                        or not np.isfinite(value) or not 0 < value <= 1):
                    raise ValueError("HistGB max_features must be a fraction in (0, 1]")
                result[key] = _bounded_number(value, .05, 1.)
            elif isinstance(value, str):
                if value not in {"sqrt", "log2"}:
                    raise ValueError("Unsupported max_features")
            elif value is not None:
                result[key] = _count_or_fraction(value, key, 1, 10000, .05)
        elif key == "max_samples":
            if value is not None:
                result[key] = _count_or_fraction(value, key, 1, 10000000, .05)
        elif key in {"bootstrap", "extra_trees", "linear_tree"}:
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError(f"{key} must be Boolean")
            result[key] = bool(value)
        elif key == "bootstrap_type" and value not in {"Bayesian", "Bernoulli", "MVS", "No"}:
            raise ValueError("Unsupported CatBoost bootstrap type")
        elif key == "grow_policy" and value not in ({"SymmetricTree", "Depthwise", "Lossguide"} if family == "catboost" else {"depthwise", "lossguide"}):
            raise ValueError("Unsupported grow policy")
        elif key == "criterion" and value not in {"gini", "entropy", "log_loss", "squared_error", "absolute_error", "friedman_mse", "poisson"}:
            raise ValueError("Unsupported ExtraTrees criterion")
        elif key == "solver" and value not in {"saga", "lbfgs", "liblinear", "lsqr", "sparse_cg", "auto"}:
            raise ValueError("Unsupported linear solver")
        elif key == "penalty" and value not in {"l1", "l2", "elasticnet", None}:
            raise ValueError("Unsupported linear penalty")
        elif key == "residual_loss" and value not in {"squared", "fair"}:
            raise ValueError("Unsupported historical residual loss")
    return result, ignored


def _transform_target(y: np.ndarray, transform: str) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if not np.isfinite(y).all():
        raise ValueError("Target contains NaN or infinity")
    if transform == "none":
        return y
    if transform == "log1p":
        if (y < 0).any():
            raise ValueError("log1p target requires non-negative training targets")
        return np.log1p(y)
    if transform == "signed_log1p":
        return np.sign(y) * np.log1p(np.abs(y))
    raise ValueError(f"Unsupported target transform: {transform}")


def _inverse_target(prediction: np.ndarray, transform: str) -> np.ndarray:
    prediction = np.asarray(prediction, dtype=np.float64)
    if prediction.ndim == 2 and prediction.shape[1] == 1:
        prediction = prediction[:, 0]
    if prediction.ndim != 1:
        raise ValueError("Regression predictions must have shape N or N x 1")
    if not np.isfinite(prediction).all():
        raise ValueError("Regression predictions must be finite before inverse transformation")
    if transform not in {"none", "log1p", "signed_log1p"}:
        raise ValueError(f"Unsupported target transform: {transform}")
    if transform == "log1p":
        prediction = np.maximum(0.0, np.expm1(np.clip(prediction, -80, 80)))
    elif transform == "signed_log1p":
        prediction = np.sign(prediction) * np.expm1(np.minimum(np.abs(prediction), 80))
    return np.clip(prediction, -1.0e35, 1.0e35)


def _probabilities(prediction: np.ndarray, n_classes: int) -> np.ndarray:
    prediction = np.asarray(prediction, dtype=np.float64)
    if n_classes < 1 or prediction.ndim not in (1, 2):
        raise ValueError("Classifier probabilities require a positive class count and N x K shape")
    if not np.isfinite(prediction).all():
        raise ValueError("Classifier probabilities must be finite before normalization")
    if prediction.ndim == 1:
        if n_classes == 1:
            prediction = prediction[:, None]
        elif n_classes == 2:
            prediction = np.column_stack([1.0 - prediction, prediction])
        else:
            raise ValueError("Multiclass probabilities must have N x K shape")
    if prediction.shape[1] != n_classes:
        raise ValueError("Classifier probability columns do not match training classes")
    if (prediction < -1.0e-8).any() or (prediction > 1.0 + 1.0e-8).any():
        raise ValueError("Classifier probabilities must lie in [0, 1]")
    if n_classes == 1 and not np.allclose(prediction, 1., atol=1.0e-8, rtol=0):
        raise ValueError("A single-class probability must equal one")
    # Native OVA scores need normalization, but invalid numerical output must
    # never be replaced with an invented uniform or confident distribution.
    if (np.clip(prediction, 0., 1.).sum(axis=1) <= 0.).any():
        raise ValueError("Classifier probability rows must contain positive mass")
    prediction = np.clip(prediction, 1.0e-12, 1.0)
    return prediction / np.maximum(prediction.sum(axis=1, keepdims=True), 1.0e-12)


def _metric_value(y: np.ndarray, pred: np.ndarray, task_type: str, metric: str) -> float:
    from sklearn import metrics as skm

    y = np.asarray(y)
    if task_type == "regression":
        p = np.asarray(pred, dtype=np.float64).reshape(-1)
        if metric == "mae":
            return float(skm.mean_absolute_error(y, p))
        if metric == "r2":
            return float(skm.r2_score(y, p)) if len(y) >= 2 else 0.0
        if metric == "rmsle":
            return float(np.sqrt(np.mean((np.log1p(np.maximum(y, 0)) - np.log1p(np.maximum(p, 0))) ** 2)))
        return float(np.sqrt(np.mean((y - p) ** 2)))
    p = _probabilities(pred, np.asarray(pred).shape[1] if np.asarray(pred).ndim == 2 else 2)
    labels = np.arange(p.shape[1])
    hard = p.argmax(axis=1)
    if metric == "macro_f1":
        return float(skm.f1_score(y, hard, average="macro", labels=labels, zero_division=0))
    if metric == "weighted_f1":
        return float(skm.f1_score(y, hard, average="weighted", labels=labels, zero_division=0))
    if metric == "f1":
        return float(skm.f1_score(y, hard, average="binary" if p.shape[1] == 2 else "macro", zero_division=0))
    if metric == "accuracy":
        return float(skm.accuracy_score(y, hard))
    if metric == "balanced_accuracy":
        return float(skm.balanced_accuracy_score(y, hard))
    if metric in {"roc_auc", "pr_auc"}:
        columns = [1] if p.shape[1] == 2 else list(range(p.shape[1]))
        scores = []
        for column in columns:
            binary = (y == column).astype(int)
            if len(np.unique(binary)) < 2:
                continue
            scores.append(skm.roc_auc_score(binary, p[:, column]) if metric == "roc_auc" else skm.average_precision_score(binary, p[:, column]))
        return float(np.mean(scores)) if scores else (0.5 if metric == "roc_auc" else 0.0)
    return float(skm.log_loss(y, p, labels=labels))


@dataclass
class _LGBMetric:
    task_type: str
    metric: str
    transform: str

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> tuple[str, float, bool]:
        if self.task_type == "regression":
            y_true = _inverse_target(y_true, self.transform)
            y_pred = _inverse_target(y_pred, self.transform)
        value = _metric_value(y_true, y_pred, self.task_type, self.metric)
        return f"unweighted_{self.metric}", value, self.metric in _HIGHER_IS_BETTER


@dataclass
class _XGBMetric:
    task_type: str
    metric: str
    transform: str

    @property
    def __name__(self) -> str:
        return f"custom_cost_{self.metric}"

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        if self.task_type == "regression":
            y_true = _inverse_target(y_true, self.transform)
            y_pred = _inverse_target(y_pred, self.transform)
        result = _metric_value(y_true, y_pred, self.task_type, self.metric)
        return -result if self.metric in _HIGHER_IS_BETTER else result


class _CatBoostRawRegressionMetric:
    """Additive raw-scale metric, including for log-transformed training labels."""

    def __init__(self, metric: str, transform: str):
        self.metric = "rmse" if metric == "r2" else metric
        self.transform = transform

    def is_max_optimal(self) -> bool:
        return False

    def evaluate(self, approxes, target, weight):
        prediction = _inverse_target(np.asarray(approxes[0]), self.transform)
        truth = _inverse_target(np.asarray(target), self.transform)
        if self.metric == "rmsle":
            difference = np.log1p(np.maximum(prediction, 0)) - np.log1p(np.maximum(truth, 0))
        else:
            difference = prediction - truth
        errors = np.abs(difference) if self.metric == "mae" else difference * difference
        # Intentionally ignore training class/sample weights for selection.
        return float(np.sum(errors)), float(len(errors))

    def get_final_error(self, error: float, weight: float) -> float:
        value = error / max(weight, 1.0e-20)
        return value if self.metric == "mae" else math.sqrt(max(value, 0.0))


class _CatBoostDeadline:
    def __init__(self, deadline: float):
        self.deadline = deadline

    def after_iteration(self, info) -> bool:
        return time.monotonic() < self.deadline


class _LGBDeadline:
    order = 35
    before_iteration = False

    def __init__(self, deadline: float):
        self.deadline = deadline
        self.best_iteration = -1
        self.best_score = None
        self.best_result = None

    def __call__(self, env):
        results = env.evaluation_result_list or []
        if results:
            first = results[0]
            score = float(first[2])
            higher_is_better = bool(first[3])
            improved = self.best_score is None or (score > self.best_score if higher_is_better else score < self.best_score)
            if improved:
                self.best_score = score
                self.best_iteration = env.iteration
                self.best_result = list(results)
        if time.monotonic() >= self.deadline:
            from lightgbm.callback import EarlyStopException
            iteration = self.best_iteration if self.best_iteration >= 0 else env.iteration
            raise EarlyStopException(iteration, self.best_result or results)


@dataclass
class _ConstantClassifier:
    def predict_proba(self, X) -> np.ndarray:
        return np.ones((len(X), 1), dtype=np.float64)


@dataclass
class _PriorClassifier:
    probabilities: np.ndarray

    def predict_proba(self, X) -> np.ndarray:
        return np.tile(self.probabilities, (len(X), 1))


@dataclass
class _ConstantRegressor:
    value: float

    def predict(self, X) -> np.ndarray:
        return np.full(len(X), self.value, dtype=np.float64)


@dataclass
class ModelBundle:
    features: FeatureBuilder
    estimator: Any
    task_type: str
    n_classes: int
    classes_seen: np.ndarray
    target_transform: str
    preprocessor: Any = None
    family: str = ""
    supervised_features: Any = None
    target_baseline: str = ""
    nonnegative_output: bool = False
    history_support: dict | None = None


def _predict_transformed(bundle: ModelBundle, X: pd.DataFrame, target_offset: np.ndarray | None = None,
                         *, deadline: float | None = None) -> np.ndarray:
    if len(X) == 0:
        return np.zeros((0, bundle.n_classes), dtype=np.float64) if bundle.task_type == "classification" else np.zeros(0, dtype=np.float64)
    processed = bundle.preprocessor.transform(X) if bundle.preprocessor is not None else X
    prediction_options = ({"deadline": deadline} if deadline is not None
                          and getattr(bundle.estimator, "supports_prediction_deadline", False) else {})
    if bundle.task_type == "classification":
        probabilities = _probabilities(bundle.estimator.predict_proba(processed, **prediction_options), len(bundle.classes_seen))
        if len(probabilities) != len(X):
            raise ValueError("Classifier prediction rows do not match input rows")
        aligned = np.full((len(X), bundle.n_classes), 1.0e-12, dtype=np.float64)
        if probabilities.shape[1] != len(bundle.classes_seen):
            raise RuntimeError("Classifier probability columns do not match training classes")
        aligned[:, bundle.classes_seen] = probabilities
        return aligned / aligned.sum(axis=1, keepdims=True)
    prediction = _inverse_target(bundle.estimator.predict(processed, **prediction_options), bundle.target_transform)
    if len(prediction) != len(X):
        raise ValueError("Regression prediction rows do not match input rows")
    if getattr(bundle, "target_baseline", ""):
        target_offset = np.asarray(target_offset, dtype=np.float64) if target_offset is not None else None
        if (target_offset is None or target_offset.ndim != 1
                or len(target_offset) != len(prediction) or not np.isfinite(target_offset).all()):
            raise ValueError("Residual prediction requires an aligned historical baseline")
        prediction = prediction + target_offset
        if not np.isfinite(prediction).all():
            raise ValueError("Restored residual predictions must be finite")
    if getattr(bundle, "nonnegative_output", False):
        prediction = np.maximum(prediction, 0.)
    return prediction


def predict_bundle(bundle: ModelBundle, X: pd.DataFrame) -> np.ndarray:
    """Apply the stored train-fitted transformation and restore global class order."""
    if getattr(bundle, "family", "") == "llm_ensemble":
        return bundle.predict(X)
    if bundle.task_type in {"clustering", "anomaly_detection", "ranking"}:
        return bundle.predict(X)
    offset = None
    if bundle.supervised_features is not None:
        X = bundle.supervised_features.transform(X)
        if getattr(bundle, "target_baseline", ""):
            offset = bundle.supervised_features.prediction_baseline(X, bundle.target_baseline)
    return _predict_transformed(bundle, bundle.features.transform(X), offset)


def _catboost_metric(task_type: str, metric: str, classes: int, transform: str, has_nondefault_weights: bool = False):
    def unweighted(name: str) -> str:
        # CatBoost rejects an explicit use_weights option if no non-default
        # object weights exist.  With default weights the metric is unweighted
        # already; with class weights it must opt out explicitly.
        if not has_nondefault_weights:
            return name
        return name + (";" if ":" in name else ":") + "use_weights=false"

    if task_type == "regression":
        if transform != "none" or metric == "rmsle":
            return _CatBoostRawRegressionMetric(metric, transform)
        return {"mae": "MAE", "r2": "R2"}.get(metric, "RMSE")
    if metric == "macro_f1":
        return unweighted("TotalF1:average=Macro")
    if metric == "weighted_f1":
        return unweighted("TotalF1:average=Weighted")
    if metric == "accuracy":
        return unweighted("Accuracy")
    if metric == "f1":
        return unweighted("F1" if classes == 2 else "TotalF1:average=Macro")
    if metric == "balanced_accuracy" and classes == 2:
        return unweighted("BalancedAccuracy")
    if metric == "roc_auc" and classes == 2:
        return "AUC"
    if metric == "pr_auc" and classes == 2:
        return unweighted("PRAUC:type=Classic")
    return "MultiClass" if classes > 2 else "Logloss"


def _boosting_count(params: dict, family: str, default: int) -> int:
    best = params.pop("best_iteration", None)
    if best is not None:
        params.pop("n_estimators", None)
        params.pop("iterations", None)
        if family == "histgb":
            params.pop("max_iter", None)
        return int(best)
    if family == "catboost":
        other = params.pop("n_estimators", default)
        return int(params.pop("iterations", other))
    if family == "histgb":
        other = params.pop("n_estimators", default)
        return int(params.pop("max_iter", other))
    other = params.pop("iterations", default)
    return int(params.pop("n_estimators", other))


def _importance(bundle: ModelBundle) -> dict[str, float]:
    estimator = bundle.estimator
    try:
        if hasattr(estimator, "feature_importances_"):
            values = np.asarray(estimator.feature_importances_, dtype=float).reshape(-1)
        elif hasattr(estimator, "coef_"):
            coefs = np.asarray(estimator.coef_, dtype=float)
            magnitudes = np.abs(coefs) if coefs.ndim == 1 else np.abs(coefs).mean(axis=0)
            if bundle.preprocessor is None:
                values = magnitudes
            else:
                values = np.zeros(len(bundle.features.output_feature_names_), dtype=float)
                encoded_names = bundle.preprocessor.get_feature_names_out()
                for name, value in zip(encoded_names, magnitudes):
                    match = re.search(r"(?:^|__)f(\d{5})(?:_|$)", str(name))
                    if match:
                        values[int(match.group(1))] += float(value)
        else:
            return {}
        values = np.nan_to_num(np.maximum(values, 0), nan=0.0, posinf=0.0)
        total = float(values.sum())
        if total > 0:
            values /= total
        return {str(name): float(value) for name, value in zip(bundle.features.display_feature_names_, values)}
    except (ValueError, AttributeError, IndexError, TypeError):
        return {}


def fit_predict(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_valid: pd.DataFrame | None,
    X_test: pd.DataFrame,
    *,
    task_type: str,
    metric: str,
    n_classes: int,
    candidate: dict,
    seed: int,
    threads: int,
    max_seconds: float,
    y_valid: np.ndarray | None = None,
    groups_train: np.ndarray | None = None,
    groups_valid: np.ndarray | None = None,
    task_metadata: dict | None = None,
) -> dict:
    """Fit one hypothesis and return validation/test predictions and its bundle.

    ``best_iteration`` is a *count*, never a zero-based tree index.  It can be
    passed back in ``candidate.params.best_iteration`` for a complete-data refit.
    Validation labels are only used for early stopping, never feature fitting.
    ``max_seconds`` is a cooperative wall-clock limit; the caller must enforce
    a process deadline for feature construction or a long individual tree.
    """
    if str(candidate.get("family", "")).lower() == "llm_ensemble":
        from frankenml_stacking import fit_predict_ensemble
        return fit_predict_ensemble(
            X_train, y_train, X_valid, X_test, task_type=task_type, metric=metric,
            n_classes=n_classes, candidate=candidate, seed=seed, threads=threads,
            max_seconds=max_seconds, y_valid=y_valid, groups_train=groups_train,
            groups_valid=groups_valid, task_metadata=task_metadata)
    if task_type in {"clustering", "anomaly_detection", "ranking"}:
        from frankenml_cleaning import normalize_cleaning_config
        if normalize_cleaning_config(candidate.get("cleaning"))["method"] != "none":
            raise ValueError("Training-row cleaning supports supervised classification/regression only")
        from frankenml_special_models import fit_predict_special
        return fit_predict_special(
            X_train, y_train, X_valid, X_test, task_type=task_type, metric=metric,
            n_classes=n_classes, candidate=candidate, seed=seed, threads=threads,
            max_seconds=max_seconds, y_valid=y_valid, groups_train=groups_train,
            groups_valid=groups_valid, task_metadata=task_metadata)
    started = time.monotonic()
    if task_type not in {"classification", "regression"}:
        raise ValueError("Unsupported task_type")
    family = str(candidate.get("family", "catboost")).lower()
    if family not in _ALLOWED:
        raise ValueError(f"Unsupported model family: {family}")
    params, ignored = _clean_parameters(family, candidate.get("params", {}), task_type)
    if family == "tabm":
        # A missing optional runtime never masquerades as a different learner,
        # including on constant inputs that other families can shortcut.
        from frankenml_tabm import require_torch
        require_torch()
    residual_loss = params.pop("residual_loss", "squared")
    threads = max(1, min(8, int(threads)))
    deadline = started + max(1.0, float(max_seconds)) * 0.92
    transform = str(candidate.get("target_transform", "none")) if task_type == "regression" else "none"
    if X_valid is None and y_valid is not None:
        raise ValueError("y_valid was supplied without X_valid")
    if len(y_train) != len(X_train) or len(X_train) == 0:
        raise ValueError("Training target and features must have equal, non-zero lengths")
    if y_valid is not None and len(y_valid) != len(X_valid):
        raise ValueError("Validation target and features have different lengths")

    # Cleaning sees training X/y only, before any fitted representation or
    # target-history state. Validation/test/confirmation rows remain untouched.
    training_input_rows = len(X_train)
    feature_config = dict(candidate.get("features", {}))
    selected = feature_config.get("selected_columns")
    selected = set(map(str, selected)) if selected is not None else set(map(str, X_train.columns))
    dropped = set(map(str, feature_config.get("drop_columns", [])))
    cleaning_columns = [c for c in X_train.columns if str(c) in selected and str(c) not in dropped]
    from frankenml_cleaning import clean_training_rows
    kept, cleaning_weights, cleaning_metadata = clean_training_rows(
        X_train, np.asarray(y_train), candidate.get("cleaning"),
        task_type=task_type, seed=seed, deadline=deadline, eligible_columns=cleaning_columns)
    kept = np.asarray(kept, dtype=np.int64)
    cleaning_weights = np.asarray(cleaning_weights, dtype=np.float64)
    if (len(kept) < 1 or len(cleaning_weights) != len(kept)
            or not np.isfinite(cleaning_weights).all() or np.any(cleaning_weights <= 0)
            or np.any(kept < 0) or np.any(kept >= training_input_rows)
            or np.any(np.diff(kept) <= 0)):
        raise ValueError("Cleaning returned invalid aligned training rows/weights")
    if not np.array_equal(kept, np.arange(training_input_rows)):
        X_train = X_train.iloc[kept].reset_index(drop=True)
        y_train = np.asarray(y_train)[kept]
        if groups_train is not None:
            groups_train = np.asarray(groups_train)[kept]
    if time.monotonic() >= deadline:
        raise TimeoutError("Training budget exhausted during training-only cleaning")
    feature_config = dict(candidate.get("features", {}))
    domain_mode = feature_config.pop("domain_weighting", "none")
    if domain_mode not in ("none", "conditional"):
        raise ValueError("Unsupported domain weighting mode")
    if domain_mode != "none" and task_type != "classification":
        raise ValueError("Domain weighting is supported for classification only")
    domain_metadata = {"requested": domain_mode != "none", "applied": False}
    history_encoder = None
    history_config = feature_config.get("temporal_history")
    target_baseline = str(history_config.get("residual_baseline", "")) if isinstance(history_config, dict) else ""
    requested_target_baseline = target_baseline
    history_support = None
    if residual_loss == "fair" and not (family == "lightgbm" and task_type == "regression"
                                        and metric == "rmse" and transform == "none" and target_baseline):
        raise ValueError("Fair residual loss requires LightGBM historical residual regression with raw RMSE")
    offset_train = offset_valid = offset_test = None
    if target_baseline and (target_baseline not in {"last_mean", "mean"} or
                            task_type != "regression" or metric not in {"rmse", "mae"} or transform != "none"):
        raise ValueError("Historical residuals require rmse/mae regression, no target transform, and mean/last_mean baseline")
    if history_config:
        if task_type != "regression":
            raise ValueError("temporal_history is currently supported for regression only")
        from frankenml_supervised_features import TemporalHistoryEncoder
        history_encoder = TemporalHistoryEncoder(history_config)
        X_train = history_encoder.fit_transform(X_train, y_train)
        history_support = dict(history_encoder.training_support_)
        # A fit with no historical training examples learned raw targets.
        # Persist one effective mode for the entire bundle: validation, later
        # query, nested-ensemble member and saved-model reload all use it.
        target_baseline = (history_support["effective_baseline"]
                           if history_support["effective_baseline"] != "none" else "")
        X_valid = history_encoder.transform(X_valid) if X_valid is not None else None
        X_test = history_encoder.transform(X_test)
        if target_baseline:
            offset_train = history_encoder.prediction_baseline(X_train, target_baseline)
            offset_valid = history_encoder.prediction_baseline(X_valid, target_baseline) if X_valid is not None else None
            offset_test = history_encoder.prediction_baseline(X_test, target_baseline)
    if family == "histgb":
        feature_config["max_categories"] = min(int(feature_config.get("max_categories", 252)), int(params.get("max_bins", 255)) - 3)
    if family == "text_linear":
        from frankenml_text import TextFrameBuilder
        builder = TextFrameBuilder(feature_config)
    else:
        builder = FeatureBuilder(feature_config, family=("catboost" if family == "tabm" else
            "linear" if family in CLASSICAL_PARAMS else family))
    train = builder.fit_transform(X_train)
    valid = builder.transform(X_valid) if X_valid is not None else None
    test = builder.transform(X_test)
    feature_seconds = time.monotonic() - started
    y = np.asarray(y_train).reshape(-1)
    yv = np.asarray(y_valid).reshape(-1) if y_valid is not None else None
    if target_baseline:
        # Per-row translation preserves RMSE/MAE exactly, including early stopping.
        # Every offset was computed from strictly earlier training labels only.
        y = y.astype(np.float64) - offset_train
        yv = yv.astype(np.float64) - offset_valid if yv is not None else None
    eval_features = valid
    eval_y = yv
    ignored_validation_rows = 0
    class_weight_power = 0.0
    weights = None
    if task_type == "classification":
        if not np.isfinite(y.astype(float)).all() or (y != y.astype(np.int64)).any():
            raise ValueError("Classification targets must be finite integer class indices")
        y = y.astype(np.int64)
        classes_seen = np.unique(y)
        if n_classes < 1 or classes_seen.min() < 0 or classes_seen.max() >= n_classes:
            raise ValueError("Classification target is outside 0..n_classes-1")
        local_y = np.searchsorted(classes_seen, y)
        if yv is not None:
            mask = np.isin(yv, classes_seen)
            ignored_validation_rows = int((~mask).sum())
            if mask.any():
                eval_features = valid.loc[mask].reset_index(drop=True)
                eval_y = np.searchsorted(classes_seen, yv[mask])
            else:
                eval_features = None
                eval_y = None
        counts = np.bincount(local_y, minlength=len(classes_seen)).astype(float)
        default_power = 0.35 if metric in {"macro_f1", "balanced_accuracy"} else 0.0
        class_weight_power = float(np.clip(candidate.get("class_weight_power", default_power), 0, 1))
        if class_weight_power > 0 and len(classes_seen) > 1:
            per_class = np.power(len(y) / (len(classes_seen) * np.maximum(counts, 1)), class_weight_power)
            per_class = np.minimum(per_class, float(candidate.get("max_class_weight", 100)))
            weights = per_class[local_y]
            weights /= weights.mean()
        fit_y = local_y
        if domain_mode == "conditional":
            from frankenml_domain import conditional_domain_weights
            # Leave most of the original trial allocation
            # for its supervised learner. Validation contributes features only.
            domain_seconds = min(90., max(0., float(max_seconds) * .25),
                                 max(0., deadline - time.monotonic() - float(max_seconds) * .65))
            domain_weights, domain_metadata = conditional_domain_weights(
                X_train, y, X_test, source_extra=X_valid, seed=seed, threads=threads,
                max_seconds=domain_seconds)
            if domain_metadata["applied"]:
                weights = domain_weights * (weights if weights is not None else 1.)
                weights /= weights.mean()
        if family == "tabm" and len(classes_seen) > 1:
            # The neural output axis is declared by the task, even when an OOF
            # training fold omits a class. Early stopping must score every
            # validation row on that same global axis.
            classes_seen = np.arange(n_classes, dtype=np.int64)
            fit_y, eval_features, eval_y = y, valid, yv
            ignored_validation_rows = 0
    else:
        classes_seen = np.array([], dtype=np.int64)
        fit_y = _transform_target(y, transform)
        eval_y = _transform_target(yv, transform) if yv is not None else None
    if not np.all(cleaning_weights == 1.):
        weights = cleaning_weights * (weights if weights is not None else 1.)
        weights /= weights.mean()
    fair_c = None
    if residual_loss == "fair":
        # Preserve the requested fair objective under a no-history fallback,
        # explicitly on raw targets. Recompute on every full-data refit;
        # validation targets affect early stopping but never this loss scale.
        fair_c = max(float(np.median(np.abs(fit_y - np.median(fit_y)))), 1.0)
        if not np.isfinite(fair_c):
            raise ValueError("Training residual MAD is not finite")
    if history_support is not None:
        history_support.update({
            "requested_residual_loss": residual_loss,
            "effective_loss": ("fair" if residual_loss == "fair" else
                               ("absolute" if metric == "mae" else "squared")
                               if family in {"lightgbm", "catboost", "xgboost"}
                               else "family_defined"),
            "training_target_scale": "historical_residual" if target_baseline else "original_target",
            "fair_c_source": ("training_residual_mad" if target_baseline else "training_raw_target_mad")
                             if fair_c is not None else "not_applicable",
        })
        # Persist the exact fit semantics in both the prediction bundle and
        # the ordinary history diagnostic consumed by planner feedback.
        history_encoder.training_support_ = copy.deepcopy(history_support)
    has_eval = eval_features is not None and eval_y is not None and len(eval_y) > 0
    patience = int(params.pop("early_stopping_rounds", 75))
    preprocessor = None
    best_iteration = 0
    lgb_requested_count = None
    metadata = {
        "family": family,
        "training_input_rows": training_input_rows,
        "training_effective_rows": len(X_train),
        "training_cleaning": cleaning_metadata,
        "target_transform": transform,
        "target_baseline": target_baseline or None,
        "requested_target_baseline": requested_target_baseline or None,
        "history_support": copy.deepcopy(history_support),
        "residual_loss": residual_loss if requested_target_baseline and metric == "rmse" else None,
        "training_target_scale": "historical_residual" if target_baseline else "original_target",
        "residual_loss_scope": ("historical_residual" if target_baseline else "raw_target_fallback")
                               if requested_target_baseline else None,
        "fair_c": fair_c,
        "fair_c_source": ("training_residual_mad" if target_baseline else "training_raw_target_mad")
                         if fair_c is not None else None,
        "class_weight_power": class_weight_power,
        "domain_weighting": domain_metadata,
        "ignored_parameters": ignored,
        "feature_seconds": feature_seconds,
        "validation_rows_with_unseen_training_class": ignored_validation_rows,
        "classes_seen": np.unique(y).tolist() if task_type == "classification" else [],
        "selection_metric": metric,
        "selection_scale": "original_target",
        "features": builder.metadata(),
        "temporal_history": history_encoder.metadata() if history_encoder is not None else {"enabled": False},
    }
    no_variation = bool((train.nunique(dropna=False) <= 1).all())
    with safe_threadpool_limits(limits=threads):
        if task_type == "classification" and len(classes_seen) == 1:
            estimator = _ConstantClassifier()
            if family == "tabm":
                metadata["tabm"] = {"model": "constant_single_training_class", "neural_model_trained": False,
                    "classes": classes_seen.tolist(), "train_rows": len(fit_y),
                    "reason": "Only one class is present in this training fold"}
        elif family == "tabm":
            from frankenml_tabm import TabMAdapter, TabMConfig
            tabm_params = dict(params)
            fixed_epochs = tabm_params.pop("best_iteration", None)
            if fixed_epochs is not None:
                tabm_params["max_epochs"] = int(fixed_epochs)
            configuration = TabMConfig(**tabm_params)
            estimator = TabMAdapter(task_type, metric, seconds=max(.001, deadline - time.monotonic()),
                threads=threads, seed=int(seed), config=configuration, target_transform=transform)
            def tabm_score(truth, prediction):
                if task_type == "regression":
                    truth, prediction = _inverse_target(truth, transform), _inverse_target(prediction, transform)
                    if target_baseline:
                        truth, prediction = truth + offset_valid, prediction + offset_valid
                    if metric == "rmsle":
                        prediction = np.maximum(prediction, 0.)
                return _metric_value(truth, prediction, task_type, metric)
            estimator.fit(train, fit_y, eval_features if has_eval else None, eval_y if has_eval else None,
                deadline=deadline, sample_weight=weights,
                classes=np.arange(len(classes_seen)) if task_type == "classification" else None,
                fixed_epochs=None if has_eval else configuration.max_epochs,
                score_callback=tabm_score if has_eval else None)
            best_iteration = estimator.best_epoch_
            metadata["tabm"] = estimator.metadata_
        elif no_variation:
            if task_type == "classification":
                priors = np.bincount(fit_y, weights=weights, minlength=len(classes_seen)).astype(float)
                estimator = _PriorClassifier(priors / priors.sum())
            else:
                if metric == "mae":
                    raw_constant = float(np.median(np.asarray(y, dtype=float)))
                    if weights is not None:
                        order = np.argsort(y, kind="stable")
                        position = np.searchsorted(np.cumsum(weights[order]), weights.sum() * .5)
                        raw_constant = float(np.asarray(y)[order[min(position, len(order)-1)]])
                elif metric == "rmsle":
                    raw_constant = float(np.expm1(np.average(np.log1p(np.maximum(np.asarray(y, dtype=float), 0)), weights=weights)))
                else:
                    raw_constant = float(np.average(np.asarray(y, dtype=float), weights=weights))
                estimator = _ConstantRegressor(float(_transform_target(np.array([raw_constant]), transform)[0]))
            best_iteration = 1
            metadata["constant_features_fallback"] = True
        elif family in CLASSICAL_PARAMS:
            from frankenml_classical import ClassicalPreprocessor, fit_classical
            preprocessor = ClassicalPreprocessor(builder.categorical_feature_names_, feature_config)
            encoded_train = preprocessor.fit_transform(train)
            estimator, best_iteration, classical_metadata = fit_classical(
                encoded_train, fit_y, family=family, task_type=task_type, params=params,
                weights=weights, seed=seed, threads=threads, deadline=deadline)
            metadata["classical"] = classical_metadata
            metadata["classical_preprocessing"] = preprocessor.metadata()
        elif family == "catboost":
            from catboost import CatBoostClassifier, CatBoostRegressor

            count = _boosting_count(params, family, 600)
            defaults = dict(iterations=count, depth=6, learning_rate=0.06, l2_leaf_reg=5.0, random_strength=0.5)
            defaults.update(params)
            if defaults.get("bootstrap_type", "Bayesian") == "Bayesian":
                defaults.pop("subsample", None)
            else:
                defaults.pop("bagging_temperature", None)
            if defaults.get("grow_policy", "SymmetricTree") != "Lossguide":
                defaults.pop("max_leaves", None)
            defaults.update(random_seed=int(seed), thread_count=threads, task_type="CPU", allow_writing_files=False, verbose=False)
            has_nondefault_weights = weights is not None and bool(np.any(np.asarray(weights) != 1.0))
            defaults["eval_metric"] = _catboost_metric(task_type, metric, len(classes_seen), transform, has_nondefault_weights)
            if task_type == "classification":
                defaults["loss_function"] = "MultiClass" if len(classes_seen) > 2 else "Logloss"
                estimator = CatBoostClassifier(**defaults)
            else:
                defaults["loss_function"] = "MAE" if metric == "mae" else "RMSE"
                estimator = CatBoostRegressor(**defaults)
            fit_options = dict(cat_features=builder.categorical_indices_, sample_weight=weights, callbacks=[_CatBoostDeadline(deadline)])
            if has_eval:
                fit_options.update(eval_set=(eval_features, eval_y), early_stopping_rounds=patience, use_best_model=True)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Can't optim.*")
                estimator.fit(train, fit_y, **fit_options)
            best_iteration = int(estimator.tree_count_)
            metadata["early_stopping_metric"] = str(defaults["eval_metric"]) if isinstance(defaults["eval_metric"], str) else "raw_" + metric
        elif family == "lightgbm":
            import lightgbm as lgb

            count = _boosting_count(params, family, 1200)
            lgb_requested_count = count
            defaults = dict(n_estimators=count, learning_rate=0.04, num_leaves=31, min_child_samples=30, colsample_bytree=0.9, subsample=0.85, subsample_freq=1, reg_alpha=0.05, reg_lambda=3.0, max_bin=255)
            defaults.update(params)
            defaults.update(n_jobs=threads, random_state=int(seed), verbosity=-1, deterministic=True, force_col_wise=True, metric="None", device_type="cpu")
            if task_type == "classification":
                defaults["objective"] = params.get("objective", "multiclass" if len(classes_seen) > 2 else "binary")
                if defaults["objective"] in {"multiclass", "multiclassova"}:
                    # Explicit multiclass recipes also work in a fold retaining
                    # only two classes; sklearn otherwise omits num_class.
                    defaults["num_class"] = len(classes_seen)
                estimator = lgb.LGBMClassifier(**defaults)
            else:
                defaults["objective"] = "regression_l1" if metric == "mae" else "regression"
                if residual_loss == "fair":
                    defaults.update(objective="fair", fair_c=fair_c)
                estimator = lgb.LGBMRegressor(**defaults)
            metadata["training_objective"] = defaults["objective"]
            callbacks = [_LGBDeadline(deadline), lgb.log_evaluation(0)]
            fit_options = dict(sample_weight=weights, callbacks=callbacks)
            if has_eval:
                callbacks.append(lgb.early_stopping(patience, first_metric_only=True, verbose=False))
                fit_options.update(eval_set=[(eval_features, eval_y)], eval_metric=_LGBMetric(task_type, metric, transform))
            estimator.fit(train, fit_y, **fit_options)
            best_iteration = int(estimator.best_iteration_ or estimator.booster_.current_iteration())
            metadata["early_stopping_metric"] = "unweighted_" + metric
        elif family == "xgboost":
            import xgboost as xgb

            class _DeadlineCallback(xgb.callback.TrainingCallback):
                def after_iteration(self, model, epoch: int, evals_log) -> bool:
                    return time.monotonic() >= deadline

            count = _boosting_count(params, family, 1000)
            defaults = dict(n_estimators=count, max_depth=6, learning_rate=0.05, min_child_weight=3.0, subsample=0.85, colsample_bytree=0.9, reg_alpha=0.02, reg_lambda=5.0, max_bin=256)
            defaults.update(params)
            if defaults.get("max_depth") is None:
                defaults["max_depth"] = 6
            defaults.update(n_jobs=threads, random_state=int(seed), tree_method="hist", device="cpu", enable_categorical=True, verbosity=0, callbacks=[_DeadlineCallback()])
            if has_eval:
                defaults.update(early_stopping_rounds=patience, eval_metric=_XGBMetric(task_type, metric, transform))
            if task_type == "classification":
                defaults["objective"] = "multi:softprob" if len(classes_seen) > 2 else "binary:logistic"
                estimator = xgb.XGBClassifier(**defaults)
            else:
                defaults["objective"] = "reg:absoluteerror" if metric == "mae" else "reg:squarederror"
                estimator = xgb.XGBRegressor(**defaults)
            estimator.fit(train, fit_y, sample_weight=weights, eval_set=[(eval_features, eval_y)] if has_eval else None, verbose=False)
            try:
                best_iteration = int(estimator.best_iteration) + 1
            except AttributeError:
                best_iteration = int(estimator.get_booster().num_boosted_rounds())
            # Local callback classes cannot be pickled; fitted boosters need none.
            estimator.set_params(callbacks=None)
            metadata["early_stopping_metric"] = "custom_cost_" + metric
        elif family == "extra_trees":
            from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

            count = _boosting_count(params, family, 256)
            defaults = dict(n_estimators=min(count, 32), min_samples_leaf=2, max_features=0.85)
            defaults.update(params)
            if not defaults.get("bootstrap", False):
                defaults.pop("max_samples", None)
            if isinstance(defaults.get("max_samples"), int):
                defaults["max_samples"] = min(defaults["max_samples"], len(train))
            criterion = defaults.get("criterion")
            if task_type == "classification" and criterion not in {None, "gini", "entropy", "log_loss"}:
                raise ValueError("Regression criterion used for classification")
            if task_type == "regression" and criterion in {"gini", "entropy", "log_loss"}:
                raise ValueError("Classification criterion used for regression")
            defaults.update(n_jobs=threads, random_state=int(seed), warm_start=True)
            estimator = ExtraTreesClassifier(**defaults) if task_type == "classification" else ExtraTreesRegressor(**defaults)
            while True:
                estimator.fit(train, fit_y, sample_weight=weights)
                best_iteration = len(estimator.estimators_)
                if best_iteration >= count or time.monotonic() >= deadline:
                    break
                estimator.set_params(n_estimators=min(best_iteration + 32, count))
            estimator.set_params(warm_start=False)
        elif family == "text_linear":
            from frankenml_text import SparseTextEncoder, fit_sparse_linear

            preprocessor = SparseTextEncoder(feature_config, deadline=deadline)
            encoded_train = preprocessor.fit_transform(train)
            estimator, best_iteration, solver_metadata = fit_sparse_linear(
                encoded_train, fit_y, task_type=task_type, params=params,
                weights=weights, seed=seed, deadline=deadline)
            metadata["text_encoding"] = preprocessor.metadata()
            metadata["text_solver"] = solver_metadata
        elif family == "linear":
            from sklearn.compose import ColumnTransformer
            from sklearn.linear_model import LogisticRegression, Ridge
            from sklearn.preprocessing import OneHotEncoder, StandardScaler

            categorical = builder.categorical_feature_names_
            numeric = [c for c in train.columns if c not in categorical]
            transformers = []
            if numeric:
                transformers.append(("numeric", StandardScaler(), numeric))
            if categorical:
                transformers.append(("category", OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32, min_frequency=max(1, int(feature_config.get("onehot_min_frequency", 2))), max_categories=min(1024, max(8, int(feature_config.get("onehot_max_categories", 256))))), categorical))
            preprocessor = ColumnTransformer(transformers, sparse_threshold=1.0, n_jobs=1)
            encoded_train = preprocessor.fit_transform(train)
            if task_type == "classification":
                defaults = dict(C=1.0, solver="saga", max_iter=350, tol=1.0e-3)
                defaults.update({k: v for k, v in params.items() if k in {"C", "solver", "max_iter", "tol", "penalty", "l1_ratio"}})
                if defaults["solver"] not in {"saga", "lbfgs", "liblinear"}:
                    defaults["solver"] = "saga"
                if defaults.get("penalty", "l2") == "elasticnet":
                    defaults["solver"] = "saga"
                    defaults.setdefault("l1_ratio", 0.5)
                elif defaults.get("penalty", "l2") == "l1" and defaults["solver"] == "lbfgs":
                    defaults["solver"] = "saga"
                elif defaults.get("penalty", "l2") != "elasticnet":
                    defaults.pop("l1_ratio", None)
                defaults.update(n_jobs=threads, random_state=int(seed))
                estimator = LogisticRegression(**defaults)
            else:
                defaults = dict(alpha=10.0, solver="lsqr", max_iter=1000, tol=1.0e-3)
                defaults.update({k: v for k, v in params.items() if k in {"alpha", "solver", "max_iter", "tol"}})
                if defaults["solver"] not in {"lsqr", "sparse_cg", "auto"}:
                    defaults["solver"] = "lsqr"
                estimator = Ridge(**defaults)
            from sklearn.exceptions import ConvergenceWarning
            with warnings.catch_warnings(record=True) as solver_warnings:
                warnings.simplefilter("always", ConvergenceWarning)
                estimator.fit(encoded_train, fit_y, sample_weight=weights)
            iterations = getattr(estimator, "n_iter_", None)
            best_iteration = int(np.max(iterations)) if iterations is not None else 1
            warned = any(issubclass(w.category, ConvergenceWarning) for w in solver_warnings)
            cap = int(defaults["max_iter"])
            metadata["linear_solver"] = {"solver": defaults["solver"], "iteration_cap": cap,
                "converged": bool(not warned and (iterations is None or best_iteration < cap)),
                "convergence_warning": warned, "iterations": best_iteration}
        else:
            from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

            count = _boosting_count(params, family, 400)
            defaults = dict(max_iter=min(count, 32), learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=25, l2_regularization=1.0, max_bins=255)
            defaults.update(params)
            defaults.update(random_state=int(seed), categorical_features=builder.categorical_indices_, early_stopping=False, warm_start=True)
            estimator = HistGradientBoostingClassifier(**defaults) if task_type == "classification" else HistGradientBoostingRegressor(**defaults)
            best_model, best_score, best_round = None, -np.inf, 0
            while True:
                estimator.fit(train, fit_y, sample_weight=weights)
                current = int(estimator.n_iter_)
                if has_eval:
                    pred = estimator.predict_proba(eval_features) if task_type == "classification" else _inverse_target(estimator.predict(eval_features), transform)
                    truth = eval_y if task_type == "classification" else _inverse_target(eval_y, transform)
                    score = _metric_value(truth, pred, task_type, metric)
                    utility = score if metric in _HIGHER_IS_BETTER else -score
                    if utility > best_score + 1.0e-12:
                        best_score, best_round = utility, current
                        best_model = copy.deepcopy(estimator)
                best_iteration = current
                if current >= count or time.monotonic() >= deadline or (has_eval and current - best_round >= patience):
                    break
                estimator.set_params(max_iter=min(current + 32, count))
            if best_model is not None:
                estimator, best_iteration = best_model, best_round
            estimator.set_params(warm_start=False)

        fit_seconds = time.monotonic() - started
        bundle = ModelBundle(builder, estimator, task_type, int(n_classes), classes_seen, transform, preprocessor, family, history_encoder, target_baseline,
                             nonnegative_output=task_type == "regression" and metric == "rmsle",
                             history_support=copy.deepcopy(history_support))
        prediction_deadline = deadline if family == "tabm" else None
        valid_pred = _predict_transformed(bundle, valid, offset_valid, deadline=prediction_deadline) if valid is not None else None
        test_pred = _predict_transformed(bundle, test, offset_test, deadline=prediction_deadline)
        importance = _importance(bundle)
    metadata["cooperative_deadline_reached"] = bool(time.monotonic() >= deadline)
    if family == "lightgbm":
        # Without an eval set the only callback that can stop fitting is our
        # deadline. Fewer materialized trees otherwise means LightGBM exhausted
        # useful splits; it is not evidence of an interrupted full-data refit.
        metadata["full_fit_natural_convergence"] = bool(
            lgb_requested_count is not None and not has_eval
            and best_iteration < lgb_requested_count and not metadata["cooperative_deadline_reached"])
    metadata["total_seconds"] = time.monotonic() - started
    metadata["requested_max_seconds"] = float(max_seconds)
    metadata["threads"] = threads
    if history_encoder is not None and X_valid is not None:
        # Descriptive validation metadata only: keep raw-scale predictions and
        # the model/deadline/publication decisions made above unchanged. This
        # also runs for paired validation fits through the same worker API.
        try:
            metadata["temporal_history"]["validation_diagnostics"] = history_encoder.validation_diagnostics(
                X_valid, y_true=y_valid, predictions=valid_pred, task_type=task_type)
        except Exception as exc:
            # An optional diagnostic must not discard a successfully fitted
            # model or substitute another prediction/publication path.
            metadata["temporal_history"]["validation_diagnostics"] = {
                "status": "unavailable", "reason": "diagnostic_error",
                "exception_type": type(exc).__name__, "scope": "validation_only"}
    return {
        "valid_pred": valid_pred,
        "test_pred": test_pred,
        "model": bundle,
        "best_iteration": int(best_iteration),
        "feature_importance": importance,
        "fit_seconds": float(fit_seconds),
        "metadata": metadata,
    }
