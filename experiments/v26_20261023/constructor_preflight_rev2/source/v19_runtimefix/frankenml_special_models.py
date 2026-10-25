"""Train-only models for clustering, unsupervised anomaly scoring and ranking.

Anomaly scores are not probabilities and no hidden anomaly labels are accepted.
Clustering evaluation geometry is fixed by the task, separately from the model's
preprocessing. Query identifiers are grouping information, never ranker inputs.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
import time
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from frankenml_threads import safe_threadpool_limits as threadpool_limits

from frankenml_features import FeatureBuilder


_FAMILIES = {
    "clustering": {"kmeans", "minibatch_kmeans", "gaussian_mixture"},
    "anomaly_detection": {"isolation_forest", "lof", "ecod", "anomaly_ensemble"},
    "ranking": {"lightgbm_ranker", "catboost_ranker"},
}
_PARAMS = {
    "kmeans": {"n_clusters", "n_init", "max_iter", "tol"},
    "minibatch_kmeans": {"n_clusters", "n_init", "max_iter", "tol", "batch_size"},
    "gaussian_mixture": {"n_clusters", "n_init", "max_iter", "tol", "covariance_type", "reg_covar"},
    "isolation_forest": {"n_estimators", "max_samples", "max_features"},
    "lof": {"n_neighbors", "p"},
    "ecod": set(),
    "anomaly_ensemble": {"n_estimators", "max_samples", "max_features", "include_lof", "n_neighbors"},
    "lightgbm_ranker": {"n_estimators", "best_iteration", "learning_rate", "num_leaves", "max_depth", "min_child_samples", "colsample_bytree", "subsample", "subsample_freq", "reg_alpha", "reg_lambda", "early_stopping_rounds", "objective", "lambdarank_truncation_level", "lambdarank_norm"},
    "catboost_ranker": {"iterations", "n_estimators", "best_iteration", "depth", "learning_rate", "l2_leaf_reg", "random_strength", "border_count", "early_stopping_rounds"},
}


def _integer(value: Any, low: int, high: int, name: str) -> int:
    number = float(value)
    if not np.isfinite(number) or number != int(number) or not low <= number <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return int(number)


def _number(value: Any, low: float, high: float, name: str) -> float:
    number = float(value)
    if not np.isfinite(number) or not low <= number <= high:
        raise ValueError(f"{name} must be finite in [{low}, {high}]")
    return number


def _check_time(deadline: float) -> None:
    if time.monotonic() >= deadline:
        raise TimeoutError("Special-model cooperative fitting budget exhausted")


def _frame(X: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame(X).copy(deep=False)
    if not result.columns.is_unique:
        raise ValueError("Special models require unique feature column names")
    return result.reset_index(drop=True)


class DistanceFeatures:
    """Bounded dense geometry with train-only medians, scales and one-hot levels.

    Frequent categories get their own coordinate; remaining/unseen categories
    share an explicit other coordinate. No arbitrary ordinal category distances.
    The cap raises an explicit error rather than silently dropping columns.
    """
    def __init__(self, scaling: str = "standard", log1p: bool = False):
        if scaling not in {"standard", "robust", "none"}:
            raise ValueError("scaling must be standard, robust or none")
        self.scaling, self.log1p = scaling, bool(log1p)

    @staticmethod
    def _numeric(series: pd.Series) -> np.ndarray:
        x = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        return np.where(np.isfinite(x), np.clip(x, -1e20, 1e20), np.nan)

    @staticmethod
    def _category(series: pd.Series) -> np.ndarray:
        return ("V:" + series.astype("string")).fillna("M:").to_numpy(dtype=str)

    def fit(self, X: pd.DataFrame) -> "DistanceFeatures":
        X = _frame(X)
        self.columns_ = list(X.columns)
        self.states_ = []
        self.feature_names_ = []
        for column in self.columns_:
            s = X[column]
            if is_numeric_dtype(s.dtype):
                x = self._numeric(s)
                finite = x[np.isfinite(x)]
                median = float(np.median(finite)) if len(finite) else 0.
                x = np.where(np.isfinite(x), x, median)
                logged = self.log1p and bool(np.all(x >= 0))
                if logged:
                    x = np.log1p(x)
                if self.scaling == "standard":
                    center, scale = float(np.mean(x)), float(np.std(x))
                elif self.scaling == "robust":
                    q25, q75 = np.percentile(x, [25, 75])
                    center, scale = float(np.median(x)), float(q75 - q25)
                    if scale < 1e-12:
                        scale = float(np.std(x))
                else:
                    center, scale = 0., 1.
                self.states_.append((column, "numeric", median, logged, center, scale if scale > 1e-12 else 1.))
                self.feature_names_.append(str(column))
            else:
                counts = pd.Series(self._category(s)).value_counts()
                vocabulary = sorted(counts.nlargest(31).index.tolist())
                self.states_.append((column, "category", vocabulary))
                self.feature_names_.extend([f"{column}={v}" for v in vocabulary] + [f"{column}=OTHER"])
        if not self.feature_names_:
            raise ValueError("Special models require at least one feature")
        if len(self.feature_names_) > 2048:
            raise ValueError("Distance preprocessing exceeds the 2048-coordinate resource limit")
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X = _frame(X)
        missing = set(self.columns_) - set(X.columns)
        if missing:
            raise ValueError(f"Missing fitted feature columns: {sorted(map(str, missing))}")
        if len(X) * len(self.feature_names_) > 100_000_000:
            raise MemoryError("Distance matrix exceeds the 100 million value resource limit")
        output = np.empty((len(X), len(self.feature_names_)), dtype=np.float32)
        offset = 0
        for state in self.states_:
            column, kind = state[:2]
            if kind == "numeric":
                _, _, median, logged, center, scale = state
                x = self._numeric(X[column])
                x = np.where(np.isfinite(x), x, median)
                if logged:
                    # The transform is learned from train; new negative values
                    # cannot be logged and are mapped to the zero boundary.
                    x = np.log1p(np.maximum(x, 0.))
                output[:, offset] = np.clip((x - center) / scale, -1e20, 1e20)
                offset += 1
            else:
                vocabulary = state[2]
                x = self._category(X[column])
                known = np.zeros(len(X), dtype=bool)
                for value in vocabulary:
                    match = x == value
                    output[:, offset] = match
                    known |= match
                    offset += 1
                output[:, offset] = ~known
                offset += 1
        return output


class EmpiricalTailDetector:
    """Inductive ECOD-style tails, with reference CDFs fixed on training data.

    This deliberately does not concatenate test rows into the reference CDF:
    predictions are invariant to inference batch contents and ordering.
    """
    def fit(self, X: np.ndarray) -> "EmpiricalTailDetector":
        X = np.asarray(X, dtype=np.float64)
        self.sorted_ = np.sort(X, axis=0)
        centered = X - X.mean(axis=0)
        std = X.std(axis=0)
        normalized = centered / np.maximum(std, 1e-12)
        self.skew_sign_ = np.sign(np.mean(normalized ** 3, axis=0))
        return self

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        n = len(self.sorted_)
        result = np.zeros(len(X), dtype=np.float64)
        for j in range(X.shape[1]):
            reference = self.sorted_[:, j]
            left = np.searchsorted(reference, X[:, j], side="right")
            right = n - np.searchsorted(reference, X[:, j], side="left")
            ul = -np.log(np.maximum(left, 1) / n)
            ur = -np.log(np.maximum(right, 1) / n)
            skew = self.skew_sign_[j]
            directed = (ul if skew < 0 else ur) if skew else ul + ur
            result += np.maximum(np.maximum(ul, ur), directed)
        return result


def clustering_geometry(X_train: pd.DataFrame, X_valid: pd.DataFrame,
                        task_metadata: dict | None = None, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Build one candidate-independent evaluation geometry from raw features.

    Engine should call this once on original task frames, before any candidate
    feature code, and reuse the result for every silhouette comparison.
    """
    metadata = dict(task_metadata or {})
    transform = metadata.get("evaluation_transform", "standardize_train")
    if transform not in {"standardize_train", "log1p_standardize_train"}:
        raise ValueError("Unsupported fixed clustering evaluation transform")
    excluded = [metadata["group_column"]] if metadata.get("group_column") is not None else []
    X_train = _frame(X_train).drop(columns=excluded, errors="ignore")
    X_valid = _frame(X_valid).drop(columns=excluded, errors="ignore")
    geometry = DistanceFeatures("standard", transform == "log1p_standardize_train").fit(X_train)
    selected = np.arange(len(X_valid))
    if len(selected) > 2000:
        selected = np.sort(np.random.default_rng(seed).choice(len(selected), 2000, replace=False))
    return geometry.transform(X_valid.iloc[selected]), selected


@dataclass
class _AnomalyComponent:
    name: str
    estimator: Any
    sorted_reference: np.ndarray

    def predict(self, X: np.ndarray) -> np.ndarray:
        raw = self.estimator.anomaly_score(X) if self.name == "ecod" else -self.estimator.score_samples(X)
        # Midranks preserve ties; the reference contains training scores only.
        left = np.searchsorted(self.sorted_reference, raw, side="left")
        right = np.searchsorted(self.sorted_reference, raw, side="right")
        return (left + right + 1.) / (2. * (len(self.sorted_reference) + 1.))


@dataclass
class SpecialModelBundle:
    family: str
    task_type: str
    estimator: Any
    features: Any
    geometry: DistanceFeatures | None = None
    excluded_columns: tuple = ()

    def _input(self, X: pd.DataFrame) -> pd.DataFrame:
        return _frame(X).drop(columns=list(self.excluded_columns), errors="ignore")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = self._input(X)
        if len(X) == 0:
            return np.empty(0, dtype=int if self.task_type == "clustering" else float)
        # Bound temporary prediction matrices without changing row semantics.
        predictions = []
        for start in range(0, len(X), 8192):
            transformed = self.features.transform(X.iloc[start:start + 8192])
            if self.task_type == "anomaly_detection":
                pred = np.mean([component.predict(transformed) for component in self.estimator], axis=0)
            else:
                pred = self.estimator.predict(transformed)
            predictions.append(np.asarray(pred).reshape(-1))
        result = np.concatenate(predictions)
        return result.astype(np.int64 if self.task_type == "clustering" else np.float64)

    def transform_geometry(self, X: pd.DataFrame) -> np.ndarray:
        if self.geometry is None:
            raise ValueError("Evaluation geometry is only defined for clustering")
        return self.geometry.transform(self._input(X))


class _CatDeadline:
    def __init__(self, deadline: float):
        self.deadline = deadline

    def after_iteration(self, info):
        return time.monotonic() < self.deadline


class _LGBDeadline:
    order, before_iteration = 35, False

    def __init__(self, deadline: float):
        self.deadline = deadline
        self.best = None
        self.best_iteration = 0
        self.results = None

    def __call__(self, env):
        evaluations = env.evaluation_result_list
        if evaluations and (self.best is None or evaluations[0][2] > self.best):
            self.best, self.best_iteration, self.results = evaluations[0][2], env.iteration, evaluations
        if time.monotonic() >= self.deadline:
            from lightgbm.callback import EarlyStopException
            raise EarlyStopException(self.best_iteration if self.results else env.iteration, self.results or evaluations)


def _groups(values, rows: int, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if values is None or len(values) != rows:
        raise ValueError(f"{name} must contain one query identifier per row")
    series = pd.Series(values)
    if series.isna().any():
        raise ValueError(f"{name} cannot contain missing query identifiers")
    # String IDs are the parser's common contract; type-tagging prevents an
    # accidental collision if a direct caller provides mixed Python types.
    ids = np.asarray([f"{type(v).__name__}:{v}" for v in series.tolist()], dtype=str)
    codes, _ = pd.factorize(ids, sort=False)
    order = np.argsort(codes, kind="stable")
    counts = np.bincount(codes)
    return ids, order, counts


def _ranking_labels(values, rows: int, name: str) -> np.ndarray:
    if values is None:
        raise ValueError(f"Ranking requires {name}")
    y = np.asarray(values, dtype=float)
    if y.ndim != 1 or len(y) != rows or not np.isfinite(y).all() or np.any(y < 0) or np.any(y > 30) or np.any(y != np.floor(y)):
        raise ValueError(f"{name} must be aligned integer relevance grades from 0 to 30")
    return y.astype(np.int32)


def _fit_ranker(X_train, y_train, X_valid, y_valid, groups_train, groups_valid,
                family, params, feature_config, metadata, seed, threads, deadline, metric):
    train_ids, order, counts = _groups(groups_train, len(X_train), "groups_train")
    y = _ranking_labels(y_train, len(X_train), "y_train")
    if X_valid is not None:
        valid_ids, valid_order, valid_counts = _groups(groups_valid, len(X_valid), "groups_valid")
        if set(train_ids) & set(valid_ids):
            raise ValueError("Ranking validation queries must be disjoint from training queries")
        vy = _ranking_labels(y_valid, len(X_valid), "y_valid")
    else:
        valid_order = valid_counts = vy = None
        if y_valid is not None or groups_valid is not None:
            raise ValueError("Validation labels/groups were supplied without validation features")
    match = re.fullmatch(r"ndcg(?:_at_|@)?(\d+)?", str(metric).lower())
    if not match:
        raise ValueError("Rankers support NDCG, with an optional explicit cutoff")
    cutoff = _integer(match.group(1) or metadata.get("ndcg_at", 10), 1, 10000, "NDCG cutoff")
    gain = metadata.get("metric_contract", {}).get("gain", "2**relevance - 1")
    if gain not in {"2**relevance - 1", "2^relevance-1", "exponential"}:
        raise ValueError("Ranker objective currently requires exponential relevance gain")
    builder = FeatureBuilder(feature_config, family="catboost" if family == "catboost_ranker" else "lightgbm")
    train = builder.fit_transform(X_train).iloc[order].reset_index(drop=True)
    valid = builder.transform(X_valid).iloc[valid_order].reset_index(drop=True) if X_valid is not None else None
    _check_time(deadline)
    count = _integer(params.pop("best_iteration", params.get("iterations", params.get("n_estimators", 600))), 1, 10000, "boosting count")
    params.pop("iterations", None)
    params.pop("n_estimators", None)
    patience = _integer(params.pop("early_stopping_rounds", 80), 1, 1000, "early stopping rounds")
    if "learning_rate" in params:
        params["learning_rate"] = _number(params["learning_rate"], 1e-4, 1., "learning_rate")
    if family == "lightgbm_ranker":
        import lightgbm as lgb
        objective = params.pop("objective", "lambdarank")
        if objective not in {"lambdarank", "rank_xendcg"}:
            raise ValueError("Ranking objective must be lambdarank or rank_xendcg")
        truncation = _integer(params.pop("lambdarank_truncation_level", cutoff + 3),
                              1, 10003, "lambdarank_truncation_level")
        norm = params.pop("lambdarank_norm", True)
        if not isinstance(norm, (bool, np.bool_)):
            raise ValueError("lambdarank_norm must be boolean")
        for name, low, high in (("num_leaves", 2, 255), ("max_depth", -1, 16),
                                ("min_child_samples", 1, 10000), ("subsample_freq", 0, 100)):
            if name in params:
                params[name] = _integer(params[name], low, high, name)
        for name in ("colsample_bytree", "subsample"):
            if name in params:
                params[name] = _number(params[name], .05, 1., name)
        for name in ("reg_alpha", "reg_lambda"):
            if name in params:
                params[name] = _number(params[name], 0., 10000., name)
        defaults = dict(num_leaves=31, learning_rate=.05, min_child_samples=20)
        defaults.update(params)
        if objective == "lambdarank":
            defaults.update(lambdarank_truncation_level=truncation, lambdarank_norm=bool(norm))
        defaults.update(n_estimators=count, objective=objective, metric="ndcg",
                        label_gain=[2. ** i - 1. for i in range(31)], random_state=seed,
                        n_jobs=threads, verbosity=-1, force_col_wise=True)
        estimator = lgb.LGBMRanker(**defaults)
        kwargs = dict(group=counts, eval_at=[cutoff], callbacks=[lgb.log_evaluation(0), _LGBDeadline(deadline)])
        if valid is not None:
            kwargs.update(eval_set=[(valid, vy[valid_order])], eval_group=[valid_counts], eval_at=[cutoff],
                          eval_metric="ndcg")
            kwargs["callbacks"].append(lgb.early_stopping(patience, first_metric_only=True, verbose=False))
        estimator.fit(train, y[order], **kwargs)
        best = int(estimator.best_iteration_ or estimator.booster_.current_iteration())
        importance = dict(zip(builder.display_feature_names_, map(float, estimator.feature_importances_)))
        native_ties = "LightGBM native NDCG ordering; final selection uses task metric"
    else:
        from catboost import CatBoostRanker, Pool
        for name, low, high in (("depth", 2, 10), ("border_count", 2, 255)):
            if name in params:
                params[name] = _integer(params[name], low, high, name)
        for name in ("l2_leaf_reg", "random_strength"):
            if name in params:
                params[name] = _number(params[name], 0., 10000., name)
        defaults = dict(depth=6, learning_rate=.05, l2_leaf_reg=3.)
        defaults.update(params)
        defaults.update(iterations=count, loss_function=f"YetiRank:mode=NDCG;top={cutoff};dcg_type=Exp;dcg_denominator=LogPosition",
                        eval_metric=f"NDCG:top={cutoff};type=Exp;denominator=LogPosition",
                        random_seed=seed, thread_count=threads, task_type="CPU", allow_writing_files=False, verbose=False)
        estimator = CatBoostRanker(**defaults)
        pool = Pool(train, y[order], group_id=train_ids[order], cat_features=builder.categorical_indices_)
        kwargs = dict(callbacks=[_CatDeadline(deadline)])
        if valid is not None:
            kwargs.update(eval_set=Pool(valid, vy[valid_order], group_id=valid_ids[valid_order], cat_features=builder.categorical_indices_),
                          use_best_model=True, early_stopping_rounds=patience)
        estimator.fit(pool, **kwargs)
        best = int(estimator.tree_count_)
        # Ranking feature importance may require an expensive data-dependent
        # LossFunctionChange calculation; it is deliberately not requested.
        importance = {}
        native_ties = "CatBoost native NDCG pessimistic ties; final selection uses task metric"
    return estimator, builder, best, importance, {
        "training_queries": int(len(counts)), "validation_queries": int(len(valid_counts)) if valid_counts is not None else 0,
        "validation_query_overlap": 0, "ndcg_cutoff": cutoff, "ndcg_gain": "2**relevance - 1",
        "ndcg_discount": "log2(rank+1)", "early_stopping_metric": native_ties,
    }


def fit_predict_special(
    X_train: pd.DataFrame, y_train: np.ndarray | None,
    X_valid: pd.DataFrame | None, X_test: pd.DataFrame, *,
    task_type: str, metric: str, n_classes: int, candidate: dict,
    seed: int, threads: int, max_seconds: float,
    y_valid: np.ndarray | None = None, groups_train=None, groups_valid=None,
    task_metadata: dict | None = None,
) -> dict:
    """Fit one special-task recipe, without external labels or test fitting."""
    started = time.monotonic()
    if not np.isfinite(max_seconds) or max_seconds <= 0:
        raise TimeoutError("Special models need a positive finite time budget")
    deadline = started + max_seconds * .9
    threads = max(1, min(8, int(threads)))
    metadata = dict(task_metadata or {})
    family = str(candidate.get("family", ""))
    if family not in _FAMILIES.get(task_type, set()):
        raise ValueError(f"Unsupported {task_type} model family: {family}")
    if task_type != "ranking" and (y_train is not None or y_valid is not None):
        raise ValueError("Unsupervised fitting must not receive target labels")
    if candidate.get("target_transform", "none") != "none":
        raise ValueError("Special tasks do not accept supervised target transformations")
    raw_params = dict(candidate.get("params") or {})
    ignored = sorted(set(raw_params) - _PARAMS[family])
    params = {k: v for k, v in raw_params.items() if k in _PARAMS[family]}
    features = dict(candidate.get("features") or {})
    excluded = tuple(c for c in [metadata.get("group_column")] if c is not None)
    X_train = _frame(X_train).drop(columns=list(excluded), errors="ignore")
    X_valid = _frame(X_valid).drop(columns=list(excluded), errors="ignore") if X_valid is not None else None
    X_test = _frame(X_test).drop(columns=list(excluded), errors="ignore")
    if len(X_train) < 2:
        raise ValueError("Special models need at least two training rows")
    info = {"family": family, "ignored_parameters": ignored, "threads": threads,
            "train_rows": len(X_train), "test_features_used_for_fit": False,
            "training_labels_used": task_type == "ranking"}
    best, importance, geometry, extra = None, {}, None, {}
    with threadpool_limits(limits=threads):
        if task_type == "ranking":
            estimator, builder, best, importance, rank_info = _fit_ranker(
                X_train, y_train, X_valid, y_valid, groups_train, groups_valid,
                family, params, features, metadata, int(seed), threads, deadline, metric)
            info.update(rank_info)
        else:
            unsupported = set(features) - {"scaling", "log1p"}
            if unsupported:
                raise ValueError(f"Unsupported unsupervised feature settings: {sorted(unsupported)}")
            builder = DistanceFeatures(features.get("scaling", "standard"), features.get("log1p", False)).fit(X_train)
            # Fixed, seed-only subsampling bounds unsupervised model memory. The
            # transformer still learns all available training rows, never test.
            max_rows = 10000 if family == "lof" else 100000
            indices = np.arange(len(X_train))
            if len(indices) > max_rows:
                indices = np.sort(np.random.default_rng(seed).choice(len(indices), max_rows, replace=False))
            train = builder.transform(X_train.iloc[indices])
            info.update(model_fit_rows=len(indices), preprocessing_fit_rows=len(X_train),
                        model_input_features=train.shape[1])
            _check_time(deadline)
            if task_type == "clustering":
                from sklearn.cluster import KMeans, MiniBatchKMeans
                from sklearn.mixture import GaussianMixture
                specified_k = metadata.get("n_clusters")
                if specified_k is None:
                    specified_k = params.get("n_clusters")
                if specified_k is None:
                    raise ValueError("Clustering needs a declared or candidate n_clusters")
                k = _integer(specified_k, 2, min(256, len(train) - 1), "n_clusters")
                iterations = _integer(params.get("max_iter", 200), 1, 1000, "max_iter")
                restarts = _integer(params.get("n_init", 10 if family == "kmeans" else 1), 1, 50, "n_init")
                tol = _number(params.get("tol", 1e-4), 0., 1., "tol")
                if family == "kmeans":
                    estimator = None
                    for restart in range(restarts):
                        if estimator is not None and time.monotonic() >= deadline:
                            break
                        fitted = KMeans(n_clusters=k, n_init=1, max_iter=iterations, tol=tol,
                                        random_state=seed + restart, algorithm="lloyd").fit(train)
                        if estimator is None or fitted.inertia_ < estimator.inertia_:
                            estimator = fitted
                elif family == "minibatch_kmeans":
                    batch = _integer(params.get("batch_size", 1024), k, 65536, "batch_size")
                    estimator = MiniBatchKMeans(n_clusters=k, n_init=restarts, max_iter=iterations,
                                                batch_size=batch, tol=tol, random_state=seed).fit(train)
                else:
                    covariance = params.get("covariance_type", "diag")
                    if covariance not in {"diag", "spherical", "tied", "full"}:
                        raise ValueError("Unsupported Gaussian mixture covariance type")
                    if covariance in {"full", "tied"} and train.shape[1] > 128:
                        raise ValueError("Full covariance is limited to 128 coordinates")
                    estimator = GaussianMixture(n_components=k, covariance_type=covariance,
                                                reg_covar=_number(params.get("reg_covar", 1e-5), 1e-9, 1., "reg_covar"),
                                                max_iter=iterations, n_init=restarts, tol=max(tol, 1e-9), random_state=seed).fit(train)
                transform = metadata.get("evaluation_transform", "standardize_train")
                if transform not in {"standardize_train", "log1p_standardize_train"}:
                    raise ValueError("Unsupported fixed clustering evaluation transform")
                geometry = DistanceFeatures("standard", transform == "log1p_standardize_train").fit(X_train)
                info.update(n_clusters=k, selection_kind="heldout_silhouette", evaluation_transform=transform,
                            cluster_ids_are_nominal=True, model_iterations=int(estimator.n_iter_))
            else:
                from sklearn.ensemble import IsolationForest
                from sklearn.neighbors import LocalOutlierFactor
                names = [family] if family != "anomaly_ensemble" else ["ecod", "isolation_forest"]
                if family == "anomaly_ensemble" and params.get("include_lof", False):
                    names.append("lof")
                estimator = []
                for name in names:
                    _check_time(deadline)
                    local_train = train
                    if name == "ecod":
                        detector = EmpiricalTailDetector().fit(local_train)
                        reference = detector.anomaly_score(local_train)
                    elif name == "isolation_forest":
                        count = _integer(params.get("n_estimators", 200), 16, 1000, "n_estimators")
                        sample_count = params.get("max_samples", 256)
                        if sample_count != "auto":
                            sample_count = min(len(train), _integer(sample_count, 2, 100000, "max_samples"))
                        detector = IsolationForest(n_estimators=0, warm_start=True, max_samples=sample_count,
                                                   max_features=_number(params.get("max_features", 1.), .05, 1., "max_features"),
                                                   contamination="auto", random_state=seed, n_jobs=threads)
                        for trees in range(min(32, count), count + 32, 32):
                            detector.set_params(n_estimators=min(trees, count)).fit(local_train)
                            if trees >= count or time.monotonic() >= deadline:
                                break
                        reference = -detector.score_samples(local_train)
                    else:
                        if len(local_train) > 10000:
                            chosen = np.sort(np.random.default_rng(seed).choice(len(local_train), 10000, replace=False))
                            local_train = local_train[chosen]
                        neighbors = min(len(local_train) - 1, _integer(params.get("n_neighbors", 35), 2, 200, "n_neighbors"))
                        detector = LocalOutlierFactor(n_neighbors=neighbors, novelty=True,
                                                      p=_integer(params.get("p", 2), 1, 2, "p"), n_jobs=threads).fit(local_train)
                        reference = -detector.negative_outlier_factor_
                    estimator.append(_AnomalyComponent(name, detector, np.sort(reference)))
                info.update(selection_kind="label_free_fixed_recipe", components=[c.name for c in estimator],
                            component_weights=[1. / len(estimator)] * len(estimator),
                            anomaly_score_direction="higher_is_more_anomalous", anomaly_scores_are_probabilities=False,
                            score_calibration="train_reference_midpercentile", unsupervised_validation_auc=None)
        bundle = SpecialModelBundle(family, task_type, estimator, builder, geometry, excluded)
        valid_pred = bundle.predict(X_valid) if X_valid is not None else None
        test_pred = bundle.predict(X_test)
        if task_type == "clustering" and X_valid is not None:
            selected = np.arange(len(X_valid))
            if len(selected) > 2000:
                selected = np.sort(np.random.default_rng(seed).choice(len(selected), 2000, replace=False))
            extra["valid_geometry"] = bundle.transform_geometry(X_valid.iloc[selected])
            extra["valid_geometry_indices"] = selected
            info["silhouette_validation_rows"] = len(selected)
    return {"model": bundle, "valid_pred": valid_pred, "test_pred": test_pred,
            "best_iteration": best, "feature_importance": importance,
            "fit_seconds": time.monotonic() - started, "metadata": info, **extra}
