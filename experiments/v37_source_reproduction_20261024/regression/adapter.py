"""Independent, explicit WiDS Imputers recipe reproduction on temporal splits.

This task-specific manual research module is not an agent tool or submission.
No network, installation, discovery of files, external labels, or fitting occurs
at import. The caller owns splits, hard wall/RSS deadlines and the final test.
"""
from __future__ import annotations
import copy
import hashlib
import json
import os
from pathlib import Path
import pickle
import re
import time

import numpy as np
import pandas as pd

SOURCE_COMMIT = "8fc75689f06f0348a6c80a5bc73bd02ddc867332"
WEATHER_GROUPS = (
    ("days_above_80F", "cooling_degree_days", "august_max_temp", "september_max_temp", "october_max_temp", "november_max_temp"),
    ("days_below_30F", "heating_degree_days", "january_min_temp", "february_min_temp", "march_min_temp", "april_min_temp"),
)
RAW_COLUMNS = ("State_Factor", "facility_type", "year_built", "floor_area", "energy_star_rating")
MODEL_COLUMNS = ("facility_type", "building_class", "year_built", "floor_area", "energy_star_rating", "State_Factor", "building_ID", "PC_1", "PC_2", "PC_3", "PC_4")
REQUIRED_COLUMNS = tuple(dict.fromkeys(RAW_COLUMNS + tuple(c for group in WEATHER_GROUPS for c in group)))
BUILDING_GROUPS = (
    (r"Education_.*", "Commercial_Education"), (r".*[fF]ood_.*", "Commercial_Food"),
    (r"Health_Care_.*", "Commercial_Health"), (r"Lodging_.*", "Commercial_Hotel"),
    (r"Office_.*", "Commercial_Office"), (r"(?:Public_|Religious).*", "Commercial_Public"),
    (r"Retail_.*", "Commercial_Retail"), (r"Service_.*", "Commercial_Service"),
    (r"Warehouse_.*", "Commercial_Warehouse"), (r".*_Unit_.*", "Residential_Unit"),
    (r"Mixed_Use_.*", "Residential_Mixed"),
)
BUILDING_EXACT = {"Commercial_Unknown": "Commercial_Other", "Data_Center": "Commercial_DC",
    "Industrial": "Commercial_Industrial", "Laboratory": "Commercial_Lab", "Nursing_Home": "Commercial_Home",
    "Parking_Garage": "Commercial_Parking", "Multifamily_Uncategorized": "Residential_Multifamily"}


def digest_frame(frame):
    descriptor = json.dumps([(str(c), str(frame[c].dtype)) for c in frame], separators=(",", ":"))
    return hashlib.sha256(descriptor.encode() + pd.util.hash_pandas_object(frame, index=True).values.tobytes()).hexdigest()


def _building_class(value):
    value = str(value)
    if value in BUILDING_EXACT:
        return BUILDING_EXACT[value]
    return next((replacement for pattern, replacement in BUILDING_GROUPS if re.fullmatch(pattern, value)), value)


def _keys(frame):
    result = pd.DataFrame(index=frame.index)
    result["State_Factor"] = frame.State_Factor.astype(str)
    result["facility_type"] = frame.facility_type.astype(str)
    result["building_class"] = frame.facility_type.map(_building_class)
    columns = [result.State_Factor, result.building_class, result.facility_type,
               frame.year_built.astype(str), frame.floor_area.astype(str)]
    result["building_ID"] = list(zip(*(column.tolist() for column in columns)))
    return result


def source_training_mask(frame):
    """Original source row restrictions, applied to fit rows only, never scored rows."""
    year = pd.to_numeric(frame.year_built, errors="coerce").fillna(2016)
    return ((frame.State_Factor.astype(str) != "State_6") & year.between(1845, 2016)).to_numpy()


class SourcePreprocessor:
    """Exact named feature groups plus leakage-safe chronological target means.

    Source category/building target means included each row's own label before
    shuffled CV. Here every row is encoded from strictly earlier fit periods.
    Unknown entities stay NaN for the source ExtraTrees iterative imputer.
    Query rows never change history, PCA, medians, scales or imputation state.
    """
    def __init__(self, *, time_column, seed=1, threads=1, source_row_filters=True,
                 imputer_trees=200, imputer_iterations=10):
        self.time_column = str(time_column)
        self.seed, self.threads = int(seed), int(threads)
        self.source_row_filters = bool(source_row_filters)
        self.imputer_trees, self.imputer_iterations = int(imputer_trees), int(imputer_iterations)

    def _check(self, frame):
        missing = sorted(set(REQUIRED_COLUMNS + (self.time_column,)) - set(frame.columns))
        if missing:
            raise ValueError("WiDS source schema missing required columns: " + ", ".join(missing))
        if "site_eui" in frame:
            raise ValueError("Target must be separate from feature frame")
        times = pd.to_numeric(frame[self.time_column], errors="coerce").to_numpy(float)
        if not np.isfinite(times).all():
            raise ValueError("Explicit finite numeric periods required; no random-split fallback")
        return times

    def _raw_matrix(self, frame):
        times = self._check(frame)
        keys = _keys(frame)
        result = pd.DataFrame(index=frame.index)
        for column in ("year_built", "floor_area", "energy_star_rating"):
            result[column] = pd.to_numeric(frame[column], errors="coerce")
        for column in keys:
            values = np.full(len(frame), np.nan)
            for period in np.unique(times):
                past = {}
                for old_period, stats in self.history_:
                    if old_period >= period:
                        break
                    for key, (total, count) in stats[column].items():
                        previous = past.get(key, (0., 0))
                        past[key] = (previous[0] + total, previous[1] + count)
                positions = np.flatnonzero(times == period)
                for index in positions:
                    key = keys.iloc[index][column]
                    if key in past:
                        total, count = past[key]
                        values[index] = total / count
            result[column] = values
        for group_index, (group, fill, scale, pca) in enumerate(self.pca_):
            matrix = frame[list(group)].apply(pd.to_numeric, errors="coerce").to_numpy(float)
            matrix = np.where(np.isfinite(matrix), matrix, fill)
            components = pca.transform(scale.transform(matrix))
            for j in range(2):
                result[f"PC_{group_index * 2 + j + 1}"] = components[:, j]
        return result[list(MODEL_COLUMNS)].to_numpy(float)

    def fit_transform(self, X, y):
        from sklearn.preprocessing import StandardScaler
        from sklearn.decomposition import PCA
        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
        from sklearn.impute import IterativeImputer
        from sklearn.ensemble import ExtraTreesRegressor
        self._check(X)
        y = np.asarray(y, dtype=float).reshape(-1)
        if len(y) != len(X) or not np.isfinite(y).all():
            raise ValueError("Training target must be finite and aligned")
        self.fit_mask_ = source_training_mask(X) if self.source_row_filters else np.ones(len(X), dtype=bool)
        fit = X.loc[self.fit_mask_].copy()
        target = y[self.fit_mask_]
        times = self._check(fit)
        if len(fit) < 12 or len(np.unique(times)) < 2:
            raise ValueError("Too few retained rows or periods for strictly past target encoding")
        keys = _keys(fit)
        self.history_ = []
        for period in np.unique(times):
            positions = np.flatnonzero(times == period)
            statistics = {}
            for column in keys:
                grouped = {}
                for index in positions:
                    key = keys.iloc[index][column]
                    total, count = grouped.get(key, (0., 0))
                    grouped[key] = (total + float(target[index]), count + 1)
                statistics[column] = grouped
            self.history_.append((float(period), statistics))
        self.pca_ = []
        for group in WEATHER_GROUPS:
            matrix = fit[list(group)].apply(pd.to_numeric, errors="coerce").to_numpy(float)
            matrix[~np.isfinite(matrix)] = np.nan
            fill = np.nanmedian(matrix, axis=0)
            fill = np.where(np.isfinite(fill), fill, 0.)
            matrix = np.where(np.isfinite(matrix), matrix, fill)
            scale = StandardScaler().fit(matrix)
            pca = PCA(n_components=2, svd_solver="full").fit(scale.transform(matrix))
            self.pca_.append((group, fill, scale, pca))
        raw = self._raw_matrix(fit)
        # This runtime's IterativeImputer keep_empty_features=True incorrectly
        # marks nonempty columns missing and skips every learned-imputation
        # round. Keep the default False and explicitly stabilize only columns
        # with no observed fit values. Their query values stay constant too.
        self.empty_imputer_columns_ = np.isnan(raw).all(axis=0)
        raw[:, self.empty_imputer_columns_] = 0.
        self.imputer_ = IterativeImputer(estimator=ExtraTreesRegressor(n_estimators=self.imputer_trees,
            random_state=self.seed, n_jobs=self.threads), random_state=self.seed,
            max_iter=self.imputer_iterations, keep_empty_features=False)
        matrix = self.imputer_.fit_transform(raw)
        if matrix.shape != (len(fit), len(MODEL_COLUMNS)) or not np.isfinite(matrix).all():
            raise ValueError("Incomplete imputation output")
        self.metadata_ = {"fit_rows": len(fit), "input_rows": len(X), "filtered_rows": len(X) - len(fit),
            "source_row_filters": self.source_row_filters, "time_column": self.time_column,
            "target_history": "strictly earlier fit periods; same-period and future labels excluded",
            "pca_columns": [list(group) for group in WEATHER_GROUPS], "model_columns": list(MODEL_COLUMNS),
            "imputer_trees": self.imputer_trees, "imputer_iterations_requested": self.imputer_iterations,
            "imputer_iterations_completed": int(self.imputer_.n_iter_),
            "imputer_fitted_estimators": len(self.imputer_.imputation_sequence_),
            "empty_imputer_columns": [MODEL_COLUMNS[i] for i in np.flatnonzero(self.empty_imputer_columns_)],
            "empty_imputer_policy": "fit-empty columns fixed to zero before default learned imputer; query columns fixed identically",
            "pca_missing_policy": "fit-only median then 0 for empty columns; explicit source robustness deviation",
            "fit_frame_sha256": digest_frame(fit), "target_sha256": hashlib.sha256(target.tobytes()).hexdigest()}
        return matrix, target

    def transform(self, frame):
        self._check(frame)
        if len(frame) == 0:
            return np.empty((0, len(MODEL_COLUMNS)), dtype=float)
        raw = self._raw_matrix(frame)
        raw[:, self.empty_imputer_columns_] = 0.
        result = self.imputer_.transform(raw)
        if result.shape != (len(frame), len(MODEL_COLUMNS)) or not np.isfinite(result).all():
            raise ValueError("Incomplete transform output")
        return result


def cached_preprocessing(X, y, *, time_column, seed, threads, cache_dir=None, source_row_filters=True,
                         imputer_trees=200, imputer_iterations=10):
    target = np.asarray(y, dtype=float).reshape(-1)
    identity = {"schema": 1, "source_commit": SOURCE_COMMIT, "frame_sha256": digest_frame(X),
        "target_sha256": hashlib.sha256(target.tobytes()).hexdigest(), "time_column": time_column,
        "seed": seed, "threads": threads, "source_row_filters": source_row_filters,
        "imputer_trees": imputer_trees, "imputer_iterations": imputer_iterations,
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    path = Path(cache_dir) / (key + ".pkl") if cache_dir else None
    manifest = Path(cache_dir) / (key + ".json") if cache_dir else None
    if path and path.exists():
        record = json.loads(manifest.read_text())
        payload = path.read_bytes()
        if record["identity"] != identity or hashlib.sha256(payload).hexdigest() != record["payload_sha256"]:
            raise ValueError("Preprocessing cache identity/checksum mismatch")
        state, matrix, fit_target = pickle.loads(payload)
        return state, matrix, fit_target, {"key": key, "reused": True, "identity": identity}
    state = SourcePreprocessor(time_column=time_column, seed=seed, threads=threads, source_row_filters=source_row_filters,
                               imputer_trees=imputer_trees, imputer_iterations=imputer_iterations)
    matrix, fit_target = state.fit_transform(X, target)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = pickle.dumps((state, matrix, fit_target), protocol=pickle.HIGHEST_PROTOCOL)
        temporary = path.with_suffix('.tmp')
        temporary.write_bytes(payload)
        os.replace(temporary, path)
        manifest.write_text(json.dumps({"identity": identity, "payload_sha256": hashlib.sha256(payload).hexdigest()}, indent=2))
    return state, matrix, fit_target, {"key": key, "reused": False, "identity": identity}


def initial_candidates():
    """Fixed source portfolio; no hyperparameter search or hidden treatment."""
    return [
        {"name": "source_catboost", "family": "catboost", "params": {"iterations": 5000,
            "grow_policy": "Lossguide", "l2_leaf_reg": 1, "learning_rate": .03, "depth": 10}},
        {"name": "source_xgboost", "family": "xgboost", "params": {"n_estimators": 5000,
            "grow_policy": "lossguide", "learning_rate": .05, "max_depth": 10, "reg_lambda": 1}},
        {"name": "source_lightgbm", "family": "lightgbm", "params": {"n_estimators": 5000,
            "learning_rate": .03, "reg_lambda": 5, "num_leaves": 25}},
        {"name": "source_sklearn_mlp", "family": "sklearn_mlp", "params": {"activation": "relu",
            "solver": "adam", "learning_rate": "adaptive", "learning_rate_init": .013,
            "early_stopping": True, "hidden_layer_sizes": [200, 200], "max_iter": 10000, "momentum": .9697}},
    ]


def make_estimator(recipe, *, seed, threads, execution_device, refit=False):
    family, params = recipe["family"], copy.deepcopy(recipe["params"])
    if recipe.get("best_iteration"):
        rounds = int(recipe["best_iteration"])
        if rounds < 1:
            raise ValueError("Refit rounds must be positive")
        params[{"catboost": "iterations", "xgboost": "n_estimators", "lightgbm": "n_estimators", "sklearn_mlp": "max_iter"}[family]] = rounds
    if family == "catboost":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(**params, random_seed=seed, task_type="GPU" if execution_device == "cuda" else "CPU",
                                 thread_count=threads, verbose=False, allow_writing_files=False)
    if family == "xgboost":
        from xgboost import XGBRegressor
        return XGBRegressor(**params, random_state=seed, n_jobs=threads, tree_method="hist",
                            device="cuda" if execution_device == "cuda" else "cpu")
    if family == "lightgbm":
        from lightgbm import LGBMRegressor
        # Existing runtime's LightGBM is a CPU anchor; never silently pretend GPU.
        return LGBMRegressor(**params, random_state=seed, n_jobs=threads, device_type="cpu", verbosity=-1)
    if family == "sklearn_mlp":
        from sklearn.neural_network import MLPRegressor
        params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
        if refit:
            if not recipe.get("best_iteration"):
                raise ValueError("MLP full-data refit requires locked primary n_iter_")
            params.update(early_stopping=False, n_iter_no_change=int(params["max_iter"]) + 1, tol=0.)
        return MLPRegressor(**params, random_state=seed)
    raise ValueError("Unsupported source family: " + str(family))


def fit_predict(X_fit, y_fit, X_stop, y_stop, X_query, *, recipe, n_classes=None,
                seed=1, threads=1, max_seconds=600., refit=False, task_metadata=None):
    """Controller interface. Outer OS watchdog is mandatory for native fits.

    Frozen tree capacity5000 matches the published recipe; supplied stop labels
    are never passed into estimator.fit. MLP retains source internal early stop
    on a fit-only random10% subset. Full-data refit uses its locked epoch count,
    without internal holdout. Query may be a DataFrame or named frame mapping.
    """
    from threadpoolctl import threadpool_limits
    from sklearn.preprocessing import StandardScaler
    started = time.monotonic()
    metadata = task_metadata or {}
    time_column = metadata.get("time_column") or metadata.get("split_info", {}).get("details", {}).get("column")
    if not time_column:
        raise ValueError("Explicit temporal column is mandatory")
    if refit and (X_stop is not None or y_stop is not None):
        raise ValueError("Full-data refit must not receive stopping labels/rows")
    if not refit:
        if X_stop is None or y_stop is None or len(X_stop) != len(y_stop):
            raise ValueError("Primary requires supplied internal temporal validation arrays")
        if np.max(pd.to_numeric(X_fit[time_column])) >= np.min(pd.to_numeric(X_stop[time_column])):
            raise ValueError("Validation must strictly follow fit periods")
    state, matrix, target, cache = cached_preprocessing(X_fit, y_fit, time_column=time_column,
        seed=seed, threads=threads, cache_dir=metadata.get("preprocessing_cache"),
        source_row_filters=metadata.get("source_row_filters", True))
    valid = state.transform(X_stop) if X_stop is not None else None
    queries = X_query if isinstance(X_query, dict) else {"test": X_query}
    transformed = {key: state.transform(frame) for key, frame in queries.items()}
    preprocessing_seconds = time.monotonic() - started
    if preprocessing_seconds >= max_seconds:
        raise TimeoutError("Preprocessing exhausted allocated fit budget")
    estimator = make_estimator(recipe, seed=seed, threads=threads,
        execution_device=metadata.get("execution_device", "cuda"), refit=refit)
    scale = StandardScaler().fit(matrix) if recipe["family"] == "sklearn_mlp" else None
    train = scale.transform(matrix) if scale is not None else matrix
    fit_started = time.monotonic()
    with threadpool_limits(limits=threads):
        estimator.fit(train, target)
        predict = lambda values: (np.empty(0, dtype=float) if len(values) == 0 else
                                  estimator.predict(scale.transform(values) if scale is not None else values))
        valid_pred = np.asarray(predict(valid), float) if valid is not None else None
        predictions = {key: np.asarray(predict(values), float) for key, values in transformed.items()}
    fit_seconds = time.monotonic() - fit_started
    elapsed = time.monotonic() - started
    if elapsed > max_seconds:
        raise TimeoutError("Fit exceeded allocated budget; output must not qualify")
    for key, prediction in predictions.items():
        if prediction.shape != (len(queries[key]),) or not np.isfinite(prediction).all():
            raise ValueError("Invalid query prediction")
    rounds = int(getattr(estimator, "n_iter_", getattr(estimator, "tree_count_", recipe["params"].get("n_estimators", 0))))
    if refit and recipe["family"] == "sklearn_mlp" and rounds != int(recipe["best_iteration"]):
        raise ValueError("MLP full-data refit did not complete locked epoch count")
    return {"valid_pred": valid_pred, "test_pred": predictions if isinstance(X_query, dict) else predictions["test"],
        "best_iteration": rounds, "model": {"preprocessor": state, "estimator": estimator, "scale": scale},
        "metadata": {"source_commit": SOURCE_COMMIT, "source_recipe": copy.deepcopy(recipe),
            "full_refit": bool(refit), "validation_labels_used_by_fit": False,
            "actual_training_rows": len(target), "source_filtered_input_rows": len(X_fit),
            "source_row_filter_excluded": len(X_fit) - len(target),
            "fit_capacity_complete": True, "preprocessing_seconds": preprocessing_seconds,
            "fit_predict_seconds": fit_seconds, "elapsed_seconds": elapsed,
            "device": "cuda" if recipe["family"] in {"catboost", "xgboost"} and metadata.get("execution_device", "cuda") == "cuda" else "cpu",
            "preprocessor": state.metadata_, "preprocessing_cache": cache,
            "source_mlp_internal_early_stopping": recipe["family"] == "sklearn_mlp" and not refit,
            "internal_mlp_holdout_is_not_temporal_confirmation": True}}


def source_vote(predictions):
    """Published four-family equal vote; never silently drop a missing model."""
    expected = {recipe["name"] for recipe in initial_candidates()}
    if set(predictions) != expected:
        raise ValueError("Source voting requires all four completed source recipes")
    values = [np.asarray(predictions[name], float) for name in sorted(expected)]
    if not all(value.shape == values[0].shape and np.isfinite(value).all() for value in values):
        raise ValueError("Source vote predictions must have identical shape and finite values")
    return np.mean(values, axis=0), {name: .25 for name in sorted(expected)}


def predict_model(bundle, X):
    """Reloadable selected model prediction without fitting any state."""
    values = bundle["preprocessor"].transform(X)
    if not len(values):
        return np.empty(0, dtype=float)
    if bundle["scale"] is not None:
        values = bundle["scale"].transform(values)
    prediction = np.asarray(bundle["estimator"].predict(values), dtype=float)
    if prediction.shape != (len(X),) or not np.isfinite(prediction).all():
        raise ValueError("Reloaded model returned invalid predictions")
    return prediction


def lock_recipe_for_refit(recipe, primary):
    result = copy.deepcopy(recipe)
    result["best_iteration"] = int(primary["best_iteration"])
    if result["best_iteration"] < 1:
        raise ValueError("Primary capacity was not observed")
    return result
