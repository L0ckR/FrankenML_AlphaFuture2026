"""Strictly historical target summaries for repeated tabular entities.

The transformer is opt-in and only used for regression.  Every row, including
training rows, sees labels from strictly earlier time values.  Neither rows in
the same period nor future rows contribute to entity statistics or the global
smoothing prior.  Stored tables contain training aggregates only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype, is_numeric_dtype

from frankenml_features import _canonical_frame


@dataclass
class _HistoryGroup:
    columns: list[str]
    table: pd.DataFrame
    feature_names: dict[str, str]


class TemporalHistoryEncoder:
    """Generate past-only target summaries and optional covariate changes.

    The ``keys`` configuration contains at most three entity definitions, each
    formed from two to five input columns.  Missing key components are a stable
    category.  ``smoothing`` shrinks a nonempty entity mean toward the global
    mean of *strictly previous* training periods.  Empty histories stay zero
    and are identified explicitly by their cold-start flag.

    Optional ``lag_columns`` (up to four numeric columns, or ``"auto"``)
    adds the previous period's covariate mean, change, relative change and
    previous-value missing flag. Automatic selection uses training labels only.
    ``include_time_gap`` and ``include_target_trend`` expose the elapsed time
    and the change/slope between the two most recent historical targets.
    All options default off; unavailable new numerical features remain NaN.
    """

    def __init__(self, config: dict):
        if not isinstance(config, dict):
            raise ValueError("temporal_history must be a configuration dictionary")
        self.config = dict(config)
        self.time_column = str(config.get("time_column", ""))
        self.smoothing = float(config.get("smoothing", 5.0))
        if not np.isfinite(self.smoothing) or self.smoothing < 0:
            raise ValueError("Temporal history smoothing must be finite and nonnegative")
        self.smoothing = min(self.smoothing, 10000.0)
        self.fitted_ = False

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "TemporalHistoryEncoder":
        # Fit-time support belongs to this fitted state, never to a later query.
        self.training_support_ = None
        frame = _canonical_frame(X)
        target = np.asarray(y, dtype=np.float64).reshape(-1)
        if len(target) != len(frame) or not len(frame) or not np.isfinite(target).all():
            raise ValueError("Temporal history requires finite training labels aligned to X")
        if self.time_column not in frame:
            raise ValueError(f"Temporal history time column is absent: {self.time_column}")
        requested = self.config.get("keys", [])
        if not isinstance(requested, (list, tuple)) or not 1 <= len(requested) <= 3:
            raise ValueError("Temporal history requires one to three entity keys")
        self.key_definitions_: list[list[str]] = []
        for group in requested:
            if not isinstance(group, (list, tuple)):
                raise ValueError("Each temporal entity key must be a list of columns")
            columns = list(dict.fromkeys(str(column) for column in group))
            if not 2 <= len(columns) <= 5:
                raise ValueError("Each temporal entity key must contain two to five distinct columns")
            if self.time_column in columns:
                raise ValueError("An entity key must not contain its time column")
            missing = [column for column in columns if column not in frame]
            if missing:
                raise ValueError(f"Temporal entity columns are absent: {missing}")
            if columns not in self.key_definitions_:
                self.key_definitions_.append(columns)
        all_key_columns = list(dict.fromkeys(c for group in self.key_definitions_ for c in group))
        self.numeric_key_columns_ = {c for c in all_key_columns if is_numeric_dtype(frame[c].dtype)}
        time_series = frame[self.time_column]
        nonmissing = time_series.notna()
        numeric_times = pd.to_numeric(time_series, errors="coerce")
        if is_datetime64_any_dtype(time_series.dtype):
            self.time_kind_ = "datetime"
        else:
            self.time_kind_ = "numeric" if is_numeric_dtype(time_series.dtype) or (int(nonmissing.sum()) > 0 and float(numeric_times[nonmissing].notna().mean()) >= 0.99) else "datetime"
        times = self._time_values(frame)
        usable = np.isfinite(times)
        if not usable.any():
            raise ValueError("Temporal history time column has no usable numeric or datetime values")

        requested_lags = self.config.get("lag_columns", [])
        self.lag_columns_: list[str] = []
        self.lag_selection_: list[dict[str, Any]] = []
        excluded = set(all_key_columns + [self.time_column])
        if isinstance(requested_lags, str):
            if requested_lags != "auto":
                raise ValueError("lag_columns must be a list of numeric columns or 'auto'")
            limit = self.config.get("lag_max_columns", 1)
            if isinstance(limit, bool):
                raise ValueError("lag_max_columns must be an integer")
            limit = max(1, min(4, int(limit)))
            options = []
            for column in frame.select_dtypes(include="number"):
                if column in excluded:
                    continue
                values = pd.to_numeric(frame[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
                if values.nunique() < 3 or int(values.notna().sum()) < 10:
                    continue
                correlation = values.reset_index(drop=True).corr(pd.Series(target), method="spearman")
                if np.isfinite(correlation):
                    options.append((abs(float(correlation)), str(column), float(correlation)))
            options.sort(key=lambda item: (-item[0], item[1]))
            self.lag_columns_ = [column for _, column, _ in options[:limit]]
            self.lag_selection_ = [{"column": column, "training_spearman": correlation}
                                   for _, column, correlation in options[:limit]]
        elif isinstance(requested_lags, (list, tuple)):
            self.lag_columns_ = list(dict.fromkeys(str(column) for column in requested_lags))
            if len(self.lag_columns_) > 4:
                raise ValueError("Temporal history supports at most four lag columns")
            for column in self.lag_columns_:
                if column not in frame or not is_numeric_dtype(frame[column].dtype):
                    raise ValueError(f"Temporal lag column must exist and be numeric: {column}")
                if column in excluded:
                    raise ValueError(f"Temporal lag column cannot be a time or entity-key column: {column}")
        else:
            raise ValueError("lag_columns must be a list of numeric columns or 'auto'")
        self.include_time_gap_ = bool(self.config.get("include_time_gap", False))
        self.include_target_trend_ = bool(self.config.get("include_target_trend", False))
        self.lag_scales_ = {}
        for column in self.lag_columns_:
            values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
            finite = np.abs(values[np.isfinite(values)])
            scale = float(np.median(finite)) if len(finite) else 1.0
            self.lag_scales_[column] = scale if scale > 0 else 1.0

        base = pd.DataFrame({"__time": times[usable], "__sum": target[usable], "__sum_sq": target[usable] * target[usable]})
        global_periods = base.groupby("__time", sort=True, as_index=False).agg(__sum=("__sum", "sum"), __count=("__sum", "size"))
        global_periods[["__sum", "__count"]] = global_periods[["__sum", "__count"]].cumsum()
        self.global_history_ = global_periods.sort_values("__time", kind="stable").reset_index(drop=True)

        self.groups_: list[_HistoryGroup] = []
        occupied = set(frame.columns)
        for number, columns in enumerate(self.key_definitions_):
            working = base.copy()
            working["__key"] = self._entity_key(frame, columns).to_numpy()[usable]
            aggregations = {"__sum": ("__sum", "sum"), "__sum_sq": ("__sum_sq", "sum"),
                            "__count": ("__sum", "size")}
            for index, column in enumerate(self.lag_columns_):
                values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float, na_value=np.nan, copy=True)
                values[~np.isfinite(values)] = np.nan
                working[f"__cov_{index}"] = values[usable]
                aggregations[f"__cov_{index}"] = (f"__cov_{index}", "mean")
            periods = working.groupby(["__key", "__time"], sort=False, as_index=False).agg(**aggregations)
            periods = periods.sort_values(["__key", "__time"], kind="stable").reset_index(drop=True)
            periods["__last_mean"] = periods["__sum"] / periods["__count"]
            if self.include_time_gap_ or self.include_target_trend_:
                periods["__last_time"] = periods["__time"]
            if self.include_target_trend_:
                grouped = periods.groupby("__key", sort=False)
                periods["__target_delta"] = periods["__last_mean"] - grouped["__last_mean"].shift(1)
                periods["__target_slope"] = periods["__target_delta"] / (periods["__time"] - grouped["__time"].shift(1))
            aggregates = ["__sum", "__sum_sq", "__count"]
            periods[aggregates] = periods.groupby("__key", sort=False)[aggregates].cumsum()
            periods = periods.sort_values("__time", kind="stable").reset_index(drop=True)
            names = {}
            statistics = ["mean", "std", "count", "last_mean", "cold_start"]
            for index, _ in enumerate(self.lag_columns_):
                statistics.extend(f"lag{index}_{statistic}" for statistic in ["previous", "change", "relative_change", "missing"])
            if self.include_time_gap_:
                statistics.append("time_gap")
            if self.include_target_trend_:
                statistics.extend(["target_delta", "target_slope"])
            for statistic in statistics:
                name = f"__history_{number}_{statistic}"
                while name in occupied:
                    name += "_"
                occupied.add(name)
                names[statistic] = name
            self.groups_.append(_HistoryGroup(columns, periods, names))
        self.n_training_rows_ = int(len(frame))
        self.n_usable_training_rows_ = int(usable.sum())
        self.n_periods_ = int(len(self.global_history_))
        self.fitted_ = True
        return self

    def _time_values(self, frame: pd.DataFrame) -> np.ndarray:
        if self.time_column not in frame:
            return np.full(len(frame), np.nan, dtype=np.float64)
        if self.time_kind_ == "numeric":
            values = pd.to_numeric(frame[self.time_column], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
        else:
            parsed = pd.to_datetime(frame[self.time_column], errors="coerce", utc=True, format="mixed")
            values = parsed.astype("int64").to_numpy(dtype=np.float64, copy=True) / 1.0e9
            values[parsed.isna().to_numpy()] = np.nan
        values[~np.isfinite(values)] = np.nan
        return values

    def _entity_key(self, frame: pd.DataFrame, columns: list[str]) -> pd.Series:
        key = pd.Series("", index=pd.RangeIndex(len(frame)), dtype=object)
        for column in columns:
            source = frame[column] if column in frame else pd.Series(np.nan, index=frame.index)
            if column in self.numeric_key_columns_:
                values = pd.to_numeric(source, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
                values[~np.isfinite(values)] = np.nan
                values[values == 0] = 0.0
                # Canonical float representation makes integer 1 and float 1.0 equal.
                component = pd.Series(values).astype("string")
            else:
                component = source.reset_index(drop=True).astype("string")
            component = ("V:" + component).fillna("M:").astype(str)
            # Length-prefixing makes composite keys exact without hash collisions.
            key = key + component.str.len().astype(str) + ":" + component
        return key

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted_:
            raise RuntimeError("TemporalHistoryEncoder must be fitted before transform")
        frame = _canonical_frame(X).copy()
        times = self._time_values(frame)
        usable = np.isfinite(times)
        rows = np.flatnonzero(usable)
        query = pd.DataFrame({"__time": times[usable], "__row": rows}).sort_values("__time", kind="stable")
        global_mean = np.zeros(len(frame), dtype=np.float64)
        if len(query):
            previous = pd.merge_asof(query, self.global_history_, on="__time", direction="backward", allow_exact_matches=False)
            prior_count = previous["__count"].fillna(0).to_numpy(dtype=float)
            prior_sum = previous["__sum"].fillna(0).to_numpy(dtype=float)
            global_mean[previous["__row"].to_numpy(dtype=int)] = prior_sum / np.maximum(prior_count, 1)
        for group in self.groups_:
            arrays = {statistic: np.zeros(len(frame), dtype=np.float64) for statistic in ["mean", "std", "count", "last_mean"]}
            arrays["cold_start"] = np.ones(len(frame), dtype=np.float64)
            for statistic in group.feature_names:
                if statistic not in arrays:
                    arrays[statistic] = np.full(len(frame), 1.0 if statistic.endswith("_missing") else np.nan)
            if len(query):
                entity_query = query.copy()
                keys = self._entity_key(frame, group.columns).to_numpy()
                entity_query["__key"] = keys[entity_query["__row"].to_numpy(dtype=int)]
                previous = pd.merge_asof(entity_query, group.table, on="__time", by="__key", direction="backward", allow_exact_matches=False)
                result_rows = previous["__row"].to_numpy(dtype=int)
                count = previous["__count"].fillna(0).to_numpy(dtype=float)
                total = previous["__sum"].fillna(0).to_numpy(dtype=float)
                square_total = previous["__sum_sq"].fillna(0).to_numpy(dtype=float)
                observed = count > 0
                raw_mean = total / np.maximum(count, 1)
                variance = np.maximum(square_total / np.maximum(count, 1) - raw_mean * raw_mean, 0)
                denominator = count + self.smoothing
                smoothed = np.divide(total + self.smoothing * global_mean[result_rows], denominator, out=np.zeros_like(total), where=denominator > 0)
                arrays["mean"][result_rows] = np.where(observed, smoothed, 0)
                arrays["std"][result_rows] = np.where(observed, np.sqrt(variance), 0)
                arrays["count"][result_rows] = count
                arrays["last_mean"][result_rows] = previous["__last_mean"].fillna(0).to_numpy(dtype=float)
                arrays["cold_start"][result_rows] = (~observed).astype(float)
                for index, column in enumerate(self.lag_columns_):
                    old = previous[f"__cov_{index}"].to_numpy(dtype=float)
                    source = frame[column] if column in frame else pd.Series(np.nan, index=frame.index)
                    now = pd.to_numeric(source, errors="coerce").to_numpy(dtype=float, na_value=np.nan)[result_rows]
                    now[~np.isfinite(now)] = np.nan
                    delta = now - old
                    arrays[f"lag{index}_previous"][result_rows] = old
                    arrays[f"lag{index}_change"][result_rows] = delta
                    arrays[f"lag{index}_missing"][result_rows] = (~np.isfinite(old)).astype(float)
                    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                        arrays[f"lag{index}_relative_change"][result_rows] = delta / (np.abs(old) + .01 * self.lag_scales_[column])
                if self.include_time_gap_:
                    arrays["time_gap"][result_rows] = times[result_rows] - previous["__last_time"].to_numpy(dtype=float)
                if self.include_target_trend_:
                    for statistic in ["target_delta", "target_slope"]:
                        arrays[statistic][result_rows] = previous[f"__{statistic}"].to_numpy(dtype=float)
            for statistic, values in arrays.items():
                if statistic in {"mean", "std", "count", "last_mean", "cold_start"}:
                    values = np.nan_to_num(values, nan=0.0, posinf=1.0e35, neginf=-1.0e35)
                else:
                    values[~np.isfinite(values)] = np.nan
                frame[group.feature_names[statistic]] = values
        return frame

    def fit_transform(self, X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        encoded = self.fit(X, y).transform(X)
        requested = str(self.config.get("residual_baseline") or "")
        if requested not in {"", "mean", "last_mean"}:
            raise ValueError("Invalid historical prediction baseline")
        # The first declared key owns the residual offset. A second key with
        # history cannot provide training support for the first key's offset.
        counts = encoded[self.groups_[0].feature_names["count"]].to_numpy(dtype=float)
        warm = counts > 0
        effective = requested if warm.any() else ""
        offsets = self.prediction_baseline(encoded, requested) if requested else np.zeros(len(encoded))
        self.training_support_ = {
            "policy": "fit_defined_history_support_v38",
            "scope": "supplied_fit_rows_only",
            "key_index": 0,
            "training_rows": int(len(encoded)),
            "training_periods": self.n_periods_,
            "warm_training_rows": int(warm.sum()),
            "cold_training_rows": int((~warm).sum()),
            "warm_training_fraction": float(warm.mean()),
            "nonzero_training_baseline_rows": int(np.count_nonzero(offsets)),
            "requested_baseline": requested or "none",
            "effective_baseline": effective or "none",
            "fallback_applied": bool(requested and not effective),
            "reason": ("no_warm_training_rows" if requested and not effective else
                       "warm_training_support" if requested else "residual_not_requested"),
            "validation_labels_used": False,
            "query_rows_used": False,
            "recomputed_for_each_fit": True,
        }
        return encoded

    def prediction_baseline(self, encoded: pd.DataFrame, statistic: str = "last_mean") -> np.ndarray:
        """Read a generated past-only baseline; cold-start rows have offset zero.

        Use the recorded collision-safe name rather than assuming an input
        dataset cannot already contain a column named like a history feature.
        """
        if not self.fitted_ or not self.groups_ or statistic not in {"last_mean", "mean"}:
            raise ValueError("Invalid historical prediction baseline")
        column = self.groups_[0].feature_names[statistic]
        if column not in encoded:
            raise ValueError("Prediction baseline requires the encoded frame")
        return encoded[column].to_numpy(dtype=np.float64, copy=True)

    def validation_diagnostics(self, X: pd.DataFrame, *, y_true=None, predictions=None,
                               task_type: str = "regression") -> dict[str, Any]:
        """Describe history coverage and validation errors without fitting anything.

        Counts and period depths are looked up strictly before each query time,
        using this fit's existing training tables. Missing times count as cold
        starts. Each entity definition partitions the same validation rows into
        cold/warm groups; groups across different definitions overlap. Errors
        use the caller's already-computed, original-target validation prediction,
        never targets supplied for an external query or a reserved confirmation.
        This descriptive report does not authorize selection or change a model.
        """
        if not self.fitted_:
            raise RuntimeError("TemporalHistoryEncoder must be fitted before diagnostics")
        frame = _canonical_frame(X)
        times = self._time_values(frame)
        usable = np.isfinite(times)
        rows = np.flatnonzero(usable)
        query = pd.DataFrame({"__time": times[usable], "__row": rows}).sort_values("__time", kind="stable")
        n_rows = len(frame)
        result: dict[str, Any] = {
            "status": "ok", "scope": "validation_only_descriptive_not_selection_evidence",
            "strictly_earlier_periods_only": True, "training_tables_only": True,
            "rows": n_rows, "invalid_time_rows": int((~usable).sum()),
            "missing_times_are_cold": True, "per_key_groups_overlap": True,
            "period_depth_definition": "distinct_strictly_earlier_training_periods_for_entity",
            "keys": [],
        }
        if getattr(self, "training_support_", None) is not None:
            result["training_support"] = dict(self.training_support_)
        residual = None
        scale = None
        squared = None
        if task_type != "regression":
            result["errors"] = {"status": "unavailable", "reason": "regression_only"}
        elif y_true is None or predictions is None:
            result["errors"] = {"status": "unavailable", "reason": "validation_targets_or_predictions_absent"}
        else:
            truth = np.asarray(y_true, dtype=np.float64).reshape(-1)
            prediction = np.asarray(predictions, dtype=np.float64).reshape(-1)
            if len(truth) != n_rows or len(prediction) != n_rows:
                raise ValueError("Validation diagnostics require aligned targets and predictions")
            with np.errstate(over="ignore", invalid="ignore"):
                difference = prediction - truth
            if not np.isfinite(truth).all() or not np.isfinite(prediction).all() or not np.isfinite(difference).all():
                result["errors"] = {"status": "unavailable", "reason": "nonfinite_validation_errors"}
            else:
                residual = difference
                scale = float(np.max(np.abs(residual))) if n_rows else 0.
                # Normalize before squaring so finite large residuals cannot
                # create NaN error shares or overflow the JSON report.
                squared = (residual / scale) ** 2 if scale else np.zeros(n_rows)
                result["errors"] = {"status": "ok", "scale": "original_target",
                    "bias_definition": "mean_prediction_minus_target",
                    "squared_error_fraction_denominator": "all_validation_rows",
                    "zero_total_squared_error_fraction": 0.,
                    "predictions_recomputed": False, "diagnostic_updates_fitted_state": False}

        def summary(values):
            if not len(values):
                return {"min": None, "mean": None, "median": None, "p90": None, "max": None}
            return {"min": int(np.min(values)), "mean": float(np.mean(values)),
                    "median": float(np.median(values)), "p90": float(np.quantile(values, .9)),
                    "max": int(np.max(values))}

        def error_summary(mask):
            count = int(mask.sum())
            if not count:
                return {"rows": 0, "rmse": None, "mae": None, "bias": None,
                        "squared_error_fraction": 0., "mse_contribution": 0.}
            normalized = residual[mask] / scale if scale else np.zeros(count)
            total = float(squared.sum())
            contribution = float(squared[mask].sum()) / max(1, n_rows)
            with np.errstate(over="ignore", invalid="ignore"):
                mse = float(np.float64(scale) * np.float64(scale) * contribution) if contribution else 0.
            return {"rows": count, "rmse": float(scale * np.sqrt(np.mean(squared[mask]))),
                    "mae": float(scale * np.mean(np.abs(normalized))),
                    "bias": float(scale * np.mean(normalized)),
                    "squared_error_fraction": float(squared[mask].sum() / total) if total else 0.,
                    "mse_contribution": mse if np.isfinite(mse) else None}

        if residual is not None:
            result["errors"]["overall"] = error_summary(np.ones(n_rows, dtype=bool))
        for number, group in enumerate(self.groups_):
            counts = np.zeros(n_rows, dtype=np.int64)
            depths = np.zeros(n_rows, dtype=np.int64)
            if len(query):
                # This is a fresh diagnostic view, not an extra learned column.
                # group.table is globally time-sorted; cumcount therefore counts
                # distinct historical periods within each entity in time order.
                table = group.table[["__time", "__key", "__count"]].copy()
                table["__period_depth"] = table.groupby("__key", sort=False).cumcount() + 1
                entity_query = query.copy()
                # Query was sorted, so assign keys in its own positional order.
                entity_query["__key"] = self._entity_key(frame, group.columns).to_numpy()[entity_query["__row"].to_numpy(dtype=int)]
                previous = pd.merge_asof(entity_query, table, on="__time", by="__key",
                                         direction="backward", allow_exact_matches=False)
                positions = previous["__row"].to_numpy(dtype=int)
                counts[positions] = previous["__count"].fillna(0).to_numpy(dtype=np.int64)
                depths[positions] = previous["__period_depth"].fillna(0).to_numpy(dtype=np.int64)
            warm = counts > 0
            item = {"key_index": number, "columns": list(group.columns),
                    "cold_rows": int((~warm).sum()), "warm_rows": int(warm.sum()),
                    "history_available_fraction": float(warm.mean()) if n_rows else None,
                    "prior_training_rows": summary(counts), "prior_period_depth": summary(depths),
                    "period_depth_rows": {"0": int((depths == 0).sum()), "1": int((depths == 1).sum()),
                        "2": int((depths == 2).sum()), "3_plus": int((depths >= 3).sum())}}
            if residual is not None:
                item["errors"] = {"cold": error_summary(~warm), "warm": error_summary(warm)}
            result["keys"].append(item)
        return result

    def metadata(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "time_column": self.time_column,
            "time_kind": self.time_kind_,
            "keys": self.key_definitions_,
            "smoothing": self.smoothing,
            "residual_baseline": self.config.get("residual_baseline") or None,
            "effective_residual_baseline": ((self.training_support_ or {}).get("effective_baseline")
                                             if getattr(self, "training_support_", None) else None),
            "training_support": dict(self.training_support_) if getattr(self, "training_support_", None) else None,
            "training_rows": self.n_training_rows_,
            "training_rows_with_time": self.n_usable_training_rows_,
            "n_periods": self.n_periods_,
            "n_features": sum(len(group.feature_names) for group in self.groups_),
            "lag_columns": list(self.lag_columns_),
            "lag_selection": list(self.lag_selection_),
            "lag_scale": dict(self.lag_scales_),
            "include_time_gap": self.include_time_gap_,
            "include_target_trend": self.include_target_trend_,
            "strictly_earlier_periods_only": True,
        }
