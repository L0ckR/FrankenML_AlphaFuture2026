"""Opt-in, X-only fitted features; staging implementation, not production.

Our implementation uses sklearn's public QuantileTransformer API and general
group-aggregation ideas discussed in OpenFE. No upstream source was copied.
Every learned value is fitted on the supplied training frame. Inference never
updates state or uses other inference rows. Group statistics include the
training row itself (X only); these are not target encodings or temporal lags.
"""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from numbers import Integral, Real
import warnings

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype, is_complex_dtype, is_datetime64_any_dtype,
    is_numeric_dtype, is_object_dtype, is_string_dtype,
)
from sklearn.preprocessing import QuantileTransformer


MAX_NUMERIC_SPECS = 8
MAX_GROUP_SPECS = 4
MAX_GROUP_KEYS = 10_000
MAX_QUANTILE_ROWS = 10_000
MAX_OUTPUT_COLUMNS = 24
_STATISTICS = ("mean", "std", "count", "deviation")
_KINDS = ("quantile_normal", "quantile_uniform", "winsorize")


def _digest(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
                             separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _strings(value: object, label: str, maximum: int) -> list[str]:
    if not isinstance(value, list) or not 1 <= len(value) <= maximum:
        raise ValueError(f"{label} must be a nonempty list with at most {maximum} items")
    if any(not isinstance(x, str) or not x for x in value) or len(set(value)) != len(value):
        raise ValueError(f"{label} must contain distinct nonempty column names")
    return list(value)


def _probability(value: object, label: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite number")
    result = float(value)
    if not np.isfinite(result) or not 0 <= result <= 1:
        raise ValueError(f"{label} must be between 0 and 1")
    return result


def _validate_config(config: dict | None) -> dict:
    if config is None:
        config = {}
    if not isinstance(config, dict) or set(config) - {"numeric", "groups"}:
        raise ValueError("fitted_transforms accepts only numeric and groups")
    numeric, groups = config.get("numeric", []), config.get("groups", [])
    if not isinstance(numeric, list) or len(numeric) > MAX_NUMERIC_SPECS:
        raise ValueError(f"numeric must be a list with at most {MAX_NUMERIC_SPECS} specifications")
    if not isinstance(groups, list) or len(groups) > MAX_GROUP_SPECS:
        raise ValueError(f"groups must be a list with at most {MAX_GROUP_SPECS} specifications")
    clean_numeric, clean_groups, identities = [], [], set()
    for spec in numeric:
        if not isinstance(spec, dict):
            raise ValueError("Each numeric specification must be an object")
        kind, column = spec.get("kind"), spec.get("column")
        if not isinstance(kind, str) or kind not in _KINDS:
            raise ValueError(f"Unsupported numeric kind: {kind!r}")
        if not isinstance(column, str) or not column:
            raise ValueError("Numeric column must be a nonempty name")
        allowed = {"kind", "column", "lower", "upper"} if kind == "winsorize" else {"kind", "column", "n_quantiles"}
        if set(spec) - allowed:
            raise ValueError(f"Unsupported fields for {kind}: {sorted(set(spec) - allowed, key=str)}")
        identity = (column, kind)
        if identity in identities:
            raise ValueError(f"Duplicate numeric transformation: {identity}")
        identities.add(identity)
        item = {"column": column, "kind": kind}
        if kind == "winsorize":
            lower = _probability(spec.get("lower", .01), "lower")
            upper = _probability(spec.get("upper", .99), "upper")
            if lower >= upper:
                raise ValueError("winsorize requires lower < upper")
            item.update(lower=lower, upper=upper)
        else:
            n = spec.get("n_quantiles", 128)
            if isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral) or not 2 <= n <= 256:
                raise ValueError("n_quantiles must be an integer between 2 and 256")
            item["n_quantiles"] = int(n)
        clean_numeric.append(item)
    for spec in groups:
        if not isinstance(spec, dict) or set(spec) - {"by", "columns", "statistics"}:
            raise ValueError("Each group specification accepts only by, columns, statistics")
        by = sorted(_strings(spec.get("by"), "by", 2))
        columns = _strings(spec.get("columns"), "columns", 8)
        stats = _strings(spec.get("statistics", list(_STATISTICS)), "statistics", 4)
        if set(stats) - set(_STATISTICS):
            raise ValueError("Unsupported group statistic")
        if set(by) & set(columns):
            raise ValueError("Grouping keys cannot also be aggregated columns")
        stats = [s for s in _STATISTICS if s in stats]
        for column in columns:
            for statistic in stats:
                identity = (tuple(by), column, statistic)
                if identity in identities:
                    raise ValueError("Duplicate group output specification")
                identities.add(identity)
        clean_groups.append({"by": by, "columns": columns, "statistics": stats})
    count = len(clean_numeric) + sum(len(s["columns"]) * len(s["statistics"]) for s in clean_groups)
    if count > MAX_OUTPUT_COLUMNS:
        raise ValueError(f"At most {MAX_OUTPUT_COLUMNS} generated columns are allowed")
    # Declaration order is not a different executable experiment. Merge groups
    # with the same keys/statistics, preserving each distinct output exactly.
    merged = {}
    for spec in clean_groups:
        key = (tuple(spec["by"]), tuple(spec["statistics"]))
        merged.setdefault(key, []).extend(spec["columns"])
    canonical_groups = [{"by": list(by), "columns": sorted(columns), "statistics": list(stats)}
                        for (by, stats), columns in sorted(merged.items())]
    clean_numeric.sort(key=lambda item: (item["column"], item["kind"]))
    return {"numeric": clean_numeric, "groups": canonical_groups}


def _schema_kind(series: pd.Series) -> str:
    dtype = series.dtype
    if is_bool_dtype(dtype):
        return "boolean"
    if is_complex_dtype(dtype):
        return "complex"
    if is_numeric_dtype(dtype):
        return "numeric"
    if is_datetime64_any_dtype(dtype):
        return "datetime:" + str(getattr(dtype, "tz", None))
    if isinstance(dtype, pd.CategoricalDtype) or is_object_dtype(dtype) or is_string_dtype(dtype):
        return "categorical"
    return str(dtype)


def _frame_schema(X: pd.DataFrame) -> list[tuple[str, str]]:
    if not isinstance(X, pd.DataFrame):
        raise ValueError("Expected a pandas DataFrame")
    if not X.columns.is_unique or any(not isinstance(c, str) or not c for c in X.columns):
        raise ValueError("DataFrame columns must be unique nonempty strings")
    return [(c, _schema_kind(X[c])) for c in X.columns]


def _numeric(series: pd.Series) -> np.ndarray:
    if _schema_kind(series) != "numeric":
        raise ValueError(f"Column {series.name!r} must have a real numeric dtype (not boolean)")
    values = series.to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
    values[~np.isfinite(values)] = np.nan
    return values


def _key(value: object) -> tuple:
    # Typed tuples distinguish missing from literal strings and bool from 0/1.
    if value is None or value is pd.NA or value is pd.NaT:
        return ("missing",)
    if isinstance(value, str):
        if len(value) > 4096:
            raise ValueError("Group key strings must be at most 4096 characters")
        return ("str", value)
    if isinstance(value, (bool, np.bool_)):
        return ("bool", bool(value))
    if isinstance(value, Integral):
        return ("number", int(value), 1)
    if isinstance(value, Real):
        value = float(value)
        if not np.isfinite(value):
            return ("missing",)
        numerator, denominator = value.as_integer_ratio()
        return ("number", numerator, denominator)
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        if pd.isna(value):
            return ("missing",)
        return ("timestamp", pd.Timestamp(value).isoformat())
    raise ValueError(f"Unsupported group key scalar type: {type(value).__name__}")


def _keys(X: pd.DataFrame, by: list[str]) -> list[tuple]:
    return [tuple(_key(v) for v in row) for row in X[by].itertuples(index=False, name=None)]


def _name(kind: str, spec: dict) -> str:
    return f"__fitted_{kind}_{_digest(spec)[:20]}"


class FittedTransforms:
    """Append explicitly requested train-fitted features without modifying X.

    Schema requires identical columns/order and semantic dtype families. Numeric
    integer/float and categorical object/string/category changes are accepted;
    numeric-to-string, bool-to-number and datetime timezone changes are not.
    Missing and nonfinite numeric values yield NaN. New group keys yield zero
    count and NaN moments/deviation. fit() can be called again for full refit.
    """

    def __init__(self, config: dict | None = None):
        self._config = _validate_config(deepcopy(config))
        self.fitted_ = False

    @property
    def config(self) -> dict:
        return deepcopy(self._config)

    def fit(self, X: pd.DataFrame) -> "FittedTransforms":
        self.fitted_ = False  # Failed refits must never expose the previous fit.
        schema = _frame_schema(X)
        if not len(X):
            raise ValueError("Cannot fit on an empty frame")
        required = {s["column"] for s in self._config["numeric"]}
        for spec in self._config["groups"]:
            required.update(spec["by"] + spec["columns"])
        if required - set(X.columns):
            raise ValueError(f"Missing configured columns: {sorted(required - set(X.columns))}")
        numeric_states, group_states, output_columns = [], [], []

        def register(name: str) -> str:
            if name in X.columns or name in output_columns:
                raise ValueError(f"Generated feature name collision: {name}")
            output_columns.append(name)
            return name

        for spec in self._config["numeric"]:
            values = _numeric(X[spec["column"]])
            finite = values[np.isfinite(values)]
            state = {"spec": deepcopy(spec), "name": register(_name(spec["kind"], spec)),
                     "finite_count": len(finite), "fit_rows": 0, "status": "all_missing",
                     "minimum": None, "maximum": None}
            if len(finite):
                lo, hi = float(finite.min()), float(finite.max())
                state.update(minimum=lo, maximum=hi, status="constant" if lo == hi else "fitted")
                if spec["kind"] == "winsorize":
                    # Scaling avoids overflow when interpolating opposite extremes.
                    scale = max(abs(lo), abs(hi), 1.)
                    bounds = np.quantile(finite / scale, [spec["lower"], spec["upper"]]) * scale
                    state.update(bounds=bounds.tolist(), fit_rows=len(finite))
                elif lo != hi:
                    selected = np.arange(len(finite))
                    if len(selected) > MAX_QUANTILE_ROWS:
                        selected = np.sort(np.random.default_rng(0).choice(len(finite), MAX_QUANTILE_ROWS, replace=False))
                    sample = finite[selected]
                    transformer = QuantileTransformer(
                        n_quantiles=min(spec["n_quantiles"], len(sample)),
                        output_distribution=spec["kind"].removeprefix("quantile_"),
                        subsample=None, random_state=0, copy=True)
                    # Do not scale by max(abs(X)): sklearn uses an absolute
                    # endpoint tolerance, so one large outlier would collapse
                    # otherwise distinct normal-quantile values near zero.
                    with warnings.catch_warnings(), np.errstate(over="ignore", invalid="ignore"):
                        warnings.simplefilter("ignore", RuntimeWarning)
                        transformer.fit(sample.reshape(-1, 1))
                    if not np.isfinite(transformer.quantiles_).all():
                        raise ValueError(f"Quantile interpolation overflow in {spec['column']!r}")
                    state.update(transformer=transformer, fit_rows=len(sample),
                                 sample_sha256=sha256(sample.tobytes()).hexdigest(),
                                 effective_n_quantiles=int(transformer.n_quantiles_))
            numeric_states.append(state)

        for spec in self._config["groups"]:
            positions = {}
            for pos, key in enumerate(_keys(X, spec["by"])):
                if key not in positions:
                    if len(positions) >= MAX_GROUP_KEYS:
                        raise ValueError(f"Group key cap exceeded: at most {MAX_GROUP_KEYS} keys for {spec['by']}")
                    positions[key] = []
                positions[key].append(pos)
            names, moments = {}, {key: {} for key in positions}
            for column in spec["columns"]:
                values = _numeric(X[column])
                for statistic in spec["statistics"]:
                    identity = {"by": spec["by"], "column": column, "statistic": statistic}
                    names[(column, statistic)] = register(_name("group_" + statistic, identity))
                for key, rows in positions.items():
                    finite = values[rows]
                    finite = finite[np.isfinite(finite)]
                    if len(finite):
                        scale = max(float(np.abs(finite).max()), 1.)
                        scaled = finite / scale
                        mean, std = float(np.mean(scaled) * scale), float(np.std(scaled, ddof=0) * scale)
                    else:
                        mean, std = np.nan, np.nan
                    moments[key][column] = (mean, std, len(finite))
            group_states.append({"spec": deepcopy(spec), "names": names, "moments": moments,
                                 "key_count": len(positions)})
        self.schema_, self.numeric_states_, self.group_states_ = schema, numeric_states, group_states
        self.output_columns_, self.training_rows_ = output_columns, len(X)
        self.fitted_ = True
        return self

    def _check_fitted(self) -> None:
        if not self.fitted_:
            raise ValueError("FittedTransforms is not fitted")

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check_fitted()
        if _frame_schema(X) != self.schema_:
            raise ValueError("Input schema differs from fitted column order or semantic dtypes")
        output = X.copy(deep=True)
        output.attrs = deepcopy(X.attrs)
        for state in self.numeric_states_:
            spec = state["spec"]
            values = _numeric(X[spec["column"]])
            result = np.full(len(X), np.nan)
            mask = np.isfinite(values)
            if state["status"] != "all_missing" and mask.any():
                if spec["kind"] == "winsorize":
                    result[mask] = np.clip(values[mask], *state["bounds"])
                elif state["status"] == "constant":
                    result[mask] = .5 if spec["kind"] == "quantile_uniform" else 0.
                else:
                    # Bound to fitted support, with no statistics from this batch.
                    bounded = np.clip(values[mask], state["minimum"], state["maximum"])
                    result[mask] = state["transformer"].transform(bounded.reshape(-1, 1)).ravel()
            output[state["name"]] = result
        for state in self.group_states_:
            spec = state["spec"]
            keys = _keys(X, spec["by"])
            for column in spec["columns"]:
                values = _numeric(X[column])
                moments = np.array([state["moments"].get(key, {}).get(column, (np.nan, np.nan, 0))
                                    for key in keys], dtype=float).reshape(-1, 3)
                for statistic in spec["statistics"]:
                    if statistic == "deviation":
                        with np.errstate(over="ignore", invalid="ignore"):
                            result = values - moments[:, 0]
                        result[~np.isfinite(result)] = np.nan
                    else:
                        result = moments[:, {"mean": 0, "std": 1, "count": 2}[statistic]]
                    output[state["names"][(column, statistic)]] = result
        return output

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X).transform(X)

    def metadata(self) -> dict:
        self._check_fitted()
        numeric = []
        for state in self.numeric_states_:
            numeric.append(deepcopy({k: v for k, v in state.items() if k != "transformer"}))
        groups = [{"spec": deepcopy(s["spec"]), "key_count": s["key_count"],
                   "outputs": [{"column": c, "statistic": stat, "name": name}
                               for (c, stat), name in s["names"].items()]}
                  for s in self.group_states_]
        return {"schema_version": 1, "config": self.config, "training_rows": self.training_rows_,
                "input_schema": [list(s) for s in self.schema_], "output_columns": list(self.output_columns_),
                "numeric": numeric, "groups": groups, "fit_scope": "training_X_only",
                "group_self_inclusion": True, "group_std_ddof": 0,
                "unseen_group": {"count": 0, "moments_and_deviation": "NaN"},
                "nonfinite_numeric": "treated_as_missing; overflowing_deviations_are_NaN",
                "quantile_out_of_range": "saturate; constant_train_maps_all_finite_to_center",
                "limits": {"numeric_specs": MAX_NUMERIC_SPECS, "group_specs": MAX_GROUP_SPECS,
                           "group_keys_per_spec": MAX_GROUP_KEYS, "quantile_fit_rows": MAX_QUANTILE_ROWS,
                           "output_columns": MAX_OUTPUT_COLUMNS}}
