"""Train-only, deterministic tabular feature construction.

This module deliberately has no target argument.  Category vocabularies,
imputation values, skew decisions and numerical scales are learned from the
training partition and are reused unchanged for validation and inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any
import os
import warnings

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype, is_numeric_dtype


_MISSING = "M:"
_RARE = "R:"
_UNKNOWN = "U:"
_FLOAT_LIMIT = 1.0e20


def feature_search_profile(X: pd.DataFrame) -> dict:
    """Certify a few feature no-ops from training inputs alone.

    This intentionally errs towards keeping a proposal. Partly numeric strings
    may acquire missing values during numeric coercion, so they cannot certify
    a complete input even when the original strings contain no nulls. Generated
    code needs its own profile, computed after its isolated transformation.
    """
    frame = _canonical_frame(X)
    complete = bool(len(frame))
    numeric_only = bool(len(frame.columns))
    for column in frame.columns:
        values = frame[column]
        if values.isna().any():
            complete = False
        if is_numeric_dtype(values.dtype):
            if not np.isfinite(_numeric(values)).all():
                complete = False
        else:
            numeric_only = False
            if not isinstance(values.dtype, pd.CategoricalDtype) and not is_datetime64_any_dtype(values.dtype):
                converted = pd.to_numeric(values, errors="coerce")
                present = values.notna()
                if converted[present].notna().any() and not converted[present].notna().all():
                    complete = False
                finite = converted.dropna().to_numpy(dtype=np.float64)
                if len(finite) and not np.isfinite(finite).all():
                    complete = False
    return {"scope": "training_inputs_only", "rows": len(frame),
            "columns": len(frame.columns), "missing_count_informative": not complete,
            "missing_indicators_informative": not complete,
            "frequency_informative": not numeric_only,
            "category_interactions_informative": not numeric_only}


def _canonical_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame(frame)
    frame = frame.copy(deep=False)
    names: list[str] = []
    used: set[str] = set()
    for index, name in enumerate(frame.columns):
        base = str(name)
        candidate = base
        suffix = 1
        while candidate in used:
            candidate = f"{base}__duplicate_{suffix}"
            suffix += 1
        used.add(candidate)
        names.append(candidate)
    frame.columns = names
    return frame.reset_index(drop=True)


def _numeric(series: pd.Series) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
    values[~np.isfinite(values)] = np.nan
    return np.clip(values, -_FLOAT_LIMIT, _FLOAT_LIMIT)


def _categorical(series: pd.Series) -> pd.Series:
    # Prefix real values so a user's literal "M:" cannot collide with missing.
    strings = series.astype("string")
    return ("V:" + strings).fillna(_MISSING).astype(str).reset_index(drop=True)


def _finite_float(values: Any) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    values[~np.isfinite(values)] = np.nan
    return np.clip(values, -_FLOAT_LIMIT, _FLOAT_LIMIT).astype(np.float32)


def _flag(config: dict, *names: str, default: bool = False) -> bool:
    for name in names:
        if name in config:
            return bool(config[name])
    return default


@dataclass
class _CategoryState:
    vocabulary: list[str]
    observed: set[str]
    frequencies: dict[str, float]


class FeatureBuilder:
    """A small, pickleable feature transformer with bounded expansion.

    Supported feature configuration includes ``frequency_encoding``,
    ``missing_count``, ``missing_indicators``, ``log_skew``, ``row_aggregates``,
    ``category_interactions``, ``pairwise``, ``drop_columns`` and
    ``selected_columns``.  ``pairwise`` accepts explicit dictionaries such as
    ``{"left": "a", "right": "b", "op": "ratio"}``; a dictionary with
    ``top_n`` and ``ops`` requests bounded, target-independent pair selection.
    """

    def __init__(self, config: dict | None = None, family: str = "catboost"):
        self.config = dict(config or {})
        self.family = family
        self.fitted_ = False

    def fit(self, X: pd.DataFrame) -> "FeatureBuilder":
        if "fitted_transforms" in self.config or getattr(self, "fitted_transforms_", None) is not None:
            self.fitted_ = False
        frame = _canonical_frame(X)
        self.input_columns_ = list(frame.columns)
        if os.environ.get("FRANKEN_LLM_TOOLKIT", "1") != "0":
            from frankenml_candidates import validate_feature_column_references
            validate_feature_column_references(self.config, frame.columns, scopes=("selectors", "fitted"))
        drops = {str(c) for c in self.config.get("drop_columns", [])}
        selection = self.config.get("selected_columns")
        if selection is not None:
            selected = {str(c) for c in selection}
        else:
            selected = set(self.input_columns_)
        self.source_columns_ = [c for c in self.input_columns_ if c in selected and c not in drops]
        self.dropped_columns_ = [c for c in self.input_columns_ if c not in self.source_columns_]
        self.__dict__.pop("fitted_transforms_", None)
        feature_columns = list(self.source_columns_)
        if "fitted_transforms" in self.config:
            from frankenml_candidates import normalize_fitted_feature_config
            from frankenml_fitted_transforms import FittedTransforms
            normalized = normalize_fitted_feature_config(self.config, self.family)
            if "fitted_transforms" in normalized:
                # Restrict all fit inputs to the explicitly retained sources.
                # Generated columns are then part of this builder's ordinary
                # numeric pipeline and are serialized with the fitted state.
                fitted = FittedTransforms(normalized["fitted_transforms"])
                frame = fitted.fit_transform(frame[self.source_columns_])
                self.fitted_transforms_ = fitted
                feature_columns.extend(fitted.output_columns_)
        if os.environ.get("FRANKEN_LLM_TOOLKIT", "1") != "0":
            validate_feature_column_references(self.config, feature_columns, scopes=("interactions",))
        self.numeric_columns_: list[str] = []
        self.categorical_columns_: list[str] = []
        self.datetime_columns_: list[str] = []
        self.datetime_origins_: dict[str, float] = {}
        self.medians_: dict[str, float] = {}
        self.scales_: dict[str, float] = {}
        self.log_columns_: list[str] = []
        self.indicator_columns_: list[str] = []
        self.category_states_: dict[str, _CategoryState] = {}
        self.frequency_enabled_ = _flag(self.config, "frequency_encoding", "frequency")
        self.missing_count_enabled_ = _flag(self.config, "missing_count")
        self.row_aggregates_enabled_ = _flag(self.config, "row_aggregates", "numeric_row_aggregates")
        self.impute_ = self.family in {"linear", "extra_trees"}

        for column in feature_columns:
            series = frame[column]
            if self.config.get("drop_constant", True) and series.nunique(dropna=False) <= 1:
                self.dropped_columns_.append(column)
                continue
            if is_datetime64_any_dtype(series.dtype):
                self.datetime_columns_.append(column)
                continue
            if is_numeric_dtype(series.dtype):
                self.numeric_columns_.append(column)
                continue
            explicitly_categorical = isinstance(series.dtype, pd.CategoricalDtype)
            if not explicitly_categorical and self.config.get("numeric_coercion", True):
                nonmissing = series.notna()
                if int(nonmissing.sum()) > 0:
                    converted = pd.to_numeric(series, errors="coerce")
                    fraction = float(converted[nonmissing].notna().mean())
                    if fraction >= float(self.config.get("numeric_coercion_threshold", 0.98)):
                        self.numeric_columns_.append(column)
                        continue
            if not explicitly_categorical and self.config.get("parse_datetimes", False):
                sample = series.dropna().astype(str).head(2000)
                plausible = len(sample) > 0 and float(sample.str.contains(r"[-/:T]", regex=True).mean()) > 0.9
                if plausible:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        parsed = pd.to_datetime(sample, errors="coerce", utc=True, format="mixed")
                    if float(parsed.notna().mean()) >= 0.95:
                        self.datetime_columns_.append(column)
                        continue
            self.categorical_columns_.append(column)

        numerical = {c: _numeric(frame[c]) for c in self.numeric_columns_}
        raw_categories = {c: _categorical(frame[c]) for c in self.categorical_columns_}
        for column, values in numerical.items():
            finite = values[np.isfinite(values)]
            if len(finite):
                median = float(np.median(finite))
                q25, q75 = np.percentile(finite, [25, 75])
                scale = float(q75 - q25)
                if scale <= 1.0e-12:
                    scale = float(np.std(finite))
                if not np.isfinite(scale) or scale <= 1.0e-12:
                    scale = 1.0
            else:
                median, scale = 0.0, 1.0
            self.medians_[column] = median
            self.scales_[column] = scale
            if _flag(self.config, "missing_indicators") and np.isnan(values).any():
                self.indicator_columns_.append(column)

        log_spec = self.config.get("log_skew", self.config.get("log_skewed", False))
        if log_spec:
            requested = set(map(str, log_spec)) if isinstance(log_spec, (list, tuple)) else None
            threshold = float(self.config.get("log_skew_threshold", 1.0))
            max_log = min(128, max(0, int(self.config.get("max_log_features", 24))))
            for column, values in numerical.items():
                if len(self.log_columns_) >= max_log:
                    break
                finite = values[np.isfinite(values)]
                if not len(finite) or np.min(finite) < 0:
                    continue
                if requested is not None:
                    chosen = column in requested
                else:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        skewness = float(pd.Series(finite).skew())
                    chosen = np.isfinite(skewness) and skewness >= threshold
                if chosen:
                    self.log_columns_.append(column)
                if len(self.log_columns_) >= max_log:
                    break

        for column in self.datetime_columns_:
            parsed = pd.to_datetime(frame[column], errors="coerce", utc=True, format="mixed")
            seconds = parsed.astype("int64").to_numpy(dtype=np.float64) / 1.0e9
            seconds[parsed.isna().to_numpy()] = np.nan
            finite = seconds[np.isfinite(seconds)]
            self.datetime_origins_[column] = float(np.min(finite)) if len(finite) else 0.0

        self.category_pairs_ = self._choose_category_pairs(raw_categories)
        for left, right in self.category_pairs_:
            name = self._cross_name(left, right)
            raw_categories[name] = self._cross_values(raw_categories[left], raw_categories[right])
        max_categories = min(16384, max(8, int(self.config.get("max_categories", 4096))))
        if self.family == "histgb":
            max_categories = min(max_categories, 252)
        minimum_count = max(1, int(self.config.get("min_category_count", self.config.get("rare_min_count", 1))))
        for column, values in raw_categories.items():
            counts = values.value_counts(dropna=False)
            # Stable sorting also makes ties reproducible across processes.
            ranking = sorted(((str(k), int(v)) for k, v in counts.items()), key=lambda kv: (-kv[1], kv[0]))
            retained = [key for key, count in ranking if count >= minimum_count and key != _MISSING][:max_categories]
            vocabulary = [_MISSING, _RARE, _UNKNOWN] + retained
            self.category_states_[column] = _CategoryState(
                vocabulary=vocabulary,
                observed=set(map(str, counts.index)),
                frequencies={str(k): float(v) / max(len(values), 1) for k, v in counts.items()},
            )

        self.pairwise_specs_ = self._choose_numeric_pairs(numerical)
        self.ratio_floors_: dict[str, float] = {}
        for spec in self.pairwise_specs_:
            if spec[2] == "ratio":
                values = np.abs(numerical[spec[1]])
                values = values[np.isfinite(values) & (values > 0)]
                floor = float(np.quantile(values, 0.01)) * 1.0e-4 if len(values) else 1.0e-12
                self.ratio_floors_[spec[1]] = max(1.0e-12, floor)

        self.fitted_ = True
        generated, categorical = self._generate(frame)
        # Prune after the entire train-fitted pipeline, too: missing counts,
        # frequency columns, date components and interactions can be constant
        # even when every source column varies. Freeze this output schema so a
        # value that changes only in validation/test cannot re-enable a column.
        self.dropped_generated_columns_ = []
        if self.config.get("drop_constant", True):
            self.dropped_generated_columns_ = [name for name, values in generated.items()
                if pd.Series(values).nunique(dropna=False) <= 1]
            for name in self.dropped_generated_columns_:
                generated.pop(name)
                categorical.discard(name)
        self.display_feature_names_ = list(generated)
        if not self.display_feature_names_:
            self.display_feature_names_ = ["__bias__"]
            generated = {"__bias__": np.zeros(len(frame), dtype=np.float32)}
        self.output_feature_names_ = [f"f{i:05d}" for i in range(len(self.display_feature_names_))]
        self.feature_name_map_ = dict(zip(self.output_feature_names_, self.display_feature_names_))
        self.categorical_indices_ = [i for i, c in enumerate(self.display_feature_names_) if c in categorical]
        self.categorical_feature_names_ = [self.output_feature_names_[i] for i in self.categorical_indices_]
        self.output_medians_: dict[str, float] = {}
        if self.impute_:
            for column in self.display_feature_names_:
                if column in categorical:
                    continue
                values = np.asarray(generated[column], dtype=np.float64)
                finite = values[np.isfinite(values)]
                self.output_medians_[column] = float(np.median(finite)) if len(finite) else 0.0
        return self

    def _choose_category_pairs(self, categories: dict[str, pd.Series]) -> list[tuple[str, str]]:
        spec = self.config.get("category_interactions", False)
        if not spec:
            return []
        max_pairs = min(24, max(0, int(self.config.get("max_category_interactions", 6))))
        if max_pairs == 0:
            return []
        max_product = min(65536, max(16, int(self.config.get("interaction_max_cardinality", 4096))))
        cards = {c: int(v.nunique()) for c, v in categories.items()}
        if isinstance(spec, (list, tuple)):
            requested = []
            for pair in spec:
                if isinstance(pair, dict):
                    pair = pair.get("columns", [pair.get("left"), pair.get("right")])
                if isinstance(pair, (list, tuple)) and len(pair) == 2:
                    requested.append((str(pair[0]), str(pair[1])))
        else:
            eligible = [c for c in categories if 1 < cards[c] <= 128]
            eligible.sort(key=lambda c: (cards[c], c))
            requested = list(combinations(eligible[:12], 2))
        result = []
        for left, right in requested:
            if left not in categories or right not in categories or left == right:
                continue
            if cards[left] * cards[right] > max_product:
                continue
            pair = (left, right)
            if pair not in result and (right, left) not in result:
                result.append(pair)
            if len(result) >= max_pairs:
                break
        return result

    def _choose_numeric_pairs(self, numerical: dict[str, np.ndarray]) -> list[tuple[str, str, str]]:
        spec = self.config.get("pairwise", self.config.get("numeric_interactions", []))
        if not spec:
            return []
        max_pairs = min(64, max(0, int(self.config.get("max_pairwise_features", 12))))
        if max_pairs == 0:
            return []
        requested = []
        if isinstance(spec, dict) or spec is True:
            settings = spec if isinstance(spec, dict) else {}
            top_n = min(16, max(2, int(settings.get("top_n", 4))))
            ranking = sorted(
                numerical,
                key=lambda c: (-float(np.isfinite(numerical[c]).mean()) * np.log1p(len(np.unique(numerical[c][np.isfinite(numerical[c])]))), c),
            )[:top_n]
            operations = settings.get("ops", ["ratio", "product"])
            for left, right in combinations(ranking, 2):
                for operation in operations:
                    requested.append((left, right, str(operation)))
        elif isinstance(spec, (list, tuple)):
            for item in spec:
                if isinstance(item, dict):
                    left = item.get("left", item.get("a"))
                    right = item.get("right", item.get("b"))
                    operation = item.get("op", item.get("operation", "product"))
                    requested.append((str(left), str(right), str(operation)))
                elif isinstance(item, (list, tuple)) and len(item) >= 2:
                    requested.append((str(item[0]), str(item[1]), str(item[2]) if len(item) > 2 else "product"))
        aliases = {"mul": "product", "multiply": "product", "div": "ratio", "divide": "ratio", "sub": "difference", "add": "sum"}
        result = []
        for left, right, operation in requested:
            operation = aliases.get(operation, operation)
            item = (left, right, operation)
            if left in numerical and right in numerical and left != right and operation in {"ratio", "product", "difference", "sum", "min", "max"} and item not in result:
                result.append(item)
            if len(result) >= max_pairs:
                break
        return result

    @staticmethod
    def _cross_name(left: str, right: str) -> str:
        return f"cross::{len(left)}:{left}::{right}"

    @staticmethod
    def _cross_values(left: pd.Series, right: pd.Series) -> pd.Series:
        return left.str.len().astype(str) + ":" + left + right

    def _generate(self, frame: pd.DataFrame) -> tuple[dict[str, Any], set[str]]:
        numerical = {c: _numeric(frame[c]) for c in self.numeric_columns_}
        categories = {c: _categorical(frame[c]) for c in self.categorical_columns_}
        output: dict[str, Any] = {c: _finite_float(v) for c, v in numerical.items()}
        categorical_names: set[str] = set()
        for left, right in self.category_pairs_:
            categories[self._cross_name(left, right)] = self._cross_values(categories[left], categories[right])
        for column, raw in categories.items():
            state = self.category_states_[column]
            retained = set(state.vocabulary)
            values = raw.where(raw.isin(retained), _RARE)
            values = values.where(raw.isin(state.observed), _UNKNOWN)
            if self.family in {"catboost", "linear"}:
                output[column] = values.to_numpy(dtype=object)
                categorical_names.add(column)
            elif self.family in {"lightgbm", "xgboost"}:
                output[column] = pd.Categorical(values, categories=state.vocabulary)
                categorical_names.add(column)
            else:
                codes = pd.Categorical(values, categories=state.vocabulary).codes.astype(np.float32)
                if self.family == "histgb":
                    # HGB natively routes missing values; unseen values are missing.
                    codes[codes == 2] = np.nan
                    categorical_names.add(column)
                output[column] = codes
            if self.frequency_enabled_:
                output[f"frequency::{column}"] = raw.map(state.frequencies).fillna(0).to_numpy(dtype=np.float32)

        for column in self.log_columns_:
            values = numerical[column]
            # Signed extension is finite even if inference unexpectedly has negatives.
            output[f"log1p::{column}"] = _finite_float(np.sign(values) * np.log1p(np.abs(values)))
        for column in self.indicator_columns_:
            output[f"missing::{column}"] = np.isnan(numerical[column]).astype(np.float32)
        if self.missing_count_enabled_:
            count = np.zeros(len(frame), dtype=np.float32)
            for values in numerical.values():
                count += np.isnan(values)
            for column in self.categorical_columns_:
                count += frame[column].isna().to_numpy()
            for column in self.datetime_columns_:
                count += pd.to_datetime(frame[column], errors="coerce", utc=True, format="mixed").isna().to_numpy()
            output["row::missing_count"] = count
        if self.row_aggregates_enabled_ and numerical:
            matrix = np.column_stack([
                np.clip((values - self.medians_[column]) / self.scales_[column], -20, 20)
                for column, values in numerical.items()
            ])
            finite = np.isfinite(matrix)
            count = finite.sum(axis=1)
            clean = np.where(finite, matrix, 0.0)
            mean = clean.sum(axis=1) / np.maximum(count, 1)
            variance = np.maximum((clean * clean).sum(axis=1) / np.maximum(count, 1) - mean * mean, 0)
            minimum = np.min(np.where(finite, matrix, np.inf), axis=1)
            maximum = np.max(np.where(finite, matrix, -np.inf), axis=1)
            minimum[count == 0], maximum[count == 0] = 0, 0
            for name, values in {"mean": mean, "std": np.sqrt(variance), "min": minimum, "max": maximum}.items():
                output[f"row::robust_{name}"] = _finite_float(values)

        for left, right, operation in self.pairwise_specs_:
            a, b = numerical[left], numerical[right]
            with np.errstate(all="ignore"):
                if operation == "ratio":
                    value = np.divide(a, b, out=np.full_like(a, np.nan), where=np.abs(b) > self.ratio_floors_[right])
                elif operation == "product":
                    value = a * b
                elif operation == "difference":
                    value = a - b
                elif operation == "sum":
                    value = a + b
                elif operation == "min":
                    value = np.minimum(a, b)
                else:
                    value = np.maximum(a, b)
            output[f"{operation}::{len(left)}:{left}::{right}"] = _finite_float(value)

        for column in self.datetime_columns_:
            parsed = pd.to_datetime(frame[column], errors="coerce", utc=True, format="mixed")
            for component in ["year", "month", "day", "dayofweek", "dayofyear", "hour"]:
                output[f"date::{column}::{component}"] = _finite_float(getattr(parsed.dt, component).to_numpy(dtype=float))
            seconds = parsed.astype("int64").to_numpy(dtype=np.float64) / 1.0e9
            seconds[parsed.isna().to_numpy()] = np.nan
            output[f"date::{column}::elapsed_days"] = _finite_float((seconds - self.datetime_origins_[column]) / 86400.0)
        return output, categorical_names

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted_:
            raise RuntimeError("FeatureBuilder must be fitted before transform")
        frame = _canonical_frame(X)
        fitted = getattr(self, "fitted_transforms_", None)
        if fitted is not None:
            missing = set(self.source_columns_) - set(frame.columns)
            if missing:
                raise ValueError(f"Missing fitted transform source columns: {sorted(missing)}")
            frame = fitted.transform(frame[self.source_columns_])
        for column in self.source_columns_:
            if column not in frame:
                frame[column] = np.nan
        output, categorical = self._generate(frame)
        if "__bias__" in self.display_feature_names_ and "__bias__" not in output:
            output["__bias__"] = np.zeros(len(frame), dtype=np.float32)
        result = {}
        for safe_name, display_name in self.feature_name_map_.items():
            values = output[display_name]
            if self.impute_ and display_name not in categorical:
                values = np.asarray(values, dtype=np.float32)
                values = np.where(np.isfinite(values), values, self.output_medians_[display_name]).astype(np.float32)
            result[safe_name] = values
        return pd.DataFrame(result, index=pd.RangeIndex(len(frame)))

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X).transform(X)

    def metadata(self) -> dict:
        result = {
            "n_input_features": len(self.input_columns_),
            "n_output_features": len(self.output_feature_names_),
            "n_categorical_features": len(self.categorical_indices_),
            "dropped_columns": self.dropped_columns_,
            "dropped_generated_columns": list(getattr(self, "dropped_generated_columns_", [])),
            "log_columns": self.log_columns_,
            "category_interactions": [list(p) for p in self.category_pairs_],
            "numeric_interactions": [list(p) for p in self.pairwise_specs_],
            "category_cardinalities": {c: len(s.vocabulary) for c, s in self.category_states_.items()},
        }
        fitted = getattr(self, "fitted_transforms_", None)
        if fitted is not None:
            result["fitted_transforms"] = fitted.metadata()
            result["fitted_transforms"]["retained_output_columns"] = [
                c for c in fitted.output_columns_ if c in self.display_feature_names_]
            result["fitted_transforms"]["dropped_output_columns"] = [
                c for c in fitted.output_columns_ if c not in self.display_feature_names_]
            result["fitted_transforms"]["pipeline_order"] = "source_selection_then_fitted_transforms_then_standard_builder"
        return result
