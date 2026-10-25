"""Bounded, feature-only distribution inspection for an ML research agent.

Bins, categorical reference levels and correlations use fit-training rows only.
Validation and unlabelled test features are compared to that frozen reference.
No labels, predictions, row identifiers or individual examples are accepted.
This is descriptive evidence, never an estimate of model quality or causality.
"""
from __future__ import annotations

import hashlib
import copy
import json
import math
import warnings

import numpy as np
import pandas as pd


_QUANTILES = (0., .05, .25, .5, .75, .95, 1.)


def _number(value):
    value = float(value)
    return float(f"{value:.7g}") if math.isfinite(value) else None


def _sample(frame, maximum, seed):
    if len(frame) <= maximum:
        return frame
    chosen = np.random.default_rng(seed).choice(len(frame), maximum, replace=False)
    return frame.iloc[np.sort(chosen)]


def _numeric(series):
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _quantile(values, levels):
    scale = max(float(np.max(np.abs(values))), 1.)
    return np.quantile(values / scale, levels) * scale


def _numeric_report(series_by_split):
    arrays = {name: _numeric(series) for name, series in series_by_split.items()}
    finite = {name: values[np.isfinite(values)] for name, values in arrays.items()}
    reference = finite["train"]
    edges = np.unique(_quantile(reference, np.linspace(0., 1., 9)))[1:-1] if len(reference) else np.array([])
    result = {"kind": "numeric", "quantile_levels": list(_QUANTILES),
              "bin_edges": [_number(x) for x in edges],
              "bin_convention": "(-inf,e0),[e0,e1),...,[last,+inf); finite values only",
              "edges_fit_on": "sampled_fit_training_features", "splits": {}, "shift": {}}
    counts_by_split = {}
    for name, values in arrays.items():
        clean = finite[name]
        counts = np.bincount(np.searchsorted(edges, clean, side="right"), minlength=len(edges) + 1)
        counts_by_split[name] = counts
        with warnings.catch_warnings(), np.errstate(over="ignore", invalid="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            scale = max(float(np.max(np.abs(clean))), 1.) if len(clean) else 1.
            mean = _number(np.mean(clean / scale) * scale) if len(clean) else None
            std = _number(np.std(clean / scale) * scale) if len(clean) else None
        result["splits"][name] = {
            "rows": len(values), "finite": len(clean),
            "missing": int(pd.isna(series_by_split[name]).sum()),
            "nonfinite_nonmissing": int((~np.isfinite(values)).sum() - pd.isna(series_by_split[name]).sum()),
            "quantiles": [_number(x) for x in _quantile(clean, _QUANTILES)] if len(clean) else None,
            "mean": mean, "std": std, "zero_fraction": _number(np.mean(clean == 0)) if len(clean) else None,
            "negative_fraction": _number(np.mean(clean < 0)) if len(clean) else None,
            "bin_counts": counts.tolist(),
        }
        if name != "train":
            shift = {"available": bool(len(reference) and len(clean)), "labels_used": False}
            if shift["available"]:
                # No p-value: adaptive inspection and dependent/grouped rows do
                # not satisfy a universal independent-samples testing claim.
                points = np.union1d(reference, clean)
                first = np.searchsorted(np.sort(reference), points, side="right") / len(reference)
                second = np.searchsorted(np.sort(clean), points, side="right") / len(clean)
                statistic = np.max(np.abs(first - second))
                a, b = counts_by_split["train"] / len(reference), counts / len(clean)
                shift.update(ks_statistic=_number(statistic),
                    histogram_total_variation=_number(.5 * np.abs(a - b).sum()),
                    outside_sampled_train_range_fraction=_number(np.mean((clean < reference.min()) | (clean > reference.max()))))
            result["shift"][name] = shift
    return result


def _category(series):
    # Distinguish missing from a literal value such as '<missing>'.
    return ("value:" + series.astype("string")).fillna("missing:")


def _display_category(value):
    if value == "missing:":
        return {"missing": True}
    raw = value[len("value:"):]
    return {"value": raw[:64], "truncated": len(raw) > 64,
            **({"sha256": hashlib.sha256(raw.encode()).hexdigest()} if len(raw) > 64 else {})}


def _categorical_report(series_by_split):
    values = {name: _category(series) for name, series in series_by_split.items()}
    reference_counts = values["train"].value_counts()
    ranked = sorted(reference_counts.items(), key=lambda item: (-item[1], item[0]))
    levels = [name for name, _ in ranked[:6]]
    vocabulary = set(reference_counts.index)
    result = {"kind": "categorical", "reference_levels": [_display_category(x) for x in levels],
              "level_reference": "sampled_fit_training_features", "splits": {}, "shift": {}}
    normalized = {}
    for name, column in values.items():
        counts = column.value_counts()
        bins = [int(counts.get(level, 0)) for level in levels]
        bins.append(len(column) - sum(bins))
        normalized[name] = np.asarray(bins, dtype=float) / max(1, len(column))
        result["splits"][name] = {"rows": len(column), "missing": int(series_by_split[name].isna().sum()),
            "unique_in_sample": int(len(counts)), "level_counts_then_other": bins}
        if name != "train":
            result["shift"][name] = {"available": bool(len(values["train"]) and len(column)),
                "unseen_in_sampled_train_fraction": _number((~column.isin(vocabulary)).mean()) if len(column) else None,
                "top_levels_total_variation": _number(.5 * np.abs(normalized["train"] - normalized[name]).sum()),
                "labels_used": False}
    return result


def _text_report(series_by_split):
    texts = {name: series.astype("string").fillna("") for name, series in series_by_split.items()}
    # Length uses the entire string; token/pattern work is bounded per row.
    bounded = {name: text.str.slice(0, 4096) for name, text in texts.items()}
    characters = {name: text.str.len().astype(float) for name, text in texts.items()}
    words = {name: text.str.count(r"\S+").astype(float) for name, text in bounded.items()}
    return {"kind": "text", "raw_text_returned": False, "token_char_cap": 4096,
        "missing": {name: int(series.isna().sum()) for name, series in series_by_split.items()},
        "empty_or_whitespace_fraction": {name: _number(text.str.strip().eq("").mean()) if len(text) else None for name, text in texts.items()},
        "token_work_truncated_rows": {name: int((length > 4096).sum()) for name, length in characters.items()},
        "characters": _numeric_report(characters), "whitespace_words": _numeric_report(words)}


def inspect_distributions(X_train, X_valid, X_test, columns, *, text_columns=(), seed=2026, max_rows=4096):
    """Return small reproducible histograms for one to three requested features.

Sampling is deterministic per split; novelty/range statements explicitly refer
to the sample, not the full training population. Column names must already be
in the model's feature frame, which excludes target, ID and declared groups.
The caller owns those exclusions; this function has no task or label argument.
"""
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or not 32 <= max_rows <= 10000:
        raise ValueError("max_rows must be an integer between 32 and 10000")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if (not isinstance(columns, list) or not 1 <= len(columns) <= 3
            or any(not isinstance(c, str) or not 1 <= len(c) <= 240 for c in columns)
            or len(set(columns)) != len(columns)):
        raise ValueError("Request one to three distinct feature names")
    inputs = {"train": X_train, "validation": X_valid, "test": X_test}
    for name, frame in inputs.items():
        if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
            raise ValueError("Each split must be a DataFrame with unique column names")
        if any(column not in frame for column in columns):
            raise ValueError("Requested features must exist in all splits")
    sampled = {name: _sample(frame.loc[:, columns], max_rows, seed + index)
               for index, (name, frame) in enumerate(inputs.items())}
    declared_text = set(text_columns) | set(X_train.attrs.get("text_columns", []))
    result = {"available": True, "scope": "feature_only_fit_train_vs_validation_and_unlabelled_test",
        "labels_used": False, "quality_estimated": False, "seed": seed, "max_sample_rows": max_rows,
        "sampling": "independent deterministic uniform row samples; dependent rows are not independent evidence",
        "rows": {name: {"total": len(inputs[name]), "sampled": len(frame)} for name, frame in sampled.items()},
        "features": [], "training_correlations": [],
        "limitations": "Bins/levels use sampled training features only. Sample novelty can exceed full-data novelty. Shift does not establish target shift, leakage, or predictive usefulness; validate transformations with locked recipes."}
    numeric_columns = []
    for column in columns:
        series = {name: frame[column] for name, frame in sampled.items()}
        if column in declared_text:
            report = _text_report(series)
        elif pd.api.types.is_numeric_dtype(X_train[column]) and not pd.api.types.is_bool_dtype(X_train[column]):
            report = _numeric_report(series)
            numeric_columns.append(column)
        else:
            report = _categorical_report(series)
        result["features"].append({"feature": column, **report})
    for i, left in enumerate(numeric_columns):
        for right in numeric_columns[i + 1:]:
            a, b = _numeric(sampled["train"][left]), _numeric(sampled["train"][right])
            valid = np.isfinite(a) & np.isfinite(b)
            correlation = None
            if valid.sum() >= 3 and np.unique(a[valid]).size > 1 and np.unique(b[valid]).size > 1:
                correlation = _number(pd.Series(a[valid]).corr(pd.Series(b[valid]), method="spearman"))
            result["training_correlations"].append({"left": left, "right": right,
                "paired_rows": int(valid.sum()), "spearman": correlation, "labels_used": False})
    return result


def compact_inspection(report, maximum=4200):
    """Deliver exact observed numbers, with explicit omissions when bounded.

    The full report remains saved by the caller. A compact result is not an
    exact full report and cannot silently imply that omitted features were read.
    """
    if not isinstance(maximum, int) or isinstance(maximum, bool) or maximum < 1000:
        raise ValueError("Inspection delivery budget must be at least 1000 characters")
    value = copy.deepcopy(report)
    size = lambda: len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))
    if size() <= maximum:
        return value
    value["details_truncated"] = True
    value["full_report_sha256"] = hashlib.sha256(json.dumps(report, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    value.pop("limitations", None)
    value.pop("sampling", None)
    value.pop("training_correlations", None)
    if value.get("kind") == "error_inspection":
        total = len(value.get("slices", []))
        while size() > maximum and value.get("slices"):
            value["slices"].pop()
            value["omitted_slices"] = total - len(value["slices"])
        if size() <= maximum:
            return value
    for feature in value.get("features", []):
        objects = [feature] if feature.get("kind") == "numeric" else [
            feature[key] for key in ("characters", "whitespace_words") if key in feature]
        for numeric in objects:
            numeric.pop("bin_convention", None)
            for split in numeric.get("splits", {}).values():
                split.pop("mean", None)
                split.pop("std", None)
                split.pop("zero_fraction", None)
                split.pop("negative_fraction", None)
        if size() <= maximum:
            return value
    omitted = []
    while size() > maximum and len(value.get("features", [])) > 1:
        omitted.insert(0, value["features"].pop()["feature"])
        value["omitted_features"] = omitted
    if size() > maximum:
        for feature in value.get("features", []):
            if "whitespace_words" in feature:
                feature.pop("whitespace_words")
                feature["omitted_statistics"] = ["whitespace_words"]
            objects = [feature] if feature.get("kind") == "numeric" else [
                feature[key] for key in ("characters",) if key in feature]
            for numeric in objects:
                numeric.pop("bin_edges", None)
                for split in numeric.get("splits", {}).values():
                    split.pop("bin_counts", None)
                numeric["histogram_omitted"] = True
    if size() > maximum:
        # Do not cut a JSON object or invent a rounded/reconstructed observation.
        value = {"available": False, "reason": "Exact requested inspection cannot fit this context budget",
            "details_truncated": True, "labels_used": report.get("labels_used", False), "quality_estimated": False,
            "full_report_sha256": value["full_report_sha256"],
            "requested_features": [r["feature"] for r in report.get("features", [])],
            "instruction": "Request one feature at a time; full numerical report is saved in the run journal."}
        if size() > maximum:
            value.pop("requested_features", None)
            value["requested_feature_count"] = len(report.get("features", []))
    return value
