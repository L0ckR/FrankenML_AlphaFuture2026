"""Shared-controller interface for the leakage-safe WiDS adaptation.

Heavy fitting is invoked only by the separately queued research controller.
Importing this module does not start studies, network requests, or model fits.
"""
from __future__ import annotations
import copy
import time
from types import SimpleNamespace
import pandas as pd

try:
    from . import wids_adaptation as core
except ImportError:
    import wids_adaptation as core


def initial_candidates():
    result = core.initial_candidates({"temporal_history": True})
    for recipe in result:
        recipe["method_tag"] = "wids_adapted" if recipe["features"]["pca"] else "strong_simple_history"
    return result


def suggest_candidate(trial, family, seed):
    # Controller selects family with separate per-family studies. The seed is
    # carried by its sampler and fit call; no hidden RNG is consumed here.
    result = core.suggest_candidate(trial, {"temporal_history": True}, family=family)
    result["method_tag"] = "adaptive_feature_search"
    return result


def schema_from_training(X_fit, task_metadata=None):
    metadata = task_metadata or {}
    supplied = copy.deepcopy(metadata.get("regression_schema", {}))
    split = metadata.get("split_info", {})
    time_column = supplied.get("time_column") or metadata.get("time_column") or split.get("details", {}).get("column")
    cats = supplied.get("categorical_columns") or [str(c) for c in X_fit if
        isinstance(X_fit[c].dtype, pd.CategoricalDtype) or not pd.api.types.is_numeric_dtype(X_fit[c])]
    schema = dict(categorical_columns=cats,
                  execution_device=metadata.get("execution_device", "cpu"),
                  imputation_limits=copy.deepcopy(metadata.get("imputation_limits", {})))
    if time_column in X_fit:
        schema["time_column"] = time_column
        if supplied.get("temporal_history"):
            schema["temporal_history"] = supplied["temporal_history"]
        else:
            # Reuse the agent's label-free entity discovery to avoid giving the
            # human arm hand-picked task column names or outer-test statistics.
            from frankenml_hypotheses import temporal_history_hypotheses
            candidates, evidence = temporal_history_hypotheses(
                SimpleNamespace(X=X_fit, task_type="regression", metric="rmse"),
                {"kind": "temporal", "details": {"column": time_column}},
                [{"family": "catboost", "params": {}, "features": {}},
                 {"family": "lightgbm", "params": {}, "features": {}}])
            selected = next((c for c in candidates if c.get("changed_component") == "refined_temporal_history"), None)
            if selected is None:
                selected = next(iter(candidates), None)
            if selected:
                schema["temporal_history"] = selected["features"]["temporal_history"]
            schema["history_discovery"] = evidence
    return schema


def fit_predict(X_fit, y_fit, X_stop, y_stop, X_query, *, recipe, n_classes=None,
                seed=20261028, threads=8, max_seconds=600., refit=False, task_metadata=None):
    start = time.monotonic()
    schema = schema_from_training(X_fit, task_metadata)
    result = core.fit_predict(copy.deepcopy(recipe), X_fit, y_fit, X_stop, y_stop, X_query,
                              schema, seed, threads, start + float(max_seconds), refit=refit)
    result["metadata"]["schema"] = schema
    result["metadata"]["method_tag"] = recipe.get("method_tag", "unspecified")
    return dict(valid_pred=result["valid_prediction"], test_pred=result["predictions"],
                best_iteration=result["metadata"]["best_rounds"], metadata=result["metadata"])
