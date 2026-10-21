"""Small data-derived hypotheses. No public-task column names are encoded."""
from __future__ import annotations

import copy
import numpy as np
import pandas as pd


def temporal_history_hypotheses(task, split_info: dict, drafts: list[dict]) -> tuple[list[dict], dict]:
    """Discover repeated entity-like keys from feature statistics alone.

    This operation does not inspect y. Supervised historical aggregation is
    fitted later on the training portion, with strict past-only time semantics.
    """
    if task.task_type != "regression" or not split_info.get("kind", "").startswith("temporal"):
        return [], {"eligible": False}
    time_column = split_info.get("details", {}).get("column")
    if time_column not in task.X.columns:
        return [], {"eligible": False, "reason": "no_explicit_time_column"}
    X = task.X
    n = len(X)
    categorical = [c for c in X if c != time_column and
                   (isinstance(X[c].dtype, pd.CategoricalDtype) or X[c].dtype == "object") and 2 <= X[c].nunique() <= 256]
    categorical = sorted(categorical, key=lambda c: (X[c].nunique(), str(c)))[:3]
    anchors = []
    for column in X.select_dtypes(include="number"):
        if column == time_column:
            continue
        distinct = X[column].nunique(dropna=True)
        if not (max(30, .01 * n) < distinct < .8 * n):
            continue
        keys = [column] + categorical
        if len(keys) < 2:
            continue
        summary = X.groupby(keys, observed=True, dropna=False)[time_column].agg(["nunique", "size"])
        repeated = summary["nunique"] >= 2
        share = float(summary.loc[repeated, "size"].sum() / max(n, 1))
        collision = float((summary["size"] / summary["nunique"].clip(lower=1)).median())
        if share >= .1 and collision <= 5:
            anchors.append((share / max(collision, 1.), keys, share, collision))
    anchors.sort(key=lambda row: -row[0])
    if not anchors:
        return [], {"eligible": False, "reason": "no_repeated_entity_like_key"}
    keys = [row[1] for row in anchors[:2]]
    recipes = []
    for family in ("lightgbm", "catboost"):
        base = next((c for c in drafts if c["family"] == family), None)
        if base is None:
            continue
        c = copy.deepcopy(base)
        c["features"]["temporal_history"] = {"time_column": time_column, "keys": keys, "smoothing": 2.}
        c.update(hypothesis="Repeated entities span multiple periods: test strictly past-only target history while excluding the query period",
                 changed_component="temporal_history", parent_id=None)
        recipes.append(c)
    return recipes, {"eligible": True, "time_column": time_column, "keys": keys,
                     "feature_only_evidence": [{"keys": k, "repeated_row_fraction": share, "median_rows_per_period": collision}
                                               for _, k, share, collision in anchors[:2]]}

