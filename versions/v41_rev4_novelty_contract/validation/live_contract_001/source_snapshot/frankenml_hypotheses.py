"""Small data-derived hypotheses. No public-task column names are encoded."""
from __future__ import annotations

import copy
import numpy as np
import pandas as pd


def conditional_domain_hypothesis(base: dict) -> dict:
    """An optional model tested by the ordinary unweighted validation metric."""
    candidate = copy.deepcopy(base)
    candidate.setdefault("features", {})["domain_weighting"] = "conditional"
    candidate.update(changed_component="domain_weighting", parent_id=None,
                     hypothesis="Test bounded source-versus-unlabeled-target importance weights; preserve each training class mass and select by the original validation metric")
    return candidate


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
    refinements = []
    for original in keys:
        if len(original) >= 5:
            continue
        grouped = X.groupby(original, observed=True, dropna=False)
        periods = grouped[time_column].nunique()
        repeated_groups = periods.index[periods >= 2]
        if len(repeated_groups) < 30:
            continue
        options = []
        for column in X.select_dtypes(include="number"):
            if column == time_column or column in original or X[column].nunique() < 20:
                continue
            # A genuine entity attribute tends to stay constant across periods.
            # Stable numeric codes with almost no variation cannot qualify.
            stable = float((grouped[column].nunique(dropna=False).reindex(repeated_groups) <= 1).mean())
            if stable >= .85:
                options.append((stable, str(column)))
        if options:
            options.sort(key=lambda row: (-row[0], row[1]))
            stable, column = options[0]
            refinements.append({"keys": original + [column], "added_column": column,
                                "stable_repeated_group_fraction": stable})
    refined_keys = [item["keys"] for item in refinements[:2]]
    recipes = []
    variants = [(keys, "", "temporal_history")]
    if refined_keys:
        variants.append((refined_keys, "", "refined_temporal_history"))
    if task.metric in {"rmse", "mae"}:
        variants.append((refined_keys or keys, "last_mean", "historical_residual"))
    for variant_keys, baseline, component in variants:
        for family in ("lightgbm", "catboost"):
            base = next((c for c in drafts if c["family"] == family), None)
            if base is None:
                continue
            c = copy.deepcopy(base)
            config = {"time_column": time_column, "keys": variant_keys, "smoothing": 2.}
            if baseline:
                config["residual_baseline"] = baseline
                c["target_transform"] = "none"
            c["features"]["temporal_history"] = config
            hypothesis = "Repeated entities span multiple periods: test strictly past-only target history while excluding the query period"
            if component == "refined_temporal_history":
                hypothesis += "; refine entity identity with an attribute stable across observed periods"
            elif baseline:
                hypothesis += "; learn a residual correction to the latest known entity target"
            c.update(hypothesis=hypothesis, changed_component=component, parent_id=None,
                     history_parent_binding={"policy": "completed_bootstrap_same_family_v39",
                                             "status": "pending_bootstrap"})
            recipes.append(c)
    if task.metric == "rmse":
        base = next((c for c in recipes if c["family"] == "lightgbm"
                     and c.get("features", {}).get("temporal_history", {}).get("residual_baseline")), None)
        if base is not None:
            robust = copy.deepcopy(base)
            robust["params"]["residual_loss"] = "fair"
            robust.update(changed_component="historical_residual_loss",
                          hypothesis="Test Fair loss for historical residuals, with scale learned only from training residual MAD; select by raw RMSE")
            recipes.append(robust)
    return recipes, {"eligible": True, "time_column": time_column, "keys": keys,
                     "parent_binding": "completed_bootstrap_same_family_v39",
                     "refinements": refinements, "residual_candidates": task.metric in {"rmse", "mae"},
                     "feature_only_evidence": [{"keys": k, "repeated_row_fraction": share, "median_rows_per_period": collision}
                                               for _, k, share, collision in anchors[:2]]}


def materialize_history_template(template: dict, parent: dict) -> dict:
    """Apply just the declared history/loss intervention to a measured recipe.

    Parent eligibility and timing are owned by ExperimentGraph. In particular,
    a residual template must not silently change a log-target parent's loss.
    Execution metadata, measured best_iteration and LLM claims are not recipes.
    """
    from frankenml_candidates import ENSEMBLE_RECIPE_KEYS
    recipe = parent["candidate"]
    history = copy.deepcopy(template["features"]["temporal_history"])
    if history.get("residual_baseline", "none") not in (None, "", "none"):
        if recipe.get("target_transform", "none") != "none":
            raise ValueError("History residual requires a compatible raw-target parent")
    if recipe["family"] != template["family"]:
        raise ValueError("History parent must have the same model family")
    candidate = {key: copy.deepcopy(value) for key, value in recipe.items()
                 if key in ENSEMBLE_RECIPE_KEYS}
    candidate.setdefault("features", {})["temporal_history"] = history
    if template.get("changed_component") == "historical_residual_loss":
        candidate.setdefault("params", {})["residual_loss"] = template["params"]["residual_loss"]
    candidate.update(origin="builtin", parent_origin="builtin", parent_id=parent["trial_id"],
                     reference_ids=[], changed_component=template["changed_component"],
                     hypothesis=template["hypothesis"],
                     history_parent_binding={"policy": "completed_bootstrap_same_family_v39",
                                             "status": "materialized",
                                             "parent_trial_id": parent["trial_id"],
                                             "parent_primary_utility": float(parent["utility"])})
    return candidate
