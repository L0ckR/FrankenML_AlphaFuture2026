"""Bounded planner context without silently changing measured recipes."""
from __future__ import annotations

import copy
import hashlib
import json
import math


RECIPE_KEYS = {"family", "params", "features", "target_transform", "class_weight_power",
               "max_class_weight", "feature_code", "feature_code_sha256", "feature_request"}


def size(value):
    return len(json.dumps(value, ensure_ascii=False, default=str))


def resolve_recipe_override(proposal: dict, records: list[dict]) -> dict:
    """Copy a successful measured recipe; null is a value, $delete removes a key."""
    if not isinstance(proposal, dict):
        raise ValueError("Candidate must be a JSON object")
    if "overrides" not in proposal:
        return copy.deepcopy(proposal)
    parent_id = proposal.get("parent_id")
    parent = next((r for r in reversed(records) if r.get("trial_id") == parent_id), None)
    if not isinstance(parent_id, str) or parent is None or parent.get("status") != "ok":
        raise ValueError("Recipe overrides require a successful observed parent_id")
    recipe = parent.get("candidate")
    if not isinstance(recipe, dict) or not recipe.get("family"):
        raise ValueError("Observed parent has no executable recipe")
    overrides = proposal["overrides"]
    if not isinstance(overrides, dict) or set(overrides) - (RECIPE_KEYS - {"family"}):
        raise ValueError("Overrides contain unsupported keys; family cannot change")
    if proposal.get("family", recipe["family"]) != recipe["family"]:
        raise ValueError("Recipe overrides cannot change family")
    if "feature_code" in overrides and overrides["feature_code"] != {"$delete": True}:
        raise ValueError("Override feature_code only with $delete; use the feature coder for new code")
    mixed = (RECIPE_KEYS - {"family"}) & set(proposal)
    if mixed:
        raise ValueError("Put recipe changes inside overrides, not beside it")

    def merge(base, patch, depth=0):
        if depth > 12:
            raise ValueError("Recipe override nesting exceeds the supported depth")
        result = copy.deepcopy(base) if isinstance(base, dict) else {}
        for key, value in patch.items():
            if value == {"$delete": True}:
                result.pop(key, None)
            elif isinstance(value, dict):
                if "$delete" in value:
                    raise ValueError("Deletion must be exactly {\"$delete\": true}")
                result[key] = merge(result.get(key), value, depth + 1)
            else:
                result[key] = copy.deepcopy(value)
        return result

    result = merge({k: v for k, v in recipe.items() if k in RECIPE_KEYS}, overrides)
    for key in ("hypothesis", "reference_ids", "evidence_claims", "changed_component"):
        if key in proposal:
            result[key] = copy.deepcopy(proposal[key])
    result["parent_id"] = parent_id
    return result


def measured_recipe(record):
    """Prefer the worker-normalized configuration, retaining code by exact hash."""
    candidate = record.get("candidate") or {}
    effective = record.get("effective_config")
    source = effective if isinstance(effective, dict) and effective.get("family") else candidate
    recipe = {k: copy.deepcopy(v) for k, v in source.items() if k in RECIPE_KEYS and k != "feature_code"}
    code = candidate.get("feature_code")
    if isinstance(code, str) and code:
        recipe["feature_code_sha256"] = hashlib.sha256(code.encode()).hexdigest()
        recipe.pop("feature_request", None)
    elif candidate.get("feature_code_sha256"):
        recipe["feature_code_sha256"] = candidate["feature_code_sha256"]
    elif candidate.get("feature_request"):
        recipe["feature_request"] = copy.deepcopy(candidate["feature_request"])
    if candidate.get("parent_id"):
        recipe["parent_id"] = candidate["parent_id"]
    return recipe


def _small(value, depth=0):
    if depth > 6:
        return None
    if isinstance(value, dict):
        return {str(k)[:160]: _small(v, depth + 1) for k, v in list(value.items())[:32]}
    if isinstance(value, (list, tuple)):
        return [_small(v, depth + 1) for v in value[:8]]
    if isinstance(value, str):
        return value[:240]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return copy.deepcopy(value)


def compact_diagnostics(diagnostics, narrow=False):
    """Keep decision-relevant task diagnoses, even under context pressure."""
    if not isinstance(diagnostics, dict):
        return {}
    result = {k: _small(diagnostics[k]) for k in (
        "metric", "direction", "n_rows", "scope", "score", "macro_f1", "accuracy",
        "balanced_accuracy", "weighted_f1", "rmse", "mae", "r2") if k in diagnostics}
    count = 2 if narrow else 4
    classes = diagnostics.get("weakest_classes", diagnostics.get("per_class"))
    if isinstance(classes, list):
        valid = [r for r in classes if isinstance(r, dict)]
        valid.sort(key=lambda r: r.get("f1", 1.) if isinstance(r.get("f1", 1.), (int, float)) else 1.)
        result["weakest_classes"] = [{k: _small(r[k]) for k in (
            "class_index", "class_label", "support", "predicted_count", "precision", "recall", "f1") if k in r}
            for r in valid[:count]]
    for key in ("largest_confusions", "residual_by_target_decile"):
        if isinstance(diagnostics.get(key), list):
            result[key] = _small(diagnostics[key][:count])
    for key in ("feature_error_slices", "query_error_summary", "paired_queries", "anomaly", "validation_audit"):
        detail = diagnostics.get(key)
        if not isinstance(detail, dict):
            continue
        result[key] = _small(detail)
        for field, limit in (("slices", count), ("folds", 2), ("by_query_size", 3),
                             ("top_score_feature_contrasts", 2)):
            if isinstance(detail.get(field), list):
                result[key][field] = _small(detail[field][:limit])
        # Long repeated prose is less useful than the measured direction/support.
        result[key].pop("limitations", None)
        if narrow:
            result[key].pop("interpretation", None)
    return result


def decision_record(record, narrow=False):
    result = {k: copy.deepcopy(record[k]) for k in (
        "trial_id", "status", "origin", "score", "utility", "best_iteration") if k in record}
    recipe = measured_recipe(record)
    if recipe:
        result["candidate"] = recipe
        result["recipe_complete"] = True
    elif record.get("recipe_missing"):
        result["candidate"] = None
        result["recipe_missing"] = copy.deepcopy(record["recipe_missing"])
        result["recipe_complete"] = False
    if record.get("failure"):
        result["failure"] = _small(record["failure"])
    if record.get("error"):
        result["error"] = str(record["error"])[-240:]
    diagnostics = compact_diagnostics(record.get("diagnostics"), narrow=narrow)
    if diagnostics:
        result["diagnostics"] = diagnostics
    if record.get("effective_parent_diff"):
        diff = record["effective_parent_diff"]
        result["effective_parent_diff"] = {k: copy.deepcopy(diff[k]) for k in (
            "semantic_change", "candidate_fingerprint", "parent_fingerprint") if k in diff}
        result["effective_parent_diff"]["changes"] = [
            {"path": c.get("path")} for c in diff.get("changes", [])[:24]]
    return result


def omit_recipe(record, reason="recipe_exceeds_context_budget"):
    """Explicit omission with a usable exact-parent override, never a partial recipe."""
    recipe = record.pop("candidate", None)
    if not recipe:
        return
    record["candidate"] = None
    record["recipe_complete"] = False
    record["recipe_missing"] = {"reason": reason, "trial_id": record.get("trial_id"),
        "sha256": hashlib.sha256(json.dumps(recipe, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest(),
        "instruction": "Use parent_id plus overrides; the executor copies the complete observed recipe. Do not reconstruct defaults."}
    if record.get("status") == "ok":
        record["recipe_missing"]["use_exact_parent_override"] = {"parent_id": record.get("trial_id"), "overrides": {}}
    else:
        record["recipe_missing"]["instruction"] = "Recipe omitted; this unsuccessful trial cannot be an override parent."


def minimal_diagnostics(diagnostics):
    """Last-resort task evidence; numbers and uncertainty flags stay intact."""
    detail = compact_diagnostics(diagnostics, narrow=True)
    result = {k: v for k, v in detail.items() if isinstance(v, (int, float, bool)) or k in {"metric", "direction", "scope"}}
    row_keys = {
        "weakest_classes": ("class_index", "class_label", "support", "predicted_count", "precision", "recall", "f1"),
        "largest_confusions": ("true_class_index", "predicted_class_index", "count"),
        "residual_by_target_decile": ("decile", "count", "mae", "rmse", "mean_residual"),
        "slices": ("feature", "kind", "slice", "count", "mean_loss", "loss_ratio"),
        "top_score_feature_contrasts": ("feature", "median_shift", "standardized_mean_difference"),
    }
    for key in ("weakest_classes", "largest_confusions", "residual_by_target_decile"):
        if key in detail:
            result[key] = [{k: row[k] for k in row_keys[key] if k in row} for row in detail[key][:1] if isinstance(row, dict)]
    fields = {
        "feature_error_slices": ("available", "scope", "baseline_loss", "metric", "slices"),
        "query_error_summary": ("available", "queries", "mean_ndcg", "zero_relevance_queries", "worst_quartile_ndcg"),
        "paired_queries": ("available", "queries", "mean_delta", "standard_error", "descriptive_interval", "informative_queries"),
        "anomaly": ("labels_used", "external_quality_observable", "nondegenerate", "perturbation_probe", "top_score_feature_contrasts"),
        "validation_audit": ("available", "scope", "paired_folds", "mean_utility_gain", "min_utility_gain", "stability", "statistical_significance_established", "folds"),
    }
    for key, keys in fields.items():
        if key not in detail:
            continue
        result[key] = {k: detail[key][k] for k in keys if k in detail[key]}
        for name in ("slices", "top_score_feature_contrasts"):
            if name in result[key]:
                result[key][name] = [{k: row[k] for k in row_keys[name] if k in row} for row in result[key][name][:1] if isinstance(row, dict)]
        if "perturbation_probe" in result[key]:
            probe = result[key]["perturbation_probe"]
            result[key]["perturbation_probe"] = {k: probe[k] for k in ("available", "finite", "rank_correlation", "rows", "labels_used") if k in probe}
        if "folds" in result[key]:
            result[key]["folds"] = [{k: row[k] for k in ("fold_id", "candidate_status", "parent_status", "candidate_score", "parent_score", "utility_gain") if k in row}
                                      for row in result[key]["folds"][:2]] if isinstance(result[key]["folds"], list) else []
    return result


def compact_tool_result(result, maximum=3200):
    value = {k: _small(result[k]) for k in (
        "trial_id", "tool", "action", "status", "score", "utility", "scope", "error", "reason",
        "cached_from", "new_training_performed", "retrieved_trial_id", "per_fit_time_cap_seconds") if k in result}
    for key in ("experiment", "parent"):
        if isinstance(result.get(key), dict):
            value[key] = decision_record(result[key])
    if isinstance(result.get("diagnostics"), dict):
        value["diagnostics"] = compact_diagnostics(result["diagnostics"])
    if size(value) > maximum:
        value.pop("parent", None)
    if size(value) > maximum:
        for key in ("experiment",):
            if key in value:
                value[key] = decision_record(value[key], narrow=True)
        if "diagnostics" in value:
            value["diagnostics"] = compact_diagnostics(value["diagnostics"], narrow=True)
        for key in ("reason", "error", "scope"):
            value.pop(key, None)
    if size(value) > maximum and "experiment" in value:
        omit_recipe(value["experiment"])
    if size(value) > maximum:
        # Pathological long labels/prose must not defeat the bound. Preserve
        # scalar fold outcomes or at least one supported class/query diagnosis.
        for target in (value, value.get("experiment", {})):
            d = target.get("diagnostics", {})
            for key in list(d):
                if size(value) <= maximum:
                    break
                if key not in {"weakest_classes", "paired_queries", "validation_audit", "anomaly", "feature_error_slices"}:
                    d.pop(key)
            for key in ("weakest_classes",):
                if size(value) > maximum and isinstance(d.get(key), list):
                    d[key] = d[key][:1]
        value["details_truncated"] = True
    if size(value) > maximum:
        value.pop("action", None)
        for target in (value, value.get("experiment", {})):
            target.pop("effective_parent_diff", None)
            if "diagnostics" in target:
                target["diagnostics"] = minimal_diagnostics(target["diagnostics"])
    if size(value) > maximum:
        # Keep only the requested record, diagnosis and explicit recipe state.
        value = {k: v for k, v in value.items() if k in {
            "trial_id", "tool", "status", "score", "utility", "retrieved_trial_id", "experiment", "diagnostics"}}
        value["details_truncated"] = True
    return value


def bound_payload(payload, maximum, make_facts):
    """Trim context by usefulness; recipes are exact or explicitly unavailable."""
    cap = maximum - 1200
    over = lambda: size(payload) > cap
    if over():
        payload["context_truncated"] = True
        for key in ("dictionary", "feature_sample_records"):
            payload["profile"].pop(key, None)
        for card in payload["research_skills"]:
            card["procedure"] = card.get("procedure", [])[:2]
    if over():
        payload["evidence"] = [decision_record(r, narrow=True) for r in payload["evidence"]]
        ledger = payload["experiment_ledger"]
        ledger["adverse_parent_comparisons"] = ledger.get("adverse_parent_comparisons", [])[-2:]
        ledger["failed_trials"] = ledger.get("failed_trials", [])[-2:]
        ledger["best_by_family"] = ledger.get("best_by_family", [])[:4]
    if over():
        payload["research_skills"] = [{k: c[k] for k in ("id", "sha256", "tools") if k in c}
                                      for c in payload["research_skills"]]
        payload["profile"] = {"schema": [{k: row[k] for k in ("name", "dtype", "role", "unit") if k in row}
                                         for row in payload["profile"].get("schema", [])[:20]]}
        payload["task"] = {k: payload["task"][k] for k in ("task_type", "metric", "research_contract") if k in payload["task"]}
        payload["budget"] = {k: v for k, v in payload["budget"].items() if isinstance(v, (int, float, bool, type(None)))}
        payload["recent_proposal_rejections"] = []
    while over() and len(payload["research_results"]) > 1:
        omitted = payload["research_results"].pop(0)
        payload.setdefault("research_results_omitted", []).append({
            "trial_id": omitted.get("trial_id"), "tool": omitted.get("tool"),
            "retrieved_trial_id": omitted.get("retrieved_trial_id"),
            "reason": "older_result_exceeds_context_budget"})
    # Prefer the latest retrieved recipe and a recent measured parent/child to
    # older queue metadata; retain the first parent's diagnosis for feedback.
    while over() and len(payload["evidence"]) > 2:
        remove = next((i for i, row in enumerate(payload["evidence"])
                       if row.get("trial_id") not in payload["parent_ids"]), 1)
        payload["evidence"].pop(remove)
    if over():
        payload["profile"] = {"schema": payload["profile"].get("schema", [])[:5]}
        payload["experiment_ledger"] = {k: v for k, v in payload["experiment_ledger"].items()
                                          if isinstance(v, (int, float, bool, type(None)))}
        payload["parent_comparisons"] = payload["parent_comparisons"][-2:]
    if over():
        for r in payload["evidence"]:
            r.pop("effective_parent_diff", None)
        payload["research_skills"] = []
        payload["profile"] = {"schema": []}
        payload["parent_comparisons"] = [{k: c[k] for k in ("parent_id", "child_id", "parent_score", "child_score", "utility_delta", "changed_components", "outcome") if k in c}
                                         for c in payload["parent_comparisons"]]
    if over():
        for r in payload["evidence"]:
            omit_recipe(r)
            if not over():
                break
    if over():
        payload["request"] = "Choose one affordable experiment or research action. Copy the exact parent through parent_id and overrides if its recipe is omitted. Cite observed facts; respect llm_budget."
        payload["task"] = {k: payload["task"][k] for k in ("task_type", "metric", "research_contract") if k in payload["task"]}
        for r in payload["evidence"]:
            if "diagnostics" in r:
                r["diagnostics"] = minimal_diagnostics(r["diagnostics"])
        for r in payload["research_results"]:
            for target in (r, r.get("experiment", {})):
                if "diagnostics" in target:
                    target["diagnostics"] = minimal_diagnostics(target["diagnostics"])
                target.pop("effective_parent_diff", None)
            r.pop("action", None)
    if over():
        for r in payload["research_results"]:
            if isinstance(r.get("experiment"), dict):
                omit_recipe(r["experiment"])
    visible = {r.get("trial_id") for r in payload["evidence"]}
    payload["parent_ids"] = [t for t in payload["parent_ids"] if t in visible]
    payload["recent_ids"] = [t for t in payload["recent_ids"] if t in visible]
    ledger = payload["experiment_ledger"]
    for kind, total, rows in (("adverse_comparisons", "adverse_comparisons_total", "adverse_parent_comparisons"),
                             ("failures", "failures_total", "failed_trials"), ("family_bests", "family_count", "best_by_family")):
        ledger["omitted_" + kind] = ledger.get(total, 0) - len(ledger.get(rows, []))
    payload["observed_facts"] = make_facts(payload)
    while size(payload) > maximum and payload["observed_facts"]:
        payload["observed_facts"].pop()
    return payload
