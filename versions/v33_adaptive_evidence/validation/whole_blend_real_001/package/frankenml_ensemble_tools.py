"""Bounded LLM ensemble tools: history resolution and cached diagnostics only.

No estimator is fitted here. A proposed blend/stack becomes one atomic recipe
and follows the ordinary primary, secondary, confirmation and refit lifecycle.
"""
from __future__ import annotations

import copy
import hashlib
import math
import os

from frankenml_candidates import (
    ENSEMBLE_BASE_FAMILIES, ENSEMBLE_RECIPE_KEYS, normalize_ensemble_spec,
    normalize_ensemble_weights,
)

ENSEMBLE_TOOLS = frozenset({"inspect_ensemble", "propose_blend", "propose_stack"})


def _eligible_records(history):
    indexed = {}
    for record in history:
        identifier = record.get("trial_id")
        if not identifier:
            continue
        if identifier in indexed:
            raise ValueError("Ambiguous duplicate history trial ID")
        indexed[identifier] = record
    return indexed


def _member(record):
    from frankenml_decisions import execution_validity_issues
    if (record.get("status") != "ok" or record.get("training_completed") is not True
            or record.get("worker_started") is not True
            or record.get("purpose", "primary_search") != "primary_search"
            or record.get("candidate", {}).get("family") not in ENSEMBLE_BASE_FAMILIES):
        raise ValueError("Ensemble members must be successful ordinary primary supervised models")
    score = record.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        raise ValueError("Ensemble member has no finite measured outcome")
    if execution_validity_issues(record):
        raise ValueError("Ensemble member has invalid execution or leakage evidence")


def validate_ensemble_action(raw: dict, history: list[dict], task_type: str | None = None) -> dict:
    """Validate typed references, never accept LLM-provided execution recipes."""
    if os.environ.get("FRANKEN_LLM_TOOLKIT", "1") == "0":
        raise ValueError("The research toolkit is disabled in this comparison arm")
    if task_type not in {None, "classification", "regression"}:
        raise ValueError("LLM ensembles support classification/regression only")
    if not isinstance(raw, dict) or raw.get("tool") not in ENSEMBLE_TOOLS:
        raise ValueError("Unsupported ensemble tool")
    tool = raw["tool"]
    allowed = {"tool", "member_ids", "reason", "evidence_claims", "evidence_audit"}
    allowed |= {"folds", "meta"} if tool == "propose_stack" else {"weights"}
    if tool == "propose_blend":
        allowed |= {"weight_mode", "folds"}
    if set(raw) - allowed:
        raise ValueError("Unknown or inactive ensemble action fields; recipes must come from history")
    ids = raw.get("member_ids")
    if (not isinstance(ids, list) or not 2 <= len(ids) <= 5
            or any(not isinstance(v, str) or not v or len(v) > 200 for v in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("member_ids must name two to five distinct existing trials")
    indexed = _eligible_records(history)
    for identifier in ids:
        if identifier not in indexed:
            raise ValueError("Unknown ensemble member trial")
        _member(indexed[identifier])
        if task_type == "regression" and indexed[identifier]["candidate"]["family"] == "gaussian_nb":
            raise ValueError("GaussianNB is classification only")
    claims = raw.get("evidence_claims", [])
    if not isinstance(claims, list):
        raise ValueError("evidence_claims must be a list")
    # evidence_audit is an owner annotation, never trusted from tool input.
    # The controller passes its verified audit separately when resolving.
    result = {"tool": tool, "member_ids": list(ids), "reason": str(raw.get("reason", ""))[:800],
              "evidence_claims": copy.deepcopy(claims)}
    if tool != "propose_stack":
        if tool == "propose_blend" or "weights" in raw:
            result["weights"] = normalize_ensemble_weights(raw.get("weights"), len(ids))
        if tool == "propose_blend":
            mode = raw.get("weight_mode", "fixed")
            if mode not in {"fixed", "oof"}:
                raise ValueError("Blend weight_mode must be fixed or oof")
            if mode == "fixed" and "folds" in raw:
                raise ValueError("folds is inactive for a fixed blend")
            if mode == "oof":
                spec = normalize_ensemble_spec({"method": "blend", "weight_mode": "oof",
                    "weights": result["weights"], "folds": raw.get("folds", 3), "members": [
                        {"trial_id": identifier, "recipe": _locked_recipe(indexed[identifier])} for identifier in ids]},
                    task_type=task_type)
                result.update(weight_mode="oof", folds=spec["folds"])
    else:
        # Use the same strict schema as the executor, including task/meta match
        # and the explicit first-version OOF restrictions.
        spec = normalize_ensemble_spec({"method": "stack", "members": [
            {"trial_id": identifier, "recipe": _locked_recipe(indexed[identifier])} for identifier in ids],
            "folds": raw.get("folds", 3), "meta": raw.get("meta")}, task_type=task_type)
        result.update(folds=spec["folds"], meta=spec["meta"])
    return result


def _locked_recipe(record):
    from frankenml_search import PARAMS, sanitize
    original = record["candidate"]
    recipe = {k: copy.deepcopy(v) for k, v in original.items() if k in ENSEMBLE_RECIPE_KEYS}
    code = recipe.get("feature_code")
    if code:
        digest = hashlib.sha256(code.encode()).hexdigest()
        if (record.get("feature_applied") is not True or record.get("feature_code_sha256") != digest
                or recipe.get("feature_code_sha256", digest) != digest):
            raise ValueError("Generated ensemble member code has no verified application/hash")
        recipe["feature_code_sha256"] = digest
    elif recipe.get("feature_code_sha256"):
        raise ValueError("A member code digest has no executable source")
    best = record.get("best_iteration")
    if "best_iteration" in PARAMS[recipe["family"]]:
        if isinstance(best, bool) or not isinstance(best, int) or best < 1:
            raise ValueError("Ensemble member requires its measured training iteration count")
        recipe.setdefault("params", {})["best_iteration"] = best
    clean = sanitize(recipe, refit=True)
    return {k: v for k, v in clean.items() if k in ENSEMBLE_RECIPE_KEYS}


def resolve_ensemble_candidate(action: dict, history: list[dict], task_type: str,
                               evidence_audit: dict | None = None) -> dict:
    """Resolve exact currently successful records into a new LLM hypothesis."""
    action = validate_ensemble_action(action, history, task_type)
    if action["tool"] == "inspect_ensemble":
        raise ValueError("Inspection does not create a trainable candidate")
    indexed = _eligible_records(history)
    spec = {"method": "blend" if action["tool"] == "propose_blend" else "stack", "members": [
        {"trial_id": identifier, "recipe": _locked_recipe(indexed[identifier])}
        for identifier in action["member_ids"]]}
    spec.update({"weights": action["weights"]} if spec["method"] == "blend"
                else {"folds": action["folds"], "meta": action["meta"]})
    if action.get("weight_mode") == "oof":
        spec.update(weight_mode="oof", folds=action["folds"])
    spec = normalize_ensemble_spec(spec, task_type=task_type)
    ids = [member["trial_id"] for member in spec["members"]]
    candidate = {"family": "llm_ensemble", "params": {}, "features": {}, "target_transform": "none",
        "class_weight_power": 0., "ensemble": spec, "parent_id": ids[0], "reference_ids": ids[1:],
        "hypothesis": action["reason"] or "Test an ensemble of observed complementary models",
        "origin": "llm", "changed_component": "ensemble_composition",
        "evidence_claims": action["evidence_claims"]}
    if evidence_audit is not None:
        candidate["evidence_audit"] = copy.deepcopy(evidence_audit)
    return candidate


def resolve_automatic_blend(member_ids, weights, history, task_type):
    """Lock an automatic primary-only weight proposal without claiming LLM origin.

    This is a new, unmeasured recipe. The engine must fit it and validate the
    whole recipe before publication; member admission never substitutes for it.
    """
    if task_type not in {"classification", "regression"}:
        raise ValueError("Automatic blends require a supervised task")
    if (not isinstance(member_ids, list) or not 2 <= len(member_ids) <= 5
            or len(set(member_ids)) != len(member_ids)):
        raise ValueError("Automatic blend requires two to five distinct measured members")
    indexed = _eligible_records(history)
    for identifier in member_ids:
        if identifier not in indexed:
            raise ValueError("Unknown automatic blend member")
        _member(indexed[identifier])
    spec = normalize_ensemble_spec({"method": "blend", "weight_mode": "fixed",
        "weights": normalize_ensemble_weights(weights, len(member_ids)),
        "members": [{"trial_id": identity, "recipe": _locked_recipe(indexed[identity])}
                    for identity in member_ids]}, task_type=task_type)
    ids = [member["trial_id"] for member in spec["members"]]
    return {"family": "llm_ensemble", "params": {}, "features": {},
        "target_transform": "none", "class_weight_power": 0., "ensemble": spec,
        "parent_id": ids[0], "reference_ids": ids[1:], "origin": "builtin",
        "changed_component": "ensemble_composition", "evidence_claims": [],
        "hypothesis": "Automatic fixed blend selected on primary rows; whole-recipe validation required"}


def verify_ensemble_candidate(candidate: dict, history: list[dict], task_type: str) -> dict:
    """Rebuild from trusted history and reject forged recipes or ancestry."""
    from frankenml_search import sanitize
    if not isinstance(candidate, dict) or candidate.get("family") != "llm_ensemble":
        raise ValueError("Expected an atomic ensemble candidate")
    clean = sanitize(candidate)
    spec = normalize_ensemble_spec(clean["ensemble"], task_type=task_type)
    ids = [member["trial_id"] for member in spec["members"]]
    if candidate.get("parent_id") != ids[0] or candidate.get("reference_ids") != ids[1:]:
        raise ValueError("Ensemble ancestry must match its canonical members exactly")
    action = {"tool": "propose_blend" if spec["method"] == "blend" else "propose_stack",
              "member_ids": ids, "reason": clean["hypothesis"],
              "evidence_claims": copy.deepcopy(clean.get("evidence_claims", []))}
    action.update({"weights": spec["weights"]} if spec["method"] == "blend"
                  else {"folds": spec["folds"], "meta": spec["meta"]})
    if spec.get("weight_mode") == "oof":
        action.update(weight_mode="oof", folds=spec["folds"])
    if candidate.get("origin") == "builtin":
        if spec["method"] != "blend" or spec.get("weight_mode", "fixed") != "fixed":
            raise ValueError("Automatic ensembles support only locked fixed blends")
        if candidate.get("evidence_audit") or candidate.get("evidence_claims"):
            raise ValueError("Automatic ensembles cannot manufacture LLM evidence")
        rebuilt = resolve_automatic_blend(ids, spec["weights"], history, task_type)
    else:
        rebuilt = resolve_ensemble_candidate(action, history, task_type, clean.get("evidence_audit"))
    if spec != rebuilt["ensemble"]:
        raise ValueError("Embedded ensemble recipes differ from exact successful history")
    return rebuilt


def ensemble_component_admission(candidate, history, task_type, decision_state, *, primary_split_hash=None):
    """Check component validity, independently of standalone predictive quality.

    A weak or untested component can improve a joint predictor. Its individual
    anchor/ablation efficacy verdict therefore does not admit or veto the new
    recipe. Exact source binding, successful execution, split identity and fatal
    validity evidence (including ancestry) remain mandatory. The caller must
    additionally verify cached predictions and admit the whole fitted ensemble.
    """
    from frankenml_decisions import candidate_decision, execution_validity_issues
    result = {"eligible": False, "scope": "component_execution_validity_only",
        "standalone_quality_required": False, "whole_recipe_validation_required": True,
        "publication_authorized": False, "members": [], "reason_codes": []}
    try:
        checked = verify_ensemble_candidate(candidate, history, task_type)
        indexed = _eligible_records(history)
        if (not isinstance(decision_state, dict) or not isinstance(decision_state.get("recipes"), dict)
                or not isinstance(decision_state.get("trials"), dict)):
            raise ValueError("component_decision_history_unavailable")
        splits = set()
        completed, active = set(), set()
        for member in checked["ensemble"]["members"]:
            identity = member["trial_id"]
            row = indexed[identity]
            split = row.get("split_hash")
            if not isinstance(split, str) or not split:
                raise ValueError("component_primary_split_unavailable")
            splits.add(split)
            receipt = candidate_decision(row["candidate"], decision_state)
            if member["recipe"].get("feature_code"):
                isolation = row.get("feature_isolation")
                if (not isinstance(isolation, dict)
                        or isolation.get("filesystem_denied") is not True
                        or isolation.get("network_denied") is not True
                        or isolation.get("input_contains_labels") is not False):
                    raise ValueError("generated_component_isolation_evidence_unavailable")
            result["members"].append({"trial_id": identity,
                "recipe_fingerprint": receipt["recipe_fingerprint"],
                "standalone_admission_state": receipt["admission_state"],
                "standalone_code_ablation_state": receipt["code_ablation_state"],
                "standalone_eligible": receipt["eligible_for_final_comparison"]})
            # Iterative traversal also handles long mutation histories. Quality
            # negatives are diagnostic; explicit invalidity cannot be laundered
            # through either a parent_id or a secondary reference_ids edge.
            pending = [(identity, False)]
            while pending:
                current, exiting = pending.pop()
                if exiting:
                    active.remove(current); completed.add(current)
                    continue
                if current in active:
                    raise ValueError("component_ancestry_cycle")
                if current in completed:
                    continue
                ancestor = indexed.get(current)
                if not isinstance(ancestor, dict) or not isinstance(ancestor.get("candidate"), dict):
                    raise ValueError("component_ancestry_unavailable")
                recipe = ancestor["candidate"]
                if ancestor.get("origin", recipe.get("origin")) not in {"builtin", "llm"}:
                    raise ValueError("component_ancestry_origin_unavailable")
                state = candidate_decision(recipe, decision_state)
                key = decision_state["trials"].get(current)
                if key not in decision_state["recipes"] or key != state["recipe_fingerprint"]:
                    raise ValueError("component_decision_identity_unavailable")
                if execution_validity_issues(ancestor) or state["fatal_validity_failure"]:
                    raise ValueError("component_or_ancestor_execution_invalid")
                refs = recipe.get("reference_ids", [])
                parent = recipe.get("parent_id")
                if not isinstance(refs, list) or any(not isinstance(ref, str) or not ref for ref in refs):
                    raise ValueError("component_ancestry_reference_invalid")
                if parent is not None and (not isinstance(parent, str) or not parent):
                    raise ValueError("component_ancestry_reference_invalid")
                active.add(current); pending.append((current, True))
                pending.extend((ref, False) for ref in reversed(([parent] if parent else []) + refs))
        if len(splits) != 1 or primary_split_hash is not None and splits != {primary_split_hash}:
            raise ValueError("component_primary_split_mismatch")
        result.update(eligible=True, primary_split_hash=next(iter(splits)),
                      verified_ancestor_ids=sorted(completed))
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        result["reason_codes"].append(str(exc))
    return result


def inspect_ensemble_predictions(action: dict, successes: list, y_valid, task_type: str, metric: str) -> dict:
    """Describe one fixed blend of aligned cached primary predictions.

    ``successes`` is the engine's (record, valid_prediction, test_prediction)
    sequence; test predictions are never accessed. No weight optimization, OOF
    generation, secondary fitting or independent confirmation happens here.
    """
    import numpy as np
    from frankenml_metrics import (CLASSIFICATION_METRICS, REGRESSION_METRICS, normalize_metric,
                                   score_predictions, utility, validate_predictions)
    records = [item[0] for item in successes]
    checked = validate_ensemble_action(action, records, task_type)
    if checked["tool"] != "inspect_ensemble":
        raise ValueError("This function only inspects cached ensembles")
    metric = normalize_metric(metric)
    if metric not in (CLASSIFICATION_METRICS if task_type == "classification" else REGRESSION_METRICS):
        raise ValueError("Ensemble inspection metric does not match task")
    indexed = {item[0]["trial_id"]: item for item in successes}
    ids = checked["member_ids"]
    split_hashes = [indexed[i][0].get("split_hash") for i in ids]
    if any(not isinstance(value, str) or not value for value in split_hashes) or len(set(split_hashes)) != 1:
        raise ValueError("Ensemble inspection requires the same verified primary split")
    truth = np.asarray(y_valid)
    if truth.ndim != 1 or not len(truth):
        raise ValueError("Primary validation targets must be a nonempty vector")
    predictions = []
    width = None
    for identifier in ids:
        raw = np.asarray(indexed[identifier][1])
        if task_type == "classification":
            if raw.ndim != 2 or raw.shape[1] < 2:
                raise ValueError("Blend inspection requires class-aligned probability matrices, not labels")
            width = raw.shape[1] if width is None else width
            if raw.shape[1] != width:
                raise ValueError("Ensemble probability class axes differ")
        predictions.append(validate_predictions(raw, len(truth), task_type, n_classes=width))
    weights = checked.get("weights", [1. / len(ids)] * len(ids))
    weights = np.asarray(weights, dtype=float)
    weights /= weights.sum()
    blended = sum(weight * prediction for weight, prediction in zip(weights, predictions))
    scores = [float(score_predictions(truth, prediction, metric, n_classes=width)) for prediction in predictions]
    blend_score = float(score_predictions(truth, blended, metric, n_classes=width))
    best = max(range(len(ids)), key=lambda index: utility(scores[index], metric))
    vectors = ([prediction - truth for prediction in predictions] if task_type == "regression"
               else [prediction.reshape(-1) for prediction in predictions])
    correlations = []
    for left in range(len(ids)):
        for right in range(left + 1, len(ids)):
            a, b = vectors[left] - vectors[left].mean(), vectors[right] - vectors[right].mean()
            denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
            correlation = float(np.clip(np.dot(a, b) / denominator, -1., 1.)) if denominator > 0 and math.isfinite(denominator) else None
            correlations.append({"left_trial_id": ids[left], "right_trial_id": ids[right],
                                 "correlation": correlation, "defined": correlation is not None})
    return {"status": "ok", "tool": "inspect_ensemble", "scope": "primary_validation",
        "adaptive_diagnostic": True, "independent_confirmation": False, "oof": False,
        "new_training": False, "weight_optimization": False, "metric": metric,
        "split_hash": split_hashes[0], "validation_rows": len(truth),
        "member_ids": ids, "weights": weights.tolist(),
        "individual_scores": [{"trial_id": i, "score": score} for i, score in zip(ids, scores)],
        "blend_score": blend_score, "best_member_trial_id": ids[best], "best_member_score": scores[best],
        "utility_delta_vs_best": utility(blend_score, metric) - utility(scores[best], metric),
        "correlation_kind": "residual" if task_type == "regression" else "flattened_class_probability",
        "pairwise_correlations": correlations}
