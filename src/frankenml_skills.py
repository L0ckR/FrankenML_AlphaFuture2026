"""Portable research procedures compiled into the flat submission.

These are instructions and measured run-local memory, not pretrained weights,
dataset recipes or a claim that an experiment will improve hidden-test quality.
"""
from __future__ import annotations

import hashlib
import json
import math
import os


def toolkit_enabled():
    return os.environ.get("FRANKEN_LLM_TOOLKIT", "1") != "0"


def research_skills(task: dict, profile: dict) -> list[dict]:
    supervised = task.get("task_type") in {"classification", "regression"}
    cards = [{
        "id": "hypothesis_validation",
        "procedure": [
            "State an observed weakness, a proposed mechanism and an observable refutation separately.",
            "Read decision_options and selection_policy. Primary gains alone cannot promote supervised LLM recipes: validate exact promising changes, revise rejected ones, or retain the automatic anchor. Changed descendants do not inherit confirmation; spend the finite secondary-fit budget on a few falsifiable hypotheses.",
            "Feature importance measures model usage, not missing causal signal: a low value does not establish that a feature is underused. One-dimensional error slices do not establish an interaction. Test those explanations as hypotheses.",
            "After a fit, compare the stated refutation criterion with the actual score and affected slices. Report partial support when overall quality improves but a predicted slice correction does not occur; one split does not prove the mechanism.",
            "Change one component; preserve generated code explicitly with its exact parent SHA unless testing its removal.",
            ("Use inspect_trial to retrieve forgotten outcomes. Use validate_recipe_pair for promising or contradictory supervised changes before spending the remaining budget on refinement."
             if supervised else "Use inspect_trial to retrieve forgotten outcomes. Additional-fold research validation is unavailable for this task route; use its supplied diagnostics and selection metric."),
            "Supported additional folds use primary training rows only. They are adaptive development diagnostics, not an untouched test or proof of causality. Compare the same metrics and slices.",
        ],
        "tools": ["inspect_trial"] + (["validate_recipe_pair"] if supervised else []),
    }]
    if supervised:
        cards.append({
            "id": "semantic_feature_ablation",
            "procedure": [
                "Use dictionary descriptions, units and observed error slices to choose a small feature hypothesis. Column spelling or importance alone does not establish a physical relationship.",
                "For comparable directional quantities consider a dimensionless asymmetry or nonnegative log difference; for a count and its exposure consider a rate. Handle zero, missing and nonfinite values explicitly; choose an epsilon consistent with units. Preserve original columns.",
                "A numeric code may also deserve a prefixed nominal copy only if the dictionary supports that interpretation. Never encode row IDs or infer meaning solely from cardinality.",
                "Implement at most 24 new row-local X-only columns using feature_request. Do not fit aggregates, use labels or depend on row order in generated code. A new feature_request replaces generated code; compare against a parent without generated code for a clean additive ablation. When changing model settings, retain the exact parent's feature_code_sha256.",
                "Ablate one representation with the same parent model, seed, split and weights. Check its own metric and marginal ensemble value; an adaptive blend gain or an uncertainty interval covering zero is a promising hypothesis, not proof of improvement.",
            ],
            "tools": ["feature_request", "inspect_trial", "validate_recipe_pair"],
        })
    if task.get("task_type") == "classification":
        cards.append({
            "id": "imbalanced_classification",
            "procedure": [
                "For macro F1 inspect every class's support, precision, recall and confusions; overall accuracy can hide failure.",
                "Check training-label ambiguity before trying to fit contradictory identical features. Empirical bounds describe supplied training rows, never future-test ceilings.",
                "Separate probability estimation from the class decision. Compare class_weight_power and feature changes on the declared metric. The executor has a fixed guarded prior correction, not an arbitrary class-threshold tool; a decision gain does not imply better calibrated probabilities.",
                "A very early best_iteration may reflect a noisy rare-class metric. Inspect learning curves and repeat a locked recipe across group-disjoint splits before concluding that more trees overfit.",
            ],
            "tools": ["inspect_trial", "validate_recipe_pair", "class_weight_power"],
        })
    elif task.get("task_type") == "regression":
        cards.append({
            "id": "repeated_entity_regression",
            "procedure": [
                "Check time order, repeated-entity evidence and train/test support before constructing historical features.",
                "Use temporal_history only with schema-derived keys. Every target-history and covariate-lag value must come from strictly earlier training times; same-period rows cannot reveal each other's targets.",
                "Optional fitted history tools: lag_columns='auto' selects a numeric lag from training labels only (lag_max_columns=1 initially); include_time_gap and include_target_trend add period gaps and past target slopes. Test these separately against the unchanged parent; they are not enabled by default.",
                "Use fitted metadata to name actual selected lag columns; an auto request is not evidence that any particular column was used. Inspect the parent's effective configuration before describing its available representations.",
                "Compare history coverage and errors for known/new entities and categories. Improvement on known entities can hide cold-start degradation.",
                "Evaluate RMSE on the original target scale, inspect tail contribution and signed residuals. Robust residual losses and log targets are hypotheses, not universally superior objectives.",
                "Validate a promising historical change on multiple earlier windows and lock choices before scoring the outer diagnostic period.",
            ],
            "tools": ["temporal_history", "inspect_trial", "validate_recipe_pair"],
        })
    if profile.get("shift") and task.get("task_type") == "classification":
        cards.append({
            "id": "distribution_support",
            "procedure": [
                "Unlabeled test features may reveal covariate shift and new categories, not test accuracy or target priors.",
                "Evaluate changes on matched validation rows and report support failures. Conditional domain weights are training choices, not a substitute for a realistic validation split.",
            ],
            "tools": ["domain_weighting", "validate_recipe_pair"],
        })
    if toolkit_enabled():
        cards.append({"id": "inspect_before_transform", "procedure": [
            "Use inspect_data for one to three schema-derived columns: train/validation/test distributions, train-defined bins, missingness, tails, new categories, and text length. Test features reveal support, never test accuracy or labels.",
            "A distribution shift or skew is an observation, not a proof that normalization improves prediction. State the expected model benefit and a numerical rejection criterion.",
            "Use inspect_errors on an existing supervised trial to locate concentrated validation loss in named features, including generated features. These adaptively chosen slices are descriptive; classification slices use log loss even when the task metric is F1/AUC.",
            "Use exact parent overrides for one change. Opt-in fitted_transforms learn quantiles, clipping and group covariate statistics on training X only. No target encoding; never fit generated row-wise code across rows.",
            "Inspect generated code with inspect_trial and its page continuation before attributing a gain to a formula. For a clean entire-program ablation use ablate_feature_code; it locks model and structured settings on identical secondary training splits.",
            "Read negative and mixed secondary outcomes in research_memory. Declare acceptance_criterion before validation and follow its machine evaluation; accurate citations alone do not validate your interpretation.",
        ], "tools": ["inspect_data", "inspect_trial"] +
            (["inspect_errors", "ablate_feature_code", "fitted_transforms"] if supervised else [])})
    for card in cards:
        card["sha256"] = hashlib.sha256(json.dumps(card, sort_keys=True).encode()).hexdigest()
    return cards


def experiment_ledger(history: list[dict]) -> dict:
    """Bounded memory over the entire run, with explicit omissions and retrieval.

    Keep the best example of each family, and adverse parent/child results even
    after they disappear from recent context. The full journal remains on disk;
    inspect_trial can retrieve any real trial by its ID.
    """
    indexed = {r.get("trial_id"): r for r in history if r.get("trial_id")}
    families, negative, failed = {}, [], []
    for record in history:
        candidate = record.get("candidate", {})
        family = candidate.get("family", "unknown")
        utility = record.get("utility")
        if record.get("status") != "ok" or not isinstance(utility, (int, float)) or not math.isfinite(utility):
            failed.append({"trial_id": record.get("trial_id"), "family": family,
                           "failure": (record.get("failure") or {}).get("category", record.get("status"))})
            continue
        row = {"trial_id": record["trial_id"], "family": family, "score": record.get("score"),
               "utility": utility, "semantic_fingerprint": record.get("semantic_fingerprint")}
        if candidate.get("feature_code"):
            row["feature_code_sha256"] = hashlib.sha256(candidate["feature_code"].encode()).hexdigest()
        if family not in families or utility > families[family]["utility"]:
            families[family] = row
        parent = indexed.get(candidate.get("parent_id"), {})
        prior = parent.get("utility")
        if isinstance(prior, (int, float)) and math.isfinite(prior) and utility <= prior:
            diff = record.get("effective_parent_diff") or {}
            negative.append({"trial_id": record["trial_id"], "parent_id": parent.get("trial_id"),
                             "utility_delta": utility - prior,
                             "hypothesis": str(candidate.get("hypothesis", ""))[:150],
                             "effective_diff": str(diff)[:220]})
    return {"scope": "all attempted trials in this run, summarized; no cross-task learned weights",
            "total_trials": len(history), "family_count": len(families),
            "adverse_comparisons_total": len(negative), "failures_total": len(failed),
            "best_by_family": list(families.values())[:10],
            "adverse_parent_comparisons": negative[-4:], "failed_trials": failed[-2:],
            "omitted_adverse_comparisons": max(0, len(negative) - 4),
            "omitted_failures": max(0, len(failed) - 2),
            "retrieval": "inspect_trial returns the exact saved recipe/outcome for an observed trial_id"}


def validate_research_action(raw: dict, history: list[dict]) -> dict:
    """Only read existing records or compare two already trained recipes."""
    if not isinstance(raw, dict):
        raise ValueError("A research action must be an object")
    tool = raw.get("tool")
    if tool not in {"inspect_trial", "validate_recipe_pair", "inspect_data", "inspect_errors", "ablate_feature_code"}:
        raise ValueError("Unsupported research tool")
    if not toolkit_enabled() and tool not in {"inspect_trial", "validate_recipe_pair"}:
        raise ValueError("The research toolkit is disabled in this comparison arm")
    indexed = {r.get("trial_id"): r for r in history}
    trial_id = raw.get("trial_id")
    if not (tool == "inspect_data" and trial_id is None) and (not isinstance(trial_id, str) or trial_id not in indexed):
        raise ValueError("trial_id must name an existing experiment")
    action = {"tool": tool, "trial_id": trial_id,
              "reason": str(raw.get("reason", ""))[:800],
              "evidence_claims": raw.get("evidence_claims", [])}
    if tool in {"inspect_data", "inspect_errors"}:
        columns = raw.get("columns")
        if (not isinstance(columns, list) or not 1 <= len(columns) <= 3
                or any(not isinstance(c, str) or not 1 <= len(c) <= 240 for c in columns)
                or len(set(columns)) != len(columns)):
            raise ValueError("Inspect one to three distinct feature columns")
        action["columns"] = list(columns)
    if tool == "inspect_trial":
        for key, default, minimum, maximum in (("code_start_line", 1, 1, 10000), ("code_start_column", 0, 0, 16000)):
            value = raw.get(key, default)
            if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
                raise ValueError(key + " must be an integer within the supported source page")
            if key in raw:
                action[key] = value
    if tool in {"inspect_errors", "ablate_feature_code"} and indexed[trial_id].get("status") != "ok":
        raise ValueError("This tool requires a successfully trained recipe")
    if tool == "ablate_feature_code" and not (indexed[trial_id].get("candidate") or {}).get("feature_code"):
        raise ValueError("The requested recipe has no generated feature code to ablate")
    if "acceptance_criterion" in raw:
        criterion = raw["acceptance_criterion"]
        if tool not in {"validate_recipe_pair", "ablate_feature_code"}:
            raise ValueError("An acceptance criterion applies only to paired validation")
        if (not isinstance(criterion, dict) or set(criterion) != {"minimum_utility_gain", "require_all_folds"}
                or isinstance(criterion["minimum_utility_gain"], bool)
                or not isinstance(criterion["minimum_utility_gain"], (int, float))
                or not math.isfinite(criterion["minimum_utility_gain"])
                or not isinstance(criterion["require_all_folds"], bool)):
            raise ValueError("Acceptance requires a finite utility threshold and Boolean require_all_folds")
        action["acceptance_criterion"] = dict(criterion)
    if tool == "validate_recipe_pair":
        baseline = raw.get("baseline_trial_id")
        if not isinstance(baseline, str) or baseline not in indexed or baseline == trial_id:
            raise ValueError("baseline_trial_id must name a distinct existing experiment")
        if any(indexed[k].get("status") != "ok" for k in (trial_id, baseline)):
            raise ValueError("Validation requires two successfully trained recipes")
        action["baseline_trial_id"] = baseline
    return action
