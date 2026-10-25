"""Run-local, exact-recipe decisions from trusted execution metadata.

No estimator, data array or LLM interpretation is consulted. Secondary passes
are adaptive development evidence, never permission to publish a prediction.
The engine owns its automatic anchor and the final reserved comparison.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from numbers import Real

from frankenml_candidates import effective_config, semantic_fingerprint
from frankenml_journal import json_default


STATES = frozenset({"untested", "primary_only", "secondary_confirmed", "rejected", "inconclusive"})
_MINIMIZE = {"rmse", "rmsle", "mae", "log_loss"}
_SUPERVISED = {"classification", "regression"}
_TASKS = _SUPERVISED | {"ranking", "clustering", "anomaly_detection"}
_SCOPE = "Run-local adaptive development evidence; no outer quality, causality or significance established."


def _sha(value):
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False, default=json_default)
    return hashlib.sha256(text.encode()).hexdigest()


def _number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _count(value):
    return _number(value) and value == int(value) and 1 <= value <= 5


def _identity(candidate, context):
    return semantic_fingerprint(candidate, **context), effective_config(candidate, **context)


def _new_recipe(key, recipe=None, task_type=None):
    code_sha = (recipe or {}).get("feature_code_sha256")
    requires_ablation = bool(code_sha) and task_type in _SUPERVISED
    return {"recipe_fingerprint": key, "state": "untested", "primary_trial_ids": [],
        "primary_success_ids": [], "primary_failure_ids": [], "primary_split_hashes": [],
        "comparisons": [], "reason_codes": [], "eligible_for_final_comparison": False,
        "publication_authorized": False, "generated_code_sha256": code_sha,
        "requires_code_ablation": requires_ablation,
        "code_ablation_state": "untested" if requires_ablation else "not_required",
        "missing_evidence": ["positive_exact_recipe_code_ablation"] if requires_ablation else []}


def _comparison(result, records, context):
    """Recompute a strict paired decision; a claimed acceptance is not input."""
    action = result.get("action") or {}
    trial_id = action.get("trial_id")
    value = {"research_id": result.get("trial_id"), "source_sha256": _sha(result),
        "candidate_trial_id": trial_id, "baseline_trial_id": action.get("baseline_trial_id"),
        "state": "inconclusive", "reason": "incomplete_paired_evidence",
        "policy": "every_complete_paired_fold_gain_strictly_positive", "scope": _SCOPE}

    def fail(reason):
        value["reason"] = reason
        return value

    if context["task_type"] not in _SUPERVISED:
        return fail("supervised_secondary_quality_not_available_for_task")
    tool = action.get("tool", result.get("tool"))
    value["tool"] = tool
    if (tool not in {"validate_recipe_pair", "ablate_feature_code"}
            or result.get("tool", tool) != tool
            or not isinstance(result.get("trial_id"), str) or not result["trial_id"]):
        return fail("research_origin_unverified")
    current = records.get(trial_id)
    if not current or current.get("status") != "ok" or not _number(current.get("score")):
        return fail("candidate_primary_success_unavailable")
    if not isinstance(current.get("split_hash"), str) or not current["split_hash"]:
        return fail("primary_comparison_context_unavailable")
    current_key, current_recipe = _identity(current["candidate"], context)
    value["candidate_recipe_fingerprint"] = current_key
    if tool == "ablate_feature_code":
        baseline_raw = result.get("baseline_recipe")
        if not isinstance(baseline_raw, dict) or not current["candidate"].get("feature_code"):
            return fail("locked_ablation_recipe_unavailable")
        baseline_key, baseline_recipe = _identity(baseline_raw, context)
        expected = {k:v for k,v in current_recipe.items() if k != "feature_code_sha256"}
        if _sha(baseline_recipe) != _sha(expected):
            return fail("ablation_changed_more_than_generated_code")
        value["baseline_trial_id"] = result.get("baseline_record_id")
        value["baseline_kind"] = "locked_without_code"
    else:
        baseline = records.get(action.get("baseline_trial_id"))
        if not baseline or baseline.get("status") != "ok" or not _number(baseline.get("score")):
            return fail("baseline_primary_success_unavailable")
        if not current.get("split_hash") or current.get("split_hash") != baseline.get("split_hash"):
            return fail("primary_comparison_context_mismatch")
        baseline_key, baseline_recipe = _identity(baseline["candidate"], context)
        value["baseline_kind"] = "primary_trial"
    value["baseline_recipe_fingerprint"] = baseline_key
    value["primary_split_hash"] = current.get("split_hash")
    plan = result.get("validation_plan", result.get("plan"))
    if (result.get("status") != "ok" or result.get("budget_stopped_before_fold") is not None
            or not isinstance(plan, dict) or not _count(plan.get("folds_created"))
            or plan.get("available") is False):
        return fail("planned_comparison_not_complete")
    expected_count = int(plan["folds_created"])
    if "folds" in action and (plan.get("requested_folds") != action["folds"]
            or expected_count != action["folds"] or plan.get("requested_folds_complete") is False):
        return fail("requested_cross_validation_incomplete")
    evaluations = result.get("evaluations") or {}
    pairs = []
    for side in ("candidate", "baseline"):
        rows = evaluations.get(side)
        if not isinstance(rows, list) or len(rows) != expected_count:
            return fail("planned_fold_count_mismatch")
        mapping = {}
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("fold_id"), str) or not row["fold_id"]:
                return fail("invalid_fold_identity")
            if row["fold_id"] in mapping:
                return fail("duplicate_fold_identity")
            mapping[row["fold_id"]] = row
        pairs.append(mapping)
    if pairs[0].keys() != pairs[1].keys():
        return fail("paired_fold_identity_mismatch")
    threshold = 0.
    criterion = result.get("acceptance_criterion", action.get("acceptance_criterion"))
    if criterion is not None:
        if (not isinstance(criterion, dict) or set(criterion) != {"minimum_utility_gain", "require_all_folds"}
                or not _number(criterion.get("minimum_utility_gain"))
                or not isinstance(criterion.get("require_all_folds"), bool)):
            return fail("invalid_declared_criterion")
        threshold = max(0., float(criterion["minimum_utility_gain"]))
    value["required_gain_strictly_above"] = threshold
    folds = []
    sign = -1. if context["metric"] in _MINIMIZE else 1.
    for fold_id in sorted(pairs[0]):
        a, b = pairs[0][fold_id], pairs[1][fold_id]
        identities = []
        for row, recipe in ((a,current_recipe),(b,baseline_recipe)):
            if (row.get("status") != "ok" or not _number(row.get("score"))
                    or row.get("metric") != context["metric"]):
                return fail("paired_fit_failed_or_metric_unavailable")
            identity = row.get("execution_identity")
            if (not isinstance(identity, dict) or not isinstance(row.get("fit_trial_id"), str)
                    or not row["fit_trial_id"] or not isinstance(row.get("split_hash"), str)
                    or not row["split_hash"] or identity.get("split_hash") != row["split_hash"]
                    or _sha(identity.get("recipe")) != _sha(recipe)
                    or row.get("execution_identity_sha256") != _sha(identity)):
                return fail("execution_identity_unverified")
            if not _number(identity.get("time_cap_seconds")) or identity["time_cap_seconds"] <= 0:
                return fail("execution_budget_unavailable")
            if any(type(identity.get(k)) is not int or identity[k] < minimum
                   for k,minimum in (("seed",0),("threads",1),("memory_mb",1))):
                return fail("execution_resources_unavailable")
            identities.append({k:v for k,v in identity.items() if k != "recipe"})
        if _sha(identities[0]) != _sha(identities[1]):
            return fail("paired_split_or_resources_mismatch")
        gain = sign * (float(a["score"]) - float(b["score"]))
        folds.append({"fold_id":fold_id,"split_hash":a["split_hash"],"utility_gain":gain,
                      "candidate_fit_id":a["fit_trial_id"],"baseline_fit_id":b["fit_trial_id"]})
    audit = (result.get("diagnostics") or {}).get("validation_audit", result.get("validation_audit"))
    if "folds" in action and (not isinstance(audit, dict) or not audit.get("complete_requested_folds")):
        return fail("requested_cross_validation_summary_incomplete")
    # An implicit upper bound of two rolling diagnostics is not a demand for
    # two feasible historical windows. Keep the shortfall visible, and require
    # every actually planned pair. Explicit CV requests still fail closed above.
    permitted_uncreated = 0
    if ("folds" not in action and plan.get("kind") == "temporal_expanding"
            and plan.get("cv_requested") is False and isinstance(audit, dict)
            and _count(plan.get("requested_folds"))
            and plan["requested_folds"] >= expected_count):
        uncreated = plan["requested_folds"] - expected_count
        if (audit.get("requested_folds") == plan["requested_folds"]
                and audit.get("unobserved_requested_folds") == uncreated):
            permitted_uncreated = uncreated
    if (not isinstance(audit, dict) or not _count(audit.get("paired_folds"))
            or audit["paired_folds"] != expected_count
            or audit.get("missing_or_failed_folds", 0) != permitted_uncreated
            or audit.get("available") is False):
        return fail("summary_completeness_mismatch")
    reported = audit.get("folds")
    if not isinstance(reported,list) or len(reported) != expected_count:
        return fail("summary_folds_missing")
    by_id = {r.get("fold_id"):r for r in reported if isinstance(r,dict)}
    if len(by_id) != expected_count or set(by_id) != set(pairs[0]):
        return fail("summary_fold_identity_mismatch")
    for actual in folds:
        claimed = by_id[actual["fold_id"]]
        if (claimed.get("split_hash") != actual["split_hash"] or not _number(claimed.get("utility_gain"))
                or claimed.get("candidate_status","ok") != "ok" or claimed.get("parent_status","ok") != "ok"
                or not math.isclose(claimed["utility_gain"],actual["utility_gain"],rel_tol=1e-9,abs_tol=1e-12)):
            return fail("summary_gain_mismatch")
    gains = [f["utility_gain"] for f in folds]
    if any(not math.isfinite(g) for g in gains):
        return fail("nonfinite_paired_gain")
    value.update(folds=folds, paired_folds=len(folds), min_utility_gain=min(gains),
                 mean_utility_gain=math.fsum(gains)/len(gains))
    passed = all(g > threshold for g in gains)
    value.update(state="secondary_confirmed" if passed else "rejected",
                 reason="complete_positive_pairs" if passed else "nonpositive_or_below_declared_gain")
    return value


def build_decision_state(records, research_results, *, task_type, metric, task_metadata=None):
    """Build exact-recipe receipts from primary records and trusted tool results.

    Only full execution identities plus every planned paired fit can confirm a
    supervised recipe. No optional model claim/acceptance string is trusted.
    Contradictory comparisons remain visible: a later convenient baseline does
    not erase earlier negative evidence for the same recipe in this run.
    """
    if task_type not in _TASKS or not isinstance(metric,str) or not metric:
        raise ValueError("A declared task type and normalized metric are required")
    context = {"task_type":task_type,"metric":metric,"task_metadata":copy.deepcopy(task_metadata or {})}
    state = {"schema_version":1,"task_context":context,"recipes":{},"trials":{},
        "trial_parents":{},"evidence_issues":[],"scope":_SCOPE,
        "publication_authorized":False,"quality_scope":
            "unsupervised_proxy_only" if task_type=="clustering" else
            "quality_unobservable_without_labels" if task_type=="anomaly_detection" else
            "reserved_query_confirmation_required" if task_type=="ranking" else "supervised_development_only"}
    indexed = {}
    for record in records:
        if not isinstance(record,dict) or record.get("purpose","primary_search") != "primary_search":
            continue
        trial_id = record.get("trial_id")
        if not isinstance(trial_id,str) or not trial_id:
            state["evidence_issues"].append({"reason":"invalid_primary_trial_id"});continue
        if trial_id in indexed:
            raise ValueError("Primary trial IDs must be unique")
        try:
            key,recipe = _identity(record["candidate"],context)
        except (KeyError,TypeError,ValueError,OverflowError):
            state["evidence_issues"].append({"trial_id":trial_id,"reason":"invalid_effective_recipe"});continue
        indexed[trial_id]=record; state["trials"][trial_id]=key
        state["trial_parents"][trial_id]=(record.get("candidate") or {}).get("parent_id")
        row=state["recipes"].setdefault(key,_new_recipe(key,recipe,task_type))
        row["primary_trial_ids"].append(trial_id)
        split=record.get("split_hash")
        if isinstance(split,str) and split and split not in row["primary_split_hashes"]:
            row["primary_split_hashes"].append(split)
        success=record.get("status")=="ok" and (task_type not in _SUPERVISED or _number(record.get("score")))
        row["primary_success_ids" if success else "primary_failure_ids"].append(trial_id)
        row["state"]="primary_only" if row["primary_success_ids"] else "inconclusive"
    for result in research_results:
        if not isinstance(result,dict):
            state["evidence_issues"].append({"reason":"invalid_research_record"});continue
        action=result.get("action") or {}
        if result.get("tool",action.get("tool")) not in {"validate_recipe_pair","ablate_feature_code"}:
            continue
        key=state["trials"].get(action.get("trial_id"))
        if key is None:
            state["evidence_issues"].append({"research_id":result.get("trial_id"),"reason":"unknown_candidate_trial"});continue
        try:
            comparison=_comparison(result,indexed,context)
        except (KeyError,TypeError,ValueError,OverflowError):
            comparison={"research_id":result.get("trial_id"),"state":"inconclusive","reason":"invalid_paired_metadata"}
        state["recipes"][key]["comparisons"].append(comparison)
    for row in state["recipes"].values():
        outcomes={c["state"] for c in row["comparisons"]}
        if len(row["primary_split_hashes"])>1:
            row["state"]="inconclusive";row["reason_codes"].append("multiple_primary_contexts")
        elif "rejected" in outcomes:
            row["state"]="rejected"
        elif "secondary_confirmed" in outcomes:
            row["state"]="secondary_confirmed"
        elif "inconclusive" in outcomes:
            row["state"]="inconclusive"
        row["reason_codes"].extend(dict.fromkeys(c["reason"] for c in row["comparisons"]))
        if row["requires_code_ablation"]:
            # A stronger model can beat another recipe despite harmful added
            # code. Only the same recipe with that code removed isolates the
            # component. This pass still requires the engine's sealed final
            # comparison against its builtin ensemble before publication.
            ablations = [comparison["state"] for comparison in row["comparisons"]
                         if comparison.get("tool") == "ablate_feature_code"]
            if "rejected" in ablations:
                row["code_ablation_state"] = "rejected"
            elif "secondary_confirmed" in ablations:
                row["code_ablation_state"] = "secondary_confirmed"
            elif "inconclusive" in ablations:
                row["code_ablation_state"] = "inconclusive"
            if row["code_ablation_state"] == "secondary_confirmed":
                row["missing_evidence"] = []
            else:
                row["reason_codes"].append("positive_exact_recipe_code_ablation_required")
                if row["state"] == "secondary_confirmed":
                    row["state"] = "inconclusive"
        row["eligible_for_final_comparison"]=row["state"]=="secondary_confirmed"
    state["source_sha256"]=_sha({"records":records,"research_results":research_results,"context":context})
    return state


def candidate_decision(candidate, state):
    """A changed descendant reopens its own recipe, never a whole family ban."""
    key,recipe=_identity(candidate,state["task_context"])
    row=copy.deepcopy(state["recipes"].get(key,_new_recipe(key,recipe,state["task_context"]["task_type"])))
    negative=[];unresolved=[];seen=set();parent=candidate.get("parent_id")
    while parent:
        if not isinstance(parent,str) or parent in seen or parent not in state["trials"]:
            unresolved.append(str(parent));break
        seen.add(parent)
        prior=state["recipes"][state["trials"][parent]]
        if prior["state"]=="rejected":
            negative.append({"trial_id":parent,"recipe_fingerprint":prior["recipe_fingerprint"]})
        parent=state["trial_parents"].get(parent)
    row.update(negative_ancestor_refs=negative,unresolved_ancestor_refs=unresolved,
        requires_revalidation=row["state"]!="secondary_confirmed",
        decision_scope="Exact recipe in this run; different settings do not inherit a pass or causal rejection.",
        publication_authorized=False)
    return row


def decision_options(state, delivered_facts, *, maximum=4):
    """Bounded suggestions using only fact IDs in the actually delivered view."""
    if isinstance(maximum,bool) or not isinstance(maximum,int) or not 1<=maximum<=12:
        raise ValueError("maximum must be an integer in 1..12")
    facts={f["fact_id"] for f in delivered_facts if isinstance(f,dict) and isinstance(f.get("fact_id"),str)}
    priority={"rejected":0,"inconclusive":1,"primary_only":2,"untested":3,"secondary_confirmed":4}
    rows=sorted(state["recipes"].values(),key=lambda r:(priority[r["state"]],r["recipe_fingerprint"]))
    output=[]
    for row in rows[:maximum]:
        identities=row["primary_trial_ids"]+[c.get("research_id") for c in row["comparisons"]]
        visible=sorted(f for f in facts if any(isinstance(i,str) and f.startswith(i+":") for i in identities))
        options=["inspect","retain_baseline"]
        if visible:
            if row["state"] != "rejected" and row["missing_evidence"]:
                options.insert(1,"ablate_feature_code")
            else:
                options.insert(1,"revise" if row["state"] in {"rejected","inconclusive"} else "validate")
        output.append({"recipe_fingerprint":row["recipe_fingerprint"],"state":row["state"],
            "requires_code_ablation":row["requires_code_ablation"],
            "code_ablation_state":row["code_ablation_state"],
            "missing_evidence":list(row["missing_evidence"]),
            "trial_ids":row["primary_trial_ids"][-2:],"omitted_trial_ids":max(0,len(row["primary_trial_ids"])-2),
            "research_ids":[i for i in identities if i not in row["primary_trial_ids"]][-2:],
            # One pointer grounds the hint without duplicating the fact catalog;
            # omitted_fact_ids is explicit and delivered facts remain intact.
            "options":options,"delivered_fact_ids":visible[:1],"omitted_fact_ids":max(0,len(visible)-1),
            "evidence_available":bool(visible),"eligible_for_final_comparison":row["eligible_for_final_comparison"],
            "publication_authorized":False})
    return {"items":output,"omitted_count":max(0,len(rows)-len(output)),
        "source_sha256":state["source_sha256"],"scope":"Options are not decisions; valid citations cannot promote a recipe."}
