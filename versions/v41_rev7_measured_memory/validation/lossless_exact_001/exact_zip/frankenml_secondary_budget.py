"""Canonical secondary-fit identities and cache-aware scheduling.

Each dispatched hard ceiling is execution identity. A source-bound measured
ceiling is fixed on first planning, independent of current remaining time.
Caches are local to one Engine with immutable task data and runtime. Failed or
capacity-limited executions are terminal for that exact recipe/split/resources.
"""
from __future__ import annotations

import copy
import math
import os

from frankenml_candidates import effective_config
from frankenml_evidence_memory import sha256, physical_resources_match


def _context(engine):
    return {"task_type": engine.task.task_type, "metric": engine.task.metric,
            "task_metadata": engine.task.task_metadata}


def _expected_from_source(seconds, cap):
    # Saturate before multiplication, including corrupt-but-finite huge timings.
    work = cap if seconds >= max(0., (cap - 3.) / 1.5) else math.ceil(1.5 * seconds + 3.)
    return min(cap, max(10., work))


def _estimate(engine, record, recipe, cap):
    # Prefer an actual primary execution of this exact recipe. An ablation's
    # copied timing is only a fallback, never a reason to alter execution identity.
    measured = record.get("elapsed_seconds", 0.)
    for prior in getattr(engine, "records", []):
        if prior.get("status") == "ok" and effective_config(prior["candidate"], **_context(engine)) == recipe:
            measured = prior.get("elapsed_seconds", measured)
            break
    try:
        measured = float(measured)
    except (ValueError, TypeError):
        measured = 0.
    if not math.isfinite(measured) or measured < 0:
        measured = 0.
    return _expected_from_source(measured, cap)


def _measured_source(engine, record, recipe):
    """A cost observation is not a claim that the proposed fit completed."""
    for prior in getattr(engine, "records", []):
        if (completed_secondary_fit(prior)
                and effective_config(prior["candidate"], **_context(engine)) == recipe):
            seconds = prior.get("elapsed_seconds")
            if isinstance(seconds, (int, float)) and not isinstance(seconds, bool) and math.isfinite(seconds) and seconds > 0:
                return float(seconds), {"source_kind": "completed_exact_primary_recipe",
                    "source_trial_ids": [prior["trial_id"]], "source_record_sha256": [sha256(prior)]}
    # A not-yet-trained automatic blend can reserve its work from its locked
    # components. Resolve owner-created recipes instead of trusting copied timing.
    candidate = record.get("candidate", {})
    if candidate.get("family") == "llm_ensemble":
        from frankenml_candidates import normalize_ensemble_spec
        from frankenml_ensemble_tools import _locked_recipe
        try:
            spec = normalize_ensemble_spec(candidate["ensemble"], task_type=engine.task.task_type)
            indexed = {r.get("trial_id"): r for r in getattr(engine, "records", [])}
            total, ids, hashes = 0., [], []
            for member in spec["members"]:
                prior = indexed[member["trial_id"]]
                if (not completed_secondary_fit(prior)
                        or member["recipe"] != _locked_recipe(prior)):
                    return None, None
                seconds = prior.get("elapsed_seconds")
                if (isinstance(seconds, bool) or not isinstance(seconds, (int, float))
                        or not math.isfinite(seconds) or seconds <= 0):
                    return None, None
                total += float(seconds)
                ids.append(prior["trial_id"]); hashes.append(sha256(prior))
            multiplier = spec["folds"] + 1 if spec["method"] == "stack" or spec.get("weight_mode") == "oof" else 1
            if math.isfinite(total * multiplier):
                return total * multiplier, {"source_kind": "compiled_member_cost_estimate",
                    "source_trial_ids": ids, "source_record_sha256": hashes,
                    "physical_fit_multiplier": multiplier, "ensemble_training_claimed": False}
        except (KeyError, TypeError, ValueError, OverflowError):
            pass
    return None, None


def _frozen_execution_budget(engine, record, recipe, fold, configured_cap):
    """Pin cap before execution; later observations cannot reopen a failed fit.

    Smaller secondary folds need not inherit the global twelve-minute ceiling.
    Expected work is 1.5 times source wall plus three seconds (floor ten);
    three times that estimate plus ten seconds is a hard safety margin, not a
    completion guarantee. The worker and total run deadline remain enforced.
    """
    base = {"recipe": recipe, "split_hash": fold["split_hash"],
        "seed": engine.config.seed, "threads": engine.config.threads,
        "memory_mb": engine.config.memory_mb, "configured_cap_seconds": configured_cap}
    key = sha256(base)
    budgets = getattr(engine, "_secondary_execution_budgets", None)
    if budgets is None:
        budgets = engine._secondary_execution_budgets = {}
    if key not in budgets:
        measured, evidence = _measured_source(engine, record, recipe)
        expected = (_estimate(engine, record, recipe, configured_cap) if measured is None
                    else _expected_from_source(measured, configured_cap))
        derived = (configured_cap if expected >= max(0., (configured_cap - 10.) / 3.)
                   else math.ceil(3. * expected + 10.))
        cap = configured_cap if measured is None else min(configured_cap, max(30., derived))
        budgets[key] = {"time_cap_seconds": cap, "expected_seconds": expected,
            "cap_evidence": {"policy": "source_bound_measured_ceiling_v33", "base_identity_sha256": key,
                "configured_ceiling_seconds": configured_cap, "frozen_before_dispatch": True,
                "remaining_time_used": False, "completion_guaranteed": False,
                **(evidence or {"source_kind": "unmeasured_configured_ceiling"})}}
    return budgets[key]


def completed_secondary_fit(item):
    """Require physical completion; a finite score alone proves no training."""
    if (not isinstance(item, dict) or item.get("status") != "ok"
            or any(item.get(key) is not True for key in
                   ("worker_started", "training_started", "training_completed"))
            or item.get("secondary_source_valid") is False):
        return False
    execution = item.get("execution")
    if (not isinstance(execution, dict) or execution.get("status") != "ok"
            or type(execution.get("returncode")) is not int or execution["returncode"] != 0):
        return False
    score = item.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        return False
    metadata = item.get("metadata") or {}
    if not isinstance(metadata, dict):
        return False
    from frankenml_decisions import execution_validity_issues
    if execution_validity_issues(item):
        return False
    if metadata.get("cooperative_deadline_reached") is True or metadata.get("fit_capacity_complete") is False:
        return False
    def capacity_limited(value):
        if isinstance(value, dict):
            if (value.get("cooperative_deadline_reached") is True
                    or value.get("fit_capacity_complete") is False
                    or value.get("stop_reason") in ("deadline", "timeout", "time_budget_exhausted")):
                return True
            return any(capacity_limited(child) for child in value.values())
        if isinstance(value, list):
            return any(capacity_limited(child) for child in value)
        return False
    if capacity_limited(metadata):
        return False
    return True


def _source_identity_issues(engine, item, identity):
    """Compare producer evidence to the intended physical fit, not just its hash.

    Hashes preserve bytes but do not establish that a source was produced by the
    named recipe/split/resources. Both fresh cache insertion and later reuse
    enforce this relation. Original worker evidence is never rewritten.
    """
    issues = []
    if not completed_secondary_fit(item):
        issues.append("physical_training_incomplete")
    if not isinstance(item.get("trial_id"), str) or not item["trial_id"]:
        issues.append("missing_physical_trial_id")
    if item.get("purpose") != "secondary_validation":
        issues.append("source_purpose_mismatch")
    if item.get("split_hash") != identity.get("split_hash"):
        issues.append("source_split_mismatch")
    try:
        expected = sha256(identity["recipe"])
        if (sha256(item.get("effective_config")) != expected
                or sha256(effective_config(item["candidate"], **_context(engine))) != expected):
            issues.append("source_recipe_mismatch")
    except (KeyError, TypeError, ValueError, OverflowError):
        issues.append("source_recipe_unverifiable")
    settings = item.get("execution_settings")
    if not physical_resources_match(settings, identity):
        issues.append("source_resources_mismatch")
    return issues


def cached_secondary_fit(engine, key):
    if os.environ.get("FRANKEN_LLM_TOOLKIT", "1") == "0":
        return None
    item = getattr(engine, "research_fit_cache", {}).get(key)
    if item is None or not completed_secondary_fit(item):
        return None
    identity = item.get("secondary_execution_identity")
    if (not isinstance(identity, dict) or sha256(identity) != key
            or item.get("secondary_execution_identity_sha256") != key):
        return None
    if _source_identity_issues(engine, item, identity):
        return None
    source = {name: value for name, value in item.items()
              if name not in {"secondary_source_record_sha256", "secondary_execution_identity",
                              "secondary_execution_identity_sha256"}}
    if item.get("secondary_source_record_sha256") != sha256(source):
        return None
    return item


def plan_secondary_fits(engine, current, baseline, folds):
    """Return a complete, label-free execution plan plus measured cost estimates.

    ``required_seconds`` is estimated new physical fit time, suitable for search
    reservation. ``dispatch_seconds`` additionally ensures every projected new
    dispatch still has the unchanged hard ceiling available. Neither is proof
    that actual fits finish on estimate; the executor rechecks before each fit.
    """
    configured_cap = float(engine.config.trial_seconds)
    if not math.isfinite(configured_cap) or configured_cap <= 0:
        raise ValueError("Secondary validation needs a positive configured fit ceiling")
    cache_enabled = os.environ.get("FRANKEN_LLM_TOOLKIT", "1") != "0"
    cache = getattr(engine, "research_fit_cache", {}) if cache_enabled else {}
    terminal = getattr(engine, "_secondary_terminal_attempts", {})
    entries, new_keys = [], set()
    estimated, dispatch, reused, blocked, new_dispatches = 0., 0., 0, 0, 0
    for fold_index, fold in enumerate(folds):
        for side, record in (("baseline", baseline), ("candidate", current)):
            recipe = effective_config(record["candidate"], **_context(engine))
            budget = _frozen_execution_budget(engine, record, recipe, fold, configured_cap)
            entries.append({"side": side, "fold": fold, "fold_index": fold_index,
                "record": record, "recipe": recipe, "derived_cap_seconds": budget["time_cap_seconds"],
                "estimated_seconds": budget["expected_seconds"],
                "cap_evidence": copy.deepcopy(budget["cap_evidence"])})
    # Paired evidence must have the same permitted execution capacity on both
    # sides and all folds. Comparator changes can produce a new shared ceiling;
    # that is a real cache miss, never relabelled reuse of a differently capped fit.
    # A duration has one JSON representation from plan/cache identity through worker evidence.
    cap = float(max((entry["derived_cap_seconds"] for entry in entries), default=configured_cap))
    terminal_recipes = getattr(engine, "_secondary_terminal_recipe_attempts", {})
    for entry in entries:
        recipe, fold = entry.pop("recipe"), entry["fold"]
        identity = {"recipe": recipe, "split_hash": fold["split_hash"],
            "seed": engine.config.seed, "threads": engine.config.threads,
            "memory_mb": engine.config.memory_mb, "time_cap_seconds": cap}
        key = sha256(identity)
        cached = cached_secondary_fit(engine, key)
        failed = terminal.get(key) or terminal_recipes.get(entry["cap_evidence"]["base_identity_sha256"])
        if cache_enabled and key in cache and cached is None:
            # Never turn corrupted or insufficient source evidence into an
            # implicit retry that could overwrite the original execution.
            failed = {"status": "invalid_cache_source", "trial_id": cache[key].get("trial_id")}
        if cached is not None:
            reused += 1
        elif failed is not None:
            blocked += 1
        elif not cache_enabled or key not in new_keys:
            # With caching disabled, equivalent sides/folds still execute
            # separately. Count actual uncached calls, not unique identities.
            dispatch = max(dispatch, estimated + cap)
            estimated += entry["estimated_seconds"]
            new_keys.add(key)
            new_dispatches += 1
        entry["cap_evidence"].update(shared_pair_ceiling_seconds=cap,
            individually_derived_ceiling_seconds=entry.pop("derived_cap_seconds"),
            pair_capacity_policy="max_frozen_sources_equal_both_sides_and_folds")
        entry.update({"execution_identity": identity,
            "execution_identity_sha256": key, "time_cap_seconds": cap,
            "cached_fit": cached, "terminal_attempt": failed})
    return {"entries": entries, "required_new_fits": new_dispatches,
        "unique_new_execution_identities": len(new_keys),
        "required_seconds": estimated, "dispatch_seconds": max(dispatch, estimated),
        "hard_next_cap": max((entry["time_cap_seconds"] for entry in entries
                              if entry["execution_identity_sha256"] in new_keys), default=0.),
        "per_fit_caps_seconds": [entry["time_cap_seconds"] for entry in entries],
        "cap_policy": "source_bound_shared_pair_ceiling_v33", "cached_fits": reused,
        "blocked_terminal_fits": blocked, "cache_enabled": cache_enabled}


def remember_secondary_fit(engine, entry, item):
    """Bind reusable/terminal evidence to its original physical execution."""
    key = entry["execution_identity_sha256"]
    source = copy.deepcopy(item)
    source["secondary_source_record_sha256"] = sha256(item)
    source["secondary_execution_identity"] = copy.deepcopy(entry["execution_identity"])
    source["secondary_execution_identity_sha256"] = key
    issues = _source_identity_issues(engine, item, entry["execution_identity"])
    if issues:
        source["secondary_source_valid"] = False
        source["secondary_source_issues"] = issues
    if completed_secondary_fit(source):
        if os.environ.get("FRANKEN_LLM_TOOLKIT", "1") != "0":
            if not hasattr(engine, "research_fit_cache"):
                engine.research_fit_cache = {}
            engine.research_fit_cache[key] = source
    else:
        if not hasattr(engine, "_secondary_terminal_attempts"):
            engine._secondary_terminal_attempts = {}
        engine._secondary_terminal_attempts[key] = source
        # A different comparator's shared ceiling must not implicitly retry a
        # failed/capacity-limited source recipe. Retain the original failed ID.
        base_key = entry.get("cap_evidence", {}).get("base_identity_sha256")
        if base_key:
            if not hasattr(engine, "_secondary_terminal_recipe_attempts"):
                engine._secondary_terminal_recipe_attempts = {}
            engine._secondary_terminal_recipe_attempts[base_key] = source
    return source
