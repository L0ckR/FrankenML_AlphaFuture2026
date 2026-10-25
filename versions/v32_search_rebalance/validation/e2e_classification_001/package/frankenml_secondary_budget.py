"""Canonical secondary-fit identities and cache-aware scheduling.

The configured fit ceiling is execution identity. Measured recipe costs are
only estimates for admission; they never silently change a worker's deadline.
Caches are local to one Engine with immutable task data and runtime. Failed or
capacity-limited executions are terminal for that exact recipe/split/resources.
"""
from __future__ import annotations

import copy
import math
import os

from frankenml_candidates import effective_config
from frankenml_evidence_memory import sha256


def _context(engine):
    return {"task_type": engine.task.task_type, "metric": engine.task.metric,
            "task_metadata": engine.task.task_metadata}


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
    return min(cap, max(10., math.ceil(1.5 * measured + 3.)))


def completed_secondary_fit(item):
    """Reject failed, nonfinite and explicitly capacity-limited fit outcomes."""
    if item.get("status") != "ok" or item.get("training_completed") is False:
        return False
    score = item.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        return False
    metadata = item.get("metadata") or {}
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
    cap = float(engine.config.trial_seconds)
    if not math.isfinite(cap) or cap <= 0:
        raise ValueError("Secondary validation needs a positive configured fit ceiling")
    cache_enabled = os.environ.get("FRANKEN_LLM_TOOLKIT", "1") != "0"
    cache = getattr(engine, "research_fit_cache", {}) if cache_enabled else {}
    terminal = getattr(engine, "_secondary_terminal_attempts", {})
    entries, new_keys = [], set()
    estimated, dispatch, reused, blocked = 0., 0., 0, 0
    for fold_index, fold in enumerate(folds):
        for side, record in (("baseline", baseline), ("candidate", current)):
            recipe = effective_config(record["candidate"], **_context(engine))
            identity = {"recipe": recipe, "split_hash": fold["split_hash"],
                "seed": engine.config.seed, "threads": engine.config.threads,
                "memory_mb": engine.config.memory_mb, "time_cap_seconds": cap}
            key = sha256(identity)
            cached = cached_secondary_fit(engine, key)
            failed = terminal.get(key)
            if cache_enabled and key in cache and cached is None:
                # Never turn corrupted or insufficient source evidence into an
                # implicit retry that could overwrite the original execution.
                failed = {"status": "invalid_cache_source", "trial_id": cache[key].get("trial_id")}
            if cached is not None:
                reused += 1
            elif failed is not None:
                blocked += 1
            elif key not in new_keys:
                dispatch = max(dispatch, estimated + cap)
                estimated += _estimate(engine, record, recipe, cap)
                new_keys.add(key)
            entries.append({"side": side, "fold": fold, "fold_index": fold_index,
                "record": record, "execution_identity": identity,
                "execution_identity_sha256": key, "time_cap_seconds": cap,
                "estimated_seconds": _estimate(engine, record, recipe, cap),
                "cached_fit": cached, "terminal_attempt": failed})
    return {"entries": entries, "required_new_fits": len(new_keys),
        "required_seconds": estimated, "dispatch_seconds": max(dispatch, estimated),
        "hard_next_cap": cap if new_keys else 0., "cached_fits": reused,
        "blocked_terminal_fits": blocked, "cache_enabled": cache_enabled}


def remember_secondary_fit(engine, entry, item):
    """Bind reusable/terminal evidence to its original physical execution."""
    key = entry["execution_identity_sha256"]
    source = copy.deepcopy(item)
    source["secondary_source_record_sha256"] = sha256(item)
    source["secondary_execution_identity"] = copy.deepcopy(entry["execution_identity"])
    source["secondary_execution_identity_sha256"] = key
    if completed_secondary_fit(source):
        if os.environ.get("FRANKEN_LLM_TOOLKIT", "1") != "0":
            if not hasattr(engine, "research_fit_cache"):
                engine.research_fit_cache = {}
            engine.research_fit_cache[key] = source
    else:
        if not hasattr(engine, "_secondary_terminal_attempts"):
            engine._secondary_terminal_attempts = {}
        engine._secondary_terminal_attempts[key] = source
    return source
