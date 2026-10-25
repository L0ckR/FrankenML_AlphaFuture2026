"""Owner-side admission, reservations and observations for an async harness.

This module starts no processes and performs no API, model, or data access.
Planner still validates the actual delivered payload/claims and executable
recipe. Engine owns counters, graph admission, split isolation and publication.
The helpers must run on that single owner, never inside the HTTP transport.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import math
import re
import threading
import time

from frankenml_candidates import effective_config, semantic_fingerprint
from frankenml_decisions import build_decision_state, candidate_decision
from frankenml_journal import json_default


_TASKS = {"classification", "regression", "ranking", "clustering", "anomaly_detection"}
_SUPERVISED = {"classification", "regression"}
_ID = re.compile(r"[A-Za-z0-9_.:@-]{1,160}\Z")
_COUNTS = ("primary_fits", "secondary_fits", "api_calls", "output_tokens")
# Metadata safety bounds cover the time policy's emergency work ceilings.
# They do not truncate dependency identities or negative evidence.
MAX_PRIMARY_RECORDS = 10000
MAX_OBSERVATION_BYTES = 16 * 1024 * 1024
MAX_LIFECYCLE_INTERVALS = 65536


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      default=json_default, allow_nan=False)


def _sha(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _id(value):
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError("Expected bounded opaque identity, not free text")
    return value


def _seconds(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError("Expected finite nonnegative seconds")
    return float(value)


def _count(value):
    if type(value) is not int or value < 0:
        raise ValueError("Expected nonnegative integer count")
    return value


def builtin_allowance(trial_seconds, wall_remaining, final_reserve_seconds, *,
                      active_cycle_seconds=0., safety_seconds=8.):
    """Spend only wall time outside finalization and already admitted cycles.

    The caller owns the final reserve estimate, including actual outstanding
    checks when no cycle holds them. A failed *future* cycle admission does not
    reserve resources. Negative remaining wall is an exhausted deadline; all
    other supplied budgets must be finite and nonnegative.
    """
    if type(wall_remaining) not in (float, int) or not math.isfinite(wall_remaining):
        raise ValueError("Expected finite remaining wall time")
    available = (wall_remaining - _seconds(final_reserve_seconds)
                 - _seconds(active_cycle_seconds) - _seconds(safety_seconds))
    return min(_seconds(trial_seconds), max(0., available))


def _context(task_type, metric, task_metadata):
    if task_type not in _TASKS:
        raise ValueError("Unsupported declared task type")
    return {"task_type": task_type, "metric": _id(metric), "task_metadata": task_metadata or {}}


def _index(history):
    if not isinstance(history, (list, tuple)) or len(history) > MAX_PRIMARY_RECORDS:
        raise ValueError("Bounded primary history required")
    result = {}
    for record in history:
        if not isinstance(record, dict):
            raise ValueError("History record must be an object")
        if record.get("purpose", "primary_search") != "primary_search":
            continue
        key = _id(record.get("trial_id"))
        if key in result:
            raise ValueError("Duplicate primary trial identity")
        result[key] = record
    return result


def _ancestry(identifiers, indexed):
    found, active = set(), set()
    # An iterative DFS keeps the complete closure without Python's recursion
    # ceiling rejecting an otherwise valid long sequence of experiments.
    for identifier in identifiers:
        stack = [(identifier, False)]
        while stack:
            key, exiting = stack.pop()
            _id(key)
            if exiting:
                active.remove(key)
                found.add(key)
                continue
            if key in active or key not in indexed:
                raise ValueError("Unknown or cyclic recipe ancestry")
            if key in found:
                continue
            if len(found) + len(active) >= MAX_PRIMARY_RECORDS:
                raise ValueError("Ancestry exceeds bounded admission scope")
            active.add(key)
            candidate = indexed[key]["candidate"]
            refs = candidate.get("reference_ids", [])
            if not isinstance(refs, (list, tuple)) or len(refs) > 16:
                raise ValueError("Invalid ancestor references")
            stack.append((key, True))
            parents = [candidate.get("parent_id"), *refs]
            stack.extend((parent, False) for parent in reversed(parents) if parent is not None)
    return found


def _parent_identity(record, context):
    recipe = effective_config(record["candidate"], **context)
    return {"trial_id": record["trial_id"], "status": record.get("status"),
            "split_hash": record.get("split_hash"),
            "semantic_fingerprint": semantic_fingerprint(record["candidate"], **context),
            "feature_code_sha256": recipe.get("feature_code_sha256"),
            "record_sha256": _sha(record)}


def _adverse(state):
    result = {}
    for key, row in state["recipes"].items():
        tokens = {_sha({"primary_failure_id": value}) for value in row["primary_failure_ids"]}
        for comparison in row["comparisons"]:
            if comparison["state"] in {"rejected", "inconclusive"}:
                # A cached replay of the same measured pair is not new evidence.
                measured = {k: v for k, v in comparison.items()
                            if k not in {"research_id", "source_sha256"}}
                tokens.add(_sha(measured))
        if tokens:
            result[key] = sorted(tokens)
    return result


@dataclass(frozen=True)
class Observation:
    """Immutable owner observation; the separately sealed LLM payload is external."""
    payload_json: str
    sha256: str

    def __post_init__(self):
        if (not isinstance(self.payload_json, str)
                or len(self.payload_json.encode()) > MAX_OBSERVATION_BYTES):
            raise ValueError("Observation exceeds metadata bound")
        parsed = json.loads(self.payload_json)
        if (parsed.get("schema_version") != 1 or _json(parsed) != self.payload_json
                or hashlib.sha256(self.payload_json.encode()).hexdigest() != self.sha256):
            raise ValueError("Observation identity mismatch")

    def as_dict(self):
        return json.loads(self.payload_json)


def freeze_observation(profile, history, parents, research_results, *, split_hash,
                       task_type, metric, task_metadata=None, delivered_fact_ids=()):
    """Hash raw sources; retain only identities, ancestry and adverse fact hashes.

    Caller supplies development-only profile/history and the actual visible
    parent records (or IDs). No raw profile, recipe source, errors or credentials
    are copied into the pending observation. Planner remains the wire auditor.
    """
    context = _context(task_type, metric, task_metadata)
    indexed = _index(history)
    if not isinstance(parents, (list, tuple)) or not 1 <= len(parents) <= 16:
        raise ValueError("One to sixteen visible measured parents required")
    ids = []
    for parent in parents:
        key = _id(parent.get("trial_id") if isinstance(parent, dict) else parent)
        if key in ids or key not in indexed or indexed[key].get("status") != "ok":
            raise ValueError("Parent must be a distinct successful primary trial")
        if isinstance(parent, dict) and _sha(parent) != _sha(indexed[key]):
            raise ValueError("Supplied parent differs from primary history")
        if indexed[key].get("split_hash") != split_hash:
            raise ValueError("Parent split differs from current development split")
        ids.append(key)
    ancestors = _ancestry(ids, indexed)
    facts = sorted({_id(value) for value in delivered_fact_ids})
    if len(facts) > 2048:
        raise ValueError("Too many delivered fact IDs")
    state = build_decision_state(history, research_results, **context)
    payload = {"schema_version": 1, "scope": "development_admission_only",
        "split_hash": _id(split_hash), "context_sha256": _sha(context),
        "profile_sha256": _sha(profile), "history_sha256": _sha(history),
        "research_sha256": _sha(research_results), "parent_ids": ids,
        "parents": {key: _parent_identity(indexed[key], context) for key in sorted(ancestors)},
        "history_record_hashes": {key: _sha(row) for key, row in indexed.items()},
        "adverse": _adverse(state), "delivered_fact_ids": facts,
        "publication_authorized": False}
    encoded = _json(payload)
    return Observation(encoded, hashlib.sha256(encoded.encode()).hexdigest())


def revalidate_reply(observation, candidate, history, research_results, *, profile,
                     split_hash, task_type, metric, task_metadata=None,
                     claimed_fact_ids=(), seen=(), pending=()):
    """Revalidate against current trusted state, without inventing newer claims.

    An already-known negative ancestor does not ban a changed descendant. A
    relevant adverse result arriving after dispatch requires a fresh decision.
    This receipt admits only a search proposal, never final selection.
    """
    receipt = {"accepted": False, "reason": "invalid_observation_or_recipe",
               "observation_sha256": getattr(observation, "sha256", None),
               "publication_authorized": False}
    try:
        if not isinstance(observation, Observation):
            return receipt
        snap = observation.as_dict()
        context = _context(task_type, metric, task_metadata)
        key = semantic_fingerprint(candidate, **context)
        receipt["semantic_fingerprint"] = key

        def reject(reason):
            receipt["reason"] = reason
            return receipt

        if snap["split_hash"] != split_hash or snap["context_sha256"] != _sha(context):
            return reject("split_or_task_context_changed")
        if snap["profile_sha256"] != _sha(profile):
            return reject("profile_changed")
        if not set(claimed_fact_ids) <= set(snap["delivered_fact_ids"]):
            return reject("claim_not_in_frozen_observation")
        indexed = _index(history)
        parent = candidate.get("parent_id")
        ensemble = candidate.get("family") == "llm_ensemble"
        if ensemble:
            # Composite recipes come only from trusted resolution of observed
            # trial IDs. Their parents may be inspected older trials, outside
            # the three current top parents, but never outside this snapshot.
            from frankenml_ensemble_tools import verify_ensemble_candidate
            verify_ensemble_candidate(candidate, history, task_type)
        if parent not in (snap["history_record_hashes"] if ensemble else snap["parent_ids"]):
            return reject("parent_not_in_frozen_observation")
        refs = candidate.get("reference_ids", [])
        if not isinstance(refs, (list, tuple)) or len(refs) > 16:
            return reject("invalid_recipe_references")
        dependencies = _ancestry([parent, *refs], indexed)
        for identifier in dependencies:
            if snap["history_record_hashes"].get(identifier) != _sha(indexed[identifier]):
                return reject("parent_or_ancestor_identity_changed")
        if key in set(seen) or key in set(pending):
            return reject("semantic_duplicate")
        state = build_decision_state(history, research_results, **context)
        decision = candidate_decision(candidate, state)
        affected = {key, *(semantic_fingerprint(indexed[i]["candidate"], **context) for i in dependencies)}
        current = _adverse(state)
        new = sorted(k for k in affected if set(current.get(k, ())) - set(snap["adverse"].get(k, ())))
        if new:
            receipt["changed_adverse_recipe_fingerprints"] = new[:16]
            receipt["omitted_changed_adverse_count"] = max(0, len(new) - 16)
            return reject("relevant_adverse_evidence_changed")
        if decision["state"] == "rejected":
            return reject("exact_recipe_rejected")
        receipt.update(accepted=True, reason="admitted_for_search",
            stale_history=snap["history_sha256"] != _sha(history),
            stale_research=snap["research_sha256"] != _sha(research_results),
            requires_revalidation=decision["requires_revalidation"],
            negative_ancestor_count=len(decision["negative_ancestor_refs"]),
            parent_id=parent)
        return receipt
    except (ValueError, TypeError, KeyError, OverflowError):
        # No unbounded exception text, raw code, profile or secrets in receipts.
        return receipt


def revalidate_action(observation, action, history, *, profile, split_hash,
                      task_type, metric, task_metadata=None, claimed_fact_ids=()):
    """Bind a research request to immutable, previously observed target recipes.

    Newly available adverse evidence does not prohibit asking for diagnostics.
    The result must return through a new feedback observation; this admission
    neither admits a model candidate nor authorizes final selection. Engine
    still owns tool availability, action cost/cache and actual execution.
    """
    receipt = {"accepted": False, "reason": "invalid_observation_or_action",
        "observation_sha256": getattr(observation, "sha256", None),
        "publication_authorized": False, "model_candidate_admitted": False}
    try:
        if not isinstance(observation, Observation):
            return receipt
        from frankenml_skills import validate_research_action
        snap = observation.as_dict()
        context = _context(task_type, metric, task_metadata)

        def reject(reason):
            receipt["reason"] = reason
            return receipt

        if snap["split_hash"] != split_hash or snap["context_sha256"] != _sha(context):
            return reject("split_or_task_context_changed")
        if snap["profile_sha256"] != _sha(profile):
            return reject("profile_changed")
        if not set(claimed_fact_ids) <= set(snap["delivered_fact_ids"]):
            return reject("claim_not_in_frozen_observation")
        checked = validate_research_action(action, history, task_type=task_type)
        indexed = _index(history)
        targets = [checked[k] for k in ("trial_id", "baseline_trial_id") if checked.get(k) is not None]
        targets.extend(checked.get("member_ids", []))
        if any(key not in snap["history_record_hashes"] for key in targets):
            return reject("tool_target_not_in_frozen_history")
        dependencies = _ancestry(targets, indexed)
        if any(snap["history_record_hashes"].get(key) != _sha(indexed[key]) for key in dependencies):
            return reject("tool_target_or_ancestor_identity_changed")
        receipt.update(accepted=True, reason="admitted_for_research", tool=checked["tool"],
            action_sha256=_sha(checked), target_ids=targets,
            stale_history=snap["history_sha256"] != _sha(history),
            fresh_feedback_required=True)
        return receipt
    except (ValueError, TypeError, KeyError, OverflowError):
        return receipt


class RecipeRegistry:
    """Supplemental owner-side dedup; Engine graph remains authoritative."""
    def __init__(self, max_pending=2):
        if type(max_pending) is not int or not 1 <= max_pending <= 16:
            raise ValueError("Invalid pending bound")
        self.max_pending, self._owner = max_pending, threading.get_ident()
        self._pending, self._attempted = {}, set()

    def _check(self):
        if self._owner != threading.get_ident():
            raise RuntimeError("Only the coordinator owner may change registry")

    @property
    def pending(self):
        return frozenset(self._pending)

    @property
    def attempted(self):
        return frozenset(self._attempted)

    def reserve(self, key, observation_id, parent_id=None):
        self._check(); _id(key); _id(observation_id)
        if parent_id is not None:
            _id(parent_id)
        if key in self._pending or key in self._attempted:
            return {"accepted": False, "reason": "semantic_duplicate"}
        if len(self._pending) >= self.max_pending:
            return {"accepted": False, "reason": "pending_capacity"}
        self._pending[key] = {"semantic_fingerprint": key,
            "observation_sha256": observation_id, "parent_id": parent_id}
        return {"accepted": True, "reason": "reserved"}

    def finish(self, key, *, attempted=True):
        self._check()
        if type(attempted) is not bool or key not in self._pending:
            raise ValueError("Unknown reservation or invalid attempted flag")
        row = self._pending.pop(key)
        if attempted:
            self._attempted.add(key)
        return {**row, "attempted": attempted, "reason": "attempted" if attempted else "discarded_without_fit"}

    def metadata(self):
        return {"pending": [dict(row) for row in self._pending.values()],
                "attempted_count": len(self._attempted), "max_pending": self.max_pending}


@dataclass(frozen=True)
class CyclePhase:
    name: str
    primary_fits: int = 0
    secondary_fits: int = 0
    api_calls: int = 0
    output_tokens: int = 0
    wall_seconds: float = 0.

    def __post_init__(self):
        _id(self.name)
        for key in _COUNTS:
            _count(getattr(self, key))
        _seconds(self.wall_seconds)


@dataclass(frozen=True)
class CycleCost:
    phases: tuple[CyclePhase, ...]

    def __post_init__(self):
        if (not isinstance(self.phases, tuple) or not 1 <= len(self.phases) <= 16
                or any(not isinstance(p, CyclePhase) for p in self.phases)
                or len({p.name for p in self.phases}) != len(self.phases)):
            raise ValueError("Distinct bounded immutable phases required")

    @classmethod
    def for_task(cls, task_type, *, request_tokens, request_seconds, fit_seconds,
                 secondary_fit_seconds=0., coder_tokens=0, coder_seconds=0.,
                 feedback_tokens, feedback_seconds):
        if task_type not in _TASKS:
            raise ValueError("Unsupported task type")
        if any(_seconds(v) <= 0 for v in (request_seconds, fit_seconds, feedback_seconds)):
            raise ValueError("Complete cycle requires positive request/fit/feedback estimates")
        if min(_count(request_tokens), _count(feedback_tokens)) <= 0:
            raise ValueError("API output reservations must be positive")
        if bool(_count(coder_tokens)) != bool(_seconds(coder_seconds)):
            raise ValueError("Coder time and output must be reserved together")
        phases = [CyclePhase("request", api_calls=1, output_tokens=request_tokens, wall_seconds=request_seconds)]
        if coder_tokens:
            phases.append(CyclePhase("coder", api_calls=1, output_tokens=coder_tokens, wall_seconds=coder_seconds))
        phases.append(CyclePhase("primary", primary_fits=1, wall_seconds=fit_seconds))
        if task_type in _SUPERVISED:
            if _seconds(secondary_fit_seconds) <= 0:
                raise ValueError("Supervised two-fold paired comparison requires four fit estimates")
            phases.append(CyclePhase("secondary", secondary_fits=4, wall_seconds=4 * secondary_fit_seconds))
        else:
            _seconds(secondary_fit_seconds)
        phases.append(CyclePhase("feedback", api_calls=1, output_tokens=feedback_tokens, wall_seconds=feedback_seconds))
        return cls(tuple(phases))

    def totals(self):
        return {key: sum(getattr(p, key) for p in self.phases) for key in (*_COUNTS, "wall_seconds")}


@dataclass(frozen=True)
class LiveBudget:
    primary_remaining: int
    secondary_remaining: int
    api_remaining: int
    output_remaining: int
    wall_remaining: float
    finalization_seconds: float = 0.
    final_review_seconds: float = 0.
    final_review_calls: int = 1
    final_review_tokens: int = 0

    def __post_init__(self):
        for key in ("primary_remaining", "secondary_remaining", "api_remaining",
                    "output_remaining", "final_review_calls", "final_review_tokens"):
            _count(getattr(self, key))
        for key in ("wall_remaining", "finalization_seconds", "final_review_seconds"):
            _seconds(getattr(self, key))


@dataclass(frozen=True)
class CycleLease:
    lease_id: str
    cost: CycleCost
    remaining_phases: tuple[str, ...]
    receipts_json: tuple[str, ...] = ()
    closed: bool = False

    def __post_init__(self):
        _id(self.lease_id)
        if (not isinstance(self.cost, CycleCost) or not isinstance(self.remaining_phases, tuple)
                or len(set(self.remaining_phases)) != len(self.remaining_phases)
                or set(self.remaining_phases) - {p.name for p in self.cost.phases}
                or not isinstance(self.receipts_json, tuple) or type(self.closed) is not bool
                or self.closed and self.remaining_phases):
            raise ValueError("Invalid lease state")

    def held(self):
        return {key: sum(getattr(p, key) for p in self.cost.phases if p.name in self.remaining_phases)
                for key in (*_COUNTS, "wall_seconds")}

    def consume(self, phase, *, actual_output_tokens=None, output_usage_known=None, status="ok"):
        """Release a phase hold AFTER Engine charged live attempted resources.

        Failures still consume their actual attempts. Unknown API usage charges
        its reserved output, or the caller's explicit accounted charge with
        output_usage_known=False. A counter delta is not itself measured usage.
        Known overshoot is recorded, not hidden or capped.
        This is an accounting receipt, not proof every paired fit succeeded.
        """
        if self.closed or phase not in self.remaining_phases:
            raise ValueError("Phase already consumed or lease closed")
        if status not in {"ok", "failed", "timeout", "cancelled", "partial"}:
            raise ValueError("Invalid terminal phase status")
        item = next(p for p in self.cost.phases if p.name == phase)
        if actual_output_tokens is not None:
            _count(actual_output_tokens)
        if output_usage_known is not None and type(output_usage_known) is not bool:
            raise ValueError("Usage-known flag must be boolean or absent")
        if not item.api_calls and actual_output_tokens not in (0, None):
            raise ValueError("Model phase cannot report API output")
        if item.api_calls and output_usage_known is True and actual_output_tokens is None:
            raise ValueError("Known API usage requires a measured count")
        known = (actual_output_tokens is not None if output_usage_known is None else output_usage_known)
        if not item.api_calls:
            known = True
        charge = item.output_tokens if actual_output_tokens is None else actual_output_tokens
        receipt = {"phase": phase, "status": status, "live_already_charged": True,
            "output_usage_known": known,
            "output_charge_source": "not_applicable" if not item.api_calls else
                "measured" if known else "accounted_unknown_usage",
            "output_charge": charge, "reserved_output_tokens": item.output_tokens,
            "output_reservation_exceeded": charge > item.output_tokens,
            "paired_success_established": False}
        remaining = tuple(p for p in self.remaining_phases if p != phase)
        return replace(self, remaining_phases=remaining,
            receipts_json=(*self.receipts_json, _json(receipt)), closed=not remaining)

    def release(self, reason):
        if self.closed:
            raise ValueError("Lease already closed")
        receipt = {"reason": _id(reason), "released_without_execution": list(self.remaining_phases)}
        return replace(self, remaining_phases=(), receipts_json=(*self.receipts_json, _json(receipt)), closed=True)

    def skip(self, phase, reason):
        """Release one unexecuted phase, without claiming a fit/API charge."""
        if self.closed or phase not in self.remaining_phases:
            raise ValueError("Phase already consumed or lease closed")
        receipt = {"phase": phase, "status": "skipped", "reason": _id(reason),
            "live_already_charged": False, "actual_primary_fits": 0,
            "actual_secondary_fits": 0, "actual_api_calls": 0, "output_charge": 0,
            "paired_success_established": False}
        remaining = tuple(p for p in self.remaining_phases if p != phase)
        return replace(self, remaining_phases=remaining,
            receipts_json=(*self.receipts_json, _json(receipt)), closed=not remaining)


def reserve_cycle(lease_id, cost, live, active_leases=()):
    """Conservative serial wall sum; do not credit unmeasured future overlap."""
    _id(lease_id)
    if not isinstance(cost, CycleCost) or not isinstance(live, LiveBudget):
        raise ValueError("CycleCost and LiveBudget required")
    leases = tuple(active_leases)
    if (len(leases) > 16 or any(not isinstance(v, CycleLease) for v in leases)
            or len({v.lease_id for v in leases}) != len(leases)
            or any(v.lease_id == lease_id for v in leases)):
        raise ValueError("Duplicate or invalid active lease")
    held = {key: sum(v.held()[key] for v in leases if not v.closed) for key in (*_COUNTS, "wall_seconds")}
    required = cost.totals()
    available = {"primary_fits": live.primary_remaining, "secondary_fits": live.secondary_remaining,
        "api_calls": live.api_remaining - live.final_review_calls,
        "output_tokens": live.output_remaining - live.final_review_tokens,
        "wall_seconds": live.wall_remaining - live.finalization_seconds - live.final_review_seconds}
    remaining = {key: available[key] - held[key] for key in available}
    insufficient = [key for key in required if required[key] > remaining[key]]
    receipt = {"accepted": not insufficient, "reason": "reserved" if not insufficient else "insufficient_cycle_budget",
        "insufficient": insufficient, "required": required, "available_after_existing_holds_and_final_reserves": remaining,
        "wall_policy": "serial_upper_estimate_no_overlap_credit", "publication_authorized": False}
    if insufficient:
        return None, receipt
    return CycleLease(lease_id, cost, tuple(p.name for p in cost.phases)), receipt


def _union(intervals):
    result = []
    for start, end in sorted(intervals):
        if not result or start > result[-1][1]:
            result.append([start, end])
        else:
            result[-1][1] = max(result[-1][1], end)
    return result


class HarnessJournal:
    """Owner-only lifecycle receipts with measured monotonic interval overlap.

    The owner supplies actual dispatch/collection times by calling start/finish.
    Intervals measure observation boundaries, not CPU time or provider work.
    Only allowlisted opaque metadata enters the optional Journal.emit callback.
    """
    def __init__(self, emit=None, clock=time.monotonic):
        self._emit, self._clock, self._owner = emit, clock, threading.get_ident()
        self._origin = _seconds(clock())
        self._active, self._finished = {}, []
        self._seen = set()
        self._sequence = 0

    def _check(self):
        if threading.get_ident() != self._owner:
            raise RuntimeError("Only the coordinator owner may journal lifecycle")

    def _event(self, event, **metadata):
        self._sequence += 1
        row = {"sequence": self._sequence, **metadata}
        if self._emit:
            self._emit(event, **row)
        return {"event": event, **row}

    def start(self, kind, identifier, **metadata):
        self._check(); _id(identifier)
        if kind not in {"http", "model", "secondary", "refit"}:
            raise ValueError("Unknown execution kind")
        allowed = {"request_id", "trial_id", "observation_sha256", "semantic_fingerprint", "phase", "lease_id"}
        if set(metadata) - allowed:
            raise ValueError("Non-allowlisted lifecycle metadata")
        for value in metadata.values():
            _id(value)
        if identifier in self._seen:
            raise ValueError("Duplicate execution identity")
        if len(self._active) >= 16 or len(self._seen) >= MAX_LIFECYCLE_INTERVALS:
            raise ValueError("Bounded lifecycle capacity exceeded")
        stamp = _seconds(self._clock())
        if stamp < self._origin:
            raise ValueError("Monotonic clock moved backwards")
        self._seen.add(identifier)
        self._active[identifier] = {"kind": kind, "identifier": identifier, "start": stamp, **metadata}
        return self._event("harness_execution_started", kind=kind, identifier=identifier,
                           monotonic_seconds=stamp, **metadata)

    def finish(self, kind, identifier, status):
        self._check()
        row = self._active.get(identifier)
        if row is None or row["kind"] != kind or status not in {"ok", "failed", "timeout", "cancelled"}:
            raise ValueError("Unknown interval or terminal status")
        stamp = _seconds(self._clock())
        if stamp < row["start"]:
            raise ValueError("Monotonic clock moved backwards")
        self._active.pop(identifier)
        self._finished.append({**row, "end": stamp, "status": status})
        return self._event("harness_execution_finished", kind=kind, identifier=identifier,
            monotonic_seconds=stamp, duration_seconds=stamp-row["start"], status=status)

    def summary(self):
        self._check()
        http = _union([(r["start"], r["end"]) for r in self._finished if r["kind"] == "http"])
        models = _union([(r["start"], r["end"]) for r in self._finished if r["kind"] != "http"])
        overlap = sum(max(0., min(a1, b1)-max(a0, b0)) for a0,a1 in http for b0,b1 in models)
        return {"completed_intervals": len(self._finished),
            "active": [{k:v for k,v in row.items() if k != "start"} for row in self._active.values()],
            "http_interval_seconds": sum(b-a for a,b in http),
            "model_interval_seconds": sum(b-a for a,b in models), "overlap_seconds": overlap,
            "overlap_scope": "completed_owner_observed_intervals_not_cpu_or_provider_time",
            "active_intervals_excluded": True, "quality_improvement_established": False}
