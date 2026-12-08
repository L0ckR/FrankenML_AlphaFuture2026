"""Fixed startup readiness and one-use dispatch metadata; no model or network code.

The watcher persists one startup clock. Preparing/validating sources cannot
consume the subsequent 10800-second task budgets. A single exclusive grant
starts a 60-second dispatch window and fixes the overall audit deadline.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

STARTUP_SECONDS = 900
DISPATCH_SECONDS = 60
TASK_SECONDS = 10800
AUDIT_SECONDS = 300
MAX_TOTAL_SECONDS = STARTUP_SECONDS + DISPATCH_SECONDS + TASK_SECONDS + AUDIT_SECONDS


class StartupError(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise StartupError(reason)


def _number(value):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0, "invalid_clock_value")
    return value


def _sha(value):
    require(isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value), "invalid_sha256")
    return value


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _identity(value, host):
    require(isinstance(value, dict) and set(value) == {"pid", "start_ticks", "boot_id", "namespace"}, "invalid_identity_fields")
    require(type(value["pid"]) is int and value["pid"] > 0, "invalid_pid")
    ticks = value["start_ticks"]
    require((type(ticks) is int and ticks > 0) or (isinstance(ticks, str) and ticks.isdigit() and int(ticks) > 0), "invalid_start_ticks")
    require(value["boot_id"] == host["boot_id"] and value["namespace"] == host["namespace"], "identity_host_mismatch")
    return {**value, "start_ticks": str(ticks)}


def _binding(value):
    keys = {"protocol_sha256", "authorization_sha256", "candidate_sha256", "host", "supervisor", "watcher"}
    require(isinstance(value, dict) and set(value) == keys, "invalid_binding_fields")
    for key in ("protocol_sha256", "authorization_sha256", "candidate_sha256"):
        _sha(value[key])
    host = value["host"]
    require(isinstance(host, dict) and set(host) == {"boot_id", "namespace"}, "invalid_host_fields")
    require(isinstance(host["boot_id"], str) and bool(host["boot_id"])
            and isinstance(host["namespace"], str) and host["namespace"].startswith("pid:["), "invalid_host")
    result = copy.deepcopy(value)
    for role in ("supervisor", "watcher"):
        result[role] = _identity(value[role], host)
    require(result["supervisor"] != result["watcher"], "supervisor_and_watcher_not_distinct")
    return result


def make_startup_clock(started_at, start_monotonic):
    _number(started_at); _number(start_monotonic)
    return {"schema": "v41_rev14_startup_clock_v1", "started_at": started_at,
            "deadline_at": started_at + STARTUP_SECONDS, "startup_seconds": STARTUP_SECONDS,
            "started_monotonic": start_monotonic, "startup_deadline_monotonic": start_monotonic + STARTUP_SECONDS}


def validate_startup_clock(clock, now=None, now_monotonic=None):
    require(isinstance(clock, dict) and set(clock) == {"schema", "started_at", "deadline_at", "startup_seconds", "started_monotonic", "startup_deadline_monotonic"}, "invalid_startup_clock_fields")
    require(clock == make_startup_clock(clock["started_at"], clock["started_monotonic"]), "startup_clock_changed")
    if now is not None:
        _number(now); _number(now_monotonic)
        require(clock["started_monotonic"] <= now_monotonic <= clock["startup_deadline_monotonic"], "startup_deadline_exhausted_or_monotonic_reversed")
    return copy.deepcopy(clock)


def make_prepared(clock, binding, role, process, verification_sha256, prepared_at, prepared_monotonic):
    validate_startup_clock(clock, prepared_at, prepared_monotonic); expected = _binding(binding); _sha(verification_sha256)
    require(isinstance(role, str) and bool(role), "invalid_prepared_role")
    identity = _identity(process, expected["host"])
    if role == "supervisor":
        require(identity == expected["supervisor"], "prepared_supervisor_mismatch")
    else:
        require(identity not in (expected["supervisor"], expected["watcher"]), "prepared_wrapper_not_distinct")
    return {"schema": "v41_rev14_prepared_v1", "role": role, "process": identity,
            "startup_clock_sha256": _digest(clock), "binding_sha256": _digest(expected),
            "checks_complete": True, "verification_sha256": verification_sha256,
            "prepared_at": prepared_at, "prepared_monotonic": prepared_monotonic}


def _records(clock, binding, records, task_ids, now, now_monotonic):
    validate_startup_clock(clock, now, now_monotonic); expected = _binding(binding)
    require(isinstance(task_ids, (list, tuple)) and len(task_ids) == 2 and len(set(task_ids)) == 2
            and all(isinstance(x, str) and x and x != "supervisor" for x in task_ids), "invalid_task_roles")
    require(isinstance(records, list) and len(records) == 3, "incomplete_prepared_barrier")
    require({r.get("role") for r in records if isinstance(r, dict)} == {"supervisor", *task_ids}, "prepared_roles_mismatch")
    normalized = []
    for record in records:
        require(isinstance(record, dict), "invalid_prepared_record")
        required = make_prepared(clock, expected, record["role"], record["process"], record["verification_sha256"], record["prepared_at"], record["prepared_monotonic"])
        require(record == required and record["prepared_monotonic"] <= now_monotonic, "prepared_record_changed_or_future")
        normalized.append(required)
    identities = [r["process"] for r in normalized]
    require(len({_digest(x) for x in identities}) == 3, "duplicate_prepared_process")
    return expected, sorted(normalized, key=lambda r: r["role"]), sorted(task_ids)


def validate_prepared(clock, binding, records, task_ids, now, now_monotonic, identity_alive):
    expected, rows, tasks = _records(clock, binding, records, task_ids, now, now_monotonic)
    for process in [expected["supervisor"], expected["watcher"], *[r["process"] for r in rows]]:
        require(identity_alive(process) is True, "prepared_process_not_alive")
    return {"binding": expected, "prepared": rows, "task_ids": tasks}


def claim_marker_path(path):
    return Path(str(path) + ".claim")


def _publish(path, value):
    """Publish complete durable bytes atomically, without replacing a result."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=path.name + ".pending-", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, sort_keys=True, allow_nan=False); stream.write("\n")
        stream.flush(); os.fsync(stream.fileno())
    try:
        os.link(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try: os.fsync(descriptor)
        finally: os.close(descriptor)
    finally:
        temporary.unlink()


def _exclusive(path, build, failure_schema):
    """A durable claim marker consumes the attempt before building/publishing.

    The public record is absent until complete bytes are atomically linked.
    A process crash leaves the marker consumed; it never permits recreation.
    """
    path = Path(path)
    try:
        stream = claim_marker_path(path).open("x")
    except FileExistsError as exc:
        raise StartupError("exclusive_record_already_exists") from exc
    with stream:
        json.dump({"schema": "v41_rev14_exclusive_claim_v1", "destination": str(path.resolve()), "pid": os.getpid()}, stream)
        stream.write("\n")
        stream.flush(); os.fsync(stream.fileno())
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(descriptor)
    finally: os.close(descriptor)
    require(not path.exists(), "exclusive_result_already_exists")
    try:
        result = build()
    except Exception as exc:
        failure = {"schema": failure_schema, "status": "REJECTED", "error_type": type(exc).__name__}
        if isinstance(exc, StartupError): failure["reason"] = str(exc)
        _publish(path, failure)
        raise
    _publish(path, result)
    return result


def create_grant(path, clock, binding, records, task_ids, now, now_monotonic, identity_alive):
    def build():
        ready = validate_prepared(clock, binding, records, task_ids, now, now_monotonic, identity_alive)
        grant = {"schema": "v41_rev14_dispatch_grant_v1", "status": "GRANTED",
                 "startup_clock": copy.deepcopy(clock), **ready, "granted_at": now, "granted_monotonic": now_monotonic,
                 "dispatch_deadline_at": now + DISPATCH_SECONDS, "task_budget_seconds": TASK_SECONDS,
                 "audit_seconds": AUDIT_SECONDS, "hard_deadline_at": now + DISPATCH_SECONDS + TASK_SECONDS + AUDIT_SECONDS,
                 "dispatch_deadline_monotonic": now_monotonic + DISPATCH_SECONDS,
                 "hard_deadline_monotonic": now_monotonic + DISPATCH_SECONDS + TASK_SECONDS + AUDIT_SECONDS}
        grant["grant_sha256"] = _digest(grant)
        return grant
    return _exclusive(path, build, "v41_rev14_dispatch_grant_v1")


def validate_grant(grant, clock, binding, task_ids):
    """Immutable record validation only; valid after any owner process exits."""
    require(isinstance(grant, dict), "invalid_grant")
    keys = {"schema", "status", "startup_clock", "binding", "prepared", "task_ids", "granted_at", "granted_monotonic",
            "dispatch_deadline_at", "task_budget_seconds", "audit_seconds", "hard_deadline_at", "grant_sha256",
            "dispatch_deadline_monotonic", "hard_deadline_monotonic"}
    require(set(grant) == keys and grant["schema"] == "v41_rev14_dispatch_grant_v1" and grant["status"] == "GRANTED", "grant_not_issued")
    require(grant["startup_clock"] == clock and grant["binding"] == _binding(binding), "grant_binding_changed")
    expected, rows, tasks = _records(clock, binding, grant["prepared"], task_ids, grant["granted_at"], grant["granted_monotonic"])
    require(grant["task_ids"] == tasks and grant["prepared"] == rows, "grant_prepared_changed")
    require(grant["dispatch_deadline_at"] == grant["granted_at"] + DISPATCH_SECONDS
            and grant["task_budget_seconds"] == TASK_SECONDS and grant["audit_seconds"] == AUDIT_SECONDS
            and grant["hard_deadline_at"] == grant["granted_at"] + DISPATCH_SECONDS + TASK_SECONDS + AUDIT_SECONDS
            and grant["dispatch_deadline_monotonic"] == grant["granted_monotonic"] + DISPATCH_SECONDS
            and grant["hard_deadline_monotonic"] == grant["granted_monotonic"] + DISPATCH_SECONDS + TASK_SECONDS + AUDIT_SECONDS,
            "grant_deadline_changed")
    raw = {k: v for k, v in grant.items() if k != "grant_sha256"}
    require(grant["grant_sha256"] == _digest(raw), "grant_digest_changed")
    return copy.deepcopy(grant)


def validate_dispatch(grant, clock, binding, task_ids, task_id, process, now, now_monotonic, identity_alive):
    validated = validate_grant(grant, clock, binding, task_ids); _number(now); _number(now_monotonic)
    require(task_id in validated["task_ids"], "dispatch_task_unknown")
    require(validated["granted_monotonic"] <= now_monotonic <= validated["dispatch_deadline_monotonic"], "dispatch_late_or_monotonic_reversed")
    expected = validated["binding"]; process = _identity(process, expected["host"])
    record = next(r for r in validated["prepared"] if r["role"] == task_id)
    require(process == record["process"], "dispatch_wrapper_identity_changed")
    for identity in (process, expected["supervisor"], expected["watcher"]):
        require(identity_alive(identity) is True, "dispatch_process_not_alive")
    return {"schema": "v41_rev14_task_dispatch_claim_v1", "status": "CLAIMED", "grant_sha256": validated["grant_sha256"],
            "task_id": task_id, "process": process, "claimed_at": now, "claimed_monotonic": now_monotonic,
            "task_deadline_at": now + TASK_SECONDS, "hard_deadline_at": validated["hard_deadline_at"],
            "task_deadline_monotonic": now_monotonic + TASK_SECONDS, "hard_deadline_monotonic": validated["hard_deadline_monotonic"]}


def claim_dispatch(path, grant, clock, binding, task_ids, task_id, process, now, now_monotonic, identity_alive):
    return _exclusive(path, lambda: validate_dispatch(grant, clock, binding, task_ids, task_id, process, now, now_monotonic, identity_alive),
                      "v41_rev14_task_dispatch_claim_v1")
