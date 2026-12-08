"""Standard-library provenance checks for one supervisor invocation's CSV.

A diagnostic prior is never a trained submission. A trained checkpoint is
accepted only when its current-run metadata, CSV bytes, and actual successful
worker evidence all agree. This detects stale or accidentally changed files;
it is not an authentication boundary against a writer who controls this code.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import time
import uuid

from frankenml_journal import atomic_json
from frankenml_decisions import execution_validity_issues


def new_run_id() -> str:
    return time.strftime("%Y%m%dT%H%M%S", time.gmtime()) + "_" + uuid.uuid4().hex


def run_directory(task_path: Path, run_id: str) -> Path:
    if not re.fullmatch(r"\d{8}T\d{6}_[0-9a-f]{32}", run_id):
        raise ValueError("Invalid supervisor invocation ID")
    return Path(task_path).resolve().parent / "frankenml_runs" / run_id


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _state_digest(state: dict) -> str:
    payload = {key: value for key, value in state.items() if key != "state_sha256"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def write_state(path: Path, state: dict) -> dict:
    state = {**state, "schema_version": 1}
    state["state_sha256"] = _state_digest(state)
    atomic_json(path, state)
    return state


def _read_json(path: Path, limit: int = 1048576):
    with Path(path).open("rb") as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Provenance record exceeds its size limit")
    return json.loads(data)


def fit_capacity_incomplete(value) -> bool:
    """An explicit nested capacity failure cannot be erased by a fit counter."""
    if isinstance(value, dict):
        if (value.get("cooperative_deadline_reached") is True
                or value.get("fit_capacity_complete") is False
                or value.get("stop_reason") in {"deadline", "timeout", "time_budget_exhausted"}):
            return True
        return any(fit_capacity_incomplete(item) for item in value.values())
    return isinstance(value, list) and any(fit_capacity_incomplete(item) for item in value)


def validate_fit_provenance(evidence: dict, fit_id: str, *, full: bool) -> None:
    """Require the worker and final-refit proof the engine actually writes.

    A successful status or completed flag alone cannot establish execution.
    This validates saved metadata, not predictive quality or authenticity.
    """
    if not isinstance(evidence, dict):
        raise ValueError("Selected model evidence must be an object")
    if execution_validity_issues(evidence):
        raise ValueError("Selected model has explicit invalid execution evidence")
    execution = evidence.get("execution") or {}
    if (evidence.get("trial_id") != fit_id or evidence.get("status") != "ok"
            or any(evidence.get(key) is not True for key in
                   ("worker_started", "training_started", "training_completed"))
            or not isinstance(execution, dict) or execution.get("status") != "ok"
            or type(execution.get("returncode")) is not int or execution["returncode"] != 0):
        raise ValueError("Selected model lacks confirmed successful worker execution")
    split = evidence.get("split_hash")
    if (evidence.get("purpose") != ("full_refit" if full else "primary_search")
            or not isinstance(split, str) or not split
            or (split == "full_training") != full):
        raise ValueError("Selected model fit identity or purpose is inconsistent")
    if full:
        completion = evidence.get("refit_completion") or {}
        if (not isinstance(completion, dict)
                or any(completion.get(key) is not True for key in
                       ("complete", "full_training_rows", "fit_capacity_complete"))
                or completion.get("cooperative_deadline_reached") is not False
                or fit_capacity_incomplete(evidence.get("metadata"))):
            raise ValueError("Selected full-data refit lacks complete rows and fit-capacity proof")


def validate_member_weights(members: list) -> None:
    """Validate the locked composition before overwriting a trained artifact."""
    if not isinstance(members, list) or not 1 <= len(members) <= 5:
        raise ValueError("A trained submission must identify one to five selected models")
    ids, weights = set(), []
    for member in members:
        if not isinstance(member, dict):
            raise ValueError("Selected member must be an object")
        identity, weight = member.get("trial_id"), member.get("weight")
        if (not isinstance(identity, str) or not re.fullmatch(r"t\d{3,}_[0-9a-f]{8}", identity)
                or identity in ids):
            raise ValueError("Invalid or repeated selected trial ID")
        if type(weight) not in (int, float) or not math.isfinite(weight) or weight <= 0:
            raise ValueError("Invalid selected model weight")
        ids.add(identity); weights.append(weight)
    if abs(math.fsum(weights) - 1.0) > 1e-7:
        raise ValueError("Selected model weights do not sum to one")


def inspect_submission(task_path: Path, output_path: Path, run_id: str,
                       started_wall: float) -> dict:
    result = {"verified": False, "trained_prediction": False,
              "submission_ready": False, "reason": "missing_provenance",
              "run_id": run_id, "source": None,
              "selected_trial_ids": [], "refits_successful": 0,
              "full_refit_complete": False}
    task_path, output_path = Path(task_path).resolve(), Path(output_path).resolve()
    directory = run_directory(task_path, run_id)
    try:
        state = _read_json(directory / "submission_state.json")
        if not isinstance(state, dict) or type(state.get("schema_version")) is not int or state["schema_version"] != 1:
            raise ValueError("Unknown submission provenance schema")
        if state.get("state_sha256") != _state_digest(state):
            raise ValueError("Submission provenance checksum mismatch")
        if (state.get("run_id") != run_id or state.get("task_path") != str(task_path)
                or state.get("output_path") != str(output_path)):
            raise ValueError("Submission provenance belongs to a different invocation or task")
        if state.get("task_sha256") != file_sha256(task_path):
            raise ValueError("Task description changed after loading")
        written = state.get("written_at_unix")
        if type(written) not in (int, float) or not math.isfinite(written) or written < started_wall:
            raise ValueError("Submission provenance predates the current invocation")
        trained = state.get("trained_prediction") is True
        source = state.get("source")
        if source not in {"emergency_prior", "selected_validation_models", "full_data_refit"}:
            raise ValueError("Unknown submission source")
        if trained != (source != "emergency_prior"):
            raise ValueError("Submission source contradicts its training status")
        artifact = output_path if trained else directory / "emergency_prior.csv"
        if state.get("artifact_path") != str(artifact):
            raise ValueError("Submission artifact path mismatch")
        stat = artifact.stat()
        if stat.st_size != state.get("csv_bytes") or file_sha256(artifact) != state.get("csv_sha256"):
            raise ValueError("Submission CSV changed or does not match its provenance")
        members = state.get("members")
        if not isinstance(members, list) or len(members) > 5 or bool(members) != trained:
            raise ValueError("Submission does not identify the trained models used")
        if trained:
            validate_member_weights(members)
        weights, trial_ids, refits = [], [], 0
        for member in members:
            trial_id = member.get("trial_id", "")
            if not re.fullmatch(r"t\d{3,}_[0-9a-f]{8}", trial_id) or trial_id in trial_ids:
                raise ValueError("Invalid or repeated selected trial ID")
            weight = member.get("weight")
            if not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
                raise ValueError("Invalid selected model weight")
            if type(member.get("full_data_refit")) is not bool:
                raise ValueError("Selected model refit flag must be Boolean")
            full = member["full_data_refit"]
            if full != (source == "full_data_refit"):
                raise ValueError("Submission source contradicts selected model refit provenance")
            fit_id = "refit_" + trial_id if full else trial_id
            fit_path = directory / ("refits" if full else "trials") / fit_id / "evidence.json"
            if file_sha256(fit_path) != member.get("fit_evidence_sha256"):
                raise ValueError("Selected model evidence changed")
            evidence = _read_json(fit_path)
            validate_fit_provenance(evidence, fit_id, full=full)
            weights.append(weight)
            trial_ids.append(trial_id)
            refits += int(full)
        if trained and abs(sum(weights) - 1.0) > 1e-7:
            raise ValueError("Selected model weights do not sum to one")
        if (type(state.get("refits_successful")) is not int or state["refits_successful"] != refits
                or state.get("full_refit_complete") is not bool(trained and refits == len(members))):
            raise ValueError("Full-data refit claim does not match the selected models")
        result.update(verified=True, trained_prediction=trained, submission_ready=trained,
                      reason="ok" if trained else "emergency_prior_only",
                      source=source, csv_sha256=state["csv_sha256"], csv_bytes=stat.st_size,
                      selected_trial_ids=trial_ids, refits_successful=refits,
                      selected_models=len(members), full_refit_complete=bool(trained and refits == len(members)),
                      artifact_path=str(artifact))
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        result["reason"] = f"{type(exc).__name__}: {exc}"
    return result


def training_summary(directory: Path) -> dict:
    """Expose short actual trial failures at the top level, including crashes."""
    summary = {"trials_attempted": None, "trials_successful": None,
               "refits_attempted": None, "refits_successful": None,
               "trial_failures": []}
    try:
        rows = _read_json(Path(directory) / "trials.json", 4194304)
        if isinstance(rows, list):
            summary.update(trials_attempted=len(rows),
                           trials_successful=sum(row.get("status") == "ok" and row.get("training_completed") is True for row in rows))
            summary["trial_failures"] = [
                {"trial_id": row.get("trial_id"), "family": row.get("candidate", {}).get("family"),
                 "status": row.get("status"), "error": str(row.get("error", ""))[-1200:]}
                for row in rows if row.get("status") != "ok"][-3:]
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    try:
        refits = _read_json(Path(directory) / "refits.json", 2097152)
        if isinstance(refits, list):
            summary.update(refits_attempted=len(refits),
                           refits_successful=sum(row.get("status") == "ok" and row.get("training_completed") is True for row in refits))
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return summary
