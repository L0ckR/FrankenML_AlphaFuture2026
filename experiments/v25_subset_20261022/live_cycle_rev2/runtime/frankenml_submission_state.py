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
        if not isinstance(state, dict) or state.get("schema_version") != 1:
            raise ValueError("Unknown submission provenance schema")
        if state.get("state_sha256") != _state_digest(state):
            raise ValueError("Submission provenance checksum mismatch")
        if (state.get("run_id") != run_id or state.get("task_path") != str(task_path)
                or state.get("output_path") != str(output_path)):
            raise ValueError("Submission provenance belongs to a different invocation or task")
        if state.get("task_sha256") != file_sha256(task_path):
            raise ValueError("Task description changed after loading")
        written = state.get("written_at_unix")
        if not isinstance(written, (int, float)) or not math.isfinite(written) or written < started_wall:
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
        weights, trial_ids, refits = [], [], 0
        for member in members:
            trial_id = member.get("trial_id", "")
            if not re.fullmatch(r"t\d{3,}_[0-9a-f]{8}", trial_id) or trial_id in trial_ids:
                raise ValueError("Invalid or repeated selected trial ID")
            weight = member.get("weight")
            if not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
                raise ValueError("Invalid selected model weight")
            full = member.get("full_data_refit") is True
            fit_id = "refit_" + trial_id if full else trial_id
            fit_path = directory / ("refits" if full else "trials") / fit_id / "evidence.json"
            if file_sha256(fit_path) != member.get("fit_evidence_sha256"):
                raise ValueError("Selected model evidence changed")
            evidence = _read_json(fit_path)
            if (evidence.get("trial_id") != fit_id or evidence.get("status") != "ok"
                    or evidence.get("training_completed") is not True
                    or (evidence.get("split_hash") == "full_training") != full):
                raise ValueError("Selected model lacks confirmed successful training")
            weights.append(weight)
            trial_ids.append(trial_id)
            refits += int(full)
        if trained and abs(sum(weights) - 1.0) > 1e-7:
            raise ValueError("Selected model weights do not sum to one")
        if (state.get("refits_successful") != refits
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
