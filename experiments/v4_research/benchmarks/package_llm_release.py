"""Package the frozen LLM experiment only after all release evidence is ready.

This stdlib-only tool performs no API call, model training, metric scoring, or
credential lookup. Original evidence bytes are retained. The main comparison
and its independent verifier must pass; the selected full-public summary is
checked separately. --help does not inspect evidence or create any files.

Example, after verification and both selected full-public runs have finished:
    python benchmarks/package_llm_release.py \
        --full-summary benchmarks/full_selected_full_public_results.json \
        --outputdir ../deliverables_llm
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import sys
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {"offline", "legacy", "adaptive"}
TASKS = {"regression", "classification"}
MANIFEST = "release_manifest.json"
CORE_GATES = {
    "completed", "source_unchanged", "inputs_unchanged", "inner_split_fixed",
    "duplicate_overlap_zero", "all_classes_represented", "metric_fixed",
    "common_config_matches", "wall_budget", "cpu_limit", "memory_limit",
    "trial_budget", "call_budget", "output_token_budget", "configured_llm_limits",
    "mode_matches", "transport_matches", "offline_zero_calls",
    "no_features_execution_when_disabled", "origin_instrumented",
    "submission_valid", "no_credential_in_generated_text",
}
FULL_GATES = {"full_training_row_count", "full_test_row_count",
              "prediction_matches_submission", "selected_provenance_unchanged"}
RUN_REQUIRED = (
    "report.json", "profile.json", "config.json", "trials.json", "refits.json",
    "events.jsonl", "llm_events.jsonl", "split.npz", "selection.json",
    "selected_predictions.npz",
)
RUN_EXTENSIONS = {".json", ".jsonl", ".npz", ".py", ".log", ".txt"}
DOCUMENT_EXTENSIONS = {".md", ".txt", ".pdf", ".png", ".svg", ".html", ".css", ".js"}
VALIDATION_EXTENSIONS = {".json", ".jsonl", ".log", ".md", ".txt", ".png", ".svg"}
DENIED_DIRECTORIES = {"venv", "__pycache__", "node_modules", "models", "secrets", "tmp", "temp"}
DENIED_NAMES = {"train.csv", "test.csv", "sample_submission.csv"}
REQUIRED_SCRIPTS = (
    "llm_benchmark.py", "llm_components.py", "llm_full_public.py",
    "probe_opencode.py", "live_planner_smoke.py", "verify_llm_results.py",
    "package_llm_release.py", "live_coder_smoke.py",
)


class ReleaseError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise ReleaseError(message)


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def source_files(directory):
    directory = Path(directory)
    files = sorted([directory / "solution.py", *(directory / "frankenml").glob("*.py")])
    require(len(files) > 1 and all(path.is_file() for path in files), "Source snapshot is incomplete")
    for path in files:
        required_file(path)
    return files


def source_hash(directory):
    result = hashlib.sha256()
    for path in source_files(directory):
        result.update(path.name.encode())
        result.update(path.read_bytes())
    return result.hexdigest()


def member_name(value):
    value = str(value)
    path = PurePosixPath(value)
    require(value and path.parts and not path.is_absolute() and ".." not in path.parts
            and "\\" not in value and "\x00" not in value, "Unsafe archive path")
    return path.as_posix()


def safe_name(value):
    name = member_name(value)
    parts = PurePosixPath(name).parts
    if any(part.startswith((".", "feature-sandbox-")) or part.casefold() in DENIED_DIRECTORIES for part in parts):
        return False
    leaf = parts[-1].casefold()
    if leaf in DENIED_NAMES:
        return False
    if leaf.startswith(("library", "upload", "credential", "key_path", "keyfile", "key_file", "token_file", "temp_", "tmp_")):
        return False
    if Path(leaf).suffix in {".pkl", ".pickle", ".joblib", ".cbm", ".model", ".onnx", ".pt", ".pth", ".bin", ".key", ".pem"}:
        return False
    return True


def local_path(value):
    raw = Path(value)
    raw = raw if raw.is_absolute() else ROOT / raw
    require(".." not in raw.parts, "Parent traversal is not allowed in release paths")
    try:
        relative = raw.relative_to(ROOT)
    except ValueError:
        raise ReleaseError("Release inputs must be inside the experimental project") from None
    require(safe_name(relative.as_posix()), f"Excluded release path: {relative.as_posix()}")
    cursor = ROOT
    for part in relative.parts:
        cursor /= part
        require(not cursor.is_symlink(), f"Symlink is not an admissible release input: {relative.as_posix()}")
    resolved = raw.resolve()
    require(resolved.is_relative_to(ROOT), "Release path escaped the experimental project")
    return resolved


def required_file(value):
    path = local_path(value)
    require(path.is_file(), f"Required release artifact is missing: {path.relative_to(ROOT)}")
    return path


def read_json(value):
    path = required_file(value)

    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, f"Duplicate JSON key in {path.relative_to(ROOT)}")
            result[key] = value
        return result

    def invalid_constant(value):
        raise ReleaseError(f"Non-finite JSON value in {path.relative_to(ROOT)}")

    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs,
                          parse_constant=invalid_constant)
    except (ValueError, UnicodeError) as exc:
        raise ReleaseError(f"Invalid JSON: {path.relative_to(ROOT)} ({type(exc).__name__})") from None


def by_task(rows, label):
    require(isinstance(rows, list) and len(rows) == 2, f"{label}: exactly two task records are required")
    require(all(isinstance(row, dict) for row in rows), f"{label}: invalid task record")
    indexed = {row.get("task"): row for row in rows}
    require(set(indexed) == TASKS, f"{label}: both distinct tasks are required")
    return indexed


def primary_mapping(inner, outer):
    """Read the committed identities; never admit cancelled tags by a wildcard."""
    tags = inner.get("tags")
    require(isinstance(tags, list) and len(tags) == len(set(tags)) == 3,
            "The inner comparison must commit exactly three unique tags")
    require(all(isinstance(tag, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", tag) for tag in tags),
            "Invalid primary tag")
    require(len(outer.get("tags", [])) == 3 and set(outer["tags"]) == set(tags),
            "Both comparison stages must use the same three tags")
    mapping = None
    for label, comparison in (("inner", inner), ("development", outer)):
        candidates = comparison.get("candidates")
        require(isinstance(candidates, list) and len(candidates) == 3, f"{label}: expected three candidates")
        current = {row.get("tag"): row.get("variant") for row in candidates}
        require(set(current) == set(tags) and set(current.values()) == VARIANTS,
                f"{label}: candidate tag/variant mapping is incomplete or duplicated")
        require(mapping is None or mapping == current, "Candidate identities changed between selection stages")
        mapping = current
    return {tag: mapping[tag] for tag in tags}


def source_snapshot(protocol):
    path = protocol.get("source_snapshot", "benchmarks/frozen_llm_source")
    require(isinstance(path, str) and not Path(path).is_absolute(), "Source snapshot must be archive-relative")
    snapshot = local_path(path)
    require(snapshot.parent == ROOT / "benchmarks", "Source snapshot must be directly below benchmarks")
    require(source_hash(snapshot) == protocol.get("source_sha256"), "Snapshot/source commitment differs")
    required_file(snapshot / "requirements.txt")
    expected = {path.relative_to(snapshot).as_posix() for path in source_files(snapshot)} | {"requirements.txt"}
    actual = {path.relative_to(snapshot).as_posix() for path in snapshot.rglob("*") if path.is_file()}
    require(actual == expected, "Source snapshot inventory includes missing or unexpected assets")
    return snapshot


def read_events(path):
    events = []
    with required_file(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    raise ReleaseError("Completed API event log contains malformed JSON") from None
    return events


def expected_mode(variant):
    return {"llm_enabled": variant != "offline",
            "loop": "legacy" if variant in {"offline", "legacy"} else "adaptive",
            "features_enabled": variant != "offline"}


def verify_checks(checks, required, label):
    require(isinstance(checks, dict) and bool(checks), f"{label}: checks are missing")
    require(required <= set(checks), f"{label}: required checks are missing")
    failed = [key for key, value in checks.items() if value is not True]
    require(not failed, f"{label}: failed checks: {', '.join(failed)}")


class Payload:
    """One entry per safe relative name, with no JSON/path normalization."""

    def __init__(self):
        self.entries = {}

    def add_file(self, value, name=None, expected_sha256=None):
        path = required_file(value)
        name = member_name(name or path.relative_to(ROOT).as_posix())
        require(safe_name(name), f"Excluded archive member: {name}")
        if path.suffix.casefold() == ".csv":
            require(path.name in {"submission.csv", "data_dictionary.csv"}, "Raw CSV is excluded from the release")
        observed = digest(path)
        if expected_sha256 is not None:
            require(observed == expected_sha256, f"Committed evidence changed: {name}")
        item = {"source": path, "sha256": observed, "bytes": path.stat().st_size}
        if name in self.entries:
            old = self.entries[name]
            require(old.get("sha256") == observed and old.get("bytes") == item["bytes"], f"Conflicting archive member: {name}")
        else:
            self.entries[name] = item

    def add_generated(self, name, data):
        name = member_name(name)
        require(safe_name(name) and name not in self.entries, f"Duplicate or excluded generated member: {name}")
        data = data.encode("utf-8") if isinstance(data, str) else data
        self.entries[name] = {"data": data, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}

    def add_tree(self, directory, extensions):
        directory = local_path(directory)
        require(directory.is_dir(), f"Required artifact directory is missing: {directory.relative_to(ROOT)}")
        for path in sorted(directory.rglob("*")):
            name = path.relative_to(ROOT).as_posix()
            if safe_name(name) and path.suffix.casefold() in extensions and path.is_file():
                self.add_file(path)

    def write(self, archive):
        files = []
        for name, item in sorted(self.entries.items()):
            data = item["source"].read_bytes() if "source" in item else item["data"]
            require(len(data) == item["bytes"] and hashlib.sha256(data).hexdigest() == item["sha256"],
                    f"Release input changed while packaging: {name}")
            compression = zipfile.ZIP_STORED if Path(name).suffix in {".npz", ".png", ".pdf"} else zipfile.ZIP_DEFLATED
            archive.writestr(name, data, compress_type=compression)
            files.append({"path": name, "sha256": item["sha256"], "bytes": len(data)})
        return files


def inspect_run(row, common, source, payload, *, full=False):
    label = f"{row.get('tag')}/{row.get('task')}"
    require(row.get("task") in TASKS and row.get("variant") in VARIANTS, f"{label}: unknown task/variant")
    require(row.get("status") == "completed" and row.get("completion_passed") is True,
            f"{label}: run is unfinished or failed")
    require(row.get("returncode") == 0 and row.get("harness_timeout") is False, f"{label}: harness did not complete cleanly")
    require(row.get("code_sha256") == source and row.get("code_sha256_after") == source,
            f"{label}: source differs from the frozen solver")
    verify_checks(row.get("gates"), CORE_GATES | (FULL_GATES if full else set()), label)
    runtime = row.get("runtime") or {}
    require(runtime.get("status") == "completed" and runtime.get("returncode") == 0, f"{label}: runtime failed")
    require(finite_number(runtime.get("wall_seconds")) and 0 <= runtime["wall_seconds"] <= common["seconds"] + .5,
            f"{label}: wall-clock budget exceeded")
    require(runtime.get("budget_seconds") == common["seconds"], f"{label}: supervisor budget differs")
    require(runtime.get("threads") == common["threads"] == 8, f"{label}: CPU budget differs")
    require(isinstance(runtime.get("affinity_cpus"), list) and 0 < len(set(runtime["affinity_cpus"])) <= 8,
            f"{label}: CPU affinity evidence differs")
    require(runtime.get("memory_monitor_available") is True and runtime.get("memory_limit_mb") == common["memory_limit_mb"],
            f"{label}: measured memory limit is unavailable or different")
    require(finite_number(runtime.get("peak_process_tree_rss_mb"))
            and 0 < runtime["peak_process_tree_rss_mb"] <= common["memory_limit_mb"], f"{label}: invalid measured peak memory")
    require(finite_number(row.get("internal_score")), f"{label}: no finite internal score")
    directory = local_path(row.get("task_directory", ""))
    expected = ROOT / "benchmarks" / ("full_public_work" if full else "work") / row["task"] / row["tag"]
    require(directory == expected, f"{label}: task directory differs from the recorded tag")
    run = local_path(row.get("run_directory", ""))
    require(run.parent == directory / "frankenml_runs" and run.is_dir(), f"{label}: invalid run directory")
    evidence = row.get("evidence_sha256")
    require(isinstance(evidence, dict) and bool(evidence), f"{label}: committed evidence hashes are missing")
    for name, expected_hash in evidence.items():
        path = local_path(name)
        require(path.is_relative_to(directory), f"{label}: evidence escapes its task directory")
        payload.add_file(path, expected_sha256=expected_hash)
    for name in ("frankenml_report.json", "frankenml_runtime.json", "submission.csv", "task.md"):
        payload.add_file(directory / name)
    if (directory / "data_dictionary.csv").is_file():
        payload.add_file(directory / "data_dictionary.csv")
    for name in RUN_REQUIRED:
        payload.add_file(run / name)
    require(read_json(directory / "frankenml_runtime.json") == runtime, f"{label}: runtime summary differs from its artifact")
    report = read_json(run / "report.json")
    require(digest(run / "report.json") == digest(directory / "frankenml_report.json"), f"{label}: canonical and task reports differ")
    require(report.get("split_hash") == row.get("split_hash") and report.get("metric") == row.get("metric"), f"{label}: split/metric metadata differ")
    require((report.get("selection") or {}).get("score") == row["internal_score"], f"{label}: internal score differs from selected artifact")
    config = read_json(run / "config.json")
    mode = expected_mode(row["variant"])
    expected_config = {"seconds": common["seconds"], "threads": common["threads"],
                       "memory_mb": common["memory_limit_mb"], "seed": common["seed"],
                       "policy": common["policy"], "max_trials": common["max_trials"],
                       "llm": mode["llm_enabled"], "refit": common["refit"], "ensemble": common["ensemble"]}
    require(all(config.get(key) == value for key, value in expected_config.items()), f"{label}: actual solver configuration differs")
    usage = report.get("llm_usage") or {}
    require(all(usage.get(key) == value for key, value in (row.get("llm_usage") or {}).items()),
            f"{label}: safe usage differs from canonical report")
    require(usage.get("loop") == mode["loop"] and usage.get("features_enabled") == mode["features_enabled"]
            and usage.get("api_format") == common["api_format"] and usage.get("thinking_mode") == common["thinking_mode"]
            and usage.get("model_requested") == common["model_requested"] and usage.get("proxy_enabled") == common["use_env_proxy"],
            f"{label}: LLM mode/transport differs")
    require(isinstance(usage.get("calls_attempted"), int) and 0 <= usage["calls_attempted"] <= common["max_calls"]
            and usage.get("max_calls") == common["max_calls"]
            and finite_number(usage.get("output_budget_charged")) and 0 <= usage["output_budget_charged"] <= common["max_output_tokens"]
            and usage.get("max_output_tokens") == common["max_output_tokens"], f"{label}: LLM budget failed")
    llm_events = read_events(run / "llm_events.jsonl")
    requests = [event for event in llm_events if event.get("event") == "request"]
    responses = [event for event in llm_events if event.get("event") == "response"]
    require(len(requests) == len(responses) == usage["calls_attempted"], f"{label}: actual API request count differs")
    require(sum(event.get("status") == "ok" for event in responses) == usage.get("successful_calls"),
            f"{label}: actual parsed response count differs")
    require(mode["llm_enabled"] or not requests, f"{label}: offline control contacted a provider")
    submission = row.get("submission_validation") or {}
    require(submission.get("valid") is True and submission.get("exact_identifier_order") is True
            and submission.get("all_values_valid") is True, f"{label}: CSV validation failed")
    require(digest(directory / "submission.csv") == submission.get("sha256"), f"{label}: submission CSV changed")
    prediction = required_file(row.get("prediction_artifact", ""))
    require(prediction.parent == run and prediction.name in {"selected_predictions.npz", "final_test_predictions.npz"},
            f"{label}: unexpected selected prediction artifact")
    require(prediction.relative_to(ROOT).as_posix() in evidence, f"{label}: selected predictions were not committed")
    if full:
        require(row.get("prediction_matches_submission") is True, f"{label}: full CSV/NPZ consistency was not verified")
        require(row.get("prediction_sha256") == digest(prediction) and row.get("submission_sha256") == digest(directory / "submission.csv"),
                f"{label}: full prediction/submission bytes changed")
        require(row.get("official_test_metric") is None and row.get("independent_test") is False,
                f"{label}: full-public prediction run must not claim an official score")
    trials = read_json(run / "trials.json")
    refits = read_json(run / "refits.json")
    require(isinstance(trials, list) and isinstance(refits, list) and trials,
            f"{label}: trial/refit journal is invalid")
    require(report.get("trials_attempted") == len(trials) <= common["max_trials"], f"{label}: trial budget/count differs")
    for records, folder in ((trials, "trials"), (refits, "refits")):
        ids = set()
        for record in records:
            trial_id = record.get("trial_id")
            require(isinstance(trial_id, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,199}", trial_id)
                    and trial_id not in ids, f"{label}: invalid or duplicate trial ID")
            ids.add(trial_id)
            # Historical absolute record.path is provenance, not a file locator.
            trial_dir = local_path(run / folder / trial_id)
            for name in ("candidate.json", "evidence.json"):
                payload.add_file(trial_dir / name)
            require(read_json(trial_dir / "candidate.json") == record.get("candidate"), f"{label}/{trial_id}: candidate evidence differs")
            if record.get("status") == "ok":
                for name in ("predictions.npz", "request.json", "result.json", "execution.json", "trial_program.py"):
                    payload.add_file(trial_dir / name)
            if (record.get("candidate") or {}).get("feature_code"):
                code_path = required_file(trial_dir / "features.py")
                require(code_path.read_text(encoding="utf-8") == record["candidate"]["feature_code"], f"{label}/{trial_id}: feature program differs")
                payload.add_file(code_path)
    # All successful and failed trial artifacts, not just ensemble members.
    payload.add_tree(run, RUN_EXTENSIONS)
    expected_log = ROOT / "benchmarks" / (f"{row['tag']}_full_public_{row['task']}.log" if full else f"{row['tag']}_{row['task']}.log")
    payload.add_file(expected_log)
    return {"task": row["task"], "tag": row["tag"], "variant": row["variant"],
            "run_directory": run.relative_to(ROOT).as_posix(), "trial_count": len(trials), "refit_count": len(refits),
            "successful_trial_count": sum(record.get("status") == "ok" for record in trials),
            "api_requests": len(requests), "runtime_wall_seconds": runtime["wall_seconds"],
            "submission": directory / "submission.csv", "submission_sha256": submission["sha256"]}


def inspect_aborted_v1(payload):
    """Preserve incomplete v1 evidence without treating it as a valid arm."""
    record_path = ROOT / "validation" / "protocol_llm_comparison_aborted_v1.json"
    record = read_json(record_path)
    require(record.get("status") == "aborted_for_technical_coder_contract_failure"
            and record.get("inner_choice_committed") is False
            and record.get("outer_scoring_performed_for_this_series") is False,
            "The technical cancellation record lost its non-selection status")
    old_protocol = read_json(record["protocol_path"])
    require(old_protocol.get("series") == record.get("series")
            and old_protocol.get("source_sha256") == record.get("source_sha256")
            and digest(required_file(record["protocol_path"])) == record.get("protocol_sha256"),
            "Cancelled v1 protocol differs from the preserved commitment")
    snapshot = source_snapshot({**old_protocol, "source_snapshot": record["source_snapshot"]})
    copies = {item["original_path"]: item for item in record["files"]}
    for original, expected in (("benchmarks/llm_benchmark.py", old_protocol["harness_sha256"]),
                               ("docs/llm_protocol.md", old_protocol["protocol_document_sha256"])):
        require(copies.get(original, {}).get("sha256") == expected, "Cancelled v1 harness/document copy differs")
    for item in copies.values():
        path = required_file(item["snapshot_path"])
        require(path.stat().st_size == item["bytes"], "Cancelled v1 copy size differs")
        payload.add_file(path, expected_sha256=item["sha256"])
    payload.add_file(record_path)
    payload.add_file(record["protocol_path"], expected_sha256=record["protocol_sha256"])
    payload.add_file(ROOT / "benchmarks" / "aborted_v1_harness" / "manifest.json")
    payload.add_tree(snapshot, {".py", ".txt"})
    diagnostics = []
    for tag in record["tags_excluded_from_primary_winner"]:
        require(isinstance(tag, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", tag), "Invalid cancelled tag")
        path = ROOT / "benchmarks" / f"{tag}_summary.json"
        if not path.is_file():
            continue
        summary = read_json(path)
        require(summary.get("source_sha256") == old_protocol["source_sha256"]
                and summary.get("harness_sha256") == old_protocol["harness_sha256"]
                and summary.get("series") == record["series"], "Cancelled run summary has unrelated provenance")
        payload.add_file(path)
        for row in summary.get("runs", []):
            require(row.get("task") in TASKS and row.get("tag") == tag, "Cancelled run has invalid identity")
            require(row.get("code_sha256") in {None, old_protocol["source_sha256"]}
                    and row.get("code_sha256_after") in {None, old_protocol["source_sha256"]},
                    "Cancelled run code provenance differs")
            directory = ROOT / "benchmarks" / "work" / row["task"] / tag
            if directory.is_dir():
                payload.add_tree(directory, RUN_EXTENSIONS)
                for filename in ("submission.csv", "data_dictionary.csv"):
                    if (directory / filename).is_file():
                        payload.add_file(directory / filename)
            log = ROOT / "benchmarks" / f"{tag}_{row['task']}.log"
            if log.is_file():
                payload.add_file(log)
            diagnostics.append({"series": record["series"], "tag": tag, "task": row["task"],
                "recorded_status": row.get("status"), "source_sha256": old_protocol["source_sha256"],
                "interpretation": "Cancelled technical series; excluded from primary winner and six-run verification"})
    return {"record": record, "protocol": old_protocol, "snapshot": snapshot,
            "harness_path": copies["benchmarks/llm_benchmark.py"]["snapshot_path"], "runs": diagnostics}


def inspect_pilot(path, current_protocol, aborted, payload):
    path = required_file(path)
    pilot = read_json(path)
    require(pilot.get("pilot") is True and isinstance(pilot.get("runs"), list) and bool(pilot["runs"]),
            "The diagnostic pilot must contain completed pilot runs")
    matched = None
    for protocol in (current_protocol, aborted["protocol"]):
        if (pilot.get("source_sha256") == protocol["source_sha256"]
                and pilot.get("series") == protocol["series"]):
            matched = protocol
            break
    require(matched is not None, "Pilot has no matching immutable core/protocol provenance")
    recorded_harness = pilot.get("harness_sha256")
    require(isinstance(recorded_harness, str) and re.fullmatch(r"[0-9a-f]{64}", recorded_harness),
            "Pilot does not retain its original harness digest")
    harness_retained = recorded_harness == matched["harness_sha256"]
    require(harness_retained or matched is aborted["protocol"],
            "Only the explicitly historical diagnostic pilot may lack an exact harness snapshot")
    runs = [inspect_run(row, pilot["common_settings"], matched["source_sha256"], payload) for row in pilot["runs"]]
    payload.add_file(path)
    return runs, {"summary": path.relative_to(ROOT).as_posix(), "series": pilot["series"],
                  "source_sha256": matched["source_sha256"],
                  "source_snapshot": matched.get("source_snapshot", "benchmarks/frozen_llm_source"),
                  "recorded_harness_sha256": recorded_harness, "harness_snapshot_available": harness_retained,
                  "formal_series_harness_sha256": matched["harness_sha256"],
                  "harness_provenance_limitation": (None if harness_retained else
                      "Pilot preceded the retained formal v1 harness snapshot; exact early harness source was not saved. Its recorded digest is preserved, not reconstructed."),
                  "core_snapshot_available": True, "diagnostic_only": True,
                  "included_in_primary_selection": False}


def inspect_coder_diagnostic(path, source, payload):
    directory = local_path(path)
    request = read_json(directory / "request.json")
    result = read_json(directory / "result.json")
    coded = read_json(directory / "coded_candidate.json")
    require(request.get("diagnostic_only") is True and result.get("diagnostic_only") is True,
            "Live Coder check must remain a diagnostic, outside primary selection")
    require(request.get("source_sha256") == result.get("source_sha256_before") == result.get("source_sha256_after") == source,
            "Live Coder diagnostic uses a different source")
    require(result.get("status") == "passed", "Live Coder contract did not pass before v2")
    verify_checks(result.get("checks"), {"source_unchanged", "live_feature_code_accepted", "both_models_trained",
        "generated_code_executed_and_applied", "equal_split_seed_and_allowance",
        "formula_exact_on_train_validation_and_unlabelled_test", "within_diagnostic_deadline", "isolation_attested"},
        "Live Coder diagnostic")
    require(result.get("outer_labels_read") is False and request.get("outer_labels_read") is False
            and result.get("independent_quality_estimate") is None,
            "Live Coder diagnostic incorrectly claims independent/outer evaluation")
    require(finite_number(result.get("wall_seconds")) and 0 <= result["wall_seconds"] <= request["max_seconds"],
            "Live Coder diagnostic exceeded its own time budget")
    run = local_path(result.get("run_directory", ""))
    require(run.parent == directory / "task" / "frankenml_runs", "Live Coder run directory is not canonical")
    records = read_json(run / "trials.json")
    require(records == result.get("trials") and len(records) == 2
            and all(row.get("status") == "ok" and row.get("training_completed") is True for row in records),
            "Live Coder matched trial evidence differs")
    require(records[0].get("origin") == "builtin" and records[1].get("origin") == "llm"
            and records[0].get("split_hash") == records[1].get("split_hash")
            and records[1].get("feature_executed") is True and records[1].get("feature_applied") is True,
            "Live Coder check lacks matched control/generated-feature execution")
    require(coded.get("feature_code") == (records[1].get("candidate") or {}).get("feature_code"),
            "Live Coder implementation differs from the trained candidate")
    for record in records:
        identifier = record.get("trial_id")
        require(isinstance(identifier, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", identifier),
                "Invalid Coder trial identity")
        trial = run / "trials" / identifier
        for filename in ("candidate.json", "evidence.json", "predictions.npz", "request.json", "result.json", "execution.json", "trial_program.py"):
            payload.add_file(trial / filename)
        require(read_json(trial / "evidence.json") == record, "Live Coder trial evidence differs")
    usage = result["llm_usage"]
    events = read_events(run / "llm_events.jsonl")
    calls = sum(event.get("event") == "request" for event in events)
    require(calls == usage.get("calls_attempted") and 0 < calls <= request["max_http_attempts"],
            "Live Coder actual request count differs")
    payload.add_tree(directory, RUN_EXTENSIONS)
    if (directory / "task" / "data_dictionary.csv").is_file():
        payload.add_file(directory / "task" / "data_dictionary.csv")
    return {"path": directory.relative_to(ROOT).as_posix(), "source_sha256": source,
            "diagnostic_only": True, "included_in_primary_selection": False,
            "api_requests": calls, "runtime_wall_seconds": result["wall_seconds"], "matched_models": 2,
            "request_origin": result.get("request_origin")}


def inspect_context(args, payload):
    protocol_path = ROOT / "validation" / f"protocol_{args.series}.json"
    protocol = read_json(protocol_path)
    require(protocol.get("status") == "source_and_protocol_frozen", "The source/protocol has not been frozen")
    current = source_hash(ROOT)
    snapshot = source_snapshot(protocol)
    require(current == protocol.get("source_sha256") == source_hash(snapshot), "Production differs from the frozen source")
    require(digest(required_file(ROOT / "requirements.txt")) == digest(required_file(snapshot / "requirements.txt")),
            "requirements.txt differs from the frozen requirements")
    require(digest(required_file(ROOT / "benchmarks" / "llm_benchmark.py")) == protocol.get("harness_sha256"),
            "The primary comparison harness differs from the frozen version")
    require(digest(required_file(ROOT / "docs" / "llm_protocol.md")) == protocol.get("protocol_document_sha256"),
            "The primary protocol document differs from its committed bytes")
    inner_path = ROOT / "benchmarks" / f"{args.series}_inner_comparison.json"
    outer_path = ROOT / "benchmarks" / f"{args.series}_development_comparison.json"
    inner, outer = read_json(inner_path), read_json(outer_path)
    primary = primary_mapping(inner, outer)
    for label, comparison, stage in (("inner", inner, "pre_outer_internal_selection"),
                                      ("development", outer, "post_outer_development_selection")):
        require(comparison.get("source_sha256") == current and comparison.get("series") == args.series,
                f"{label} comparison source/series differs")
        require(set(comparison.get("tags", [])) == set(primary), f"{label} comparison tags differ")
        require(comparison.get("selection_stage") == stage and comparison.get("independent_test") is False,
                f"{label} comparison has invalid selection provenance")
        require(comparison.get("official_score") is False, f"{label} comparison incorrectly claims an official score")
    require(inner.get("outer_arrays_loaded") is False and outer.get("outer_arrays_loaded") is True,
            "Both committed comparison stages are required")
    require(outer.get("pre_outer_comparison_sha256") == digest(inner_path), "The pre-outer comparison changed")
    require(outer.get("pre_outer_selected_tag") == inner.get("selected_tag")
            and outer.get("pre_outer_selected_variant") == inner.get("selected_variant"), "The original internal selection was not preserved")
    require(outer.get("selected_tag") in primary
            and primary[outer["selected_tag"]] == outer.get("selected_variant"), "Invalid selected primary variant")
    winner = next((row for row in outer.get("candidates", []) if row.get("tag") == outer["selected_tag"]), None)
    require(winner is not None and winner.get("selection_eligible") is True, "Selected comparison candidate is not eligible")
    for name in (protocol_path, inner_path, outer_path):
        payload.add_file(name)
    primary_runs = []
    for tag, variant in primary.items():
        summary_path = ROOT / "benchmarks" / f"{tag}_summary.json"
        summary = read_json(summary_path)
        require(summary.get("tag") == tag and summary.get("variant") == variant and summary.get("pilot") is False,
                f"{tag}: primary summary identity is invalid")
        require(summary.get("series") == args.series and summary.get("source_sha256") == current
                and summary.get("harness_sha256") == protocol["harness_sha256"], f"{tag}: frozen provenance differs")
        require(summary.get("common_settings") == protocol.get("common_settings"), f"{tag}: common budget/settings differ")
        require(summary.get("variant_settings") == expected_mode(variant), f"{tag}: variant settings differ")
        require(inner.get("summary_sha256", {}).get(tag) == digest(summary_path), f"{tag}: summary changed after selection")
        for row in by_task(summary.get("runs"), tag).values():
            require(row.get("tag") == tag and row.get("variant") == variant, f"{tag}: run identity differs")
            primary_runs.append(inspect_run(row, summary["common_settings"], current, payload))
        payload.add_file(summary_path)
    verification_path = required_file(args.verification)
    verification = read_json(verification_path)
    require(verification.get("status") == "passed" and verification.get("ok") is True
            and verification.get("errors") == [], "Primary evidence verification did not pass")
    require(verification.get("source_sha256") == current and verification.get("series") == args.series,
            "Verification report source/series differs")
    require(set(verification.get("tags", [])) == set(primary), "Verification report covers different primary tags")
    require(verification.get("primary_runs_verified", verification.get("formal_runs_verified")) == 6,
            "Verification did not cover all six primary runs")
    verify_checks(verification.get("checks"), {"source_protocol_harness_frozen", "reference_hashes_and_class_alignment",
        "original_evidence_hashes", "six_completed_runs_resources_splits_and_request_counts", "all_successful_trial_metrics",
        "six_selected_inner_metrics", "six_development_outer_metrics", "both_selection_stages_preserved"}, "primary verification")
    require(verification.get("selected_inner_scores_verified") == verification.get("outer_scores_verified") == 6
            and verification.get("successful_trial_scores_verified") == sum(run["successful_trial_count"] for run in primary_runs),
            "Verification report did not score every successful primary trial and selected prediction")
    require(verification.get("selected_tag") == outer["selected_tag"], "Verifier selected tag differs")
    if "harness_sha256" in verification:
        require(verification["harness_sha256"] == protocol["harness_sha256"], "Verifier harness hash differs")
    payload.add_file(verification_path)
    full_path = required_file(args.full_summary)
    full = read_json(full_path)
    provenance = full.get("provenance") or {}
    require(full.get("variant") == outer["selected_variant"] and provenance.get("selected_tag") == outer["selected_tag"],
            "Full-public runs do not use the selected primary variant")
    require(full.get("variant_settings") == expected_mode(full["variant"]), "Full-public mode flags differ from the selected variant")
    require(provenance.get("series") == args.series and provenance.get("source_sha256") == current
            and provenance.get("source_snapshot") == snapshot.relative_to(ROOT).as_posix()
            and provenance.get("selection_stage") == outer["selection_stage"],
            "Full-public source/selection provenance differs")
    require(provenance.get("protocol_sha256") == digest(protocol_path)
            and provenance.get("development_comparison_sha256") == digest(outer_path), "Full-public comparison/protocol bytes changed")
    require(provenance.get("comparison_harness_sha256") == protocol["harness_sha256"]
            and provenance.get("full_public_harness_sha256") == digest(required_file(ROOT / "benchmarks" / "llm_full_public.py")),
            "Full-public harness provenance differs")
    require(full.get("evaluation_scope") == "official_unlabelled_test_prediction_run"
            and full.get("independent_test") is False and full.get("official_test_metric") is None
            and full.get("official_test_labels_loaded") is False and full.get("sealed_or_outer_arrays_loaded") is False,
            "Full-public evidence has an invalid quality/data-access claim")
    common = full.get("common_settings") or {}
    require(finite_number(common.get("seconds")) and 0 < common["seconds"] <= 10620,
            "Full-public budget exceeds the solver's three-hour reserve")
    require(common.get("threads") == 8 and common.get("memory_limit_mb") == 6500, "Full-public resource settings differ")
    full_runs = []
    for row in by_task(full.get("runs"), "selected full-public").values():
        require(row.get("tag") == full.get("tag") and row.get("variant") == full["variant"], "Full-public run identity differs")
        require(row.get("full_public_harness_sha256_after") == provenance["full_public_harness_sha256"], "Full-public harness changed during a run")
        full_runs.append(inspect_run(row, common, current, payload, full=True))
    payload.add_file(full_path)
    aborted = inspect_aborted_v1(payload)
    require(not (set(primary) & set(aborted["record"]["tags_excluded_from_primary_winner"])),
            "Cancelled v1 tags cannot enter the replacement primary series")
    pilot_runs, pilot_provenance = inspect_pilot(args.pilot_summary, protocol, aborted, payload)
    coder_diagnostic = inspect_coder_diagnostic(args.coder_diagnostic, current, payload)
    reference = ROOT / "benchmarks" / "reference"
    for name in ("manifest.json", "regression_inner.npz", "classification_inner.npz",
                 "regression_outer.npz", "classification_outer.npz"):
        payload.add_file(reference / name)
    for task in TASKS:
        require(digest(reference / f"{task}_outer.npz") == protocol["reference"]["tasks"][task]["outer_array_sha256"],
                f"{task}: portable outer bytes differ from the committed reference")
    reference_manifest = read_json(reference / "manifest.json")
    require(verification.get("reference_manifest_sha256") == digest(reference / "manifest.json")
            and reference_manifest.get("source_sha256") == current
            and reference_manifest.get("series") == args.series and set(reference_manifest.get("tags", [])) == set(primary),
            "Portable references changed after their successful verification")
    for item in [*reference_manifest["files"], *reference_manifest["artifact_files"]]:
        path = required_file(item["path"])
        require(path.stat().st_size == item["bytes"], "Reference evidence file size changed")
        payload.add_file(path, expected_sha256=item["sha256"])
    return {"source_sha256": current, "baseline_source_sha256": source_hash(ROOT / "benchmarks" / "baseline_source"),
            "protocol": protocol, "inner": inner, "outer": outer, "full": full,
            "primary": primary, "source_snapshot": snapshot.relative_to(ROOT).as_posix(),
            "primary_runs": primary_runs, "full_runs": full_runs, "pilot_runs": pilot_runs,
            "pilot_provenance": pilot_provenance, "aborted_v1": aborted["runs"],
            "coder_diagnostic": coder_diagnostic,
            "verification_path": verification_path.relative_to(ROOT).as_posix(),
            "full_summary": full_path.relative_to(ROOT).as_posix()}


def release_readme(context, template):
    mode = context["full"]["variant_settings"]
    common = context["full"]["common_settings"]
    settings = {
        "FRANKEN_LLM": int(mode["llm_enabled"]), "FRANKEN_LLM_LOOP": mode["loop"],
        "FRANKEN_LLM_FEATURES": int(mode["features_enabled"]),
        "FRANKEN_SECONDS": common["seconds"], "FRANKEN_MAX_TRIALS": common["max_trials"],
        "FRANKEN_THREADS": common["threads"], "FRANKEN_MEMORY_MB": common["memory_limit_mb"],
        "FRANKEN_POLICY": "portfolio", "FRANKEN_LLM_MAX_CALLS": common["max_calls"],
        "FRANKEN_LLM_MAX_TOKENS": common["max_output_tokens"],
        "FRANKEN_LLM_API_FORMAT": common["api_format"], "FRANKEN_LLM_THINKING": common["thinking_mode"],
        "FRANKEN_LLM_USE_ENV_PROXY": int(common["use_env_proxy"]),
    }
    rows = "\n".join(f"export {name}={shlex.quote(str(value))}" for name, value in settings.items())
    return template.rstrip() + f"""

## Конфигурация этой сборки

Исходники: `{context['source_sha256']}`.
Серия: `{context['protocol']['series']}`; снимок: `{context['source_snapshot']}`.
Выбранный тег: `{context['outer']['selected_tag']}`; вариант: `{context['outer']['selected_variant']}`.
Предыдущий внутренний выбор сохранён: `{context['inner']['selected_tag']}`.
Выбор выполнен после просмотра повторно используемой выборки разработки
(`post_outer_development_selection`); независимая оценка качества отсутствует.
Полные публичные прогоны: `{context['full_summary']}`.

Исходники сохраняют зафиксированные значения по умолчанию. Для запуска именно
выбранной конфигурации задайте следующие переменные, затем запустите solution.py:

```bash
{rows}
python solution.py /path/to/task.md
```

Эти параметры одинаковы для обеих задач. Режим извлечён из уже зафиксированного
development comparison; упаковщик не подменяет выбранный режим значениями
по умолчанию и не изменяет исходники. Базовые значения default могут отличаться
от выбранного варианта, поэтому перед запуском необходим этот блок настроек.

Для включённой LLM отдельно задайте `OPENAI_API_KEY`, `OPENAI_MODEL` и
`OPENAI_BASE_URL` в защищённом окружении. Ключ в архив не входит. Формат API
должен соответствовать указанному endpoint. Перенос с исследовательской модели
на организаторскую модель требует отдельной оценки.

В каталоге распакованного research-архива точная проверка этой серии:

```bash
python -B benchmarks/verify_llm_results.py . --series {shlex.quote(context['protocol']['series'])} --tags {' '.join(shlex.quote(tag) for tag in context['primary'])} --expected-source-sha256 {context['source_sha256']} --output ../llm_verification_check.json
```

Команда сверяет сохранённые метрики и байты архива. Ключ, исходные CSV и
обучение для неё не требуются. Отчёт находится снаружи проверяемого payload.
"""


def collect_files(context, payload, readme):
    for path in source_files(ROOT):
        payload.add_file(path)
    payload.add_file(ROOT / "requirements.txt")
    payload.add_generated("README.md", readme)
    payload.add_file(ROOT / "README_llm.md")
    payload.add_tree(ROOT / "tests", {".py"})
    payload.add_tree(ROOT / "docs", DOCUMENT_EXTENSIONS)
    payload.add_tree(ROOT / "validation", VALIDATION_EXTENSIONS)
    for name in REQUIRED_SCRIPTS:
        payload.add_file(ROOT / "benchmarks" / name)
    for path in sorted((ROOT / "benchmarks").glob("*.py")):
        if safe_name(path.relative_to(ROOT).as_posix()):
            payload.add_file(path)
    for directory in (ROOT / "benchmarks" / "baseline_source", ROOT / "benchmarks" / "frozen_llm_source",
                      ROOT / context["source_snapshot"], ROOT / "benchmarks" / "aborted_v1_harness"):
        payload.add_tree(directory, {".py", ".txt", ".md", ".json"})
    payload.add_tree(ROOT / "benchmarks" / "reference", {".json", ".npz", ".md"})
    # Final summaries, plots and component analyses can be added after the
    # solver freeze; only explicitly related top-level names are collected.
    for path in sorted((ROOT / "benchmarks").iterdir()):
        if path.is_file() and path.suffix in {".json", ".jsonl", ".log", ".md", ".png", ".svg", ".pdf"}:
            if "llm" in path.name or path.name.startswith("pilot_adaptive_r1") or path.name == "previous_manifest.json":
                # Do not include an unrelated/running experiment summary while
                # omitting the evidence paths it commits. The explicitly gated
                # six primary, selected full-public and pilot summaries are
                # already present, with every one of their committed artifacts.
                if (path.name.endswith("_summary.json") or path.name.endswith("_full_public_results.json")) \
                        and path.relative_to(ROOT).as_posix() not in payload.entries:
                    continue
                if safe_name(path.relative_to(ROOT).as_posix()):
                    payload.add_file(path)


def payload_hash(files):
    content = "".join(f"{row['path']}\0{row['sha256']}\n" for row in sorted(files, key=lambda row: row["path"]))
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def inspect_zip(path, expected_members):
    with zipfile.ZipFile(path) as archive:
        items = archive.infolist()
        names = [item.filename for item in items]
        require(len(names) == len(set(names)) and set(names) == set(expected_members), f"ZIP inventory mismatch: {path.name}")
        require(all(safe_name(name) for name in names), f"Excluded file in ZIP: {path.name}")
        require(archive.testzip() is None, f"ZIP CRC verification failed: {path.name}")
        return {"name": path.name, "sha256": digest(path), "bytes": path.stat().st_size,
                "file_count": len(items), "uncompressed_bytes": sum(item.file_size for item in items),
                "members": [{"path": item.filename, "bytes": item.file_size, "compressed_bytes": item.compress_size}
                            for item in sorted(items, key=lambda item: item.filename)]}


def package(args):
    payload = Payload()
    context = inspect_context(args, payload)
    template = required_file(ROOT / "README_llm.md").read_text(encoding="utf-8")
    readme = release_readme(context, template)
    collect_files(context, payload, readme)
    output = args.outputdir.resolve()
    old_output = (ROOT.parent / "deliverables").resolve()
    require(output != old_output and not output.is_relative_to(old_output), "The original deliverables directory is immutable")
    require(not output.is_relative_to(ROOT.with_name("alpha_automl").resolve()), "The original project is immutable")
    output.mkdir(parents=True, exist_ok=True)
    names = ("frankenml_llm_solution.zip", "frankenml_llm_research.zip",
             "regression_submission_llm.csv", "classification_submission_llm.csv")
    platform = Payload()
    for path in source_files(ROOT):
        platform.add_file(path)
    platform.add_file(ROOT / "requirements.txt")
    platform.add_generated("README.md", readme)
    with tempfile.TemporaryDirectory(prefix="frankenml-llm-package-", dir=output) as temporary:
        staging = Path(temporary)
        with zipfile.ZipFile(staging / names[0], "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            platform.write(archive)
        with zipfile.ZipFile(staging / names[1], "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            files = payload.write(archive)
            manifest = {
                "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                "source_sha256": context["source_sha256"], "baseline_source_sha256": context["baseline_source_sha256"],
                "series": args.series, "tags": list(context["primary"]), "primary_variants": context["primary"],
                "source_snapshot": context["source_snapshot"],
                "core_python_file_count": len(source_files(ROOT)), "source_asset_count_with_requirements": len(source_files(ROOT)) + 1,
                "requirements_sha256": digest(ROOT / "requirements.txt"), "requirements_in_core_source_hash": False,
                "selected_tag": context["outer"]["selected_tag"],
                "selected_variant": context["outer"]["selected_variant"], "pre_outer_selected_tag": context["inner"]["selected_tag"],
                "selection_stage": "post_outer_development_selection", "independent_test": False,
                "primary_runs_count": len(context["primary_runs"]), "full_public_runs_count": len(context["full_runs"]),
                "pilot_runs_count": len(context["pilot_runs"]), "full_public_summary": context["full_summary"],
                "pilot_provenance": context["pilot_provenance"], "cancelled_v1_runs": context["aborted_v1"],
                "coder_contract_diagnostic": context["coder_diagnostic"],
                "primary_actual_api_requests": sum(run["api_requests"] for run in context["primary_runs"]),
                "full_public_actual_api_requests": sum(run["api_requests"] for run in context["full_runs"]),
                "primary_total_supervisor_seconds": sum(run["runtime_wall_seconds"] for run in context["primary_runs"]),
                "full_public_total_supervisor_seconds": sum(run["runtime_wall_seconds"] for run in context["full_runs"]),
                "verification_report": context["verification_path"], "files": files,
                "payload_sha256": payload_hash(files), "excluded_from_payload": [MANIFEST],
                "payload_file_count": len(files), "payload_bytes": sum(row["bytes"] for row in files),
                "evidence_bytes_preserved": True, "original_absolute_paths_preserved_as_metadata": True,
                "reference_prefix": "benchmarks/reference", "array_bytes_hashed": True, "arrays_decoded_by_packager": False,
                "exclusions": ["raw train/test/sample_submission CSV", "fitted model/pickle files", "virtual environments and bytecode",
                               "library/upload metadata", "credential/key/temp paths"],
            }
            archive.writestr(MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        require(source_hash(ROOT) == context["source_sha256"] == source_hash(ROOT / context["source_snapshot"]),
                "Solver source changed while packaging")
        records = [inspect_zip(staging / names[0], platform.entries),
                   inspect_zip(staging / names[1], [*payload.entries, MANIFEST])]
        for run in context["full_runs"]:
            filename = f"{run['task']}_submission_llm.csv"
            shutil.copyfile(run["submission"], staging / filename)
            require(digest(staging / filename) == run["submission_sha256"], "Selected submission changed while packaging")
            records.append({"name": filename, "bytes": (staging / filename).stat().st_size,
                            "sha256": digest(staging / filename), "task": run["task"], "selected_variant": run["variant"]})
        artifact_manifest = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                             "source_sha256": context["source_sha256"], "research_payload_sha256": manifest["payload_sha256"],
                             "selected_tag": context["outer"]["selected_tag"], "selected_variant": context["outer"]["selected_variant"],
                             "artifacts": records}
        (staging / "artifact_manifest_llm.json").write_text(json.dumps(artifact_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        # No existing deliverable changes until all evidence and ZIP gates pass.
        for name in (*names, "artifact_manifest_llm.json"):
            (staging / name).replace(output / name)
    print(json.dumps({"status": "packaged", "source_sha256": context["source_sha256"],
                      "research_payload_sha256": manifest["payload_sha256"],
                      "artifacts": [{key: value for key, value in row.items() if key != "members"} for row in records]},
                     ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-summary", type=Path, required=True, help="Completed results of both selected full-public tasks")
    parser.add_argument("--outputdir", type=Path, default=ROOT.parent / "deliverables_llm")
    parser.add_argument("--verification", type=Path, default=ROOT / "validation" / "llm_results_verification.json")
    parser.add_argument("--pilot-summary", type=Path, default=ROOT / "benchmarks" / "pilot_adaptive_r1_summary.json")
    parser.add_argument("--coder-diagnostic", type=Path, default=ROOT / "validation" / "coder_contract_v2")
    parser.add_argument("--series", default="llm_comparison_v2")
    args = parser.parse_args()
    require(bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", args.series)), "Invalid series name")
    try:
        package(args)
    except (ReleaseError, OSError, KeyError, TypeError, ValueError) as exc:
        print(f"Release packaging failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
