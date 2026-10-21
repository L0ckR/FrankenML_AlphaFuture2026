#!/usr/bin/env python3
"""Summarize saved benchmark evidence without loading targets or running models.

Accept a benchmark root, one run/task directory, or an evaluator result.json.
Structured statuses take precedence over exception text. Missing evidence and
validation limitations are not counted as demonstrated model failures.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / "experiments/external_benchmark_20261021"
EXCEPTION = re.compile(r"^([\w.]+(?:Error|Exception)):\s*(.*)$", re.MULTILINE)
TRACE_FRAME = re.compile(r'  File "([^"]+)", line (\d+), in (\S+)')
CATEGORIES = {
    "parser_load": "Input parsing, loading, or declared task contract",
    "invalid_candidate": "Explicit candidate/parameter rejection",
    "timeout_memory": "Reported deadline, timeout, or memory limit",
    "model_feature": "Worker/model or generated-feature execution failure",
    "validation_strategy": "Observed split limitations; not proof of leakage",
    "refit_provenance": "Refit stage or submission provenance checks",
    "schema_probability": "Output schema, row alignment, numeric/probability contract",
    "quality": "A declared predictive-quality comparison failed",
    "llm_scope": "Configured LLM path was not evaluated",
    "unknown": "Failure recorded; cause not established by available evidence",
    "collection": "Missing, incomplete, or unreadable evidence",
}


def _dict(value):
    return value if isinstance(value, dict) else {}


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source(path, pointer=""):
    return {"path": str(path), "json_pointer": pointer}


def classify_failure(status, message, stage="trial", record=None):
    """Classify observed evidence; SIGKILL alone is deliberately not called OOM."""
    record = record or {}
    names = [match.group(1) for match in EXCEPTION.finditer(message)]
    if status in {"timeout", "deadline", "memory_limit", "deadline_with_trained_checkpoint"}:
        return "timeout_memory", "structured execution status", names
    if any(name.rsplit(".", 1)[-1] in {"MemoryError", "TimeoutError", "TimeoutExpired"} for name in names):
        return "timeout_memory", "explicit exception type", names
    if re.search(r"Unsupported (?:model family|parameter|target transform)|Unknown (?:model family|parameter)|"
                 r"(?:Invalid|Rejected) candidate|Generated features are disabled|Unimplemented feature_request|Rejected feature code", message):
        return "invalid_candidate", "explicit candidate rejection message", names
    if re.search(r"probabilities must|probability columns|prediction rows|Predictions contain|"
                 r"submission (?:shape|schema)|Submission identifiers|RMSLE requires nonnegative|"
                 r"Targets contain an index outside", message, re.IGNORECASE):
        return "schema_probability", "explicit prediction/metric contract error", names
    if stage == "engine" and ("frankenml_data.py" in message or "load_task(" in message
                              or "Unsupported declared primary metric" in message):
        return "parser_load", "input-loader traceback or explicit metric rejection", names
    if record.get("worker_started") or record.get("feature_execution_attempted"):
        return "model_feature", "failed worker/feature stage; specific cause remains in evidence", names
    return "unknown", "no sufficiently specific structured evidence", names


class Collector:
    def __init__(self, input_path):
        self.input_path = Path(input_path).resolve()
        self.files = {}
        self.findings = []
        self.cases = {}
        self._identities = set()

    def add(self, case, category, kind, message, evidence, **metadata):
        identity = json.dumps([case, category, kind, message, evidence], sort_keys=True)
        if identity in self._identities:
            return
        self._identities.add(identity)
        self.findings.append({"case": case, "category": category, "kind": kind,
                              "message": message, "evidence": evidence, **metadata})

    def read(self, path, case="_collection"):
        path = Path(path).resolve()
        try:
            raw = path.read_bytes()
            self.files[str(path)] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
            return json.loads(raw)
        except (OSError, ValueError) as exc:
            self.add(case, "collection", "unknown", "Could not read JSON evidence",
                     [_source(path)], error=f"{type(exc).__name__}: {exc}")
            return None

    def case(self, task_dir, name=None):
        key = str(Path(task_dir).resolve())
        if key not in self.cases:
            self.cases[key] = {"case": name or Path(key).parent.name, "task_dir": key,
                               "results": [], "trial_ledgers": [], "refit_ledgers": []}
        return self.cases[key]

    def discover(self):
        anchor = self.input_path
        directory = anchor.parent if anchor.is_file() else anchor
        paths = [anchor] if anchor.is_file() else sorted(directory.rglob("result.json"))
        for path in paths:
            # Worker result.json files are described by their trial ledgers.
            if "frankenml_runs" in path.parts:
                continue
            obj = self.read(path)
            if not isinstance(obj, dict) or not any(k in obj for k in ("runtime", "report", "checks", "task_dir")):
                continue
            declared = obj.get("task_dir")
            declared = declared.get("path") if isinstance(declared, dict) else declared
            if declared:
                task = Path(declared)
                if not task.is_absolute():
                    choices = [path.parent / task, directory / task, ROOT / task]
                    task = next((p for p in choices if p.exists()), choices[0])
            elif path.parent.parent.name == "results":
                task = path.parent.parent.parent / "runs" / path.parent.name / "task"
            else:
                task = path.parent / "task"
            self.case(task, path.parent.name)["results"].append((path.resolve(), obj))
        candidates = set(directory.rglob("frankenml_runtime.json")) | set(directory.rglob("frankenml_report.json"))
        for path in sorted(candidates):
            self.case(path.parent)
        for path in sorted(directory.rglob("trials.json")):
            if "frankenml_runs" in path.parts:
                idx = path.parts.index("frankenml_runs")
                self.case(Path(*path.parts[:idx]))
        for task in sorted(directory.glob("runs/*/task")):
            self.case(task)
        if not self.cases:
            self.add("_collection", "collection", "unknown", "No benchmark result or runtime evidence found",
                     [_source(anchor)])

    def failure(self, case, record, path, pointer, stage):
        execution = _dict(record.get("execution"))
        status = record.get("status") or execution.get("status")
        message = str(record.get("error") or execution.get("stderr_tail") or execution.get("stdout_tail") or "")
        category, basis, names = classify_failure(status, message, stage, record)
        self.add(case, category, "confirmed_failure", f"Recorded {stage} failure",
                 [_source(path, pointer)], stage=stage, status=status,
                 trial_id=record.get("trial_id"), family=_dict(record.get("candidate")).get("family"),
                 fingerprint=record.get("fingerprint"), exception_names=names, classification_basis=basis,
                 error=message, execution=execution,
                 training_completed=record.get("training_completed"),
                 trial_path=record.get("path"), metadata=record.get("metadata"))

    def inspect_split(self, case, split, path, pointer, scope):
        if not split:
            return
        self.add(case, "validation_strategy", "observation", f"Recorded {scope} validation strategy",
                 [_source(path, pointer)], split=split, scope=scope)
        if split.get("duplicate_overlap", 0):
            self.add(case, "validation_strategy", "risk", "Recorded exact-feature overlap across the split",
                     [_source(path, pointer + "/duplicate_overlap")], count=split["duplicate_overlap"])
        if split.get("missing_train_classes") or split.get("missing_validation_classes"):
            self.add(case, "validation_strategy", "risk", "Some global classes are absent from a split partition",
                     [_source(path, pointer)], missing_train_classes=split.get("missing_train_classes"),
                     missing_validation_classes=split.get("missing_validation_classes"))

    def inspect_checks(self, case, checks, path):
        for name, value in checks.items():
            failed = value is False or (isinstance(value, dict) and value.get("passed") is False)
            if not failed:
                continue
            if re.search(r"beats|baseline|prior|quality", name):
                category, kind = "quality", "observation"
            elif re.search(r"refit", name):
                category, kind = "refit_provenance", "risk"
            elif re.search(r"schema|row_order|row_count|ids_and_order|finite|probab|nonnegative|columns|shape|predictions_and_metric", name):
                category, kind = "schema_probability", "confirmed_failure"
            elif name in {"requested_task_type_matches", "requested_metric_matches"}:
                category, kind = "parser_load", "confirmed_failure"
            elif re.search(r"source_hash|archive|provenance|submission_verified|test_has_no_target", name):
                category, kind = "refit_provenance", "confirmed_failure"
            elif re.search(r"llm", name):
                category, kind = "llm_scope", "risk"
            else:
                category, kind = "unknown", "confirmed_failure"
            self.add(case, category, kind, f"Evaluator check returned false: {name}",
                     [_source(path, "/checks/" + name)], check_value=value)

    def inspect_case(self, item):
        case, task = item["case"], Path(item["task_dir"])
        first_finding = len(self.findings)
        runtime = report = {}
        requested = {}
        runtime_source = report_source = None
        for path, result in item["results"]:
            requested = _dict(result.get("metadata")) or requested
            runtime = _dict(result.get("runtime")) or runtime
            report = _dict(result.get("report")) or report
            if runtime:
                runtime_source = (path, "/runtime")
            if report:
                report_source = (path, "/report")
            self.inspect_checks(case, _dict(result.get("checks")), path)
            self.inspect_split(case, _dict(result.get("split")), path, "/split", "external")
            self.inspect_split(case, _dict(_dict(result.get("metadata")).get("split")),
                               path, "/metadata/split", "external")
            error_key = "evaluation_error" if result.get("evaluation_error") else "error"
            if result.get(error_key):
                category, basis, names = classify_failure(None, str(result[error_key]), "evaluation")
                self.add(case, category, "confirmed_failure", "Evaluator recorded an error",
                         [_source(path, "/" + error_key)], error=result[error_key], exception_names=names,
                         classification_basis=basis)
            if not report and str(result.get("llm_mode", "")).startswith("disabled"):
                self.add(case, "llm_scope", "limitation", "Evaluator explicitly disabled LLM; provider/model-planning quality was not tested",
                         [_source(path, "/llm_mode")], llm_mode=result["llm_mode"])
        for filename, label in (("frankenml_runtime.json", "runtime"), ("frankenml_report.json", "report")):
            path = task / filename
            if path.exists():
                obj = _dict(self.read(path, case))
                if label == "runtime":
                    runtime, runtime_source = obj, (path, "")
                else:
                    report, report_source = obj, (path, "")
        item["runtime_status"] = runtime.get("status")
        item["archive_sha256"] = next((result.get("archive_sha256") for _, result in item["results"]
                                       if result.get("archive_sha256")), None)
        item["run_id"] = runtime.get("run_id") or report.get("run_id")
        item["metric"] = report.get("metric")
        item["checks"] = {str(p): r.get("checks") for p, r in item["results"]}
        item["summary"] = {key: report.get(key) for key in
                           ("trials_attempted", "trials_successful", "refits_attempted", "refits_successful")}
        for filename, stage in (("trials.json", "trial"), ("refits.json", "refit")):
            for path in sorted((task / "frankenml_runs").glob("*/" + filename)):
                records = self.read(path, case)
                if not isinstance(records, list):
                    self.add(case, "collection", "unknown", "Expected a list in the trial/refit ledger", [_source(path)])
                    continue
                item[stage + "_ledgers"].append({"path": str(path), "run_id": path.parent.name,
                                                "records": len(records),
                                                "successful": sum(_dict(r).get("status") == "ok" for r in records)})
                for index, record in enumerate(records):
                    if isinstance(record, dict) and record.get("status") not in {"ok", "running", "pending"}:
                        self.failure(case, record, path, f"/{index}", stage)
        if runtime_source:
            path, pointer = runtime_source
            status = runtime.get("status")
            if status == "deadline_with_trained_checkpoint":
                self.add(case, "timeout_memory", "observation", "Deadline reached with a verified trained checkpoint",
                         [_source(path, pointer)], status=status)
            elif status not in {"completed", "running", None}:
                category, basis, _ = classify_failure(status, "", "engine")
                if status in {"invalid_submission", "no_trained_submission"}:
                    category = "refit_provenance"
                self.add(case, category, "confirmed_failure", "Runtime recorded a non-success status",
                         [_source(path, pointer)], status=status, returncode=runtime.get("returncode"),
                         exit_code=runtime.get("exit_code"), classification_basis=basis)
            provenance = _dict(runtime.get("submission_provenance"))
            if provenance.get("full_refit_complete") is False:
                self.add(case, "refit_provenance", "risk", "Final output did not complete every selected full-data refit",
                         [_source(path, pointer + "/submission_provenance")], provenance=provenance)
            if runtime.get("submission_verified") is False or provenance.get("verified") is False:
                self.add(case, "refit_provenance", "confirmed_failure", "Submission provenance verification returned false",
                         [_source(path, pointer + "/submission_provenance")], provenance=provenance)
        if report_source:
            path, pointer = report_source
            split = _dict(report.get("split"))
            self.inspect_split(case, split, path, pointer + "/split", "internal")
            usage = _dict(report.get("llm_usage"))
            if report.get("llm_enabled") is False or usage.get("configured") is False or usage.get("successful_calls") == 0:
                self.add(case, "llm_scope", "limitation", "No configured LLM response was evaluated; results cover built-in search only",
                         [_source(path, pointer + "/llm_usage")], llm_enabled=report.get("llm_enabled"),
                         configured=usage.get("configured"), successful_calls=usage.get("successful_calls"),
                         llm_available=report.get("llm_available"))
            item["report_limitations"] = report.get("limitations", [])
        # Read only the launch-log tail, and only when the process failed. A
        # word such as 'error' in a successful progress log is not evidence.
        exit_code = runtime.get("exit_code")
        if exit_code is None and item["results"]:
            exit_code = item["results"][-1][1].get("returncode")
        if exit_code not in (None, 0):
            for path in (task.parent / "launch.log", task / "launch.log"):
                if not path.is_file():
                    continue
                with path.open("rb") as stream:
                    stream.seek(max(0, path.stat().st_size - 32768))
                    tail = stream.read().decode("utf-8", errors="replace")
                names = [match.group(1) for match in EXCEPTION.finditer(tail)]
                if names:
                    category, basis, names = classify_failure(None, tail, "engine")
                    self.add(case, category, "confirmed_failure", "Failed process emitted exception traceback",
                             [_source(path)], exception_names=names, error=tail,
                             classification_basis=basis, excerpt_is_tail=True)
                    # A loader traceback before any recorded trial is direct
                    # evidence of the initiating failure. Later missing-CSV,
                    # missing-provenance, and absent-report checks are symptoms.
                    failures = list(EXCEPTION.finditer(tail))
                    frames = list(TRACE_FRAME.finditer(tail[:failures[0].start()]))
                    recorded_trials = sum(ledger["records"] for ledger in item["trial_ledgers"] + item["refit_ledgers"])
                    if (category == "parser_load" and frames and not recorded_trials
                            and Path(frames[-1].group(1)).name == "frankenml_data.py"):
                        failure, frame = failures[0], frames[-1]
                        reason = "input_loader_error"
                        description = "Task loading failed before model trials were recorded"
                        if ("Cannot infer a unique target" in failure.group(2)
                                and requested.get("task_type") in {"clustering", "anomaly_detection"}
                                and requested.get("target") is None):
                            reason = "unsupervised_task_requires_target_in_loader"
                            description = "The declared unsupervised task has no target; the loader requires a supervised target"
                        elif "Unsupported declared primary metric" in failure.group(2):
                            reason = "unsupported_primary_metric"
                            description = "The loader explicitly rejects the declared primary metric"
                        item["primary_failure"] = {
                            "category": "parser_load", "reason_code": reason, "description": description,
                            "requested_task_type": requested.get("task_type"), "requested_metric": requested.get("metric"),
                            "exception_name": failure.group(1), "exception_message": failure.group(2),
                            "source_location": {"path": frame.group(1), "line": int(frame.group(2)), "function": frame.group(3)},
                            "evidence": [_source(path)], "scope": "Observed pretraining loader rejection",
                        }
                break
        if not runtime:
            self.add(case, "collection", "unknown", "No runtime summary available; run may be pending or failed before summary creation",
                     [_source(task / "frankenml_runtime.json")])
        # A copied internal report must not turn unrelated task history into
        # evidence for the current artifact. Keep all ledger run IDs visible.
        ids = {r["run_id"] for r in item["trial_ledgers"] + item["refit_ledgers"]}
        if item["run_id"] and ids - {item["run_id"]}:
            self.add(case, "refit_provenance", "observation", "Task directory contains evidence from multiple run IDs",
                     [_source(task / "frankenml_runs")], current_run_id=item["run_id"], ledger_run_ids=sorted(ids))
        if item.get("primary_failure"):
            for finding in self.findings[first_finding:]:
                if finding["kind"] != "confirmed_failure":
                    continue
                finding["failure_role"] = ("primary_evidence" if finding["message"] == "Failed process emitted exception traceback"
                                           else "downstream_symptom")
                finding["primary_reason_code"] = item["primary_failure"]["reason_code"]
        item["result_paths"] = [str(path) for path, _ in item.pop("results")]

    def collect(self):
        self.discover()
        for item in self.cases.values():
            self.inspect_case(item)
        findings = self.findings
        return {
            "schema_version": 1, "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "input": str(self.input_path), "collector_sha256": _hash(Path(__file__)),
            "scope": "Saved runtime/evaluator evidence only; no targets or model predictions loaded; no training",
            "interpretation": [
                "A finding is an evidence item, not a unique root cause; one incident can have multiple evidence items.",
                "Risks, observations, limitations and unreadable evidence are not counted as confirmed failures.",
                "Exit code -9 alone does not establish out-of-memory; missing files do not establish model failure.",
                "Offline runs cannot establish LLM planning, generated-feature, or provider integration quality.",
                "Internal validation scores are not external benchmark scores or a Boosters score.",
            ],
            "categories": CATEGORIES,
            "counts_by_kind": dict(Counter(f["kind"] for f in findings)),
            "confirmed_failure_counts_by_category": dict(Counter(f["category"] for f in findings if f["kind"] == "confirmed_failure")),
            "primary_or_independent_failure_counts_by_category": dict(Counter(f["category"] for f in findings
                if f["kind"] == "confirmed_failure" and f.get("failure_role") != "downstream_symptom")),
            "downstream_symptom_evidence_count": sum(f.get("failure_role") == "downstream_symptom" for f in findings),
            "primary_case_failure_counts_by_reason": dict(Counter(item["primary_failure"]["reason_code"]
                for item in self.cases.values() if item.get("primary_failure"))),
            "cases": list(self.cases.values()), "findings": findings, "json_evidence_files": self.files,
        }


def markdown(report):
    lines = ["# External benchmark evidence taxonomy", "", report["scope"], "",
             "Counts describe evidence items, not independent incidents or proven root causes.", ""]
    primary = [item for item in report["cases"] if item.get("primary_failure")]
    if primary:
        lines += ["## Observed initiating failures", "", "| Case | Initiating failure | Source location | Evidence |", "|---|---|---|---|"]
        for item in primary:
            failure = item["primary_failure"]
            location = failure["source_location"]
            lines.append(f"| {item['case']} | {failure['description']} | {Path(location['path']).name}:{location['line']} | {failure['evidence'][0]['path']} |")
        lines += ["", "Missing submission CSVs and absent report/provenance checks following these loader failures are downstream symptoms.", ""]
    lines += [
             "| Case | Category | Kind | Observation | Evidence |", "|---|---|---|---|---|"]
    for finding in report["findings"]:
        source = finding["evidence"][0]
        role = finding.get("failure_role")
        observation = finding["message"] + (f" ({role})" if role else "")
        cells = [finding["case"], finding["category"], finding["kind"], observation,
                 source["path"] + source.get("json_pointer", "")]
        lines.append("| " + " | ".join(str(cell).replace("|", "\\|").replace("\n", " ") for cell in cells) + " |")
    lines += ["", *["- " + value for value in report["interpretation"]], ""]
    return "\n".join(lines)


def snapshot_evidence(report, output):
    """Persist compact evidence, preserving pointers but removing profile rows.

    Snapshot filenames intentionally do not match discovery's runtime/result
    patterns, and ledgers are outside frankenml_runs/, avoiding double counting.
    """
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    copied, issues = {}, []

    def copy_json(source, destination, profile=False):
        source, destination = Path(source).resolve(), Path(destination).resolve()
        if not source.is_file():
            return
        try:
            raw = source.read_bytes()
            obj = json.loads(raw)
            removed = []
            if profile and isinstance(obj, dict) and "feature_sample_records" in obj:
                obj.pop("feature_sample_records")
                removed.append("/feature_sample_records")
            destination.parent.mkdir(parents=True, exist_ok=True)
            serialized = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode() + b"\n"
            destination.write_bytes(serialized)
            copied[str(source)] = {"snapshot_path": str(destination),
                                   "original_sha256": hashlib.sha256(raw).hexdigest(),
                                   "snapshot_sha256": hashlib.sha256(serialized).hexdigest(),
                                   "snapshot_bytes": len(serialized), "removed_json_pointers": removed,
                                   "transformation": "Compact JSON serialization; raw profile example rows removed" if profile else "Compact JSON serialization; values unchanged"}
        except (OSError, ValueError) as exc:
            issues.append({"path": str(source), "error": f"{type(exc).__name__}: {exc}"})

    for case in report["cases"]:
        destination, task = output / case["case"], Path(case["task_dir"])
        for index, source in enumerate(case["result_paths"]):
            filename = "evaluator_result.json" if index == 0 else f"evaluator_result_{index}.json"
            copy_json(source, destination / filename)
            copy_json(Path(source).parent / "protocol.json", destination / f"protocol_{index}.json")
        for filename, saved in (("frankenml_runtime.json", "runtime.json"), ("frankenml_report.json", "report.json")):
            copy_json(task / filename, destination / saved)
        for source in sorted((task / "frankenml_runs").glob("*/*")):
            if source.name in {"trials.json", "refits.json", "profile.json", "report.json"}:
                copy_json(source, destination / source.parent.name / source.name, profile=source.name == "profile.json")
        for finding in report["findings"]:
            if finding["case"] != case["case"]:
                continue
            for entry in finding["evidence"]:
                source = Path(entry["path"]).resolve()
                if source.suffix != ".log" or not source.is_file() or str(source) in copied:
                    continue
                raw = source.read_bytes()
                saved = destination / "launch_tail.log"
                saved.parent.mkdir(parents=True, exist_ok=True)
                tail = raw[-32768:]
                saved.write_bytes(tail)
                copied[str(source)] = {"snapshot_path": str(saved),
                                       "original_sha256": hashlib.sha256(raw).hexdigest(),
                                       "snapshot_sha256": hashlib.sha256(tail).hexdigest(),
                                       "snapshot_bytes": len(tail), "transformation": "Last 32768 bytes of referenced launch log"}
    manifest = {"scope": "Aggregate JSON evidence and referenced error-log tails; no predictions or raw data tables",
                "profile_example_rows_removed": True, "files": copied, "issues": issues,
                "snapshot_bytes": sum(entry["snapshot_bytes"] for entry in copied.values())}
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def redirect(entries):
        for entry in entries:
            original = str(Path(entry["path"]).resolve())
            if original in copied:
                entry["original_path"] = entry["path"]
                entry["path"] = copied[original]["snapshot_path"]
    for finding in report["findings"]:
        redirect(finding["evidence"])
    for case in report["cases"]:
        if case.get("primary_failure"):
            redirect(case["primary_failure"]["evidence"])
    report["evidence_snapshot"] = {"manifest_path": str(manifest_path), "manifest_sha256": _hash(manifest_path),
                                   "files": len(copied), "bytes": manifest["snapshot_bytes"], "issues": issues}
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--snapshot-evidence", action="store_true",
                        help="Save compact aggregate evidence under output/evidence and redirect finding references")
    args = parser.parse_args()
    if not args.input.exists():
        parser.error(f"Evidence path does not exist: {args.input}")
    output = args.output_dir or (args.input.parent if args.input.is_file() else args.input)
    report = Collector(args.input).collect()
    output.mkdir(parents=True, exist_ok=True)
    if args.snapshot_evidence:
        snapshot_evidence(report, output / "evidence")
    (output / "errors.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "error_taxonomy.md").write_text(markdown(report), encoding="utf-8")
    print(json.dumps({"output": str(output.resolve()), "cases": len(report["cases"]),
                      "counts_by_kind": report["counts_by_kind"],
                      "primary_or_independent_failure_counts_by_category": report["primary_or_independent_failure_counts_by_category"],
                      "primary_case_failure_counts_by_reason": report["primary_case_failure_counts_by_reason"]}))


if __name__ == "__main__":
    main()
