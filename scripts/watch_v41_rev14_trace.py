"""Metadata fail-stop monitor; never launches fits/API or reads outer labels. Stops only its source-bound registered run on confirmed execution failures."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import tempfile
import time

TRACE_COUNTS = ("requests", "responses_ok", "responses_error", "responses_cancelled", "pending_calls",
                "failed_calls", "completed_physical_trials", "capacity_incomplete_trials",
                "execution_failure_events", "quality_or_policy_rejection_events", "refits_observed",
                "fit_failure_events", "context_integrity_rejection_events", "context_budget_rejection_events", "semantic_admission_failure_events")
TRACE_DURATIONS = ("llm_elapsed_seconds", "trial_wall_seconds", "refit_wall_seconds", "screen_wall_seconds",
                   "research_action_wall_seconds_inclusive")
TRACE_METADATA = frozenset({"events.jsonl", "llm_events.jsonl", "trials.json", "research_results.json"})
TRACE_ANOMALIES = frozenset({"metadata_path_rejected", "metadata_read_error", "malformed_complete_jsonl_line",
                           "malformed_json_snapshot", "expected_list", "missing_timestamp"})


def export_state(summary):
    """Only known counters, durations and anomaly enums enter the watcher snapshot."""
    counts, measured, anomalies = summary["counts"], summary["measured_wall_seconds"], summary["anomalies"]
    if not isinstance(counts, dict) or not isinstance(measured, dict) or not isinstance(anomalies, list):
        raise ValueError("Invalid exporter summary contract")
    safe_counts, safe_measured, safe_anomalies = {}, {}, []
    for key in TRACE_COUNTS:
        if key not in counts: continue
        if type(counts[key]) is not int or counts[key] < 0:
            raise ValueError("Invalid exporter counter")
        safe_counts[key] = counts[key]
    for key in TRACE_DURATIONS:
        if key not in measured: continue
        value = measured[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("Invalid exporter elapsed duration")
        safe_measured[key] = value
    for anomaly in anomalies:
        row = anomaly if isinstance(anomaly, dict) else {}
        source, kind = row.get("source"), row.get("kind")
        safe = {"source": source if isinstance(source, str) and source in TRACE_METADATA else "unknown",
                "kind": kind if isinstance(kind, str) and kind in TRACE_ANOMALIES else "unknown"}
        if type(row.get("line")) is int and row["line"] > 0: safe["line"] = row["line"]
        safe_anomalies.append(safe)
    status = summary.get("metadata_export_status")
    return {"metadata_export_status": status if status in ("ok", "anomalies") else "unknown",
            "trace_counts": safe_counts, "measured_wall_seconds": safe_measured,
            "export_anomalies": safe_anomalies, "export_anomaly_count": len(safe_anomalies)}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def atomic(path, value):
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".snapshot-")
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)


def identity():
    fields = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()
    return {"pid": os.getpid(), "start_ticks": fields[19],
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "namespace": os.readlink("/proc/self/ns/pid")}


def publish_chain(directory, chain, *, case, work, plan, protocol_sha256, sources, iteration):
    """Publish immutable audit evidence, then one small atomic safety envelope."""
    reports=directory/'chain_reports';reports.mkdir(exist_ok=True)
    report=reports/('%06d.json'%iteration)
    with report.open('x') as stream:
        json.dump(chain,stream,indent=2,allow_nan=False);stream.write('\n')
    atomic(directory/'chain.json',chain)
    atomic(directory/'chain_binding.json',{'schema':'v41_rev14_chain_binding_v1',
        'protocol_sha256':protocol_sha256,'archive_sha256':plan['archives']['v41']['sha256'],
        'case':case,'workdir':str(work.resolve()),'source_sha256':sources,
        'report':{'path':str(report.resolve()),'sha256':hashlib.sha256(report.read_bytes()).hexdigest()}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=30.)
    parser.add_argument("--max-seconds", type=float, default=12060.)
    args = parser.parse_args()
    if not math.isfinite(args.interval) or not 10 <= args.interval <= 300 or args.max_seconds != 12060.:
        raise ValueError("Bounded local observation required")
    root = args.protocol.resolve().parent
    args.output = args.output.resolve()
    if args.output.is_relative_to(root) or root.is_relative_to(args.output):
        raise ValueError("Observer output must not overlap the experiment tree")
    if args.output != root.parent / "live_tracing":
        raise ValueError("Fixed sibling live_tracing directory required")
    raw = args.protocol.read_bytes(); plan = json.loads(raw)
    archive = Path(plan["archives"]["v41"]["path"])
    if hashlib.sha256(archive.read_bytes()).hexdigest() != plan["archives"]["v41"]["sha256"]:
        raise ValueError("Archive identity differs")
    args.output.mkdir(parents=True, exist_ok=False)
    scripts = Path(__file__).resolve().parent
    clock = load('local_startup_clock', scripts / 'v41_rev14_startup_clock.py')
    if plan['dependency_sha256'].get(str((scripts/'v41_rev14_startup_clock.py').resolve())) != hashlib.sha256((scripts/'v41_rev14_startup_clock.py').read_bytes()).hexdigest():
        raise ValueError('Startup clock helper differs from protocol')
    exporter = load("local_trace_exporter", scripts / "export_frankenml_trace_v41_rev14.py")
    safety = load("local_fail_stop_safety", scripts / "v41_rev14_monitor_safety_v2.py")
    observer = load("local_v41_chain_observer", scripts / "observe_v41_rev14_early_chain.py")
    sources = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
               (Path(__file__).resolve(), scripts / "export_frankenml_trace_v41_rev14.py", scripts / "observe_v41_rev14_early_chain.py", scripts / "v41_rev14_monitor_safety_v2.py", scripts / "v41_rev14_startup_clock.py")}
    chain_sources={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in
        (scripts/'observe_v41_rev14_early_chain.py',scripts/'audit_v41_rev18_tools.py')}
    if any(plan['dependency_sha256'].get(path)!=digest for path,digest in chain_sources.items()):
        raise ValueError('Chain observer sources differ from frozen protocol')
    startup_clock = clock.make_startup_clock(time.time(), time.monotonic())
    registration = {"process": identity(), "protocol_sha256": hashlib.sha256(raw).hexdigest(),
                    "started_epoch": startup_clock["started_at"], "startup_clock": startup_clock, "interval_seconds": args.interval,
                    "max_seconds": args.max_seconds, "source_sha256": sources,
                    "fits": 0, "api_calls": 0, "external_data_read": False,
                    "fail_stop_enabled": True, "poll_seconds": 2.}
    atomic(args.output / "registration.json", registration)
    monitor = safety.Monitor(root, plan, hashlib.sha256(raw).hexdigest(), args.output, atomic, args.max_seconds, startup_clock, clock)
    monitor.start()
    start = time.monotonic(); iteration = 0
    terminal = stopped = False
    try:
        while time.monotonic() - startup_clock["started_monotonic"] < args.max_seconds and not monitor.failed.is_set():
            iteration += 1; cases = {}; anomalies = []
            for name in ("original_regression", "original_classification_shift"):
                work_root = root / "runs" / "s20261028" / "v41" / name / "task" / "frankenml_runs"
                if not work_root.resolve().is_relative_to(root):
                    anomalies.append({"case": name, "code": "workdir_escapes_experiment"}); continue
                runs = list(work_root.glob("*"))
                works = [p for p in runs if p.is_dir() and (p / "events.jsonl").exists()]
                if any(not p.resolve().is_relative_to(work_root.resolve()) for p in works):
                    anomalies.append({"case": name, "code": "workdir_escapes_expected_parent"}); continue
                if not works:
                    cases[name] = {"status": "waiting_for_workdir"}; continue
                if len(works) != 1:
                    anomalies.append({"case": name, "code": "ambiguous_workdir"}); continue
                destination = args.output / name; destination.mkdir(exist_ok=True)
                try:
                    chain = observer.audit_chain(works[0], archive)
                    publish_chain(destination,chain,case=name,work=works[0],plan=plan,
                        protocol_sha256=hashlib.sha256(raw).hexdigest(),sources=chain_sources,iteration=iteration)
                    summary = exporter.export_snapshot(works[0], destination / "trace", chain_report=destination / "chain.json")
                    exported = export_state(summary)
                    cases[name] = {"status": chain["status"], "chain_status": chain["status"], **exported,
                        "verified_real_fits": chain["verified_real_fits"],
                        "successful_numeric_feedback_cycles": chain["successful_numeric_feedback_cycles"],
                        "trace_summary": str(destination / "trace" / "summary.json")}
                    if chain["issues"]:
                        cases[name]["status"] = "needs_review"
                        anomalies.append({"case": name, "code": "chain_needs_review", "issue_count": len(chain["issues"])})
                    if exported["metadata_export_status"] != "ok" or exported["export_anomaly_count"]:
                        cases[name]["status"] = "needs_review"
                        anomalies.append({"case": name, "code": "metadata_export_needs_review",
                                          "issue_count": exported["export_anomaly_count"]})
                    failures = {key: value for key, value in exported["trace_counts"].items()
                                if key in ("execution_failure_events", "fit_failure_events", "responses_error", "failed_calls",
                                           "context_integrity_rejection_events", "context_budget_rejection_events", "semantic_admission_failure_events")
                                and value > 0}
                    if failures:
                        cases[name]["status"] = "needs_review"
                        anomalies.append({"case": name, "code": "execution_failure_observed", "counts": failures})
                except json.JSONDecodeError:
                    cases[name] = {"status": "pending_snapshot", "reason": "metadata_write_in_progress"}
                except Exception as exc:
                    cases[name] = {"status": "needs_review", "reason": "observer_exception"}
                    anomalies.append({"case": name, "code": "observer_exception", "exception_type": type(exc).__name__})
                    # A failed audit cannot leave the last successful report
                    # looking healthy to the independent safety thread.
                    error_chain={'schema':'v41_rev14_early_live_chain_observer_v1',
                        'archive_sha256':plan['archives']['v41']['sha256'],'workdir':str(works[0].resolve()),
                        'status':'needs_review','issues':[{'reason':'observer_exception','exception_type':type(exc).__name__}],
                        'fits':0,'api_calls':0,'external_data_read':False,'scope':'observer_exception_only'}
                    publish_chain(destination,error_chain,case=name,work=works[0],plan=plan,
                        protocol_sha256=hashlib.sha256(raw).hexdigest(),sources=chain_sources,iteration=iteration+1000000)
            terminal = len(list((root / "runs").glob("s20261028/v41/*/harness_receipt.json"))) == 2 and monitor.active_count == 0
            stopped = (root / "observer_user_cancellation_retired_20261024.json").exists()
            snapshot = {"epoch": time.time(), "iteration": iteration, "cases": cases,
                        "status": "needs_review" if anomalies else "observing",
                        "anomalies": anomalies, "both_terminal_receipts_exist": terminal,
                        "cancelled": stopped, "full_end_to_end_qualification": "not_assessed_by_observer"}
            atomic(args.output / "latest.json", snapshot)
            if anomalies:
                incident = args.output / ("review_%06d.json" % iteration)
                atomic(incident, snapshot)
            if terminal or stopped: break
            monitor.failed.wait(args.interval)
    finally:
        monitor.close()
    atomic(args.output / "observer_completed.json", {"epoch": time.time(), "iterations": iteration,
        "reason": "fail_stopped" if monitor.failed.is_set() else "terminal" if terminal else "cancelled" if stopped else "observer_deadline",
        "models_fitted": 0, "api_calls": 0, "experiment_files_modified": False, "own_process_stop_attempted": monitor.failed.is_set()})


if __name__ == "__main__":
    main()
