"""Copy only permitted root ZIP files and run the exact documented command.

This is an integration test, not a real LLM, organizer-model evaluation, quality
benchmark, or Docker reproduction. Public labels in test.csv are unavailable.
The feature program below is predefined test data, never an LLM discovery.
Run only after the source owner has explicitly frozen the submission source.
"""
from __future__ import annotations

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import signal
import subprocess
import threading
import time
import zipfile


ROOT = Path(__file__).resolve().parents[2]
MODEL = "mock-organizer-contract"
FIXTURE_KEY = "local-mock-fixture"
FEATURE_CODE = '''import pandas as pd

def transform(X):
    result = X.copy()
    result["protocol_missing_count"] = X.isna().sum(axis=1).astype("float64")
    result["protocol_zero_count"] = X.eq(0).sum(axis=1).astype("float64")
    return result
'''
FEATURE_REQUEST = (
    "Protocol fixture: add two deterministic row-wise features: the number of "
    "missing values and the number of input values equal to numeric zero. "
    "Preserve all original columns and add the two new columns. This is a predefined integration-test "
    "hypothesis, not a model-discovered improvement."
)
LIMITATIONS = [
    "HTTP responses and feature code are predefined local protocol fixtures.",
    "No organizer API, Qwen3.8-27B, OpenCode provider, or real LLM was used.",
    "This copies root files and launches python3 solution.py task.md with real learners; Docker was not reproduced.",
    "The public test targets and the official baseline thresholds are unavailable; platform score is unknown.",
    "Four trials test execution and output contracts; this is not the full default search budget.",
]


def dump(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def source_manifest(source: Path):
    return {p.name: digest(p) for p in sorted(source.iterdir())
            if p.is_file() and not p.is_symlink()
            and (p.suffix == ".py" or p.name == "requirements.txt")}


def copy_root_submission(archive_path: Path, target: Path):
    copied, skipped = {}, []
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP CRC check failed")
        for item in archive.infolist():
            name = item.filename
            allowed = (not item.is_dir() and len(PurePosixPath(name).parts) == 1
                       and "/" not in name and "\\" not in name
                       and (name.endswith(".py") or name == "requirements.txt"))
            if allowed:
                payload = archive.read(item)
                (target / name).write_bytes(payload)
                copied[name] = hashlib.sha256(payload).hexdigest()
            else:
                skipped.append(name)
    return copied, skipped


def read_json(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def api_fixture(log_path: Path):
    requests = []
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            data = self.rfile.read(length)
            try:
                body = json.loads(data)
                system = "\n".join(str(m.get("content", "")) for m in body.get("messages", [])
                                   if m.get("role") == "system")
                match = re.search(r"(?:^|\n)Role: ([a-z_]+)", system)
                role = match.group(1) if match else "unknown"
                response = {
                    "planner": {"candidates": []},
                    "feature_hypothesis": {"feature_request": FEATURE_REQUEST,
                        "hypothesis": "Predefined protocol fixture; quality gain is not asserted."},
                    "feature_coder": {"feature_code": FEATURE_CODE},
                    "feature_code_repair": {"feature_code": FEATURE_CODE},
                }.get(role)
                headers = {key.lower(): value for key, value in self.headers.items()}
                record = {
                    "path": self.path, "role": role, "body": body,
                    "header_names": sorted(headers), "user_agent": headers.get("user-agent"),
                    "authorization_present": "authorization" in headers,
                    "authorization_matches_fixture": headers.get("authorization") == "Bearer " + FIXTURE_KEY,
                    "request_bytes": len(data), "fixture_response": response,
                    "real_llm": False,
                }
                with lock:
                    requests.append(record)
                    with log_path.open("a", encoding="utf-8") as log:
                        log.write(json.dumps(record, ensure_ascii=False) + "\n")
                    request_number = len(requests)
                if response is None:
                    self.send_error(400, "Unexpected test role")
                    return
                envelope = {
                    "id": f"local-contract-fixture-{request_number}",
                    "object": "chat.completion", "created": int(time.time()), "model": MODEL,
                    "choices": [{"index": 0, "message": {"role": "assistant",
                                "content": json.dumps(response)}, "finish_reason": "stop"}],
                }
                # No invented token-usage measurements: usage is intentionally absent.
                payload = json.dumps(envelope).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except Exception as exc:
                self.send_error(500, type(exc).__name__)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    return server, worker, requests


def prepare_task(name: str, run_root: Path, official: Path):
    import numpy as np
    import pandas as pd

    task_dir = run_root / "task_workspace"
    task_dir.mkdir(parents=True)
    if name == "synthetic_entry":
        rng = np.random.default_rng(1904)
        def table(n, offset):
            size = rng.uniform(0.1, 12, n)
            cost = rng.normal(0, 1, n)
            sector = rng.choice(["north", "south", "east"], size=n)
            frame = pd.DataFrame({"id": rng.permutation(n) + offset,
                                  "size": size, "cost": cost, "sector": sector})
            target = 4 * size + 2 * cost + (sector == "north") * 3
            return frame, target
        train, target = table(128, 100)
        test, _ = table(29, 1000)
        train["response"] = target
        data_dir = task_dir / "participants"
        data_dir.mkdir()
        train.to_csv(data_dir / "train.csv", index=False)
        test.to_csv(data_dir / "test.csv", index=False)
        pd.DataFrame({"id": test["id"], "response": 0.0}).to_csv(data_dir / "sample_submission.csv", index=False)
        pd.DataFrame([
            {"feature": key, "role": "target" if key == "response" else "id" if key == "id" else "feature",
             "dtype": "category" if key == "sector" else "float", "unit": "", "description_ru": key}
            for key in train.columns
        ]).to_csv(data_dir / "data_dictionary.csv", index=False)
        task_text = ("Regression task. Target: `response`. Metric: RMSE.\n"
                     "Input paths are relative to this Markdown file: `participants/train.csv`, "
                     "`participants/test.csv`, `participants/data_dictionary.csv`, "
                     "`participants/sample_submission.csv`.\n"
                     "Write `submission.csv` in this Markdown file's directory, with columns "
                     "`id,response`, in test order, without an index.\n")
        (task_dir / "task.md").write_text(task_text, encoding="utf-8")
        return task_dir / "task.md", data_dir, "response", 128, 29
    relative_prefix = "regression" if name == "regression" else "multiclass"
    input_parent = task_dir / relative_prefix
    input_parent.mkdir()
    data_dir = input_parent / "participants"
    shutil.copytree(official / name, data_dir)
    task_path = task_dir / "task.md"
    shutil.copyfile(official / f"{name}_task.md", task_path)
    target = "site_eui" if name == "regression" else "attack_cat"
    train_n, test_n = (53308, 22449) if name == "regression" else (87670, 41166)
    return task_path, data_dir, target, train_n, test_n


def contains_key(paths, needle):
    hits = []
    for path in paths:
        if not path.is_file() or path.is_symlink():
            continue
        tail = b""
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                if needle in tail + chunk:
                    hits.append(str(path))
                    break
                tail = chunk[-len(needle):]
    return hits


def run_one(name, archive, official, requirements, output, python):
    import numpy as np
    import pandas as pd

    run_root = output / name
    run_root.mkdir()
    task_path, data_dir, target, train_n, test_n = prepare_task(name, run_root, official)
    cwd = task_path.parent
    copied, skipped = copy_root_submission(archive, cwd)
    before = source_manifest(cwd)
    input_before = {p.name: digest(p) for p in sorted(data_dir.glob("*.csv"))}
    dump(run_root / "source_before.json", before)
    seconds, n_trials = (45, 1) if name == "synthetic_entry" else (300, 4)
    env = {"PATH": str(python.parent) + os.pathsep + os.defpath,
           "LANG": "C.UTF-8", "PYTHONNOUSERSITE": "1"}
    env.update({
        "PYTHONDONTWRITEBYTECODE": "1",
        "FRANKEN_SECONDS": str(seconds), "FRANKEN_MAX_TRIALS": str(n_trials),
        "FRANKEN_THREADS": "8", "FRANKEN_MEMORY_MB": "6500",
        "FRANKEN_LLM": "0" if name == "synthetic_entry" else "1",
        "FRANKEN_LLM_FEATURES": "1", "FRANKEN_REFIT": "1",
        "OPENAI_API_KEY": FIXTURE_KEY, "OPENAI_MODEL": MODEL,
        "NO_PROXY": "localhost,127.0.0.1",
    })
    probe_code = "import importlib,json,pathlib; root=pathlib.Path.cwd(); print(json.dumps({p.stem:str(pathlib.Path(importlib.import_module(p.stem).__file__).resolve()) for p in sorted(root.glob('frankenml_*.py'))}))"
    probe = subprocess.run(["python3", "-c", probe_code], cwd=cwd, env=env,
                           capture_output=True, text=True, timeout=30)
    module_origins = json.loads(probe.stdout) if probe.returncode == 0 else {}
    dump(run_root / "module_import_provenance.json", {"returncode": probe.returncode,
        "module_origins": module_origins, "stderr": probe.stderr,
        "scope": "Imports every flat module in the same clean task directory and startup environment."})
    # Standard interpreter tracing verifies the actual supervisor/engine loads too.
    env["PYTHONVERBOSE"] = "1"
    server, server_thread, requests = api_fixture(run_root / "mock_requests.jsonl")
    env["OPENAI_BASE_URL"] = f"http://127.0.0.1:{server.server_port}/v1"
    command = ["python3", "solution.py", "task.md"]
    dump(run_root / "launch.json", {
        "command": command, "cwd": str(cwd), "source_zip": str(archive),
        "archive_sha256": digest(archive), "copied_files": copied, "skipped_members": skipped,
        "startup_PYTHONPATH_present": "PYTHONPATH" in env,
        "python_binary_directory": str(python.parent),
        "environment_settings": {key: value for key, value in env.items()
            if key.startswith(("UV_", "FRANKEN_")) or key in {"VIRTUAL_ENV", "OPENAI_MODEL"}},
        "credentials": "Local test credential only; value omitted from evidence.",
        "limits": {"seconds": seconds, "threads": 8, "memory_mb": 6500},
        "limitations": LIMITATIONS,
    })
    started = time.monotonic()
    timed_out = False
    with (run_root / "stdout.txt").open("wb") as stdout, (run_root / "stderr.txt").open("wb") as stderr:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=stdout, stderr=stderr, start_new_session=True)
        try:
            returncode = process.wait(timeout=seconds + 30)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
            returncode = process.returncode
    elapsed = time.monotonic() - started
    server.shutdown()
    server.server_close()
    server_thread.join(timeout=2)
    after = source_manifest(cwd)
    dump(run_root / "source_after.json", after)
    runtime = read_json(task_path.parent / "frankenml_runtime.json", {})
    report = read_json(task_path.parent / "frankenml_report.json", {})
    evidence_dir = Path(report["run_directory"]) if report.get("run_directory") else task_path.parent / "missing_run"
    trials = read_json(evidence_dir / "trials.json", [])
    refits = read_json(evidence_dir / "refits.json", [])
    checks = []
    def check(label, passed, observed=None):
        checks.append({"check": label, "passed": bool(passed), "observed": observed})
    check("actual_python3_process_exit_zero", returncode == 0 and not timed_out, returncode)
    check("source_bytes_unchanged", before == after)
    check("input_bytes_unchanged", input_before == {p.name: digest(p) for p in sorted(data_dir.glob("*.csv"))})
    check("exact_platform_command_and_cwd", command == ["python3", "solution.py", "task.md"] and cwd == task_path.parent)
    check("root_files_only_no_skipped_members", not skipped, skipped)
    check("copied_source_bytes_match_zip", before == copied)
    check("requirements_match_official_bytes", (cwd / "requirements.txt").read_bytes() == requirements.read_bytes())
    check("no_original_package_directory", not (cwd / "frankenml").exists())
    check("clean_startup_without_pythonpath", "PYTHONPATH" not in env)
    expected_modules = {Path(name).stem for name in copied if name.startswith("frankenml_") and name.endswith(".py")}
    check("all_flat_modules_import_from_task_directory", probe.returncode == 0
          and set(module_origins) == expected_modules
          and all(Path(origin).parent == cwd for origin in module_origins.values()), module_origins)
    trace_text = (run_root / "stderr.txt").read_text(encoding="utf-8", errors="replace")
    loaded_paths = sorted(set(re.findall(r"^# code object from (.*frankenml_[a-z_]+\.py)$", trace_text, re.M)))
    expected_runtime = {"frankenml_engine.py", "frankenml_config.py", "frankenml_data.py"}
    check("actual_runtime_flat_module_loads_from_task_directory", bool(loaded_paths)
          and expected_runtime.issubset({Path(path).name for path in loaded_paths})
          and all(Path(path).parent == cwd for path in loaded_paths), loaded_paths)
    check("runtime_reports_success", runtime.get("exit_code") == 0 and runtime.get("submission_verified") is True,
          {key: runtime.get(key) for key in ["status", "exit_code", "submission_verified"]})
    check("within_configured_time", elapsed <= seconds, round(elapsed, 3))
    check("within_configured_memory", 0 < runtime.get("peak_process_tree_rss_mb", 0) <= 6500,
          runtime.get("peak_process_tree_rss_mb"))
    check("runtime_uses_eight_cpus", runtime.get("threads") == 8 and len(runtime.get("affinity_cpus", [])) <= 8)
    check("expected_full_public_input_sizes", report.get("training_rows") == train_n and report.get("test_rows") == test_n,
          {key: report.get(key) for key in ["training_rows", "test_rows"]})
    check("all_requested_trials_successfully_trained", len(trials) == n_trials and
          all(row.get("status") == "ok" and row.get("training_completed") is True for row in trials),
          {"attempted": len(trials), "successful": sum(r.get("status") == "ok" for r in trials)})
    state = read_json(evidence_dir / "submission_state.json", {})
    members = state.get("members", [])
    measured_refit_rows = []
    for member in members:
        result = read_json(evidence_dir / "refits" / ("refit_" + member["trial_id"]) / "result.json", {})
        measured_refit_rows.append({
            "trial_id": member["trial_id"],
            "training_rows": result.get("actual_training_rows"),
            "target_rows": result.get("actual_training_target_rows"),
            "validation_rows": result.get("actual_validation_rows"),
        })
    check("selected_models_all_fully_refitted", bool(members) and state.get("full_refit_complete") is True
          and all(m.get("full_data_refit") is True for m in members))
    check("refit_worker_measured_all_train_rows", bool(measured_refit_rows) and all(
          row["training_rows"] == train_n and row["target_rows"] == train_n and row["validation_rows"] == 0
          for row in measured_refit_rows), measured_refit_rows)
    output_path = task_path.parent / "submission.csv"
    check("submission_in_task_directory", output_path.is_file())
    if output_path.is_file():
        out = pd.read_csv(output_path)
        test = pd.read_csv(data_dir / "test.csv", usecols=["id"])
        train_target = pd.read_csv(data_dir / "train.csv", usecols=[target])[target]
        check("csv_exact_column_names_and_order", list(out.columns) == ["id", target], list(out.columns))
        check("csv_exact_row_count", len(out) == test_n, len(out))
        check("csv_ids_match_test_in_original_order", "id" in out and out["id"].equals(test["id"]))
        check("csv_unique_nonmissing_ids", "id" in out and out["id"].is_unique and out["id"].notna().all())
        if target in out:
            check("csv_nonmissing_nonconstant_predictions", out[target].notna().all() and out[target].nunique() > 1,
                  int(out[target].nunique()))
            if name == "classification":
                check("csv_labels_in_original_class_vocabulary", set(out[target]).issubset(set(train_target)),
                      sorted(str(c) for c in out[target].unique()))
            else:
                values = pd.to_numeric(out[target], errors="coerce").to_numpy()
                check("csv_finite_numeric_predictions", np.isfinite(values).all(),
                      {"min": float(np.nanmin(values)), "max": float(np.nanmax(values))})
    roles = [request["role"] for request in requests]
    if name != "synthetic_entry":
        check("llm_fixture_all_three_roles_observed", {"planner", "feature_hypothesis", "feature_coder"}.issubset(roles), roles)
        check("all_requests_chat_body_model_messages_only", bool(requests) and
              all(set(r["body"]) == {"model", "messages"} and r["body"].get("model") == MODEL for r in requests))
        check("all_requests_chat_completions_endpoint", bool(requests) and
              all(r["path"] == "/v1/chat/completions" for r in requests))
        check("all_requests_standard_auth_no_provider_headers", bool(requests) and all(
              r["authorization_matches_fixture"] and not any(
                  h.startswith(("x-opencode", "anthropic")) for h in r["header_names"])
              and "FrankenML" not in (r["user_agent"] or "") for r in requests))
        feature_trials = [row for row in trials if row.get("feature_applied")]
        check("actual_generated_feature_program_executed_and_trained", any(
              row.get("feature_executed") is True and row.get("training_completed") is True
              and row.get("status") == "ok" for row in feature_trials),
              [{key: row.get(key) for key in ["trial_id", "feature_executed", "feature_applied", "training_completed", "status"]}
               for row in feature_trials])
        check("executed_feature_code_matches_protocol_fixture", bool(feature_trials) and all(
              row.get("feature_code_sha256") == hashlib.sha256(FEATURE_CODE.encode()).hexdigest()
              for row in feature_trials))
        expected_feature_columns = len(pd.read_csv(data_dir / "train.csv", nrows=0).columns) - 2 + 2
        feature_widths = [{"trial_id": row.get("trial_id"),
                          "n_input_features": row.get("metadata", {}).get("features", {}).get("n_input_features")}
                         for row in feature_trials]
        check("generated_model_receives_all_original_features_plus_two", bool(feature_widths) and
              all(row["n_input_features"] == expected_feature_columns for row in feature_widths),
              {"expected": expected_feature_columns, "observed": feature_widths})
        by_id = {row.get("trial_id"): row for row in trials}
        parent_comparisons = []
        for row in feature_trials:
            candidate = row.get("candidate", {})
            parent = by_id.get(candidate.get("parent_id"), {})
            recipe = parent.get("candidate", {})
            fields = ["family", "params", "features", "target_transform", "class_weight_power"]
            parent_comparisons.append({
                "trial_id": row.get("trial_id"), "parent_id": candidate.get("parent_id"),
                "parent_successful": parent.get("status") == "ok",
                "identical_model_recipe": all(candidate.get(k) == recipe.get(k) for k in fields),
                "identical_validation_split": bool(parent) and row.get("split_hash") == parent.get("split_hash"),
                "parent_internal_validation_score": parent.get("score"),
                "fixture_feature_internal_validation_score": row.get("score"),
            })
        check("coding_trial_uses_parent_model_recipe_and_same_validation", bool(parent_comparisons) and all(
              row["parent_successful"] and row["identical_model_recipe"] and row["identical_validation_split"]
              for row in parent_comparisons), parent_comparisons)
        activity = report.get("llm_activity", {})
        check("reported_llm_activity_matches_execution", activity.get("llm_feature_trials_trained", 0) >= 1
              and activity.get("feature_applied_trials") == len(feature_trials), activity)
    else:
        check("no_llm_requests_when_explicitly_disabled", not requests)
    leaks = contains_key(task_path.parent.rglob("*"), FIXTURE_KEY.encode())
    check("no_api_credential_in_agent_produced_files", not leaks, leaks)
    result = {
        "task": name, "kind": "root_zip_copy_python3_local_http_fixture_integration", "real_llm": False,
        "returncode": returncode, "wall_seconds": round(elapsed, 3), "checks": checks,
        "passed": all(c["passed"] for c in checks),
        "checks_passed": sum(c["passed"] for c in checks), "checks_total": len(checks),
        "source_manifest_sha256": digest(run_root / "source_before.json"),
        "submission_sha256": digest(output_path) if output_path.is_file() else None,
        "runtime": runtime, "llm_roles": roles,
        "trials": [{key: row.get(key) for key in ["trial_id", "status", "score", "error", "feature_applied", "training_completed"]}
                   for row in trials],
        "measured_selected_refit_rows": measured_refit_rows,
        "limitations": LIMITATIONS,
    }
    dump(run_root / "checks.json", result)
    print(json.dumps({key: result[key] for key in ["task", "returncode", "wall_seconds", "passed", "checks_passed", "checks_total"]}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--official", type=Path, default=ROOT / "v6_investigation/official")
    parser.add_argument("--requirements", type=Path, default=ROOT / "upload/requirements.txt")
    parser.add_argument("--python", type=Path, default=ROOT / "v6_investigation/venv/bin/python")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=["regression", "classification", "synthetic_entry"],
                        default=["regression", "classification", "synthetic_entry"])
    parser.add_argument("--source-frozen", action="store_true", required=True,
                        help="Caller confirms that concurrent ZIP editing has stopped.")
    args = parser.parse_args()
    archive = args.archive.resolve()
    # Preserve the venv symlink path rather than resolve it to the base interpreter.
    python = args.python.absolute()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    archive_before = digest(archive)
    shutil.copyfile(Path(__file__), output / Path(__file__).name)
    results = []
    for name in args.tasks:
        result = run_one(name, archive, args.official.resolve(), args.requirements.resolve(), output, python)
        results.append(result)
        dump(output / "summary.json", {"runs": results, "archive_sha256": archive_before,
            "archive_unchanged_for_entire_suite": archive_before == digest(archive),
            "passed": all(r["passed"] for r in results), "limitations": LIMITATIONS})
    return 0 if all(r["passed"] for r in results) and archive_before == digest(archive) else 1


if __name__ == "__main__":
    raise SystemExit(main())
