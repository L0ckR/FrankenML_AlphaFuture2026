"""Single-run controlled TRAIN-only diagnostic; no selection/refit/provider."""
import copy
import hashlib
import json
import os
from pathlib import Path
import pickle
import resource
import signal
import subprocess
import sys
import time
import traceback
import zipfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "submissions/frankenml_solution_v38_rev1_history_support_candidate_flat.zip"
ARCHIVE_SHA = "267c9534cf21bfd2a626be885c731f34e2637a524f06123dcb18e56c09c18f22"
PRIOR = ROOT / "versions/v38_history_support/validation/temporal_fit_refit_002/plan.json"
PRIOR_SHA = "c010a1281f2d89bd29c1f5fae1c9e52054e28af737742c9d4382bf3da3b28d6b"
LIVE = ROOT / "experiments/v38_three_hour_20261024/comparison_three_hour"
PYTHON = Path("/home/lockr/.cache/frankenml_v29_validation_runtime_20261023/bin/python")
SEED = 20261028
LIMIT = 8 * 1024 ** 3


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def record(path):
    return {"path": str(Path(path).resolve()), "sha256": sha(path)}


def dump(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def identity(pid):
    try:
        p = Path(f"/proc/{pid}")
        stat = (p / "stat").read_text().rsplit(")", 1)[1].split()
        return {"pid": pid, "start_ticks": stat[19], "state": stat[0], "ppid": int(stat[1]),
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "namespace": os.readlink(p / "ns/pid")}
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return None


def live_status():
    rows = []
    for path in [LIVE / "detached_launch_000.json", *sorted((LIVE / "launch_records").glob("*.json"))]:
        if path.name.endswith(".intent.json"):
            continue
        item = json.loads(path.read_text())
        if "process" in item:
            rows.append({"registration": record(path), "expected": item["process"],
                "observed": identity(item["process"]["pid"])})
    return rows


def limits():
    os.sched_setaffinity(0, {15})
    os.nice(max(0, 19 - os.getpriority(os.PRIO_PROCESS, 0)))
    resource.setrlimit(resource.RLIMIT_AS, (LIMIT, LIMIT))


def owned_tree(pid, known):
    # Descendants are recorded while their parent is still alive; never claim
    # a recycled PID or unrelated process solely because its number matches.
    processes = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        item = identity(int(entry.name))
        if item:
            processes[item["pid"]] = item
    active = {p for p, ticks in known.items() if p in processes and processes[p]["start_ticks"] == ticks}
    changed = True
    while changed:
        changed = False
        for p, item in processes.items():
            if item["ppid"] in active and p not in active:
                active.add(p); known[p] = item["start_ticks"]; changed = True
    rss = 0
    for p in active:
        try:
            for line in Path(f"/proc/{p}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    rss += int(line.split()[1]) * 1024
        except FileNotFoundError:
            pass
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmRSS:'):
            rss += int(line.split()[1]) * 1024
    return active, rss


def retire_owned(process, known):
    """Retire only our recorded process tree, including after monitor errors."""
    active, _ = owned_tree(process.pid, known)
    frozen = set()
    for _ in range(8):
        new = active - frozen
        if not new:
            break
        for pid in new:
            item = identity(pid)
            if item and item['start_ticks'] == known[pid] and item['state'] not in ('Z', 'X'):
                try: os.kill(pid, signal.SIGSTOP)
                except ProcessLookupError: pass
            frozen.add(pid)
        active, _ = owned_tree(process.pid, known)
    for sig in (signal.SIGTERM, signal.SIGCONT):
        for pid in sorted(frozen, reverse=True):
            item = identity(pid)
            if item and item['start_ticks'] == known[pid] and item['state'] not in ('Z', 'X'):
                try: os.kill(pid, sig)
                except ProcessLookupError: pass
    if frozen:
        time.sleep(.2)
    for pid, ticks in known.items():
        item = identity(pid)
        if item and item['start_ticks'] == ticks and item['state'] not in ('Z', 'X'):
            try: os.kill(pid, signal.SIGKILL)
            except ProcessLookupError: pass
    process.wait(timeout=5)
    deadline = time.monotonic() + 3
    while True:
        remaining = []
        for pid, ticks in known.items():
            item = identity(pid)
            if item and item['start_ticks'] == ticks:
                remaining.append(item)
        if not remaining or time.monotonic() >= deadline:
            return remaining
        time.sleep(.05)


def main():
    assert Path(sys.executable).resolve() == PYTHON.resolve()
    assert Path(sys.prefix) == PYTHON.parent.parent
    assert not (OUT / "study_plan.json").exists(), "No duplicate/retry"
    assert sha(ARCHIVE) == ARCHIVE_SHA
    assert sha(PRIOR) == PRIOR_SHA
    limits()
    os.environ.update({k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")})
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    for key in list(os.environ):
        if any(word in key.upper() for word in ("API_KEY", "CREDENTIAL", "AUTHORIZATION", "TOKEN")):
            os.environ.pop(key)
    source = OUT / "exact_zip"
    source.mkdir()
    with zipfile.ZipFile(ARCHIVE) as z:
        assert len(z.namelist()) == 56 and all(Path(n).name == n and n.endswith(".py") for n in z.namelist())
        z.extractall(source)
    sys.path.insert(0, str(source))
    import numpy as np
    import pandas as pd
    from frankenml_data import _metadata, _dtype, _CATEGORY_TYPES, _TEXT_TYPES
    from frankenml_models import predict_bundle
    from frankenml_supervised_features import TemporalHistoryEncoder
    from frankenml_validation import secondary_splits
    from frankenml_threads import safe_threadpool_limits

    prior = json.loads(PRIOR.read_text())
    for key in ("train", "dictionary", "split", "trial_snapshot"):
        assert sha(prior[key]["path"]) == prior[key]["sha256"]
    dictionary = pd.read_csv(prior["dictionary"]["path"], encoding="utf-8-sig", dtype=str, keep_default_na=False)
    metadata = _metadata(dictionary)
    train_path = prior["train"]["path"]
    header = pd.read_csv(train_path, nrows=0).columns
    dtypes = {k: object for k, v in metadata.items() if _dtype(v) in _CATEGORY_TYPES | _TEXT_TYPES and k != "id" and k in header}
    train = pd.read_csv(train_path, encoding="utf-8-sig", low_memory=False, dtype=dtypes, converters={"id": str})
    X, y = train.drop(columns=["site_eui", "id"]), train.site_eui.to_numpy(dtype=float)
    assert X.shape == (35000, 62) and np.isfinite(y).all()
    splits = np.load(prior["split"]["path"], allow_pickle=False)
    work = Path(prior["split"]["path"]).parent
    event = next(json.loads(line) for line in (work / "events.jsonl").open() if json.loads(line).get("event") == "task_loaded")
    folds, meta = secondary_splits(X, y, "regression", splits["train_idx"], splits["valid_idx"], event["validation"], SEED, max_folds=2, groups=None, cv=False)
    assert [f["split_hash"] for f in folds] == [f["split_hash"] for f in prior["folds"]]
    assert meta["source_signature"] == "7bf9815aea124ac5aa52e446d9c08c1650a207c9962b13a7771a09da89efe9ba"
    original = prior["candidates"]
    anchor, history, fair = [copy.deepcopy(original[k]["recipe"]) for k in ("anchor", "history", "fair")]
    spec = copy.deepcopy(fair["features"]["temporal_history"])
    def derived(params, features):
        return {"family": "lightgbm", "params": copy.deepcopy(params), "features": copy.deepcopy(features)}
    recipes = {
        "anchor_t002": anchor,
        "params31_no_features": derived(history["params"], {}),
        "params31_missing_only": derived(history["params"], {"missing_count": True}),
        "exact_t017_squared_history": history,
        "exact_t019_fair_history": fair,
        "anchor_params_history_only": derived(anchor["params"], {"temporal_history": spec}),
        "anchor_params_history_missing": derived(anchor["params"], {"temporal_history": spec, "missing_count": True}),
        "anchor_params_history_fair": derived({**anchor["params"], "residual_loss": "fair"}, {"temporal_history": spec})}
    for i, f in enumerate(folds, 1):
        np.savez(OUT / f"fold_{i:02d}_indices.npz", train_idx=f["train_idx"], valid_idx=f["valid_idx"])
    plan = {"schema": "v38_remaining_cause_train_only_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "archive": record(ARCHIVE), "harness": record(__file__), "prior_methodology_plan": record(PRIOR),
        "runtime_python": record(PYTHON), "source_sha256": {p.name: sha(p) for p in source.glob("*.py")},
        "inputs": {k: prior[k] for k in ("train", "dictionary", "split", "trial_snapshot")},
        "seed": SEED, "threads": 1, "cpu_affinity": [15], "nice": 19, "memory_mib": 8192,
        "max_worker_wall_seconds": 90, "worker_training_budget_seconds": 85,
        "folds": prior["folds"], "indices": [record(OUT / f"fold_{i:02d}_indices.npz") for i in (1, 2)],
        "recipes": recipes, "expected_fits": 16, "full_refits": 0, "selection_performed": False,
        "external_labels_read": False, "external_prediction_read": False, "provider_calls": 0,
        "network_policy": "Exact production worker sandbox requires network_isolated=true",
        "fit_order": "recipe in declared order, then exact temporal fold1,fold2; sequential",
        "live_v38_before": live_status(), "scope": "Previously exposed TRAIN-only controlled development ablation",
        "limitations": ["Concurrent V38 uses same host/CPU15; durations not fair compute comparisons", "No independent holdout or confirmation", "No promotion/selection/refit in this study", "One seed; feature/objective/hyperparameter contrasts only"]}
    dump(OUT / "study_plan.json", plan)
    plan_sha = sha(OUT / "study_plan.json")
    dump(OUT / "study_started.json", {"plan_sha256": plan_sha, "identity": identity(os.getpid()), "started_utc": datetime.now(timezone.utc).isoformat()})
    reports, identities = [], []
    started = time.monotonic()
    for label, candidate in recipes.items():
        for fi, fold in enumerate(folds, 1):
            assert sha(OUT / "study_plan.json") == plan_sha and sha(ARCHIVE) == ARCHIVE_SHA
            name = f"{label}__temporal_{fi:02d}"
            case = OUT / name; case.mkdir(); (case / "tmp").mkdir()
            tr, va = fold["train_idx"], fold["valid_idx"]
            Xtr, Xva, ytr, yva = X.iloc[tr], X.iloc[va], y[tr], y[va]
            with (case / "input.pkl").open("wb") as stream:
                pickle.dump({"X_train": Xtr, "y_train": ytr, "X_valid": Xva, "y_valid": yva, "X_test": Xva}, stream, protocol=pickle.HIGHEST_PROTOCOL)
            request = {"work_dir": str(case), "package_root": str(source), "task_type": "regression", "metric": "rmse", "n_classes": 0,
                "candidate": candidate, "seed": SEED, "threads": 1, "max_seconds": 85, "save_model": True, "toolkit_enabled": True,
                "task_metadata": {"text_columns": []}}
            dump(case / "request.json", request)
            env = os.environ.copy(); env.update({"PYTHONPATH": str(source), "TMPDIR": str(case / "tmp"), "TMP": str(case / "tmp"), "TEMP": str(case / "tmp")})
            report = {"name": name, "recipe_name": label, "fold": fi, "split_hash": fold["split_hash"], "status": "FAIL", "request": record(case / "request.json"), "input": record(case / "input.pkl")}
            tick = time.monotonic(); peak = 0; known = {}
            process = None; ident = None; remaining = []
            try:
                with (case / "stdout.log").open("x") as stdout, (case / "stderr.log").open("x") as stderr:
                    process = subprocess.Popen([str(PYTHON), "-B", "-m", "frankenml_worker", str(case / "request.json")], cwd=case, env=env,
                        stdout=stdout, stderr=stderr, start_new_session=True, preexec_fn=limits)
                    ident = identity(process.pid); assert ident is not None
                    identities.append(ident); known[process.pid] = ident["start_ticks"]
                    dump(case / "process_started.json", {"identity": ident, "cpu_affinity": sorted(os.sched_getaffinity(process.pid)), "nice": os.getpriority(os.PRIO_PROCESS, process.pid)})
                    while process.poll() is None:
                        active, rss = owned_tree(process.pid, known); peak = max(peak, rss)
                        if time.monotonic() - tick >= 90 or rss > LIMIT:
                            report["termination_reason"] = "worker_wall_limit" if time.monotonic() - tick >= 90 else "aggregate_rss_limit"
                            break
                        time.sleep(.1)
            except Exception as exc:
                report['monitor_error'] = {'type': type(exc).__name__, 'message': str(exc)}
            finally:
                if process is not None:
                    remaining = retire_owned(process, known)
                    code = process.returncode
                else:
                    code = -999
            report.update({"returncode": code, "worker_wall_seconds": time.monotonic() - tick, "sampled_peak_aggregate_rss_bytes": peak})
            dump(case / "process_retired.json", {"registered": ident, "owned_pid_start_ticks": known, "remaining": remaining, "retired": not remaining})
            try:
                assert code == 0 and not remaining and 'monitor_error' not in report and 'termination_reason' not in report
                result = json.loads((case / "result.json").read_text())
                assert result["actual_training_rows"] == len(tr) and result["actual_validation_rows"] == len(va)
                assert all(result["isolation"].get(k) is True for k in ("sandboxed", "filesystem_isolated", "network_isolated"))
                prediction = np.load(case / "predictions.npz", allow_pickle=False)["valid_pred"]
                with (case / "model.pkl").open("rb") as stream: model = pickle.load(stream)
                with safe_threadpool_limits(limits=1): reloaded = predict_bundle(model, Xva)
                assert np.isfinite(prediction).all() and np.array_equal(prediction, reloaded)
                # A diagnostic history transformer gives identical warm/cold
                # membership to ALL recipes and never supplies model features.
                diagnostic = TemporalHistoryEncoder(spec)
                diagnostic.fit_transform(Xtr, ytr)
                warmcold = diagnostic.validation_diagnostics(Xva, y_true=yva, predictions=prediction)
                report.update({"status": "PASS", "rmse": float(np.sqrt(np.mean((prediction - yva) ** 2))),
                    "prediction_sha256": hashlib.sha256(prediction.astype("<f8").tobytes()).hexdigest(), "reload_prediction_equal": True,
                    "best_iteration": result["best_iteration"], "effective_estimator_params": model.estimator.get_params(),
                    "effective_features": list(model.features.display_feature_names_), "feature_name_map": model.features.feature_name_map_,
                    "builder_summary": model.features.metadata(), "metadata": result["metadata"], "history_support": getattr(model, "history_support", None),
                    "warm_cold_diagnostics": warmcold, "result": record(case / "result.json"), "model": record(case / "model.pkl"), "predictions": record(case / "predictions.npz")})
            except Exception as exc:
                report.update({"error_type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc()})
            report["process_retired"] = record(case / "process_retired.json")
            dump(case / "evidence.json", report); reports.append(report)
            print(json.dumps({k: report.get(k) for k in ("name", "status", "rmse", "best_iteration", "worker_wall_seconds", "error")}), flush=True)
            if report["status"] != "PASS":
                dump(OUT / "failure.json", {"case": name, "evidence": record(case / "evidence.json"), "automatic_retry": False})
                raise RuntimeError(f"Ablation stopped at {name}; no automatic retry")
        dump(OUT / (label + "__batch_completed.json"), {"plan_sha256": plan_sha, "cases": reports[-2:], "completed_utc": datetime.now(timezone.utc).isoformat()})
    summary = {"status": "PASS", "plan": record(OUT / "study_plan.json"), "cases": reports, "actual_fits": len(reports), "full_refits": 0,
        "selection_performed": False, "provider_calls": 0, "external_data_read": False, "wall_seconds": time.monotonic() - started,
        "live_v38_after": live_status(), "registered_workers": identities, "limitations": plan["limitations"]}
    dump(OUT / "summary.json", summary)
    dump(OUT / "process_retired.json", {"summary": record(OUT / "summary.json"), "remaining": [identity(i["pid"]) for i in identities if identity(i["pid"])],
        "original_task_processes_modified": False})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
