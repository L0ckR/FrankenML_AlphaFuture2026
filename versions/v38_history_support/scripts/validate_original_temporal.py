"""Source-bound V38 regression train-only temporal fit/refit/reload validation.

Only the already-exposed 35k-row task TRAIN is read. X_test in the worker
transport is an internal diagnostic view, never the task's external test file.
Contract PASS is deliberately independent of RMSE gains/admission.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import pickle
import resource
import subprocess
import sys
import time
import traceback
import zipfile

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "experiments/v37_three_hour_20261024/comparison_three_hour/runs/s20261028/v37/original_regression/task/frankenml_runs/20261024T193348_670005cc05e340e195f5ae08e729c500"
TRAIN = WORK.parents[1] / "data/train.csv"
DICTIONARY = WORK.parents[1] / "data/data_dictionary.csv"
TRIALS = ROOT / "experiments/v37_three_hour_20261024/internal_snapshot_20261024T194520Z/original_regression/trials.json"
TRAIN_SHA = "0745501257ea54e294fdab8b09df03211225cf2df894706c3dd7675c894c20b1"
DICTIONARY_SHA = "ffd7a8574fa4b203c43915e26a53e4072637c0dce8f1e6e7bcf93374a89a26a3"
FOLD_HASHES = ["658c272b1c94658a2baf6d578a80c10f9ae4202522b54f0c57dcd71f7abc28b3", "bbcfe627d6786be0766571e8757376b3e2f7422a3c2eaabe4ea02294d6d626e4"]
IDS = {"anchor": "t002_bd7d5b2a", "history": "t017_a8104809", "fair": "t019_4fe7f219"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def record(path):
    return {"path": str(Path(path).resolve()), "sha256": sha(path)}


def identity(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().split(")", 1)[1].split()
        return {"pid": pid, "start_ticks": int(stat[19]), "state": stat[0],
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "pid_namespace": os.readlink(f"/proc/{pid}/ns/pid")}
    except FileNotFoundError:
        return None


def bounded_worker():
    os.sched_setaffinity(0, set(range(8)))
    resource.setrlimit(resource.RLIMIT_AS, (24576 * 1024 ** 2,) * 2)


def main(args):
    out = Path(args.output).resolve()
    if out.exists():
        raise FileExistsError(f"No retries/overwrite: {out}")
    out.mkdir(parents=True)
    started = time.time()
    archive = Path(args.archive).resolve()
    assert sha(archive) == args.archive_sha256
    source = out / "exact_zip"
    source.mkdir()
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        assert len(names) == 56 and all(Path(n).name == n and n.endswith(".py") for n in names)
        z.extractall(source)
    source_hashes = {p.name: sha(p) for p in sorted(source.glob("*.py"))}
    sys.path.insert(0, str(source))
    os.environ.update({"OMP_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "8", "MKL_NUM_THREADS": "8",
        "NUMEXPR_NUM_THREADS": "8", "PYTHONDONTWRITEBYTECODE": "1"})
    os.sched_setaffinity(0, set(range(8)))
    import numpy as np
    import pandas as pd
    from frankenml_candidates import ENSEMBLE_RECIPE_KEYS, normalize_ensemble_spec
    from frankenml_data import _metadata, _dtype, _CATEGORY_TYPES, _TEXT_TYPES
    from frankenml_models import predict_bundle, _inverse_target
    from frankenml_stacking import pack_ensemble_views, _check_fit
    from frankenml_threads import safe_threadpool_limits
    from frankenml_validation import secondary_splits

    assert sha(TRAIN) == TRAIN_SHA and sha(DICTIONARY) == DICTIONARY_SHA
    dictionary = pd.read_csv(DICTIONARY, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    metadata = _metadata(dictionary)
    header = pd.read_csv(TRAIN, nrows=0).columns
    dtypes = {k: object for k, v in metadata.items()
              if _dtype(v) in _CATEGORY_TYPES | _TEXT_TYPES and k != "id" and k in header}
    train = pd.read_csv(TRAIN, encoding="utf-8-sig", low_memory=False, dtype=dtypes, converters={"id": str})
    X = train.drop(columns=["site_eui", "id"])
    y = train["site_eui"].to_numpy(dtype=float)
    assert len(X) == 35000 and X.shape[1] == 62 and np.isfinite(y).all()
    split = np.load(WORK / "split.npz", allow_pickle=False)
    tr, va = split["train_idx"], split["valid_idx"]
    event = next(json.loads(line) for line in (WORK / "events.jsonl").open()
                 if json.loads(line).get("event") == "task_loaded")
    folds, split_meta = secondary_splits(X, y, "regression", tr, va, event["validation"],
        20261028, max_folds=2, groups=None, cv=False)
    assert [f["split_hash"] for f in folds] == FOLD_HASHES
    assert split_meta["source_signature"] == "7bf9815aea124ac5aa52e446d9c08c1650a207c9962b13a7771a09da89efe9ba"
    all_trials = {t["trial_id"]: t for t in json.loads(TRIALS.read_text())}
    candidates = {name: copy.deepcopy(all_trials[tid]["candidate"]) for name, tid in IDS.items()}
    assert candidates["fair"]["params"]["residual_loss"] == "fair"
    assert candidates["history"]["params"].get("residual_loss", "squared") == "squared"
    plan = {"schema": "v38_original_temporal_fit_refit_v1", "archive_path": str(archive),
        "archive_sha256": args.archive_sha256, "source_sha256": source_hashes,
        "script": record(__file__), "train": record(TRAIN), "dictionary": record(DICTIONARY),
        "split": record(WORK / "split.npz"), "trial_snapshot": record(TRIALS),
        "external_data_read": False, "api_calls": 0, "seed": 20261028,
        "threads": 8, "cpu_pool": list(range(8)), "memory_mib": 24576,
        "folds": [{k: v for k, v in f.items() if k not in {"train_idx", "valid_idx"}}
                  | {"train_rows": len(f["train_idx"]), "valid_rows": len(f["valid_idx"]),
                     "train_periods": sorted(X.iloc[f["train_idx"]].Year_Factor.unique().tolist()),
                     "valid_periods": sorted(X.iloc[f["valid_idx"]].Year_Factor.unique().tolist())}
                  for f in folds],
        "candidates": {n: {"source_trial_id": IDS[n], "recipe": c} for n, c in candidates.items()},
        "scope": "TRAIN-only exposed development diagnostics; full refit probe scores are not quality estimates",
        "primary_budget_seconds": 720, "temporal_budget_seconds": 40,
        "nested_budget_seconds": 120, "refit_budget_seconds": 120}
    dump(out / "plan.json", plan)
    reports, workers = [], []

    def run_case(name, candidate, train_indices, valid_indices, *, seconds, expected_fallback=None,
                 refit=False, source_trial=None, capacity_source=None):
        case = out / name
        case.mkdir()
        Xtr, ytr = X.iloc[train_indices], y[train_indices]
        Xva = X.iloc[valid_indices] if valid_indices is not None else None
        yva = y[valid_indices] if valid_indices is not None else None
        # All diagnostic prediction rows are from this TRAIN35000, including refit probes.
        probe = Xva if Xva is not None else X.iloc[np.linspace(0, len(X) - 1, 512, dtype=int)]
        nested = candidate.get("family") == "llm_ensemble"
        def pack(frame):
            return pack_ensemble_views(frame, [frame, frame]) if nested and frame is not None else frame
        inputs = {"X_train": pack(Xtr), "y_train": ytr, "X_valid": pack(Xva),
                  "y_valid": yva, "X_test": pack(probe)}
        with (case / "input.pkl").open("wb") as f:
            pickle.dump(inputs, f, protocol=pickle.HIGHEST_PROTOCOL)
        request = {"work_dir": str(case), "package_root": str(source), "task_type": "regression",
            "metric": "rmse", "n_classes": 0, "candidate": candidate, "seed": 20261028,
            "threads": 8, "max_seconds": seconds, "save_model": True, "toolkit_enabled": True,
            "task_metadata": {"text_columns": []}}
        dump(case / "request.json", request)
        report = {"name": name, "status": "FAIL", "fit_completed": False,
            "reload_prediction_equal": False, "finite_predictions": False,
            "full_refit_complete": False, "source_trial_id": source_trial,
            "training_rows": len(Xtr), "validation_rows": len(Xva) if Xva is not None else 0,
            "diagnostic_prediction_rows": len(probe), "diagnostic_prediction_source": "task_train_only",
            "capacity_source": capacity_source, "seconds_cap": seconds, "is_nested": nested,
            "external_data_read": False, "request": record(case / "request.json")}
        tic = time.monotonic()
        env = os.environ.copy()
        env["PYTHONPATH"] = str(source)
        (case / "tmp").mkdir()
        env.update({"TMPDIR": str(case / "tmp"), "TMP": str(case / "tmp"), "TEMP": str(case / "tmp")})
        # Runtime credentials are never loaded or passed by this harness.
        for key in list(env):
            if any(part in key.upper() for part in ("API_KEY", "AUTHORIZATION", "CREDENTIAL", "TOKEN")):
                env.pop(key, None)
        with (case / "worker.stdout").open("w") as stdout, (case / "worker.stderr").open("w") as stderr:
            process = subprocess.Popen([sys.executable, "-B", "-m", "frankenml_worker", str(case / "request.json")],
                cwd=case, env=env, stdout=stdout, stderr=stderr, preexec_fn=bounded_worker)
            ident = identity(process.pid)
            workers.append(ident)
            dump(case / "process_started.json", {"identity": ident, "cpu_pool": list(range(8))})
            try:
                code = process.wait(timeout=seconds + 30)
            except subprocess.TimeoutExpired:
                process.kill()
                code = process.wait(timeout=10)
                report["hard_timeout"] = True
        report["worker_wall_seconds"] = time.monotonic() - tic
        report["returncode"] = code
        dump(case / "process_retired.json", {"identity": ident, "returncode": code,
            "registered_process_absent": identity(process.pid) is None})
        try:
            assert code == 0, f"Worker exit {code}; see safe local stderr"
            result = json.loads((case / "result.json").read_text())
            report["result"] = record(case / "result.json")
            report["worker_isolation"] = result["isolation"]
            assert all(result["isolation"].get(k) is True for k in
                       ("sandboxed", "filesystem_isolated", "network_isolated"))
            assert result["actual_training_rows"] == len(Xtr)
            report["metadata"] = result["metadata"]
            report["best_iteration"] = result["best_iteration"]
            report["fit_completed"] = True
            saved = np.load(case / "predictions.npz", allow_pickle=False)
            prediction = saved["test_pred"]
            with (case / "model.pkl").open("rb") as f:
                model = pickle.load(f)
            with safe_threadpool_limits(limits=8):
                reloaded = predict_bundle(model, pack(probe))
            report["reload_prediction_equal"] = bool(np.array_equal(prediction, reloaded))
            report["finite_predictions"] = bool(np.isfinite(prediction).all() and np.isfinite(reloaded).all())
            assert report["reload_prediction_equal"] and report["finite_predictions"]
            report["prediction_sha256"] = hashlib.sha256(prediction.astype("<f8").tobytes()).hexdigest()
            report["model"] = record(case / "model.pkl")
            if Xva is not None:
                report["rmse"] = float(np.sqrt(np.mean((saved["valid_pred"] - yva) ** 2)))
            bases = model.bases if nested else [model]
            support = []
            for i, base in enumerate(bases):
                state = getattr(base, "history_support", None)
                support.append(state)
                if state is None:
                    continue
                assert state == base.supervised_features.training_support_
                assert state["requested_baseline"] == "last_mean"
                expect = expected_fallback if expected_fallback is not None else False
                assert state["effective_baseline"] == ("none" if expect else "last_mean")
                assert (state["warm_training_rows"] == 0) if expect else state["warm_training_rows"] > 0
                assert base.target_baseline == ("" if expect else "last_mean")
                if expect:
                    assert state["reason"] == "no_warm_training_rows"
                    encoded = base.supervised_features.transform(probe)
                    values = base.features.transform(encoded)
                    if base.preprocessor is not None:
                        values = base.preprocessor.transform(values)
                    raw_prediction = _inverse_target(base.estimator.predict(values), base.target_transform)
                    if base.nonnegative_output:
                        raw_prediction = np.maximum(raw_prediction, 0.)
                    actual = predict_bundle(base, probe)
                    assert np.array_equal(raw_prediction, actual), "No-support fallback added a history offset"
                    report.setdefault("fallback_zero_offset_verified_members", []).append(i)
                    if state["requested_residual_loss"] == "fair":
                        expected_mad = max(float(np.median(np.abs(ytr - np.median(ytr)))), 1.)
                        assert base.estimator.get_params()["objective"] == "fair"
                        assert np.isclose(base.estimator.get_params()["fair_c"], expected_mad, rtol=0, atol=1e-12)
                        assert state["fair_c_source"] == "training_raw_target_mad"
                        report["fair_raw_target_mad_verified"] = expected_mad
                elif state["requested_residual_loss"] == "fair":
                    assert state["fair_c_source"] == "training_residual_mad"
                    assert state["training_target_scale"] == "historical_residual"
                if Xva is not None:
                    report.setdefault("history_validation_diagnostics", []).append(
                        base.supervised_features.validation_diagnostics(probe,
                            y_true=yva, predictions=predict_bundle(base, probe)))
            report["persisted_history_support"] = support
            if nested:
                assert result["metadata"]["actual_base_fits"] == 2
                assert result["metadata"]["fit_capacity_complete"] is True
                assert len(model.bases) == 2
                with safe_threadpool_limits(limits=8):
                    independently_combined = sum(w * predict_bundle(b, probe)
                        for w, b in zip(model.weights, model.bases))
                assert np.allclose(independently_combined, prediction, rtol=0, atol=1e-12)
                report["nested_member_predictions_match_final"] = True
            if refit:
                assert Xva is None and len(Xtr) == 35000
                assert result["actual_validation_rows"] == 0
                if nested:
                    assert all(r["fit_capacity_complete"] and not r["validation_labels_used"]
                               for r in result["metadata"]["base_fit_records"])
                else:
                    _check_fit({**result, "model": model}, candidate, len(Xtr))
                report["full_refit_complete"] = True
            report["status"] = "PASS"
        except Exception as exc:
            report["error_type"] = type(exc).__name__
            report["error"] = str(exc)
            report["validation_traceback"] = traceback.format_exc()
        report["evidence_files"] = [record(p) for p in [case / "request.json", case / "process_started.json",
            case / "process_retired.json", case / "worker.stdout", case / "worker.stderr"]]
        dump(case / "evidence.json", report)
        reports.append(report)
        print(json.dumps({k: report.get(k) for k in ("name", "status", "rmse", "worker_wall_seconds", "error")} ), flush=True)
        if report["status"] != "PASS":
            raise RuntimeError(f"Real case {name} failed; original evidence preserved")
        return report

    def fixed(recipe, capacity):
        recipe = copy.deepcopy(recipe)
        recipe.setdefault("params", {})["best_iteration"] = int(capacity)
        return recipe

    def blend(anchor, history):
        members = [{"trial_id": IDS[name], "recipe": {k: copy.deepcopy(v) for k, v in rec.items()
                    if k in ENSEMBLE_RECIPE_KEYS}} for name, rec in [("anchor", anchor), ("fair", history)]]
        spec = normalize_ensemble_spec({"method": "blend", "members": members, "weights": [.5, .5]}, task_type="regression")
        return {"family": "llm_ensemble", "ensemble": spec}

    try:
        fold_reports = {}
        for n, f in enumerate(folds, 1):
            for kind in ("anchor", "history", "fair"):
                name = f"temporal_{n:02d}_{kind}"
                fold_reports[name] = run_case(name, candidates[kind], f["train_idx"], f["valid_idx"],
                    seconds=40, expected_fallback=(n == 1), source_trial=IDS[kind])
        primary_anchor = run_case("primary_anchor", candidates["anchor"], tr, va, seconds=720,
                                  source_trial=IDS["anchor"])
        primary_fair = run_case("primary_history", candidates["fair"], tr, va, seconds=720,
                                expected_fallback=False, source_trial=IDS["fair"])
        for n, f in enumerate(folds, 1):
            ac, hc = fold_reports[f"temporal_{n:02d}_anchor"], fold_reports[f"temporal_{n:02d}_fair"]
            rec = blend(fixed(candidates["anchor"], ac["best_iteration"]), fixed(candidates["fair"], hc["best_iteration"]))
            run_case(f"nested_temporal_{n:02d}", rec, f["train_idx"], f["valid_idx"], seconds=120,
                expected_fallback=(n == 1), capacity_source=[ac["name"], hc["name"]])
        full = np.arange(len(X))
        hcap = fold_reports["temporal_02_history"]
        run_case("refit_history", fixed(candidates["history"], hcap["best_iteration"]), full, None,
            seconds=120, refit=True, expected_fallback=False, source_trial=IDS["history"], capacity_source=hcap["name"])
        run_case("refit_fair", fixed(candidates["fair"], primary_fair["best_iteration"]), full, None,
            seconds=120, refit=True, expected_fallback=False, source_trial=IDS["fair"], capacity_source=primary_fair["name"])
        finalblend = blend(fixed(candidates["anchor"], primary_anchor["best_iteration"]),
                           fixed(candidates["fair"], primary_fair["best_iteration"]))
        run_case("refit_nested", finalblend, full, None, seconds=120, refit=True,
                 expected_fallback=False, capacity_source=[primary_anchor["name"], primary_fair["name"]])
        status = "PASS"
    except Exception:
        status = "FAIL"
        dump(out / "failure.json", {"error": traceback.format_exc()})
    scores = {r["name"]: r.get("rmse") for r in reports if "rmse" in r}
    gates = {}
    for kind in ("history", "fair"):
        names = [f"temporal_{n:02d}_{kind}" for n in (1, 2)]
        anchors = [f"temporal_{n:02d}_anchor" for n in (1, 2)]
        if all(name in scores for name in names + anchors):
            gains = [scores[a] - scores[c] for a, c in zip(anchors, names)]
            gates[kind] = {"paired_utility_gains": gains, "equal_fold_mean_gain": sum(gains) / 2,
                "all_folds_nonworse": all(v >= 0 for v in gains),
                "unchanged_zero_margin_temporal_gate": sum(gains) / 2 > 0 and all(v >= 0 for v in gains),
                "scope": "Training-only diagnostic of existing mean-positive/all-fold-nonworse rule; not agent admission or external quality"}
    evidence = [record(out / "plan.json")]
    for report in reports:
        evidence.append(record(out / report["name"] / "evidence.json"))
        for path in (out / report["name"]).iterdir():
            if path.is_file() and path.name in {"request.json", "result.json", "process_started.json", "process_retired.json", "worker.stdout", "worker.stderr"}:
                evidence.append(record(path))
    summary = {"schema": "v38_original_temporal_fit_refit_v1", "status": status,
        "archive_path": str(archive), "archive_sha256": args.archive_sha256, "source_sha256": source_hashes,
        "temporal_windows": 2, "primary_cases": 2, "nested_cases": 3, "full_refits": 3,
        "cases": reports, "evidence_files": evidence, "external_data_read": False, "api_calls": 0,
        "original_task_processes_modified": False, "workers": workers,
        "wall_seconds": time.time() - started,
        "physical_base_fits": sum(r.get("metadata", {}).get("actual_base_fits", 1) for r in reports if r["fit_completed"]),
        "metrics_raw_rmse": scores, "unchanged_gate_diagnostics": gates,
        "contract_pass_does_not_assert_quality_gain": True,
        "limitations": ["Previously exposed development train and splits", "No independent confirmation on temporal task", "No external holdout was read", "Manual forced fixture checks are not free LLM tool choice"]}
    dump(out / "summary.json", summary)
    remaining = [identity(i["pid"]) for i in workers if i and identity(i["pid"]) and identity(i["pid"])["start_ticks"] == i["start_ticks"]]
    dump(out / "process_retired.json", {"summary_sha256": sha(out / "summary.json"),
        "no_owned_validation_workers_remaining": not remaining, "remaining": remaining,
        "original_task_processes_modified": False, "identities_checked": workers})
    print(json.dumps({"status": status, "summary": str(out / "summary.json"), "summary_sha256": sha(out / "summary.json"),
        "case_count": len(reports), "physical_base_fits": summary["physical_base_fits"], "gates": gates}), flush=True)
    return 0 if status == "PASS" and not remaining else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", required=True)
    parser.add_argument("--archive-sha256", required=True)
    parser.add_argument("--output", required=True)
    raise SystemExit(main(parser.parse_args()))
