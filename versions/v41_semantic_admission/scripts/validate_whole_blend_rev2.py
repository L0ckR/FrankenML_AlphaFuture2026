"""Source-bound locked V40 whole-blend replay on V41 train-only fit/refit/reload validation.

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
import shutil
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
ANCHOR_ID = "t002_bd7d5b2a"
PRIMARY_HASH = "b35cb0132841433a53e8aa18f0a08b1b484d2635eb299fa922c266299af1ea8e"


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
    os.sched_setaffinity(0, {15})
    resource.setrlimit(resource.RLIMIT_AS, (8192 * 1024 ** 2,) * 2)


def main(args):
    out = Path(args.output).resolve()
    if out.exists():
        raise FileExistsError(f"No retries/overwrite: {out}")
    out.mkdir(parents=True)
    started = time.time()
    if os.getpriority(os.PRIO_PROCESS, 0) < 19:
        os.nice(19 - os.getpriority(os.PRIO_PROCESS, 0))
    actor = identity(os.getpid())
    archive = Path(args.archive).resolve() if args.archive else None
    source = out / ("exact_zip" if archive else "source_snapshot")
    source.mkdir()
    source_input = Path(args.source_dir).resolve() if args.source_dir else None
    if archive:
        assert sha(archive) == args.archive_sha256
        with zipfile.ZipFile(archive) as z:
            names = z.namelist()
            assert len(names) == 57 and all(Path(n).name == n and n.endswith(".py") for n in names)
            z.extractall(source)
    else:
        assert source_input.is_dir()
        names = sorted(p.name for p in source_input.glob("*.py"))
        assert len(names) == 57
        for name in names:
            shutil.copy2(source_input / name, source / name)
    source_hashes = {p.name: sha(p) for p in sorted(source.glob("*.py"))}
    dump(out / "source_inventory_before_fit.json", source_hashes)
    sys.path.insert(0, str(source))
    os.environ.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    os.sched_setaffinity(0, {15})
    import numpy as np
    import pandas as pd
    from types import SimpleNamespace
    from frankenml_candidates import effective_config
    from frankenml_search import ExperimentGraph
    from frankenml_hypotheses import temporal_history_hypotheses
    from frankenml_decisions import build_decision_state, candidate_decision
    from frankenml_secondary_budget import completed_secondary_fit, _source_identity_issues
    from frankenml_evidence_memory import sha256 as canonical_sha256
    from frankenml_data import _metadata, _dtype, _CATEGORY_TYPES, _TEXT_TYPES
    from frankenml_models import predict_bundle, _inverse_target
    from frankenml_stacking import pack_ensemble_views, _check_fit
    from frankenml_threads import safe_threadpool_limits
    from frankenml_validation import secondary_splits, summarize_paired_folds

    # The known invalid inherited recipe must be refused before any worker.
    from frankenml_candidates import validate_candidate_semantics
    from frankenml_search import sanitize
    rejected_path = ROOT / "experiments/v40_three_hour_20261024/comparison_three_hour/runs/s20261028/v40/original_regression/task/frankenml_runs/20261024T204114_36c88d6c57d1440bb7907919b89e0625/trials/t063_2a353e72/candidate.json"
    rejected_candidate = json.loads(rejected_path.read_text())
    rejections = []
    for name, call in (("semantic", lambda: validate_candidate_semantics(rejected_candidate, task_type="regression", metric="rmse")),
                       ("sanitize", lambda: sanitize(rejected_candidate)),
                       ("execution_identity", lambda: effective_config(rejected_candidate, task_type="regression", metric="rmse"))):
        try:
            call()
        except ValueError as error:
            rejections.append({"stage": name, "rejected": True, "error_type": type(error).__name__, "reason": str(error)})
        else:
            raise AssertionError("Known incompatible recipe escaped admission")
    dump(out / "negative_preworker.json", {"status": "PASS", "source": record(rejected_path),
        "cases": rejections, "worker_starts": 0, "api_calls": 0})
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
    bootstrap = copy.deepcopy(json.loads(TRIALS.read_text())[:3])
    assert len(bootstrap) == 3 and bootstrap[2]["trial_id"] == ANCHOR_ID
    assert all(r["purpose"] == "primary_search" and completed_secondary_fit(r)
               and r["split_hash"] == PRIMARY_HASH for r in bootstrap)
    graph = ExperimentGraph("regression", "rmse", "portfolio", 20261028,
        llm_loop="adaptive", task_metadata={"text_columns": []})
    templates, discovery = temporal_history_hypotheses(
        SimpleNamespace(task_type="regression", metric="rmse", X=X), event["validation"], graph.drafts)
    graph.drafts[3:3] = templates
    initial_keys = sorted(graph.semantic_fingerprint(c) for c in graph.drafts)
    for r in bootstrap:
        graph.observe(copy.deepcopy(r))
    materialized = [copy.deepcopy(c) for c in graph.drafts
        if c.get("family") == "lightgbm" and c.get("changed_component") == "historical_residual"
        and c.get("history_parent_binding", {}).get("status") == "materialized"]
    assert len(materialized) == 1
    child = materialized[0]
    assert child["parent_id"] == ANCHOR_ID and child["params"] == bootstrap[2]["candidate"]["params"]
    anchor = copy.deepcopy(bootstrap[2]["candidate"])
    stripped = copy.deepcopy(child)
    stripped["features"].pop("temporal_history")
    assert effective_config(stripped, task_type="regression", metric="rmse", task_metadata={"text_columns": []}) == effective_config(anchor, task_type="regression", metric="rmse", task_metadata={"text_columns": []})
    assert child["features"]["temporal_history"]["residual_baseline"] == "last_mean"
    assert child["params"].get("residual_loss", "squared") == "squared"
    graph_child = copy.deepcopy(child)
    source_candidate = Path(args.recipe_file).resolve()
    child = json.loads(source_candidate.read_text())
    assert child.get("family") == "llm_ensemble" and child["ensemble"]["method"] == "blend"
    assert len(child["ensemble"]["members"]) == 3
    effective_config(child, task_type="regression", metric="rmse", task_metadata={"text_columns": []})
    original_child_sha = canonical_sha256(child)
    source_trials = source_candidate.parents[2] / "trials.json"
    original_records = json.loads(source_trials.read_text())
    by_id = {r["trial_id"]: r for r in original_records if isinstance(r, dict) and r.get("trial_id")}
    ancestor_ids, pending = set(), [child.get("parent_id"), *child.get("reference_ids", [])]
    while pending:
        identifier = pending.pop()
        if not identifier or identifier in ancestor_ids:
            continue
        assert identifier in by_id, "Missing actual captured ancestry"
        ancestor_ids.add(identifier)
        ancestor = by_id[identifier].get("candidate", {})
        pending.extend([ancestor.get("parent_id"), *ancestor.get("reference_ids", [])])
    source_ancestry = [copy.deepcopy(r) for r in original_records if r.get("trial_id") in ancestor_ids]
    candidates = {"anchor": anchor, "candidate": child}
    materialization = {"schema": "v41_locked_actual_ensemble_recipe_v1",
        "bootstrap_snapshot": record(TRIALS), "bootstrap_records": bootstrap,
        "bootstrap_record_sha256": {r["trial_id"]: canonical_sha256(r) for r in bootstrap},
        "bootstrap_ids": [r["trial_id"] for r in bootstrap], "discovery": discovery,
        "initial_recipe_keys_before_observation": initial_keys,
        "history_parent_binding": graph.expansion_summary()["history_parent_binding"],
        "chosen_candidate": child, "chosen_candidate_sha256": canonical_sha256(child),
        "chosen_parent_id": child.get("parent_id"), "candidate_materialized_by_production_graph": False,
        "source_candidate": record(source_candidate), "source_trials": record(source_trials),
        "source_ancestry_ids": sorted(ancestor_ids), "candidate_loaded_from_frozen_source_trial": True,
        "candidate_manually_constructed": False, "candidate_chosen_before_new_fits": True,
        "effective_change_only_temporal_history": False,
        "selection_uses_primary_utility_only": False, "outer_or_secondary_used_for_parent_choice": False,
        "selection_scope": "Exact historical t046 recipe selected by user request; no new recipe/weight/cap search"}
    dump(out / "materialization.json", materialization)
    plan = {"schema": "v41_locked_wholeblend_fit_refit_v1", "archive_path": str(archive) if archive else None, "source_input": str(source_input) if source_input else None,
        "archive_sha256": args.archive_sha256, "source_sha256": source_hashes,
        "script": record(__file__), "train": record(TRAIN), "dictionary": record(DICTIONARY),
        "split": record(WORK / "split.npz"), "trial_snapshot": record(TRIALS),
        "external_data_read": False, "api_calls": 0, "seed": 20261028,
        "threads": 1, "cpu_pool": [15], "memory_mib": 8192,
        "folds": [{k: v for k, v in f.items() if k not in {"train_idx", "valid_idx"}}
                  | {"train_rows": len(f["train_idx"]), "valid_rows": len(f["valid_idx"]),
                     "train_periods": sorted(X.iloc[f["train_idx"]].Year_Factor.unique().tolist()),
                     "valid_periods": sorted(X.iloc[f["valid_idx"]].Year_Factor.unique().tolist())}
                  for f in folds],
        "candidates": candidates, "materialization_evidence": record(out / "materialization.json"),
        "primary_split_hash": PRIMARY_HASH, "admission_anchor_trial_id": "primary_anchor",
        "admission_split_hashes": FOLD_HASHES, "validation_policy": None,
        "refit_capacity_source": "unchanged captured per-member best_iteration counts",
        "refit_training_indices": "all task TRAIN; probe rows from the same TRAIN only",
        "actor": actor, "priority_nice": 19,
        "scope": "TRAIN-only exposed development diagnostics; full refit probe scores are not quality estimates",
        "primary_budget_seconds": 720, "temporal_budget_seconds": 40,
        "refit_budget_seconds": 120}
    dump(out / "plan.json", plan)
    frozen_plan_hash = sha(out / "plan.json")
    reports, workers = [], []
    if args.prepare_only:
        dump(out / "prepared.json", {"status": "PASS", "fits": 0, "plan": record(out / "plan.json"),
            "materialization": record(out / "materialization.json"), "archive_sha256": args.archive_sha256})
        print(json.dumps({"status": "PASS", "fits": 0, "plan": str(out / "plan.json")}), flush=True)
        return 0

    def run_case(name, candidate, train_indices, valid_indices, *, seconds, expected_fallback=None,
                 refit=False, source_trial=None, capacity_source=None, split_hash=None):
        case = out / name
        case.mkdir()
        Xtr, ytr = X.iloc[train_indices], y[train_indices]
        Xva = X.iloc[valid_indices] if valid_indices is not None else None
        yva = y[valid_indices] if valid_indices is not None else None
        # All diagnostic prediction rows are from this TRAIN35000, including refit probes.
        probe = Xva if Xva is not None else X.iloc[np.linspace(0, len(X) - 1, 512, dtype=int)]
        nested = candidate.get("family") == "llm_ensemble"
        def pack(frame):
            return pack_ensemble_views(frame, [frame] * len(candidate["ensemble"]["members"])) if nested and frame is not None else frame
        effective_config(candidate, task_type="regression", metric="rmse", task_metadata={"text_columns": []})
        inputs = {"X_train": pack(Xtr), "y_train": ytr, "X_valid": pack(Xva),
                  "y_valid": yva, "X_test": pack(probe)}
        with (case / "input.pkl").open("wb") as f:
            pickle.dump(inputs, f, protocol=pickle.HIGHEST_PROTOCOL)
        request = {"work_dir": str(case), "package_root": str(source), "task_type": "regression",
            "metric": "rmse", "n_classes": 0, "candidate": candidate, "seed": 20261028,
            "threads": 1, "max_seconds": seconds, "save_model": True, "toolkit_enabled": True,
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
            dump(case / "process_started.json", {"identity": ident, "cpu_pool": [15]})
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
            with safe_threadpool_limits(limits=1):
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
                # Recompute support directly from this fit's row keys and times,
                # independent of cached support flags and without a model fit.
                encoder = base.supervised_features
                times = encoder._time_values(Xtr)
                entity = encoder._entity_key(Xtr, encoder.key_definitions_[0]).to_numpy()
                first_time = pd.Series(times).groupby(entity, dropna=False).transform("min").to_numpy()
                independently_warm = np.isfinite(times) & np.isfinite(first_time) & (first_time < times)
                assert state["warm_training_rows"] == int(independently_warm.sum())
                assert state["training_rows"] == len(Xtr)
                report.setdefault("support_recomputed_from_fit_rows", []).append({
                    "member": i, "rows": len(Xtr), "warm_rows": int(independently_warm.sum()),
                    "method": "first history key has a strictly earlier observed training time"})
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
                assert result["metadata"]["actual_base_fits"] == len(candidate["ensemble"]["members"])
                assert result["metadata"]["fit_capacity_complete"] is True
                assert len(model.bases) == len(candidate["ensemble"]["members"])
                with safe_threadpool_limits(limits=1):
                    independently_combined = sum(w * predict_bundle(b, probe)
                        for w, b in zip(model.weights, model.bases))
                assert np.allclose(independently_combined, prediction, rtol=0, atol=1e-12)
                report["nested_member_predictions_match_final"] = True
            if refit:
                assert Xva is None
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
        if report["status"] == "PASS":
            measurement = {"trial_id": name, "candidate": copy.deepcopy(candidate),
                "purpose": "full_refit" if refit else "secondary_validation" if name.startswith("temporal") else "primary_search",
                "status": "ok", "score": report.get("rmse"), "utility": -report["rmse"] if "rmse" in report else None,
                "split_hash": split_hash, "metadata": report["metadata"], "worker_isolation": report["worker_isolation"],
                "worker_started": True, "training_started": True, "training_completed": True,
                "execution": {"status": "ok", "returncode": code}, "actual_training_rows": len(Xtr),
                "elapsed_seconds": report["worker_wall_seconds"], "best_iteration": report["best_iteration"],
                "effective_config": effective_config(candidate, task_type="regression", metric="rmse", task_metadata={"text_columns": []}),
                "execution_settings": {"seed": 20261028, "threads": 1, "memory_mb": 8192, "time_cap_seconds": seconds},
                "physical_result_evidence": report["result"], "physical_request_evidence": report["request"],
                "scope": "separate bounded prelaunch validation; not a live LLM run"}
            dump(case / "measurement.json", measurement)
            report["measurement"] = record(case / "measurement.json")
            report["measurement_canonical_sha256"] = canonical_sha256(measurement)
            if not refit:
                assert completed_secondary_fit(measurement), "Physical capacity incomplete"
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

    gates = {}
    cold_identity = False
    try:
        fold_reports = {}
        for n, f in enumerate(folds, 1):
            for kind in ("anchor", "candidate"):
                name = f"temporal_{n:02d}_{kind}"
                fold_reports[name] = run_case(name, candidates[kind], f["train_idx"], f["valid_idx"],
                    seconds=40, expected_fallback=(n == 1), source_trial=(source_candidate.parent.name if kind == "candidate" else ANCHOR_ID),
                    split_hash=f["split_hash"])
        ca = np.load(out / "temporal_01_anchor/predictions.npz", allow_pickle=False)["valid_pred"]
        cc = np.load(out / "temporal_01_candidate/predictions.npz", allow_pickle=False)["valid_pred"]
        cold_identity = bool(np.array_equal(ca, cc))
        # Cold equality is measured, not imposed on a different whole recipe.
        primary_anchor = run_case("primary_anchor", candidates["anchor"], tr, va, seconds=720,
                                  source_trial=ANCHOR_ID, split_hash=PRIMARY_HASH)
        primary_candidate = run_case("primary_candidate", candidates["candidate"], tr, va, seconds=720,
                                    expected_fallback=False, source_trial=source_candidate.parent.name, split_hash=PRIMARY_HASH)
        run_case("refit_full_train", copy.deepcopy(candidates["candidate"]),
            np.arange(len(X)), None, seconds=120, refit=True, expected_fallback=False,
            source_trial=source_candidate.parent.name, capacity_source="captured_member_best_iteration")
        assert canonical_sha256(candidates["candidate"]) == original_child_sha
        evaluations = {"candidate": [], "baseline": []}
        physical_records = []
        for n, f in enumerate(folds, 1):
            for side, kind in (("candidate", "candidate"), ("baseline", "anchor")):
                measured = json.loads((out / f"temporal_{n:02d}_{kind}" / "measurement.json").read_text())
                physical_records.append(measured)
                execution_identity = {"recipe": measured["effective_config"], "split_hash": f["split_hash"],
                    "seed": 20261028, "threads": 1, "memory_mb": 8192, "time_cap_seconds": 40}
                identity_issues = _source_identity_issues(
                    SimpleNamespace(task=SimpleNamespace(task_type="regression", metric="rmse", task_metadata={"text_columns": []})),
                    measured, execution_identity)
                assert not identity_issues, f"Physical producer mismatch: {identity_issues}"
                evaluations[side].append({"fold_id": f["fold_id"], "fit_trial_id": measured["trial_id"],
                    "split_hash": f["split_hash"], "status": "ok", "metric": "rmse", "score": measured["score"],
                    "worker_isolation": measured["worker_isolation"], "time_cap_seconds": 40,
                    "cached_fit": False, "source_record_sha256": canonical_sha256(measured),
                    "completion_evidence": {"complete": completed_secondary_fit(measured)},
                    "execution_identity": execution_identity, "execution_identity_sha256": canonical_sha256(execution_identity)})
        audit = summarize_paired_folds(evaluations["candidate"], evaluations["baseline"], validation_plan=split_meta)
        research = {"trial_id": "prelaunch_validation_pair", "tool": "validate_recipe_pair",
            "action": {"tool": "validate_recipe_pair", "trial_id": "primary_candidate", "baseline_trial_id": "primary_anchor"},
            "status": "ok", "validation_plan": split_meta, "evaluations": evaluations,
            "diagnostics": {"validation_audit": audit}}
        # Original bootstrap records establish actual graph ancestry; separate new
        # primary measurements provide this validation's fixed comparison anchor.
        primary_records = source_ancestry + [json.loads((out / n / "measurement.json").read_text())
                                       for n in ("primary_anchor", "primary_candidate")]
        state = build_decision_state(primary_records, [research], task_type="regression", metric="rmse",
            task_metadata={"text_columns": []}, anchor_trial_id="primary_anchor",
            admission_split_hashes=FOLD_HASHES, validation_policy=None)
        decision = candidate_decision(candidates["candidate"], state)
        gates = {"production_decision": decision, "production_state": state,
            "source_function": "frankenml_decisions.build_decision_state/candidate_decision",
            "candidate_secondary_confirmed": decision["state"] == "secondary_confirmed",
            "eligible_for_final_comparison": decision["eligible_for_final_comparison"],
            "strict_original_policy_unchanged": True, "validation_policy": state["admission_context"]["validation_policy"],
            "primary_utility_gain": primary_anchor["rmse"] - primary_candidate["rmse"],
            "primary_nonworse": primary_candidate["rmse"] <= primary_anchor["rmse"],
            "scope": "Production decision replay on fresh train-only prelaunch fits, not external quality or a live LLM result"}
        dump(out / "gate_replay.json", {"research": research, "physical_records": physical_records,
             "primary_records": primary_records, "results": gates})
        assert not decision["unresolved_ancestor_refs"], "Graph ancestry unresolved in strict replay"
        status = "PASS"
    except Exception:
        status = "FAIL"
        dump(out / "failure.json", {"error": traceback.format_exc()})
    assert {p.name: sha(p) for p in source.glob("*.py")} == source_hashes
    if source_input:
        assert {p.name: sha(p) for p in source_input.glob("*.py")} == source_hashes, "Live source changed during source-bound validation"
    assert sha(out / "plan.json") == frozen_plan_hash, "Pre-fit plan changed"
    scores = {r["name"]: r.get("rmse") for r in reports if "rmse" in r}
    evidence = [record(out / "plan.json"), record(out / "materialization.json"), record(out / "negative_preworker.json"), record(out / "source_inventory_before_fit.json")]
    if (out / "gate_replay.json").exists():
        evidence.append(record(out / "gate_replay.json"))
    for report in reports:
        evidence.append(record(out / report["name"] / "evidence.json"))
        for path in (out / report["name"]).iterdir():
            if path.is_file() and path.name in {"request.json", "result.json", "process_started.json", "process_retired.json", "worker.stdout", "worker.stderr", "measurement.json"}:
                evidence.append(record(path))
    summary = {"schema": "v41_locked_wholeblend_fit_refit_v1", "status": status,
        "archive_path": str(archive) if archive else None, "source_input": str(source_input) if source_input else None, "archive_sha256": args.archive_sha256, "source_sha256": source_hashes,
        "temporal_windows": 2, "primary_cases": 2, "full_refits": 1,
        "cold_window_prediction_identity": cold_identity, "graph_candidate_materialized": False, "captured_candidate_unchanged": canonical_sha256(candidates["candidate"]) == original_child_sha,
        "materialization_evidence": record(out / "materialization.json"), "actor": actor,
        "cases": reports, "evidence_files": evidence, "external_data_read": False, "api_calls": 0,
        "original_task_processes_modified": False, "workers": workers,
        "wall_seconds": time.time() - started,
        "physical_base_fits": sum(r.get("metadata", {}).get("actual_base_fits", 1) for r in reports if r["fit_completed"]),
        "metrics_raw_rmse": scores, "unchanged_gate_diagnostics": gates,
        "contract_pass_does_not_assert_quality_gain": True,
        "limitations": ["Previously exposed development train and splits", "No independent confirmation on temporal task", "No external holdout was read", "Locked historical ensemble replay; controlled fits are not a new LLM choice", "Recipe was chosen using already-exposed primary development results; no independent quality claim"]}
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
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--archive")
    group.add_argument("--source-dir")
    parser.add_argument("--archive-sha256")
    parser.add_argument("--output", required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--recipe-file", required=True)
    raise SystemExit(main(parser.parse_args()))
