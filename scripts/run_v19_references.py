#!/usr/bin/env python3
"""Independent frozen references for two V19 tasks; never open evaluator labels.

freeze records source/input/recipe/resource hashes without training. run launches
one bounded child and retains success/failure artifacts. There is deliberately
no scoring/evaluate command. This script imports no FrankenML model or feature
code. Run only after the comparison protocol and candidate source are frozen.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261025
RECIPES = {
    "appliances_energy": {
        "task_type": "regression", "metric": "rmse", "target": "Appliances", "output_kind": "values",
        "calendar": ["year", "month", "dayofweek", "hour", "minute", "elapsed_days_from_train_origin"],
        "inner": {"kind": "last_20_percent_unique_timestamps", "time_column": "date", "embargo_hours": 24},
        "lightgbm": {"n_estimators": 3000, "learning_rate": .03, "num_leaves": 31,
            "min_child_samples": 30, "reg_alpha": .05, "reg_lambda": 5., "colsample_bytree": .9,
            "subsample": .8, "subsample_freq": 1, "max_bin": 255, "deterministic": True,
            "force_col_wise": True, "objective": "regression", "verbosity": -1},
        "catboost": {"iterations": 3000, "learning_rate": .03, "depth": 6,
            "l2_leaf_reg": 5., "random_strength": .5, "loss_function": "RMSE", "eval_metric": "RMSE",
            "bootstrap_type": "Bayesian", "bagging_temperature": 1., "verbose": False,
            "allow_writing_files": False, "task_type": "CPU"},
        "early_stopping_rounds": 150, "full_refit": "observed best iteration counts",
        "ensemble_weights": [.5, .5], "target_transform": "none", "prediction_clipping": False},
    "pricerunner_text": {
        "task_type": "classification", "metric": "macro_f1", "target": "category", "output_kind": "labels",
        "text_column": "product_title", "categorical_column": "merchant_id", "excluded_group_column": "product_group",
        "word_tfidf": {"analyzer": "word", "ngram_range": [1, 2], "max_features": 40000,
            "min_df": 2, "sublinear_tf": True, "norm": "l2", "lowercase": True},
        "char_tfidf": {"analyzer": "char_wb", "ngram_range": [3, 5], "max_features": 60000,
            "min_df": 2, "sublinear_tf": True, "norm": "l2", "lowercase": True},
        "onehot": {"handle_unknown": "ignore"}, "block_weights": [1., 1., 1.],
        "linear_svc": {"C": 1., "class_weight": "balanced", "dual": "auto", "max_iter": 5000,
            "tol": 1e-4, "penalty": "l2", "loss": "squared_hinge", "multi_class": "ovr"},
        "hyperparameter_search": False, "fit_scope": "all supplied training rows"},
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def verify_inputs(case):
    path, meta = Path(case["case_directory"]), case["metadata"]
    if sha(path / "task.md") != meta["task_sha256"]:
        raise ValueError("Task document hash mismatch")
    for name, expected in meta["case_sha256"].items():
        candidate = (path / name).resolve()
        if not candidate.is_relative_to((path / "data").resolve()) or sha(candidate) != expected:
            raise ValueError("Case input path/hash mismatch")
    # Deliberately do not inspect source archive or evaluator-path metadata.


def freeze(args):
    if args.seconds < 1 or not 1 <= args.threads <= 8 or args.memory_mb < 1024:
        raise ValueError("Invalid reference resource limits")
    destination = args.output_root.resolve()
    if destination.exists(): raise FileExistsError("Use a new immutable reference root")
    manifest = json.loads(args.manifest.read_text())
    entries = manifest.get("cases", [])
    if [entry["metadata"]["name"] for entry in entries] != list(RECIPES):
        raise ValueError("Exactly the two preregistered cases are required, in frozen order")
    cases = {}
    for entry in entries:
        name, meta = entry["metadata"]["name"], entry["metadata"]
        verify_inputs(entry)
        for field in ["task_type", "metric", "target", "output_kind"]:
            if meta[field] != RECIPES[name][field]: raise ValueError("Reference/task contract mismatch")
        # Only input-contract metadata goes to reference workers, never label
        # locations, full provenance/raw archive paths or outer split indices.
        cases[name] = {"case_directory": entry["case_directory"], "metadata": {
            key: meta[key] for key in ["name", "task_type", "metric", "target", "output_kind", "output_column",
                "id_columns", "output_columns", "task_sha256", "case_sha256", "train_rows", "test_rows"]}}
        if name == "pricerunner_text": cases[name]["metadata"]["class_labels"] = meta["class_labels"]
    destination.mkdir(parents=True)
    plan = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Independent fixed V19 references; no parameter/feature/seed search or outer scoring",
        "script": str(Path(__file__).resolve()), "script_sha256": sha(__file__),
        "requirements_sha256": sha(ROOT / "official/requirements.txt"),
        "manifest": str(args.manifest.resolve()), "manifest_sha256": sha(args.manifest),
        "seed": SEED, "seconds": args.seconds, "threads": args.threads, "memory_mb": args.memory_mb,
        "recipes": RECIPES, "cases": cases, "evaluator_access": False,
        "comparison_scope": "Same input rows as toolkit comparison; independent fixed recipes, not published SOTA reproduction"}
    write_json(destination / "reference_plan.json", plan)
    print(json.dumps({"plan": str(destination / "reference_plan.json"), "sha256": sha(destination / "reference_plan.json")}))


def read_plan(path):
    plan = json.loads(Path(path).read_text())
    if (plan["script_sha256"] != sha(__file__) or plan["requirements_sha256"] != sha(ROOT / "official/requirements.txt")
            or plan["manifest_sha256"] != sha(plan["manifest"]) or plan["recipes"] != RECIPES or plan["seed"] != SEED):
        raise ValueError("Frozen reference source/requirements/manifest/recipe changed")
    return plan


def _temporal_indices(timestamps):
    import numpy as np
    import pandas as pd
    times = pd.to_datetime(timestamps, errors="raise", utc=True)
    unique = np.sort(times.unique())
    if len(unique) < 10: raise ValueError("Insufficient timestamps for fixed inner protocol")
    cutoff = unique[int(np.floor(.8 * len(unique)))]
    train = np.flatnonzero((times < cutoff - pd.Timedelta(hours=24)).to_numpy())
    valid = np.flatnonzero((times >= cutoff).to_numpy())
    if not len(train) or not len(valid): raise ValueError("Empty fixed inner temporal partition")
    return train, valid


def _calendar(frame, origin):
    import pandas as pd
    dates = pd.to_datetime(frame["date"], errors="raise", utc=True)
    output = frame.drop(columns="date").apply(pd.to_numeric, errors="raise").copy()
    for key in ["year", "month", "dayofweek", "hour", "minute"]:
        output["calendar_" + key] = getattr(dates.dt, key).to_numpy(dtype=float)
    output["calendar_elapsed_days"] = (dates - origin).dt.total_seconds().to_numpy() / 86400.
    return output


def _energy(train, test, threads):
    import numpy as np
    import pandas as pd
    import lightgbm as lgb
    from catboost import CatBoostRegressor
    spec = RECIPES["appliances_energy"]
    y = train[spec["target"]].to_numpy(float)
    X, Q = train.drop(columns=["row_id", spec["target"]]), test.drop(columns="row_id")
    fit_idx, valid_idx = _temporal_indices(X.date)
    origin = pd.to_datetime(X.iloc[fit_idx].date, utc=True).min()
    a, b = _calendar(X.iloc[fit_idx], origin), _calendar(X.iloc[valid_idx], origin)
    first = lgb.LGBMRegressor(**spec["lightgbm"], random_state=SEED, n_jobs=threads)
    first.fit(a, y[fit_idx], eval_set=[(b, y[valid_idx])], eval_metric="rmse",
        callbacks=[lgb.early_stopping(spec["early_stopping_rounds"], verbose=False)])
    first_count = int(first.best_iteration_ or spec["lightgbm"]["n_estimators"])
    second = CatBoostRegressor(**spec["catboost"], random_seed=SEED, thread_count=threads)
    second.fit(a, y[fit_idx], eval_set=(b, y[valid_idx]), early_stopping_rounds=spec["early_stopping_rounds"], use_best_model=True)
    second_count = int(second.get_best_iteration() + 1)
    if second_count < 1: second_count = int(second.tree_count_)
    origin = pd.to_datetime(X.date, utc=True).min()
    full, query = _calendar(X, origin), _calendar(Q, origin)
    first_params = {**spec["lightgbm"], "n_estimators": first_count}
    second_params = {**spec["catboost"], "iterations": second_count}
    first = lgb.LGBMRegressor(**first_params, random_state=SEED, n_jobs=threads).fit(full, y)
    second = CatBoostRegressor(**second_params, random_seed=SEED, thread_count=threads).fit(full, y)
    predictions = .5 * first.predict(query) + .5 * second.predict(query)
    return predictions, {"inner_train_rows": len(fit_idx), "inner_valid_rows": len(valid_idx),
        "inner_train_indices_sha256": hashlib.sha256(fit_idx.astype("<i8").tobytes()).hexdigest(),
        "inner_valid_indices_sha256": hashlib.sha256(valid_idx.astype("<i8").tobytes()).hexdigest(),
        "full_refit_iterations": {"lightgbm": first_count, "catboost": second_count},
        "calendar_origin_utc": str(origin), "blend_weights": [.5, .5],
        "inner_selection": "early stopping only; fixed model parameters, features and blend"}


def _products(train, test, threads):
    import numpy as np
    from scipy import sparse
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.svm import LinearSVC
    from sklearn.exceptions import ConvergenceWarning
    from threadpoolctl import threadpool_limits
    import warnings
    spec = RECIPES["pricerunner_text"]
    left, right = train.product_title.fillna("").astype(str), test.product_title.fillna("").astype(str)
    a, b, sizes = [], [], {}
    for name in ["word_tfidf", "char_tfidf"]:
        options = dict(spec[name]); options["ngram_range"] = tuple(options["ngram_range"])
        encoder = TfidfVectorizer(**options, dtype=np.float32)
        a.append(encoder.fit_transform(left)); b.append(encoder.transform(right))
        sizes[name] = a[-1].shape[1]
    encoder = OneHotEncoder(**spec["onehot"], dtype=np.float32, sparse_output=True)
    merchants = [frame[["merchant_id"]].astype("string").fillna("M:").to_numpy() for frame in [train, test]]
    a.append(encoder.fit_transform(merchants[0])); b.append(encoder.transform(merchants[1]))
    sizes["merchant_onehot"] = a[-1].shape[1]
    a, b = sparse.hstack(a, format="csr"), sparse.hstack(b, format="csr")
    model = LinearSVC(**spec["linear_svc"], random_state=SEED)
    with warnings.catch_warnings(record=True) as records, threadpool_limits(limits=threads):
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(a, train.category.astype(str))
        prediction = model.predict(b)
    return prediction, {"encoded_dimensions": sizes, "training_sparse_nnz": int(a.nnz),
        "iterations": int(model.n_iter_), "converged": not any(issubclass(w.category, ConvergenceWarning) for w in records),
        "classes": model.classes_.tolist(), "training_only_vocabulary": True,
        "excluded_predictors": ["row_id", "category", "product_group"]}


def worker(args):
    # Apply the memory ceiling before importing numerical libraries.
    import resource
    plan = read_plan(args.protocol); case = plan["cases"][args.case]
    ceiling = int(plan["memory_mb"]) * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (ceiling, ceiling))
    import numpy as np
    import pandas as pd
    import sklearn
    import scipy
    verify_inputs(case)
    path = Path(case["case_directory"]); meta = case["metadata"]
    train = pd.read_csv(path / "data/train.csv", dtype={"row_id": str})
    test = pd.read_csv(path / "data/test.csv", dtype={"row_id": str})
    if meta["target"] in test or len(train) != meta["train_rows"] or len(test) != meta["test_rows"]:
        raise ValueError("Label separation or input row contract failed")
    started = time.monotonic()
    predictions, details = (_energy if args.case == "appliances_energy" else _products)(train, test, plan["threads"])
    if len(predictions) != len(test): raise ValueError("Prediction row mismatch")
    if meta["output_kind"] == "values":
        if not np.isfinite(predictions).all(): raise ValueError("Nonfinite predictions")
    elif not set(map(str, predictions)) <= set(meta["class_labels"]):
        raise ValueError("Undeclared predicted class")
    output = test[meta["id_columns"]].copy(); output[meta["output_column"]] = predictions
    if list(output.columns) != meta["output_columns"]: raise ValueError("Output schema mismatch")
    destination = args.protocol.parent / "runs" / args.case
    temporary = destination / "submission.partial.csv"; output.to_csv(temporary, index=False)
    temporary.replace(destination / "submission.csv")
    write_json(destination / "worker_result.json", {"status": "ok", "case": args.case,
        "seconds": time.monotonic() - started, "details": details, "outer_scored": False,
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__},
        "prediction_sha256": sha(destination / "submission.csv")})


def run(args):
    plan = read_plan(args.protocol)
    if args.case not in plan["cases"]: raise ValueError("Unknown case")
    verify_inputs(plan["cases"][args.case])
    destination = args.protocol.parent / "runs" / args.case
    destination.mkdir(parents=True, exist_ok=False)
    environment = dict(os.environ)
    for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        environment[key] = str(plan["threads"])
    started = time.monotonic(); timeout = False; returncode = None; error = None
    try:
        with (destination / "worker.log").open("wb") as log:
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "worker", "--protocol",
                str(args.protocol.resolve()), "--case", args.case], stdout=log, stderr=subprocess.STDOUT,
                env=environment, start_new_session=True)
            try:
                returncode = process.wait(timeout=plan["seconds"])
            except subprocess.TimeoutExpired:
                timeout = True
                try: os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError: pass
                try: returncode = process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try: os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError: pass
                    returncode = process.wait()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"[:1000]
    prediction, result_path = destination / "submission.csv", destination / "worker_result.json"
    result = None
    if result_path.exists():
        try:
            result = json.loads(result_path.read_text())
            if not isinstance(result, dict): raise ValueError("Worker result must be an object")
        except (ValueError, OSError) as exc:
            error = f"Invalid worker result: {type(exc).__name__}: {exc}"[:1000]
    passed = error is None and returncode == 0 and not timeout and prediction.exists() and result is not None and result.get("status") == "ok"
    if passed: passed = sha(prediction) == result.get("prediction_sha256")
    receipt = {"schema_version": 1, "case": args.case, "completed": True, "passed": passed,
        "status": "ok" if passed else "timeout" if timeout else "failed", "returncode": returncode,
        "elapsed_seconds": time.monotonic() - started, "timeout": timeout,
        "reference_plan_sha256": sha(args.protocol), "prediction_sha256": sha(prediction) if prediction.exists() else None,
        "prediction_usable": passed, "worker_result": result, "outer_scored": False,
        "failure_retained": not passed, "error": error}
    write_json(destination / "harness_receipt.json", receipt)
    print(json.dumps({"case": args.case, "status": receipt["status"], "receipt": str(destination / "harness_receipt.json")}))
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("freeze"); p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True); p.add_argument("--seconds", type=int, default=600)
    p.add_argument("--threads", type=int, default=8); p.add_argument("--memory-mb", type=int, default=26000)
    for name in ["run", "worker"]:
        p = sub.add_parser(name); p.add_argument("--protocol", type=Path, required=True)
        p.add_argument("--case", choices=list(RECIPES), required=True)
    args = parser.parse_args()
    if args.command == "freeze": freeze(args)
    elif args.command == "worker": worker(args)
    else: raise SystemExit(run(args))


if __name__ == "__main__":
    main()
