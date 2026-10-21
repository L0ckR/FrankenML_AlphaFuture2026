#!/usr/bin/env python3
"""Independent metadata-routed references; freeze, fit, then evaluate separately.

No agent models are imported. Model recipes are fixed across datasets. Anomaly
primary is declared before labels exist; clustering/ranking primary is selected
only on inner training partitions. Evaluator labels are opened only by evaluate.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_v12_special_reference as independent
from run_external_benchmark import score_values

INPUTS = ("metadata.json", "task.md", "data/train.csv", "data/test.csv", "data/data_dictionary.csv", "data/sample_submission.csv")
SUPPORTED = {"clustering": "silhouette", "anomaly_detection": "roc_auc", "ranking": "ndcg_at_10"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False,
                              default=lambda x: x.item() if hasattr(x, "item") else x.tolist()) + "\n")


def load(path):
    return json.loads(Path(path).read_text())


def recipe_contract(metadata):
    task_type = metadata.get("task_type")
    if task_type not in SUPPORTED or metadata.get("metric") != SUPPORTED[task_type]:
        raise ValueError("Unsupported independent-reference task/metric contract")
    if task_type == "clustering":
        k = metadata.get("n_clusters")
        if k is not None and (not isinstance(k, int) or not 2 <= k <= 256):
            raise ValueError("Declared cluster count must be in 2..256")
        geometry = metadata.get("evaluation_transform", "standardize_train")
        if geometry not in {"standardize_train", "log1p_standardize_train"}:
            raise ValueError("Unknown fixed clustering evaluation geometry")
        return {"route": task_type, "candidates": copy.deepcopy(independent.CLUSTERS),
                "cluster_counts": [k] if k else [2, 3, 5, 8], "kmeans_n_init": 20, "gmm_n_init": 5,
                "max_iter": 500, "gmm_reg_covar": 1e-5, "fixed_evaluation_geometry": geometry,
                "selection": "Highest original inner silhouette in one train-fitted geometry; ties keep declared order",
                "inner_split": "Exact-feature groups, 75/25, seeded once; no target labels",
                "geometry_sample_limit": 2000,
                "refit": "Every successful candidate on all train; primary uses only inner score"}
    if task_type == "anomaly_detection":
        return {"route": task_type, "primary_method": "if_lof_rank", "selection": "None; no labels are available",
                "methods": ["isolation_forest", "lof", "ecod_inductive", "if_lof_rank", "if_lof_ecod_rank"],
                "if_trees": 200, "if_max_samples": 256, "contamination": "auto", "lof_neighbors": 35,
                "lof_novelty": True, "ensemble_weights": "Equal training-reference midpercentiles",
                "preprocessing": "Training medians for non-finite values, then train-fitted StandardScaler",
                "ecod": "Inductive empirical marginal tails; training CDF and skew fixed"}
    return {"route": task_type, "selection": "Highest original inner query-mean NDCG@10; ties keep LightGBM first",
            "inner_split": "Whole query groups, 75/25, seeded once",
            "gain": "2**relevance-1", "discount": "log2(rank+1)", "ties": "Average tied ranks in independent scorer",
            "lightgbm": {"n_estimators": 1000, "learning_rate": .05, "num_leaves": 31, "min_child_samples": 20},
            "catboost": {"iterations": 800, "learning_rate": .05, "depth": 6, "l2_leaf_reg": 3,
                         "loss": "YetiRank NDCG mode with Exp gain and LogPosition discount"},
            "early_stopping_rounds": 80, "refit": "Both methods on all train at exact inner effective tree count",
            "features": "Original numeric/categorical predictors; exclude declared ID, group and target; respect dictionary category types"}


def freeze(args):
    destination = args.output_root.resolve() / "special_protocol.json"
    if destination.exists():
        raise FileExistsError("Cannot overwrite an existing reference freeze")
    if not 1 <= args.threads <= 8 or not 10 <= args.seconds <= 10620:
        raise ValueError("Invalid reference CPU or wall budget")
    cases = {}
    for path in args.case:
        path = path.resolve()
        if path.name in cases:
            raise ValueError("Duplicate case name")
        meta = load(path / "metadata.json")
        truth = path.parent.parent / "evaluator" / f"{path.name}.npz"
        cases[path.name] = {"path": str(path), "metadata": meta, "recipe": recipe_contract(meta),
                            "input_sha256": {name: sha(path / name) for name in INPUTS},
                            "evaluator_path": str(truth), "evaluator_sha256": sha(truth)}
    protocol = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                "seed": args.seed, "threads": args.threads, "seconds": args.seconds,
                "archive": str(args.archive.resolve()), "archive_sha256": sha(args.archive),
                "script_sha256": sha(__file__), "independent_helpers_sha256": sha(independent.__file__),
                "scorer_sha256": sha(ROOT / "scripts/run_external_benchmark.py"), "cases": cases,
                "source_policy": "No agent source imports, no LLM, no model weights, no dataset-specific recipe branches",
                "outer_policy": "No label reads during fit; all selected cases must complete before evaluate",
                "failure_policy": "Each failed clustering candidate recorded; no successful candidate or case timeout fails the case. No label-dependent retries.",
                "not_sota_claim": True,
                "limitations": ["Fixed independent strong contenders; no global SOTA claim",
                                "A shared outer split, with a separately seeded inner reference split",
                                "Anomaly secondary method scores are diagnostics, never a selected primary",
                                "Numeric distance references require numeric columns; ranking supports mixed tabular features"]}
    save(destination, protocol)
    print(json.dumps({"protocol": str(destination), "sha256": sha(destination), "fits_started": False}))


def verify(path):
    protocol = load(path)
    checks = ((protocol["archive"], protocol["archive_sha256"]), (__file__, protocol["script_sha256"]),
              (independent.__file__, protocol["independent_helpers_sha256"]),
              (ROOT / "scripts/run_external_benchmark.py", protocol["scorer_sha256"]))
    if any(sha(file) != expected for file, expected in checks):
        raise ValueError("Code or agent archive changed after reference freeze")
    for name, case in protocol["cases"].items():
        if any(sha(Path(case["path"]) / p) != expected for p, expected in case["input_sha256"].items()):
            raise ValueError("Case inputs changed after freeze: " + name)
        if sha(case["evaluator_path"]) != case["evaluator_sha256"]:
            raise ValueError("Evaluator changed after freeze: " + name)
    return protocol


def read_case(case):
    import numpy as np
    import pandas as pd
    path, meta = Path(case["path"]), case["metadata"]
    types = {c: str for c in meta["id_columns"]}
    train, test = (pd.read_csv(path / "data" / filename, dtype=types) for filename in ("train.csv", "test.csv"))
    excluded = set(meta["id_columns"]) | {meta.get("target"), meta.get("group_column")}
    columns = [c for c in test if c not in excluded]
    if meta.get("target") and meta["target"] in test:
        raise ValueError("Outer target present in test features")
    if meta["task_type"] != "ranking" and meta.get("target") and meta["target"] in train:
        raise ValueError("Unsupervised task unexpectedly contains target labels")
    x, held = train[columns].copy(), test[columns].copy()
    dictionary = pd.read_csv(path / "data/data_dictionary.csv", dtype=str, keep_default_na=False)
    for row in dictionary.to_dict("records"):
        column = row.get("feature")
        if column in x and row.get("dtype", "").lower() in {"category", "categorical", "string"}:
            x[column] = x[column].astype("string")
            held[column] = held[column].astype("string")
    if meta["task_type"] == "ranking":
        labels = train[meta["target"]].to_numpy(float)
        if not (np.isfinite(labels).all() and np.equal(labels, np.floor(labels)).all() and ((labels >= 0) & (labels <= 30)).all()):
            raise ValueError("Ranking relevance must be finite integers in 0..30")
        group = meta["group_column"]
        if train[group].isna().any() or test[group].isna().any():
            raise ValueError("Ranking query identifiers cannot be missing")
    else:
        if any(not pd.api.types.is_numeric_dtype(x[c]) for c in x):
            raise ValueError("Distance references require declared numeric features")
        x, held = x.replace([np.inf, -np.inf], np.nan), held.replace([np.inf, -np.inf], np.nan)
    return meta, train, test, x, held


def run_cluster(x, test, meta, recipe, seed):
    import numpy as np
    import pandas as pd
    from sklearn.cluster import KMeans
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import silhouette_score
    from sklearn.mixture import GaussianMixture
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.preprocessing import RobustScaler, StandardScaler
    groups = pd.util.hash_pandas_object(x, index=False).to_numpy()
    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=seed).split(x, groups=groups))
    imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(x.iloc[tr])
    a, b = imputer.transform(x.iloc[tr]), imputer.transform(x.iloc[va])
    if recipe["fixed_evaluation_geometry"] == "log1p_standardize_train":
        a, b = np.log1p(a), np.log1p(b)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Declared clustering geometry is undefined")
    fixed_valid = StandardScaler().fit(a).transform(b)
    chosen_rows = np.sort(np.random.default_rng(seed).choice(len(va), min(len(va), recipe["geometry_sample_limit"]), replace=False))
    methods, records = {}, []
    for clusters in recipe["cluster_counts"]:
        for candidate in recipe["candidates"]:
            method = candidate["name"] + "_k" + str(clusters)
            record = {"method": method, "recipe": candidate, "n_clusters": clusters, "completed": False}
            start = time.monotonic()
            try:
                def fit(values):
                    impute = SimpleImputer(strategy="median", keep_empty_features=True).fit(values)
                    def transform(rows):
                        prepared = impute.transform(rows)
                        if candidate.get("log1p", False):
                            if np.any(prepared < 0):
                                raise ValueError("Preregistered log1p candidate requires nonnegative features")
                            prepared = np.log1p(prepared)
                        return prepared
                    prepared = transform(values)
                    scale = (StandardScaler() if candidate["scaling"] == "standard" else RobustScaler()).fit(prepared)
                    model = (KMeans(n_clusters=clusters, n_init=20, max_iter=500, random_state=seed)
                             if candidate["family"] == "kmeans" else
                             GaussianMixture(n_components=clusters, covariance_type=candidate["covariance_type"],
                                             n_init=5, max_iter=500, reg_covar=1e-5, random_state=seed))
                    model.fit(scale.transform(prepared))
                    return lambda rows: model.predict(scale.transform(transform(rows)))
                predict_inner = fit(x.iloc[tr])
                labels = predict_inner(x.iloc[va])
                valid_labels = labels[chosen_rows]
                if not 2 <= len(np.unique(valid_labels)) < len(valid_labels):
                    raise ValueError("Inner silhouette undefined for predicted cluster labels")
                inner = float(silhouette_score(fixed_valid[chosen_rows], valid_labels))
                predict_full = fit(x)
                methods[method] = predict_full(test)
                record.update(completed=True, inner_silhouette=inner, full_refit_complete=True)
            except Exception as exc:
                record.update(error=type(exc).__name__ + ": " + str(exc))
            record["seconds"] = time.monotonic() - start
            records.append(record)
    good = [r for r in records if r["completed"]]
    if not good:
        raise ValueError("No clustering reference completed inner validation and full refit")
    primary = max(good, key=lambda r: r["inner_silhouette"])["method"]
    return methods, primary, {"candidates": records, "train_idx": tr.tolist(), "valid_idx": va.tolist(),
                              "geometry_rows": len(chosen_rows), "inner_feature_group_overlap": 0, "labels_used": False}


def worker(args, protocol):
    import numpy as np
    from sklearn.impute import SimpleImputer
    from threadpoolctl import threadpool_limits
    case = protocol["cases"][args.case]
    output = args.protocol.resolve().parent / args.case
    independent.SEED = protocol["seed"]
    start = time.monotonic()
    try:
        meta, train, test, x, held = read_case(case)
        with threadpool_limits(limits=protocol["threads"]):
            if meta["task_type"] == "clustering":
                methods, primary, details = run_cluster(x, held, meta, case["recipe"], protocol["seed"])
            elif meta["task_type"] == "anomaly_detection":
                imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(x)
                methods, primary, details = independent.run_anomaly(imputer.transform(x), imputer.transform(held), protocol["threads"])
            else:
                import run_external_benchmark as evaluator
                methods, primary, details = independent.run_ranking(x, held, train, test, meta, evaluator, protocol["threads"])
        for name, values in methods.items():
            if np.asarray(values).shape != (len(test),) or not np.isfinite(values).all():
                raise ValueError("Invalid reference predictions: " + name)
        predictions = output / "predictions.npz"
        np.savez_compressed(predictions, row_ids=test[meta["id_columns"][0]].to_numpy(str), **methods)
        receipt = {"completed": True, "primary_method": primary, "methods": list(methods),
                   "prediction_sha256": sha(predictions), "protocol_sha256": sha(args.protocol),
                   "outer_labels_opened": False, "labels_used_for_selection": meta["task_type"] == "ranking",
                   "primary_selected_using_outer": False, "fit_predict_seconds": time.monotonic() - start,
                   "training_rows": len(train), "test_rows": len(test), "details": details}
        save(output / "prediction_freeze.json", receipt)
    except Exception as exc:
        save(output / "worker_failure.json", {"completed": False, "error": type(exc).__name__ + ": " + str(exc),
                                              "outer_labels_opened": False, "seconds": time.monotonic() - start})
        raise


def run(args):
    protocol = verify(args.protocol)
    if args.worker:
        worker(args, protocol)
        return 0
    output = args.protocol.resolve().parent / args.case
    if args.case not in protocol["cases"]:
        raise ValueError("Case not included in reference freeze")
    count = int(subprocess.check_output(["taskset", "-c", args.cpus, sys.executable, "-c", "import os;print(len(os.sched_getaffinity(0)))"], text=True))
    if count != protocol["threads"]:
        raise ValueError("CPU affinity differs from sealed thread count")
    output.mkdir(parents=True, exist_ok=False)
    env = {k: v for k, v in os.environ.items() if not k.startswith("FRANKEN_") and not k.startswith("OPENAI_")}
    env.update({name: str(protocol["threads"]) for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
    started = time.monotonic()
    with (output / "worker.log").open("w") as log:
        process = subprocess.Popen(["taskset", "-c", args.cpus, sys.executable, str(Path(__file__).resolve()),
                                    "run", "--protocol", str(args.protocol.resolve()), "--case", args.case, "--worker"],
                                   env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=protocol["seconds"])
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            code = 124
    receipt_path = output / "prediction_freeze.json"
    receipt = load(receipt_path) if receipt_path.exists() else {}
    failure_path = output / "worker_failure.json"
    failure = load(failure_path) if failure_path.exists() else {}
    passed = code == 0 and receipt.get("completed") is True
    result = {"case": args.case, "completed": True, "passed_pre_outer": passed,
              "returncode": code, "protocol_sha256": sha(args.protocol), "cpus": args.cpus,
              "wall_seconds": time.monotonic() - started, "outer_labels_opened": False,
              "worker_failure": failure, "prediction_freeze": receipt,
              "failure_reason": None if passed else failure.get("error", "Deadline or worker exit without a completed prediction freeze")}
    save(output / "run_result.json", result)
    print(json.dumps({k: result[k] for k in ("case", "passed_pre_outer", "returncode", "wall_seconds", "failure_reason")}))
    return 0 if passed else 1


def evaluate(args):
    import numpy as np
    from sklearn.metrics import adjusted_rand_score
    protocol = verify(args.protocol)
    root = args.protocol.resolve().parent
    if (root / "comparison.json").exists():
        raise FileExistsError("Reference outer evaluation is immutable")
    runs = {}
    for name in protocol["cases"]:
        runs[name] = load(root / name / "run_result.json")
        if not runs[name].get("completed") or runs[name].get("protocol_sha256") != sha(args.protocol):
            raise ValueError("All reference cases must finish before outer evaluation")
    results = []
    for name, case in protocol["cases"].items():
        run_result = runs[name]
        result = {"case": name, "passed": False, "primary_selected_using_outer": False,
                  "outer_metrics": {}, "all_predeclared_methods": {}, "run_result": run_result}
        if run_result["passed_pre_outer"]:
            receipt = run_result["prediction_freeze"]
            predictions = root / name / "predictions.npz"
            if sha(predictions) != receipt["prediction_sha256"]:
                raise ValueError("Predictions changed after freeze")
            meta, train, test, _, _ = read_case(case)
            with np.load(predictions, allow_pickle=False) as saved:
                ids = saved["row_ids"].astype(str)
                values = {method: saved[method] for method in receipt["methods"]}
            with np.load(case["evaluator_path"], allow_pickle=False) as labels:
                truth, expected = labels["y_true"], labels["row_ids"].astype(str)
            if not np.array_equal(ids, expected) or not np.array_equal(ids, test[meta["id_columns"][0]].to_numpy(str)):
                raise ValueError("Reference and evaluator row IDs differ")
            scores = {method: score_values(meta, truth, pred, train, test) for method, pred in values.items()}
            if meta["task_type"] == "clustering":
                for method, pred in values.items():
                    scores[method]["adjusted_rand_auxiliary_only"] = float(adjusted_rand_score(truth, pred))
            result.update(passed=True, primary_method=receipt["primary_method"], outer_metrics=scores[receipt["primary_method"]],
                          all_predeclared_methods=scores, holdout_labels_loaded_after_all_fit_and_predict=True)
        save(root / name / "result.json", result)
        results.append(result)
    summary = {"protocol_sha256": sha(args.protocol), "cases": results, "passed": all(r["passed"] for r in results),
               "not_sota_claim": True, "limitations": protocol["limitations"]}
    save(root / "comparison.json", summary)
    print(json.dumps({"passed": summary["passed"], "cases": len(results)}))
    return 0 if summary["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("freeze")
    p.add_argument("--case", type=Path, action="append", required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261022)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seconds", type=int, default=900)
    p = commands.add_parser("run")
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--cpus", default="0-3")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p = commands.add_parser("evaluate")
    p.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()
    try:
        return {"freeze": freeze, "run": run, "evaluate": evaluate}[args.command](args) or 0
    except Exception as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
