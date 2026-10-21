#!/usr/bin/env python3
"""Frozen independent contenders for supervised, ranking and anomaly tasks.

The runner never imports agent source. Freeze/run/evaluate are separate commands;
no evaluator labels are opened until every declared case has finished fitting.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_v13_supervised_reference as supervised
import run_v12_special_reference as special
from run_external_benchmark import score_values

INPUTS = ["metadata.json", "task.md", "data/train.csv", "data/test.csv", "data/data_dictionary.csv", "data/sample_submission.csv"]
NUMERIC = copy.deepcopy(supervised.NUMERIC) + [
    {"name": "xgboost_6", "family": "xgboost", "trees": 1000, "max_depth": 6},
    {"name": "svr_c1", "family": "svr", "C": 1., "epsilon": .1, "gamma": "scale"},
    {"name": "svr_c10", "family": "svr", "C": 10., "epsilon": .1, "gamma": "scale"},
]
TEXT = copy.deepcopy(supervised.TEXT) + [
    {"name": "word_char_regularized", "family": "text", "char": True, "nb_ratio": False, "C": 1.},
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False,
        default=lambda x: x.item() if hasattr(x, "item") else x.tolist()) + "\n")


def recipe_contract(meta):
    task, metric = meta.get("task_type"), meta.get("metric")
    if task in {"classification", "regression"}:
        if metric not in {"rmse", "roc_auc", "log_loss"}:
            raise ValueError("Unsupported supervised metric")
        text = bool(meta.get("text_columns"))
        if text and (task != "classification" or len(meta.get("class_labels", [])) != 2):
            raise ValueError("Sparse text portfolio requires binary classification")
        recipes = copy.deepcopy(TEXT if text else NUMERIC)
        if task == "classification":
            recipes = [r for r in recipes if r["family"] != "svr"]
        return {"route": task, "recipes": recipes, "selection": "One winner by original inner metric; exact ties retain recipe order",
                "inner_split": "Exact-predictor groups,80/20,one seed, no retries",
                "preprocessing": "All imputers, scales, vocabularies, NB ratios and encoders fitted on training partition only",
                "refit": "Winner fitted on all supplied training rows using exact inner selected tree count",
                "time_allocation": "Advisory target: 60 percent for inner candidates and up to 35 percent for winner refit. Cooperative callbacks cover CatBoost and inner LightGBM only; other fits can consume the target reserve. Only the total worker timeout is a hard bound; incomplete refit fails the case.",
                "numeric_defaults": copy.deepcopy(supervised.PREREGISTRATION["numeric_defaults"]),
                "text_defaults": copy.deepcopy(supervised.PREREGISTRATION["text_defaults"]),
                "xgboost_defaults": {"learning_rate": .05, "max_depth": 6, "subsample": .8, "colsample_bytree": .8,
                                     "tree_method": "hist", "early_stopping_rounds": 80},
                "svr_defaults": {"kernel": "rbf", "training_median_impute": True, "standard_scale": True, "cache_size_mb": 512}}
    if task == "ranking" and metric == "ndcg_at_10":
        return {"route": task, "methods": ["lightgbm", "catboost", "xgboost"],
                "selection": "Highest independent inner query-mean NDCG@10; exact ties retain declared order",
                "inner_split": "Whole query groups,75/25,one seed,no retries", "gain": "2**relevance-1",
                "discount": "log2(rank+1)", "ties": "Average tied permutations", "zero_ideal_or_singleton": 1,
                "lightgbm": {"trees": 1000, "learning_rate": .05, "num_leaves": 31, "min_child_samples": 20},
                "catboost": {"trees": 800, "learning_rate": .05, "depth": 6, "l2_leaf_reg": 3.,
                             "loss": "YetiRank:mode=NDCG;top=10;dcg_type=Exp;dcg_denominator=LogPosition"},
                "xgboost": {"trees": 1000, "learning_rate": .05, "max_depth": 6, "subsample": .8,
                            "colsample_bytree": .8, "objective": "rank:ndcg", "tree_method": "hist",
                            "lambdarank_pair_method": "topk", "lambdarank_num_pair_per_sample": 10},
                "early_stopping_rounds": 80, "refit": "Every completed candidate on all train using exact effective tree count",
                "preprocessing": "Training median numeric values; training categorical vocabularies; query and row identifiers excluded"}
    if task == "anomaly_detection" and metric == "roc_auc":
        return {"route": task, "primary_method": "if_ecod_rank", "selection": "None; primary fixed before reading hidden labels",
                "methods": ["isolation_forest", "lof", "ecod_inductive", "ledoit_wolf_mahalanobis", "if_ecod_rank"],
                "isolation_forest": {"n_estimators": 300, "max_samples": 256, "contamination": "auto"},
                "lof": {"n_neighbors": 35, "novelty": True},
                "ecod": "Train-fitted empirical marginal tails and skew; independent inductive implementation",
                "covariance": "LedoitWolf shrinkage covariance, squared Mahalanobis distance",
                "ensemble": "0.5 * IF training-reference midpercentile + 0.5 * ECOD training-reference midpercentile",
                "preprocessing": "Training median imputation and StandardScaler; all original rows, no target-based filters",
                "labels_used_for_fit_or_selection": False}
    raise ValueError("Unsupported task/metric contract")


def dependencies():
    return {str(Path(p).resolve()): sha(p) for p in [__file__, supervised.__file__, special.__file__,
            ROOT / "scripts/run_external_benchmark.py", ROOT / "requirements.txt"]}


def freeze(args):
    destination = args.output_root.resolve() / "reference_protocol.json"
    if destination.exists():
        raise FileExistsError("Cannot overwrite a frozen reference protocol")
    cases = {}
    for path in args.case:
        path = path.resolve()
        if path.name in cases:
            raise ValueError("Duplicate case name")
        meta = load(path / "metadata.json")
        truth = path.parent.parent / "evaluator" / f"{path.name}.npz"
        cases[path.name] = {"path": str(path), "metadata": meta, "recipe": recipe_contract(meta),
                            "input_sha256": {p: sha(path / p) for p in INPUTS},
                            "evaluator_path": str(truth), "evaluator_sha256": sha(truth)}
    if not 1 <= args.threads <= 8 or not 30 <= args.seconds <= 10620:
        raise ValueError("Invalid fixed reference budget")
    protocol = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                "seed": args.seed, "threads": args.threads, "seconds": args.seconds,
                "archive": str(args.archive.resolve()), "archive_sha256": sha(args.archive),
                "dependencies": dependencies(), "cases": cases,
                "source_policy": "Independent recipes, no agent source imports, no LLM, no external weights",
                "outer_policy": "Labels opened only by evaluate after all declared cases finish; no score-dependent retries",
                "failure_policy": "Record failed candidates; no complete inner candidate or incomplete winner refit fails supervised case. Total timeout fails case.",
                "not_sota_claim": True,
                "limitations": ["One fixed outer split; inner reference split independent of agents",
                    "Finite CPU budget and fixed contenders do not establish global SOTA or Kaggle Grandmaster skill",
                    "Anomaly secondary scores are descriptive; never select primary after looking at outer AUC",
                    "No downloaded pretrained tabular or language weights; requirements.txt is unchanged"]}
    save(destination, protocol)
    print(json.dumps({"protocol": str(destination), "sha256": sha(destination), "fits_started": False}))


def verify(path):
    protocol = load(path)
    if dependencies() != protocol["dependencies"] or sha(protocol["archive"]) != protocol["archive_sha256"]:
        raise ValueError("Reference code, dependency or agent archive changed after freeze")
    for name, case in protocol["cases"].items():
        if any(sha(Path(case["path"]) / p) != h for p, h in case["input_sha256"].items()):
            raise ValueError("Case inputs changed after freeze: " + name)
        if sha(case["evaluator_path"]) != case["evaluator_sha256"]:
            raise ValueError("Evaluator changed after freeze: " + name)
    return protocol


def read_case(case):
    import pandas as pd
    path, meta = Path(case["path"]), case["metadata"]
    dtypes = {c: str for c in meta["id_columns"]}
    if meta.get("group_column"):
        dtypes[meta["group_column"]] = str
    train, test = [pd.read_csv(path / "data" / n, dtype=dtypes) for n in ["train.csv", "test.csv"]]
    dictionary = pd.read_csv(path / "data/data_dictionary.csv", dtype=str, keep_default_na=False)
    dictionary = {r["feature"]: r for r in dictionary.to_dict("records")}
    excluded = set(meta["id_columns"]) | {meta.get("target"), meta.get("group_column")}
    columns = [c for c in test if c not in excluded]
    if meta.get("target") and meta["target"] in test:
        raise ValueError("Test contains a target column")
    if meta["task_type"] == "anomaly_detection" and any(r.get("role") == "target" for r in dictionary.values()):
        raise ValueError("Unsupervised inputs contain a target role")
    return meta, train, test, train[columns].copy(), test[columns].copy(), dictionary


def predict_extra(bundle, frame, meta):
    if bundle["family"] == "svr":
        return bundle["model"].predict(frame)
    if bundle["family"] == "xgboost":
        x = bundle["preprocessor"].transform(frame)
        if meta["task_type"] == "regression":
            return bundle["model"].predict(x)
        pred = bundle["model"].predict_proba(x)
        return pred[:, list(map(str, meta["class_labels"])).index(str(meta["positive_class"]))] if meta["metric"] == "roc_auc" else pred
    return supervised.predict(bundle, frame, meta)


def fit_extra(x, y, valid, valid_y, meta, dictionary, texts, recipe, threads, seconds, trees=None):
    import numpy as np
    from sklearn.impute import SimpleImputer
    start = time.monotonic()
    if recipe["family"] not in {"svr", "xgboost"}:
        return supervised.fit_recipe(x, y, valid, valid_y, meta, dictionary, texts, recipe, threads, seconds, trees)
    if recipe["family"] == "svr":
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVR
        model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
            SVR(C=recipe["C"], epsilon=recipe["epsilon"], gamma=recipe["gamma"], kernel="rbf", cache_size=512)).fit(x, y)
        return {"family": "svr", "model": model}, {"selected_trees": 0, "fit_seconds": time.monotonic() - start,
            "recipe": recipe, "full_refit_complete": valid is None}
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    from xgboost import XGBClassifier, XGBRegressor
    cats = [c for c in x if dictionary.get(c, {}).get("dtype", "").lower() in {"category", "categorical", "string"}]
    nums = [c for c in x if c not in cats]
    transform = ColumnTransformer([("n", SimpleImputer(strategy="median", keep_empty_features=True), nums),
        ("c", OneHotEncoder(handle_unknown="ignore", sparse_output=True), cats)], sparse_threshold=1.).fit(x)
    matrix = transform.transform(x)
    classification = meta["task_type"] == "classification"
    metric = "auc" if meta["metric"] == "roc_auc" else "mlogloss" if classification and len(meta["class_labels"]) > 2 else "logloss" if classification else "rmse"
    params = dict(n_estimators=int(trees or recipe["trees"]), learning_rate=.05, max_depth=6, subsample=.8,
                  colsample_bytree=.8, tree_method="hist", n_jobs=threads, random_state=supervised.SEED,
                  eval_metric=metric, verbosity=0)
    if valid is not None:
        params["early_stopping_rounds"] = 80
    model = (XGBClassifier if classification else XGBRegressor)(**params)
    kwargs = {"eval_set": [(transform.transform(valid), valid_y)], "verbose": False} if valid is not None else {}
    model.fit(matrix, y, **kwargs)
    selected = int(model.best_iteration + 1) if valid is not None else int(params["n_estimators"])
    return {"family": "xgboost", "model": model, "preprocessor": transform}, {
        "selected_trees": selected, "recipe": recipe, "fit_seconds": time.monotonic() - start,
        "full_refit_complete": valid is None, "params": params}


def run_supervised(meta, train, test, x, held, dictionary, recipe, protocol):
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import GroupShuffleSplit
    y, _ = supervised.encode_labels(meta, train)
    groups = pd.util.hash_pandas_object(x, index=False).to_numpy()
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=protocol["seed"]).split(x, groups=groups))
    texts = [c for c in x if dictionary.get(c, {}).get("dtype", "").lower() == "text"]
    start, records = time.monotonic(), []
    for index, candidate in enumerate(recipe["recipes"]):
        seconds = (start + .60 * protocol["seconds"] - time.monotonic()) / (len(recipe["recipes"]) - index)
        record = {"method": candidate["name"], "completed": False}
        try:
            if seconds < 1:
                raise TimeoutError("No preregistered inner budget remains")
            bundle, report = fit_extra(x.iloc[a], y[a], x.iloc[b], y[b], meta, dictionary, texts,
                                       candidate, protocol["threads"], seconds)
            pred = predict_extra(bundle, x.iloc[b], meta)
            if not np.isfinite(pred).all():
                raise ValueError("Nonfinite inner predictions")
            score = score_values(meta, train[meta["target"]].to_numpy()[b], pred, train.iloc[a], train.iloc[b])[meta["metric"]]
            record.update(completed=True, inner_score=score, fit=report)
        except Exception as exc:
            record["error"] = type(exc).__name__ + ": " + str(exc)
        records.append(record)
    good = [r for r in records if r["completed"]]
    if not good:
        raise ValueError("No independent supervised candidate completed")
    winner = (max if meta["metric"] == "roc_auc" else min)(good, key=lambda r: r["inner_score"])
    candidate = next(c for c in recipe["recipes"] if c["name"] == winner["method"])
    seconds = start + .95 * protocol["seconds"] - time.monotonic()
    if seconds < 1:
        raise TimeoutError("No winner full-refit budget remains")
    bundle, fit = fit_extra(x, y, None, None, meta, dictionary, texts, candidate, protocol["threads"],
                           seconds, winner["fit"]["selected_trees"])
    if not fit.get("full_refit_complete"):
        raise ValueError("Incomplete final refit")
    pred = predict_extra(bundle, held, meta)
    return {winner["method"]: pred}, winner["method"], {"candidates": records, "full_refit": fit,
        "train_idx": a.tolist(), "valid_idx": b.tolist(), "inner_feature_group_overlap": 0,
        "labels_used_for_selection": "Only inner training labels", "primary_selected_using_outer": False}


def run_ranking(meta, train, test, x, held, protocol):
    import numpy as np
    import pandas as pd
    import run_external_benchmark as evaluator
    from sklearn.model_selection import GroupShuffleSplit
    from xgboost import XGBRanker
    # Reuse independently frozen v12 implementations for the first two rankers.
    methods, _, details = special.run_ranking(x, held, train, test, meta, evaluator, protocol["threads"])
    records = details["candidates"]
    q = train[meta["group_column"]].astype(str).to_numpy()
    y = train[meta["target"]].to_numpy(int)
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=protocol["seed"]).split(x, groups=q))
    def grouped(indices):
        codes, _ = pd.factorize(q[indices], sort=False)
        return indices[np.argsort(codes, kind="stable")], np.bincount(codes)
    a, ac = grouped(a)
    b, bc = grouped(b)
    all_rows, all_counts = grouped(np.arange(len(x)))
    assert a.tolist() == details["train_idx"] and b.tolist() == details["valid_idx"]
    if any(not pd.api.types.is_numeric_dtype(x[c]) for c in x):
        raise ValueError("Third independent ranker requires numeric features")
    from sklearn.impute import SimpleImputer
    transform = SimpleImputer(strategy="median", keep_empty_features=True).fit(x.iloc[a])
    parameters = dict(objective="rank:ndcg", tree_method="hist", n_estimators=1000, learning_rate=.05,
        max_depth=6, subsample=.8, colsample_bytree=.8, lambdarank_pair_method="topk",
        lambdarank_num_pair_per_sample=10, eval_metric="ndcg@10", n_jobs=protocol["threads"], random_state=protocol["seed"], verbosity=0)
    start = time.monotonic()
    model = XGBRanker(**parameters, early_stopping_rounds=80).fit(transform.transform(x.iloc[a]), y[a], group=ac,
        eval_set=[(transform.transform(x.iloc[b]), y[b])], eval_group=[bc], verbose=False)
    pred = model.predict(transform.transform(x.iloc[b]))
    score = score_values(meta, y[b], pred, train.iloc[a], train.iloc[b])["ndcg_at_10"]
    best = int(model.best_iteration + 1)
    parameters["n_estimators"] = best
    transform = SimpleImputer(strategy="median", keep_empty_features=True).fit(x)
    model = XGBRanker(**parameters).fit(transform.transform(x.iloc[all_rows]), y[all_rows], group=all_counts)
    methods["xgboost"] = model.predict(transform.transform(held))
    records.append({"method": "xgboost", "inner_ndcg_at_10": score, "full_refit_trees": best,
                    "seconds": time.monotonic() - start})
    primary = max(records, key=lambda r: r["inner_ndcg_at_10"])["method"]
    return methods, primary, details


def anomaly_scores(x, held, protocol):
    import numpy as np
    from scipy.stats import rankdata, skew
    from sklearn.covariance import LedoitWolf
    from sklearn.ensemble import IsolationForest
    from sklearn.impute import SimpleImputer
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.preprocessing import StandardScaler
    impute = SimpleImputer(strategy="median", keep_empty_features=True).fit(x)
    train = impute.transform(x)
    scale = StandardScaler().fit(train)
    train, test = scale.transform(train), scale.transform(impute.transform(held))
    methods, pct = {}, {}
    forest = IsolationForest(n_estimators=300, max_samples=256, contamination="auto",
        n_jobs=protocol["threads"], random_state=protocol["seed"]).fit(train)
    methods["isolation_forest"] = -forest.score_samples(test)
    pct["if"] = special._midpercentile(-forest.score_samples(train), methods["isolation_forest"])
    local = LocalOutlierFactor(n_neighbors=min(35, len(train) - 1), novelty=True, n_jobs=protocol["threads"]).fit(train)
    methods["lof"] = -local.score_samples(test)
    sorted_train = np.sort(train, axis=0)
    directions = np.sign(np.nan_to_num(skew(train, axis=0)))
    def ecod(values, fitting=False):
        total = np.zeros(len(values))
        for col in range(train.shape[1]):
            if fitting:
                left, right = rankdata(values[:, col], method="max"), rankdata(-values[:, col], method="max")
            else:
                left = np.searchsorted(sorted_train[:, col], values[:, col], side="right")
                right = len(train) - np.searchsorted(sorted_train[:, col], values[:, col], side="left")
            lo, hi = -np.log(np.maximum(left, 1) / len(train)), -np.log(np.maximum(right, 1) / len(train))
            directed = lo if directions[col] < 0 else hi if directions[col] > 0 else lo + hi
            total += np.maximum(np.maximum(lo, hi), directed)
        return total
    methods["ecod_inductive"] = ecod(test)
    pct["ecod"] = special._midpercentile(ecod(train, True), methods["ecod_inductive"])
    methods["ledoit_wolf_mahalanobis"] = LedoitWolf().fit(train).mahalanobis(test)
    methods["if_ecod_rank"] = .5 * pct["if"] + .5 * pct["ecod"]
    return methods, "if_ecod_rank", {"labels_used_for_fit_or_selection": False,
        "primary_fixed_before_fit": True, "calibration": "Training-reference midpercentiles",
        "training_rows": len(train), "all_declared_candidates_completed": True}


def worker(args, protocol):
    import numpy as np
    from threadpoolctl import threadpool_limits
    case = protocol["cases"][args.case]
    output = args.protocol.resolve().parent / args.case
    start = time.monotonic()
    supervised.SEED = special.SEED = protocol["seed"]
    try:
        meta, train, test, x, held, dictionary = read_case(case)
        with threadpool_limits(limits=protocol["threads"]):
            if meta["task_type"] == "ranking":
                methods, primary, details = run_ranking(meta, train, test, x, held, protocol)
            elif meta["task_type"] == "anomaly_detection":
                methods, primary, details = anomaly_scores(x, held, protocol)
            else:
                methods, primary, details = run_supervised(meta, train, test, x, held, dictionary, case["recipe"], protocol)
        for method, pred in methods.items():
            pred = np.asarray(pred)
            if len(pred) != len(test) or not np.isfinite(pred).all():
                raise ValueError("Invalid reference predictions: " + method)
        predictions = output / "predictions.npz"
        np.savez_compressed(predictions, row_ids=test[meta["id_columns"][0]].to_numpy(str), **methods)
        save(output / "prediction_freeze.json", {"completed": True, "primary_method": primary, "methods": list(methods),
            "prediction_sha256": sha(predictions), "protocol_sha256": sha(args.protocol), "outer_labels_opened": False,
            "primary_selected_using_outer": False, "fit_predict_seconds": time.monotonic() - start,
            "training_rows": len(train), "test_rows": len(test), "details": details})
    except Exception as exc:
        save(output / "worker_failure.json", {"completed": False, "error": type(exc).__name__ + ": " + str(exc),
            "outer_labels_opened": False, "seconds": time.monotonic() - start})
        raise


def run(args):
    protocol = verify(args.protocol)
    if args.case not in protocol["cases"]:
        raise ValueError("Case absent from frozen protocol")
    if args.worker:
        worker(args, protocol)
        return 0
    count = int(subprocess.check_output(["taskset", "-c", args.cpus, sys.executable, "-c", "import os;print(len(os.sched_getaffinity(0)))"], text=True))
    if count != protocol["threads"]:
        raise ValueError("CPU affinity differs from fixed thread budget")
    output = args.protocol.resolve().parent / args.case
    output.mkdir(parents=True, exist_ok=False)
    env = {k: v for k, v in os.environ.items() if not k.startswith("FRANKEN_") and not k.startswith("OPENAI_")}
    env.update({k: str(protocol["threads"]) for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]})
    start = time.monotonic()
    with (output / "worker.log").open("w") as log:
        process = subprocess.Popen(["taskset", "-c", args.cpus, sys.executable, str(Path(__file__).resolve()),
            "run", "--protocol", str(args.protocol.resolve()), "--case", args.case, "--worker"],
            env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=protocol["seconds"])
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            code = 124
    receipt = load(output / "prediction_freeze.json") if (output / "prediction_freeze.json").exists() else {}
    failure = load(output / "worker_failure.json") if (output / "worker_failure.json").exists() else {}
    passed = code == 0 and receipt.get("completed") is True
    result = {"case": args.case, "completed": True, "passed_pre_outer": passed, "returncode": code,
        "protocol_sha256": sha(args.protocol), "cpus": args.cpus, "wall_seconds": time.monotonic() - start,
        "outer_labels_opened": False, "prediction_freeze": receipt, "worker_failure": failure}
    save(output / "run_result.json", result)
    print(json.dumps({k: result[k] for k in ["case", "passed_pre_outer", "returncode", "wall_seconds"]}))
    return 0 if passed else 1


def evaluate(args):
    import numpy as np
    protocol = verify(args.protocol)
    root = args.protocol.resolve().parent
    if (root / "comparison.json").exists():
        raise FileExistsError("Outer evaluation is immutable")
    # Bind after both freezes, avoiding a circular protocol hash dependency:
    # the agent protocol seals this reference protocol and implementation;
    # this evaluator verifies that seal before reading either label array.
    import run_v15_llm_benchmark as benchmark
    agent_protocol = benchmark.verify_protocol(args.agent_protocol)
    if (agent_protocol["reference_protocol_sha256"] != sha(args.protocol)
            or set(agent_protocol["cases"]) != set(protocol["cases"])
            or agent_protocol["archive_sha256"] != protocol["archive_sha256"]):
        raise ValueError("Agent protocol does not seal this reference evaluation")
    benchmark.completed_agent_runs(args.agent_protocol, agent_protocol)
    runs = {name: load(root / name / "run_result.json") for name in protocol["cases"]}
    if any(r.get("completed") is not True or r.get("case") != name
           or r.get("protocol_sha256") != sha(args.protocol) for name, r in runs.items()):
        raise ValueError("Every declared case must finish before opening outer labels")
    # Verify every reference prediction before opening labels for the first
    # case, rather than discovering a later broken receipt after earlier scores.
    for name, result in runs.items():
        if result.get("passed_pre_outer"):
            receipt = result.get("prediction_freeze", {})
            predictions = root / name / "predictions.npz"
            if (receipt.get("completed") is not True or receipt.get("protocol_sha256") != sha(args.protocol)
                    or not predictions.is_file() or sha(predictions) != receipt.get("prediction_sha256")):
                raise ValueError("Reference prediction missing or changed after completion: " + name)
    results = []
    for name, case in protocol["cases"].items():
        record = {"case": name, "passed": False, "outer_metrics": {}, "primary_selected_using_outer": False,
                  "run_result": runs[name], "all_predeclared_methods": {}}
        if runs[name]["passed_pre_outer"]:
            receipt = runs[name]["prediction_freeze"]
            path = root / name / "predictions.npz"
            if sha(path) != receipt["prediction_sha256"]:
                raise ValueError("Predictions changed after freeze")
            meta, train, test, *_ = read_case(case)
            with np.load(path, allow_pickle=False) as values:
                ids = values["row_ids"].astype(str)
                methods = {method: values[method] for method in receipt["methods"]}
            with np.load(case["evaluator_path"], allow_pickle=False) as labels:
                truth, expected = labels["y_true"], labels["row_ids"].astype(str)
            if not np.array_equal(ids, expected) or not np.array_equal(ids, test[meta["id_columns"][0]].to_numpy(str)):
                raise ValueError("Row identity contract failed")
            scores = {method: score_values(meta, truth, pred, train, test) for method, pred in methods.items()}
            record.update(passed=True, primary_method=receipt["primary_method"],
                outer_metrics=scores[receipt["primary_method"]], all_predeclared_methods=scores,
                holdout_labels_loaded_after_all_fit_and_predict=True)
        save(root / name / "result.json", record)
        results.append(record)
    save(root / "comparison.json", {"protocol_sha256": sha(args.protocol), "passed": all(r["passed"] for r in results),
        "cases": results, "not_sota_claim": True, "limitations": protocol["limitations"]})
    print(json.dumps({"cases": len(results), "passed": all(r["passed"] for r in results)}))
    return 0 if all(r["passed"] for r in results) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("freeze")
    p.add_argument("--case", type=Path, action="append", required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261024)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seconds", type=int, default=1200)
    p = commands.add_parser("run")
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--cpus", default="0-3")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p = commands.add_parser("evaluate")
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--agent-protocol", type=Path, required=True,
                   help="Sealed three-mode agent protocol; all agent and reference runs must finish first")
    args = parser.parse_args()
    return {"freeze": freeze, "run": run, "evaluate": evaluate}[args.command](args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
