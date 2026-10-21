#!/usr/bin/env python3
"""Fixed CatBoost reference, independent of release models and outer labels.

One inner split chooses only the tree count; all hyperparameters are fixed.
After a full-data refit and worker exit, the parent loads evaluator targets.
This is a fixed strong baseline, not a SOTA result or an agent replacement.
"""
from __future__ import annotations
import argparse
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


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str) + "\n")


class Deadline:
    def __init__(self, deadline):
        self.deadline = deadline
        self.reached = False

    def after_iteration(self, info):
        self.reached = time.monotonic() >= self.deadline
        return not self.reached


def load_frames(case):
    import pandas as pd
    meta = json.loads((case / "metadata.json").read_text())
    ids = meta["id_columns"]
    train = pd.read_csv(case / "data/train.csv", dtype={c: str for c in ids})
    test = pd.read_csv(case / "data/test.csv", dtype={c: str for c in ids})
    dictionary = pd.read_csv(case / "data/data_dictionary.csv", dtype=str, keep_default_na=False)
    dictionary = {str(r["feature"]): r for r in dictionary.to_dict("records")}
    columns = [c for c in train if c != meta["target"] and c not in ids]
    if meta["target"] in test:
        raise ValueError("Outer target must not be present in test features")
    return meta, train, test, dictionary, train[columns].copy(), test[columns].copy()


def inner_split(X, labels, meta, dictionary, seed=2026):
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split
    groups = pd.util.hash_pandas_object(X, index=False).to_numpy(dtype=np.uint64)
    if meta.get("split", {}).get("kind", "").startswith("chronological"):
        time_columns = [c for c in X if dictionary.get(c, {}).get("role") == "time"]
        if len(time_columns) != 1:
            raise ValueError("Chronological reference requires one declared time column")
        column = time_columns[0]
        times = pd.to_datetime(X[column], utc=True, errors="raise")
        threshold = times.sort_values().iloc[int(.8 * len(X))]
        valid = np.flatnonzero((times >= threshold).to_numpy())
        train = np.flatnonzero((times < threshold).to_numpy())
        kind = "chronological_last_20_percent"
        detail = {"time_column": column, "train_time_max": str(times.iloc[train].max()),
                  "validation_time_min": str(times.iloc[valid].min())}
    else:
        table = pd.DataFrame({"group": groups, "label": labels}).groupby("group", sort=True).label.first()
        strata = table.to_numpy() if meta["task_type"] == "classification" else None
        train_groups, valid_groups = train_test_split(table.index.to_numpy(), test_size=.2,
                                                      stratify=strata, random_state=seed)
        train, valid = np.flatnonzero(np.isin(groups, train_groups)), np.flatnonzero(np.isin(groups, valid_groups))
        kind = "feature_group_stratified_80_20" if strata is not None else "feature_group_random_80_20"
        detail = {"group_label_rule": "First training label per exact feature group, used only for stratification; conflicting labels remain unchanged"}
    if not len(train) or not len(valid) or len(np.intersect1d(groups[train], groups[valid])):
        raise ValueError("Invalid or overlapping inner split")
    return train, valid, {"kind": kind, "seed": seed, "training_rows": len(train), "validation_rows": len(valid),
                          "exact_feature_group_overlap": 0, "outer_labels_used": False, **detail}


def prepare_features(train, test, dictionary):
    """Stateless type conversion; CatBoost learns categorical encodings itself."""
    import numpy as np
    import pandas as pd
    train, test = train.copy(), test.copy()
    categorical, converted_time = [], []
    for column in train:
        dtype = dictionary.get(column, {}).get("dtype", "").lower()
        if dtype in {"datetime", "timestamp", "date"}:
            for frame in (train, test):
                dates = pd.to_datetime(frame[column], utc=True, errors="coerce")
                values = dates.astype("int64").to_numpy(dtype=float) / (86400. * 1e9)
                values[dates.isna().to_numpy()] = np.nan
                frame[column] = values
            converted_time.append(column)
        elif dtype in {"category", "categorical", "string", "text"} or not pd.api.types.is_numeric_dtype(train[column]):
            categorical.append(column)
            for frame in (train, test):
                frame[column] = frame[column].astype("string").fillna("__REFERENCE_MISSING__").astype(str)
        else:
            for frame in (train, test):
                frame[column] = pd.to_numeric(frame[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return train, test, categorical, {"categorical_columns": categorical,
                                      "datetime_columns_to_epoch_days": converted_time,
                                      "missing_categories": "__REFERENCE_MISSING__", "numeric_missing": "CatBoost native NaN",
                                      "feature_engineering": "None beyond declared type conversion; no release FeatureBuilder used"}


def fit_worker(args):
    import numpy as np
    import pandas as pd
    from catboost import CatBoostClassifier, CatBoostRegressor
    from threadpoolctl import threadpool_limits
    started = time.monotonic()
    case, output = args.case.resolve(), args.output.resolve()
    meta, train_frame, test_frame, dictionary, X, T = load_frames(case)
    raw_y = train_frame[meta["target"]].to_numpy()
    classification = meta["task_type"] == "classification"
    if classification:
        classes = [str(c) for c in meta["class_labels"]]
        if meta["metric"] == "roc_auc":
            positive = str(meta["positive_class"])
            classes = [c for c in classes if c != positive] + [positive]
        mapping = {label: i for i, label in enumerate(classes)}
        y = np.array([mapping[str(label)] for label in raw_y], dtype=int)
        objective = "Logloss" if len(classes) == 2 else "MultiClass"
        metric = "AUC" if meta["metric"] == "roc_auc" else objective
        target_transform = "none; original labels encoded using declared class vocabulary"
    else:
        classes = []
        y = np.asarray(raw_y, dtype=float)
        if meta["metric"] == "rmsle":
            if (y < 0).any(): raise ValueError("RMSLE requires nonnegative training labels")
            y = np.log1p(y)
            target_transform = "fit log1p(target); predict max(0,expm1(model_prediction)); evaluator receives original target scale"
        else:
            target_transform = "none; supplied target scale retained (Ames log_sale_price is already transformed by the case)"
        objective, metric = "RMSE", "RMSE"
    inner_train, inner_valid, split = inner_split(X, y, meta, dictionary)
    X, T, cats, feature_info = prepare_features(X, T, dictionary)
    params = dict(iterations=1000, learning_rate=.05, depth=6, l2_leaf_reg=3., random_seed=2026,
                  thread_count=args.threads, loss_function=objective, eval_metric=metric,
                  task_type="CPU", allow_writing_files=False, verbose=False)
    model_type = CatBoostClassifier if classification else CatBoostRegressor
    inner_deadline = Deadline(started + args.seconds * .45)
    with threadpool_limits(limits=args.threads):
        initial = model_type(**params)
        initial.fit(X.iloc[inner_train], y[inner_train], cat_features=cats,
                    eval_set=(X.iloc[inner_valid], y[inner_valid]), early_stopping_rounds=80,
                    use_best_model=True, callbacks=[inner_deadline])
        selected = int(initial.tree_count_)
        if selected <= 0:
            raise RuntimeError("Inner fit did not select any trees")
        inner_seconds = time.monotonic() - started
        print(json.dumps({"phase": "inner_complete", "case": case.name, "selected_trees": selected,
                          "seconds": inner_seconds}), flush=True)
        full_params = {**params, "iterations": selected}
        full = model_type(**full_params)
        full_deadline = Deadline(started + args.seconds * .95)
        full.fit(X, y, cat_features=cats, callbacks=[full_deadline])
        if int(full.tree_count_) != selected:
            raise TimeoutError("Full refit did not finish the previously selected tree count")
        if classification:
            probabilities = full.predict_proba(T)
            order = [int(c) for c in full.classes_]
            aligned = np.zeros((len(T), len(classes)))
            aligned[:, order] = probabilities
            if meta["metric"] == "roc_auc":
                prediction = aligned[:, classes.index(str(meta["positive_class"]))]
            else:
                prediction = aligned[:, [classes.index(str(c)) for c in meta["class_labels"]]]
        else:
            prediction = full.predict(T)
            if meta["metric"] == "rmsle": prediction = np.maximum(0., np.expm1(prediction))
    np.savez_compressed(output / "predictions.npz", prediction=prediction)
    full.save_model(str(output / "model.cbm"))
    training = {"method": "fixed_strong_catboost_baseline", "not_sota_claim": True,
                "params": params, "full_refit_params": full_params, "early_stopping_rounds": 80,
                "target_transform": target_transform, "features": feature_info, "inner_split": split,
                "best_iteration_trees": selected, "full_refit_trees": int(full.tree_count_),
                "inner_seconds": inner_seconds, "training_and_prediction_seconds": time.monotonic() - started,
                "inner_deadline_reached": inner_deadline.reached, "full_deadline_reached": full_deadline.reached,
                "actual_training_rows": len(X), "actual_test_rows": len(T), "classes": classes,
                "full_refit_complete": True, "outer_labels_loaded": False,
                "hyperparameter_search": False, "release_model_imports": False}
    save(output / "training.json", training)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "experiments/external_benchmark_20261021/references")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cpus", default="12-15")
    parser.add_argument("--seconds", type=int, default=600)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.threads < 1 or args.threads > 8 or args.seconds < 10:
        raise ValueError("Reference budget must be >=10 seconds and threads in1..8")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = str(args.threads)
    if args.worker:
        return fit_worker(args)
    case = args.case.resolve()
    meta = json.loads((case / "metadata.json").read_text())
    if meta["task_type"] not in {"classification", "regression"}:
        raise ValueError("This reference is supervised only")
    output = args.output_root.resolve() / case.name
    output.mkdir(parents=True, exist_ok=False)
    protocol = {"case": case.name, "method": "fixed_strong_catboost_baseline", "not_sota_claim": True,
                "metadata": meta, "seed": 2026, "threads": args.threads, "cpus": args.cpus,
                "hard_timeout_seconds": args.seconds, "reference_runner_sha256": digest(__file__),
                "input_sha256": {str(p.relative_to(case)): digest(p) for p in sorted(case.rglob("*")) if p.is_file()},
                "selection": "Fixed hyperparameters; one training-only inner split selects tree count; full refit before outer evaluation",
                "outer_labels_read_before_fit": False, "no_tuning_after_outer_evaluation": True}
    save(output / "protocol.json", protocol)
    started = time.monotonic()
    command = ["taskset", "-c", args.cpus, sys.executable, str(Path(__file__).resolve()), "--worker",
               "--case", str(case), "--output", str(output), "--threads", str(args.threads), "--seconds", str(args.seconds)]
    with (output / "launch.log").open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=args.seconds)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try: process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL); process.wait()
            code = 124
    result = {"case": case.name, "method": "fixed_strong_catboost_baseline", "not_sota_claim": True,
              "returncode": code, "wall_seconds": time.monotonic() - started, "outer_metrics": {},
              "passed": False, "protocol": protocol}
    if code == 0:
        import numpy as np
        import pandas as pd
        from run_external_benchmark import score_values
        training = json.loads((output / "training.json").read_text())
        meta, train, test, _, _, _ = load_frames(case)
        with np.load(output / "predictions.npz", allow_pickle=False) as data:
            prediction = data["prediction"]
        # The worker has finished all fitting/refitting/prediction before this read.
        with np.load(case.parent.parent / "evaluator" / f"{case.name}.npz", allow_pickle=False) as labels:
            truth, expected_ids = labels["y_true"], labels["row_ids"].astype(str)
        if not np.array_equal(test[meta["id_columns"][0]].astype(str).to_numpy(), expected_ids):
            raise ValueError("Evaluator identifiers do not match reference test order")
        result.update(outer_metrics=score_values(meta, truth, prediction, train, test), training=training,
                      passed=True, outer_labels_loaded_after_worker_exit=True)
        submission = test[meta["id_columns"]].copy()
        outputs = [str(c) for c in meta["class_labels"]] if meta["metric"] == "log_loss" else [meta["target"]]
        for index, column in enumerate(outputs):
            submission[column] = prediction[:, index] if prediction.ndim == 2 else prediction
        submission.to_csv(output / "submission.csv", index=False)
    else:
        result["error"] = (output / "launch.log").read_text()[-3000:]
    result["wall_seconds"] = time.monotonic() - started
    save(output / "result.json", result)
    print(json.dumps({key: result[key] for key in ("case", "passed", "returncode", "wall_seconds", "outer_metrics")}), flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise
