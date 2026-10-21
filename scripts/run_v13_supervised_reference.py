#!/usr/bin/env python3
"""Preregistered independent reference with mixed text and structured predictors.

No release/src imports, pretrained weights, outer-label selection or automatic
reruns. Numeric: two LightGBM, two CatBoost, one ExtraTrees recipe. Text: three
sparse linear recipes. A single training-only split chooses one winner.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
SEED = 2026
NUMERIC = [
    {"name": "lightgbm_31", "family": "lightgbm", "trees": 1000, "num_leaves": 31},
    {"name": "catboost_6", "family": "catboost", "trees": 1000, "depth": 6},
    {"name": "extra_trees", "family": "extra_trees", "trees": 400},
    {"name": "lightgbm_63", "family": "lightgbm", "trees": 1000, "num_leaves": 63},
    {"name": "catboost_8", "family": "catboost", "trees": 1000, "depth": 8},
]
TEXT = [
    {"name": "word_linear", "family": "text", "char": False, "nb_ratio": False, "C": 4.},
    {"name": "word_char_linear", "family": "text", "char": True, "nb_ratio": False, "C": 4.},
    {"name": "word_nb_svm", "family": "text", "char": False, "nb_ratio": True, "C": 4.},
]
PREREGISTRATION = {
    "method": "fixed_diverse_mixed_text_inner_selected_reference_v13", "not_sota_claim": True,
    "numeric_recipes": NUMERIC, "text_recipes": TEXT, "seed": SEED,
    "default_seconds": 600, "default_threads": 2,
    "numeric_defaults": {"boosting_learning_rate": .05, "early_stopping_rounds": 80,
                         "catboost_l2_leaf_reg": 3., "lightgbm_min_child_samples": 20,
                         "extra_trees_min_samples_leaf": 1, "extra_trees_max_features": 1.},
    "text_defaults": {"word_ngram_range": [1, 2], "char_analyzer": "char_wb", "char_ngram_range": [3, 5],
                      "max_features_each": 30000, "min_df": 2, "sublinear_tf": True,
                      "logistic_solver": "liblinear", "logistic_max_iter": 1000,
                      "numeric": "training median imputation with missing indicators followed by training standard deviation scaling; no centering",
                      "categorical": "training-fitted sparse one-hot; unseen categories ignored",
                      "representation": "Sparse horizontal concatenation of TF-IDF text, imputed/scaled numeric, and categorical one-hot features",
                      "nb_ratio": "log of add-one normalized TEXT feature sums for positive versus negative inner-training rows; numeric/category features are not rescaled by NB"},
    "split": "One exact-feature-group random80/20 split of supplied training rows, seed2026; no seed retries",
    "selection": "Single winner by original inner metric; exact ties use preregistered recipe order; no outer score read",
    "preprocessing": "Fit categorical vocabularies, numeric imputers, one-hot encoders and text vocabularies on inner training only; rebuild on all training rows for final fit",
    "time_allocation": "55% total for inner trials, equal shares of remaining inner budget; remaining time less5% output reserve for one full refit; hard per-process timeouts",
    "failure_policy": "Record failed or time-limited candidates. A partial final refit is a failure; do not read outer labels or fall back to another model after final failure.",
    "outer_evaluation": "Only after full-refit worker exit, prediction schema/hash/finite checks and serialization prediction consistency",
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str) + "\n")


def read_case(case):
    import pandas as pd
    meta = json.loads((case / "metadata.json").read_text())
    if meta["task_type"] not in {"classification", "regression"} or meta["metric"] not in {"rmse", "roc_auc", "log_loss"}:
        raise ValueError("Unsupported supervised reference contract")
    train = pd.read_csv(case / "data/train.csv", dtype={c: str for c in meta["id_columns"]})
    test = pd.read_csv(case / "data/test.csv", dtype={c: str for c in meta["id_columns"]})
    if meta["target"] in test:
        raise ValueError("Outer labels present in test inputs")
    dictionary = pd.read_csv(case / "data/data_dictionary.csv", dtype=str, keep_default_na=False)
    dictionary = {r["feature"]: r for r in dictionary.to_dict("records")}
    cols = [c for c in train if c not in set(meta["id_columns"] + [meta["target"]])]
    text = [c for c in cols if dictionary.get(c, {}).get("dtype", "").lower() == "text"]
    return meta, train, test, dictionary, cols, text


def encode_labels(meta, train):
    import numpy as np
    raw = train[meta["target"]].to_numpy()
    if meta["task_type"] == "regression":
        return raw.astype(float), []
    classes = [str(c) for c in meta["class_labels"]]
    mapping = {c: i for i, c in enumerate(classes)}
    return np.asarray([mapping[str(x)] for x in raw], dtype=int), classes


def cat_data(X, cats, levels=None):
    import numpy as np
    import pandas as pd
    result = X.copy()
    for c in result:
        if c in cats:
            value = result[c].astype("string").fillna("__REFERENCE_MISSING__").astype(str)
            result[c] = pd.Categorical(value, categories=levels[c]) if levels is not None else value
        else:
            result[c] = pd.to_numeric(result[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return result


def text_data(X, text_columns):
    result = X[text_columns].fillna("").astype(str)
    if len(text_columns) == 1:
        return result[text_columns[0]].to_numpy()
    return result.apply(lambda row: " \n ".join(f"{c} {row[c]}" for c in text_columns), axis=1).to_numpy()


class MixedTextFeatures:
    """Independent sparse training-only preprocessing, without agent imports."""

    def __init__(self, text_columns, dictionary, character=False):
        self.text_columns = list(text_columns)
        self.dictionary = dictionary
        self.character = bool(character)

    def fit(self, X):
        import numpy as np
        import pandas as pd
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import FeatureUnion, Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
        if not self.text_columns or any(c not in X for c in self.text_columns):
            raise ValueError("Mixed sparse reference requires declared text predictors")
        other = [c for c in X if c not in self.text_columns]
        self.cats = [c for c in other if self.dictionary.get(c, {}).get("dtype", "").lower()
                     in {"category", "categorical", "string"} or not pd.api.types.is_numeric_dtype(X[c])]
        self.nums = [c for c in other if c not in self.cats]
        common = dict(max_features=30000, min_df=2, sublinear_tf=True, dtype=np.float64)
        parts = [("word", TfidfVectorizer(ngram_range=(1, 2), **common))]
        if self.character:
            parts.append(("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), **common)))
        self.text = FeatureUnion(parts, n_jobs=1).fit(text_data(X, self.text_columns))
        self.text_width = self.text.transform(text_data(X.iloc[:1], self.text_columns)).shape[1]
        self.numeric = None
        self.category = None
        if self.nums:
            self.numeric = Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True,
                                                               keep_empty_features=True)),
                                     ("scaler", StandardScaler(with_mean=False))])
            self.numeric.fit(cat_data(X[self.nums], []))
        if self.cats:
            self.category = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float64)
            self.category.fit(cat_data(X[self.cats], self.cats))
        self.training_rows = len(X)
        return self

    def transform(self, X):
        from scipy import sparse
        parts = [self.text.transform(text_data(X, self.text_columns))]
        if self.numeric is not None:
            parts.append(sparse.csr_matrix(self.numeric.transform(cat_data(X[self.nums], []))))
        if self.category is not None:
            parts.append(self.category.transform(cat_data(X[self.cats], self.cats)))
        return sparse.hstack(parts, format="csr")

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def apply_text_ratio(matrix, ratio, text_width):
    """NB weights apply to nonnegative text frequencies, never numeric values."""
    if ratio is None:
        return matrix
    from scipy import sparse
    return sparse.hstack([matrix[:, :text_width].multiply(ratio), matrix[:, text_width:]], format="csr")


class CatDeadline:
    def __init__(self, deadline):
        self.deadline = deadline
        self.reached = False

    def after_iteration(self, info):
        self.reached = time.monotonic() >= self.deadline
        return not self.reached


class LgbDeadline:
    order = 25
    before_iteration = False

    def __init__(self, deadline):
        self.deadline = deadline
        self.reached = False
        self.best = None

    def __call__(self, env):
        import lightgbm as lgb
        values = list(env.evaluation_result_list)
        score, higher = float(values[0][2]), bool(values[0][3])
        if self.best is None or ((score > self.best[0]) if higher else (score < self.best[0])):
            self.best = (score, env.iteration, values)
        if time.monotonic() >= self.deadline:
            self.reached = True
            raise lgb.callback.EarlyStopException(self.best[1], self.best[2])


def predict(bundle, X, meta):
    import numpy as np
    family = bundle["family"]
    if family in {"lightgbm", "catboost"}:
        matrix = cat_data(X, bundle["cats"], bundle.get("levels"))
    elif family == "text":
        matrix = bundle["preprocessor"].transform(X)
        matrix = apply_text_ratio(matrix, bundle.get("ratio"), bundle["preprocessor"].text_width)
    else:
        matrix = bundle["preprocessor"].transform(cat_data(X, bundle["cats"]))
    model = bundle["model"]
    if meta["task_type"] == "regression":
        return np.asarray(model.predict(matrix)).reshape(-1)
    probabilities = model.predict_proba(matrix)
    aligned = np.zeros((len(X), len(bundle["classes"])), dtype=float)
    aligned[:, np.asarray(model.classes_, dtype=int)] = probabilities
    if meta["metric"] == "roc_auc":
        return aligned[:, bundle["classes"].index(str(meta["positive_class"]))]
    return aligned


def fit_recipe(X, y, V, vy, meta, dictionary, text_columns, recipe, threads, seconds, trees=None):
    import numpy as np
    import pandas as pd
    started = time.monotonic()
    classification = meta["task_type"] == "classification"
    classes = [str(c) for c in meta.get("class_labels", [])] if classification else []
    cats = [c for c in X if dictionary.get(c, {}).get("dtype", "").lower() in {"category", "categorical", "string"}
            or not pd.api.types.is_numeric_dtype(X[c])]
    family = recipe["family"]
    bundle = {"family": family, "classes": classes, "cats": cats}
    selected = int(trees if trees is not None else recipe.get("trees", 0))
    callback = None
    params = {}
    if family == "catboost":
        from catboost import CatBoostClassifier, CatBoostRegressor
        objective = "Logloss" if len(classes) == 2 else "MultiClass" if classification else "RMSE"
        params = dict(iterations=selected, learning_rate=.05, depth=recipe["depth"], l2_leaf_reg=3.,
                      loss_function=objective, eval_metric="AUC" if meta["metric"] == "roc_auc" else objective,
                      random_seed=SEED, thread_count=threads, allow_writing_files=False, verbose=False)
        model = (CatBoostClassifier if classification else CatBoostRegressor)(**params)
        callback = CatDeadline(started + seconds * .9)
        kwargs = dict(cat_features=cats, callbacks=[callback])
        if V is not None:
            kwargs.update(eval_set=(cat_data(V, cats), vy), early_stopping_rounds=80, use_best_model=True)
        model.fit(cat_data(X, cats), y, **kwargs)
        if V is None and model.tree_count_ != selected:
            raise TimeoutError("Incomplete CatBoost final refit")
        selected = int(model.tree_count_)
    elif family == "lightgbm":
        import lightgbm as lgb
        levels = {c: sorted(X[c].astype("string").fillna("__REFERENCE_MISSING__").astype(str).unique()) for c in cats}
        bundle["levels"] = levels
        metric = "auc" if meta["metric"] == "roc_auc" else "multi_logloss" if len(classes) > 2 else "binary_logloss" if classification else "rmse"
        params = dict(n_estimators=selected, learning_rate=.05, num_leaves=recipe["num_leaves"],
                      min_child_samples=20, random_state=SEED, n_jobs=threads, verbosity=-1, metric=metric)
        model = (lgb.LGBMClassifier if classification else lgb.LGBMRegressor)(**params)
        kwargs = {}
        if V is not None:
            callback = LgbDeadline(started + seconds * .9)
            kwargs = dict(eval_set=[(cat_data(V, cats, levels), vy)], eval_metric=metric,
                          callbacks=[lgb.early_stopping(80, first_metric_only=True, verbose=False), callback])
        model.fit(cat_data(X, cats, levels), y, **kwargs)
        if V is not None:
            selected = int(model.best_iteration_ or selected)
    elif family == "extra_trees":
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import OneHotEncoder
        nums = [c for c in X if c not in cats]
        transformer = ColumnTransformer([("numeric", SimpleImputer(strategy="median", add_indicator=True), nums),
                                         ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32), cats)], sparse_threshold=0)
        matrix = transformer.fit_transform(cat_data(X, cats))
        params = dict(n_estimators=selected, max_features=1., min_samples_leaf=1, random_state=SEED, n_jobs=threads)
        model = (ExtraTreesClassifier if classification else ExtraTreesRegressor)(**params)
        model.fit(matrix, y)
        bundle["preprocessor"] = transformer
    elif family == "text":
        from sklearn.linear_model import LogisticRegression
        if len(classes) != 2:
            raise ValueError("Preregistered sparse text reference requires binary classification")
        transformer = MixedTextFeatures(text_columns, dictionary, recipe["char"])
        matrix = transformer.fit_transform(X)
        ratio = None
        if recipe["nb_ratio"]:
            text_matrix = matrix[:, :transformer.text_width]
            pos = np.asarray(text_matrix[y == 1].sum(axis=0)).reshape(-1) + 1.
            neg = np.asarray(text_matrix[y == 0].sum(axis=0)).reshape(-1) + 1.
            ratio = np.log(pos / pos.sum()) - np.log(neg / neg.sum())
            matrix = apply_text_ratio(matrix, ratio, transformer.text_width)
        params = dict(C=recipe["C"], solver="liblinear", max_iter=1000, random_state=SEED)
        model = LogisticRegression(**params).fit(matrix, y)
        bundle.update(preprocessor=transformer, text_columns=text_columns, ratio=ratio)
    else:
        raise ValueError(family)
    bundle["model"] = model
    return bundle, {"recipe": recipe, "params": params, "selected_trees": selected,
                    "fit_seconds": time.monotonic() - started, "deadline_reached": bool(callback and callback.reached),
                    "full_refit_complete": V is None, "outer_labels_loaded": False, "release_model_imports": False}


def worker(args):
    import numpy as np
    from threadpoolctl import threadpool_limits
    from run_external_benchmark import score_values
    meta, train, test, dictionary, cols, texts = read_case(args.case)
    y, classes = encode_labels(meta, train)
    recipe = next(r for r in NUMERIC + TEXT if r["name"] == args.recipe)
    output = args.output
    if args.stage == "inner":
        with np.load(args.split_file, allow_pickle=False) as split:
            a, b = split["train"], split["valid"]
        if classes and (len(np.unique(y[a])) != len(classes) or len(np.unique(y[b])) != len(classes)):
            raise ValueError("A class is absent from the fixed inner split; no retry allowed")
        X, V = train[cols].iloc[a], train[cols].iloc[b]
        with threadpool_limits(limits=args.threads):
            bundle, report = fit_recipe(X, y[a], V, y[b], meta, dictionary, texts, recipe, args.threads, args.seconds)
            prediction = predict(bundle, V, meta)
        if not np.isfinite(prediction).all():
            raise ValueError("Nonfinite validation predictions")
        scores = score_values(meta, train[meta["target"]].to_numpy()[b], prediction, train.iloc[a], train.iloc[b])
        report.update(inner_metric=meta["metric"], inner_score=scores[meta["metric"]], complete=True)
        save(output / "fit.json", report)
    else:
        with threadpool_limits(limits=args.threads):
            bundle, report = fit_recipe(train[cols], y, None, None, meta, dictionary, texts, recipe, args.threads, args.seconds, args.trees)
            prediction = predict(bundle, test[cols], meta)
            with (output / "model.pkl").open("wb") as file:
                pickle.dump(bundle, file, protocol=pickle.HIGHEST_PROTOCOL)
            with (output / "model.pkl").open("rb") as file:
                reloaded = pickle.load(file)
            replay = predict(reloaded, test[cols], meta)
        if not np.isfinite(prediction).all() or not np.allclose(prediction, replay, rtol=0, atol=1e-12):
            raise ValueError("Full-refit prediction/serialization check failed")
        np.savez_compressed(output / "predictions.npz", prediction=prediction)
        report.update(serialization_prediction_consistent=True, complete=True, actual_training_rows=len(train), actual_test_rows=len(test))
        save(output / "fit.json", report)
    return 0


def launch(args, output, stage, recipe, seconds, split_file=None, trees=None):
    output.mkdir()
    command = ["taskset", "-c", args.cpus, sys.executable, str(Path(__file__).resolve()), "--stage", stage,
               "--recipe", recipe["name"], "--case", str(args.case.resolve()), "--output", str(output),
               "--seconds", str(seconds), "--threads", str(args.threads)]
    if split_file:
        command += ["--split-file", str(split_file)]
    if trees is not None:
        command += ["--trees", str(trees)]
    started = time.monotonic()
    with (output / "launch.log").open("w") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = proc.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            code = 124
    result = {"recipe": recipe["name"], "returncode": code, "wall_seconds": time.monotonic() - started,
              "budget_seconds": seconds, "completed": code == 0 and (output / "fit.json").is_file()}
    if result["completed"]:
        result["fit"] = json.loads((output / "fit.json").read_text())
    else:
        result["error"] = (output / "launch.log").read_text()[-2000:]
    save(output / "status.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path)
    parser.add_argument("--output-root", "--outputroot", dest="output_root", type=Path, default=ROOT / "experiments/v13_llm/references")
    parser.add_argument("--seconds", type=float, default=600)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--cpus", default="4-5")
    parser.add_argument("--describe", action="store_true", help="Print preregistered design without loading data or fitting")
    parser.add_argument("--stage", choices=["inner", "full"], help=argparse.SUPPRESS)
    parser.add_argument("--recipe", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--split-file", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--trees", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.describe:
        print(json.dumps(PREREGISTRATION, indent=2))
        return 0
    if args.case is None or args.threads < 1 or args.seconds < 1:
        raise ValueError("A case, positive seconds and positive thread count are required")
    for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        os.environ[key] = str(args.threads)
    if args.stage:
        return worker(args)
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import GroupShuffleSplit
    meta, train, test, dictionary, cols, texts = read_case(args.case)
    recipes = TEXT if texts else NUMERIC
    output = args.output_root.resolve() / args.case.name
    output.mkdir(parents=True, exist_ok=False)
    groups = pd.util.hash_pandas_object(train[cols], index=False).to_numpy(dtype=np.uint64)
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED).split(train, groups=groups))
    if np.intersect1d(groups[a], groups[b]).size:
        raise ValueError("Inner groups overlap")
    split_file = output / "inner_split.npz"
    np.savez_compressed(split_file, train=a, valid=b)
    hashes = {str(p.relative_to(args.case)): digest(p) for p in sorted(args.case.rglob("*")) if p.is_file()}
    protocol = {**PREREGISTRATION, "case": args.case.name, "metadata": meta, "recipes": recipes,
                "input_sha256": hashes, "reference_runner_sha256": digest(__file__),
                "scorer_sha256": digest(ROOT / "scripts/run_external_benchmark.py"),
                "inner_split_sha256": digest(split_file), "inner_rows": {"train": len(a), "valid": len(b)},
                "inner_feature_group_overlap": 0, "hard_total_seconds": args.seconds,
                "threads": args.threads, "cpus": args.cpus, "outer_labels_read_before_fit": False}
    save(output / "protocol.json", protocol)
    started = time.monotonic()
    trials = []
    for index, recipe in enumerate(recipes):
        budget = (started + .55 * args.seconds - time.monotonic()) / (len(recipes) - index)
        if budget < 2:
            trials.append({"recipe": recipe["name"], "completed": False, "error": "No inner budget remains"})
            continue
        trials.append(launch(args, output / recipe["name"], "inner", recipe, budget, split_file))
    good = [trial for trial in trials if trial.get("completed") and np.isfinite(trial["fit"]["inner_score"])]
    result = {"case": args.case.name, "method": PREREGISTRATION["method"], "not_sota_claim": True,
              "passed": False, "trials": trials, "protocol": protocol, "outer_metrics": {},
              "outer_labels_loaded_after_worker_exit": False, "release_model_imports": False}
    if good:
        winner = (max if meta["metric"] == "roc_auc" else min)(good, key=lambda t: t["fit"]["inner_score"])
        recipe = next(r for r in recipes if r["name"] == winner["recipe"])
        result["winner"] = winner["recipe"]
        budget = started + .95 * args.seconds - time.monotonic()
        if budget > 2:
            full = launch(args, output / "full", "full", recipe, budget, trees=winner["fit"]["selected_trees"])
            result.update(full=full, returncode=full["returncode"])
            unchanged = all(digest(args.case / p) == value for p, value in hashes.items())
            result["input_hashes_unchanged"] = unchanged
            if full.get("completed") and full["fit"].get("full_refit_complete") and unchanged:
                with np.load(output / "full/predictions.npz", allow_pickle=False) as values:
                    prediction = values["prediction"]
                if not np.isfinite(prediction).all():
                    raise ValueError("Nonfinite completed predictions")
                sample = pd.read_csv(args.case / "data/sample_submission.csv", dtype={c: str for c in meta["id_columns"]})
                submission = test[meta["id_columns"]].copy()
                outputs = [c for c in sample if c not in meta["id_columns"]]
                for index, c in enumerate(outputs):
                    submission[c] = prediction[:, index] if prediction.ndim == 2 else prediction
                if submission.shape != sample.shape or submission.columns.tolist() != sample.columns.tolist():
                    raise ValueError("Completed prediction schema mismatch")
                submission.to_csv(output / "submission.csv", index=False)
                # First and only access to outer labels, after completed full fit.
                with np.load(args.case.parent / "../evaluator" / f"{args.case.name}.npz", allow_pickle=False) as data:
                    truth, expected_ids = data["y_true"], data["row_ids"].astype(str)
                if not np.array_equal(test[meta["id_columns"][0]].astype(str), expected_ids):
                    raise ValueError("Evaluator row IDs differ")
                from run_external_benchmark import score_values
                result.update(outer_metrics=score_values(meta, truth, prediction, train, test), passed=True,
                              outer_labels_loaded_after_worker_exit=True, training=full["fit"])
        else:
            result["error"] = "No complete final-refit budget remains"
    else:
        result["error"] = "No reference candidate completed inner validation"
    result["wall_seconds"] = time.monotonic() - started
    save(output / "result.json", result)
    print(json.dumps({k: result.get(k) for k in ["case", "passed", "winner", "wall_seconds", "outer_metrics", "error"]}))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise
