#!/usr/bin/env python3
"""Predeclared text+table Logistic baseline and table-only ablation.

Both models fit the same full outer-training partition with fixed settings.
No outer labels are loaded until both fits and their predictions finish.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import warnings

from run_external_reference import digest, load_frames, save

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("tfidf_tabular", "tabular_only")


def fit_worker(args):
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from threadpoolctl import threadpool_limits
    meta, train, test, dictionary, X, T = load_frames(args.case.resolve())
    if meta["metric"] != "roc_auc" or len(meta["class_labels"]) != 2:
        raise ValueError("This paired reference requires binary ROC AUC")
    text_columns = meta["text_columns"]
    categorical = [c for c in X if c not in text_columns and dictionary.get(c, {}).get("dtype") in {"category", "categorical", "string"}]
    numeric = [c for c in X if c not in text_columns and c not in categorical]
    for frame in (X, T):
        frame["__combined_reference_text"] = frame[text_columns].fillna("").astype(str).agg(" ".join, axis=1)
        for column in categorical: frame[column] = frame[column].astype("string").fillna("__REFERENCE_MISSING__").astype(str)
        for column in numeric: frame[column] = pd.to_numeric(frame[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    y = (train[meta["target"]].astype(str).to_numpy() == str(meta["positive_class"])).astype(int)
    training, predictions = {}, {}
    with threadpool_limits(limits=args.threads):
        for method in METHODS:
            started = time.monotonic()
            components = []
            if numeric:
                components.append(("numeric", Pipeline([("impute", SimpleImputer(strategy="median")),
                                                         ("scale", StandardScaler(with_mean=False))]), numeric))
            if categorical:
                components.append(("category", OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32), categorical))
            if method == "tfidf_tabular":
                components.append(("text", TfidfVectorizer(ngram_range=(1, 2), max_features=30000, min_df=2,
                                                            sublinear_tf=True, strip_accents="unicode", dtype=np.float32),
                                   "__combined_reference_text"))
            transform = ColumnTransformer(components, sparse_threshold=1.)
            model = Pipeline([("features", transform), ("classifier", LogisticRegression(
                C=4., solver="liblinear", max_iter=1000, random_state=2026))])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(X, y)
            predictions[method] = model.predict_proba(T)[:, 1]
            n_text = len(transform.named_transformers_["text"].vocabulary_) if method == "tfidf_tabular" else 0
            training[method] = {"method": method, "fixed_params": {"C": 4., "solver": "liblinear", "max_iter": 1000, "random_state": 2026},
                                "text_params": {"ngram_range": [1, 2], "max_features": 30000, "min_df": 2, "sublinear_tf": True,
                                                "strip_accents": "unicode"} if n_text else None,
                                "text_vocabulary_size": n_text, "numeric_columns": numeric, "categorical_columns": categorical,
                                "text_columns": text_columns if n_text else [], "fit_rows": len(X), "test_rows": len(T),
                                "n_iterations": model.named_steps["classifier"].n_iter_.tolist(),
                                "convergence_warnings": [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)],
                                "seconds": time.monotonic() - started, "outer_labels_used": False,
                                "feature_fitting": "TF-IDF vocabulary/IDF, numeric imputation/scaling and one-hot categories learned only from training rows",
                                "hyperparameter_search": False, "fit_protocol": "Fixed settings; full training partition, no model selection"}
            joblib.dump(model, args.output / f"{method}.joblib", compress=3)
            print(json.dumps({"phase": "fit_complete", "method": method, "seconds": training[method]["seconds"], "n_text_features": n_text}), flush=True)
    np.savez_compressed(args.output / "predictions.npz", **predictions)
    save(args.output / "training.json", training)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "experiments/external_benchmark_20261021/references")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--cpus", default="12-13")
    parser.add_argument("--seconds", type=int, default=600)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = str(args.threads)
    if args.worker: return fit_worker(args)
    case = args.case.resolve()
    output = args.output_root.resolve() / case.name
    output.mkdir(parents=True, exist_ok=False)
    protocol = {"case": case.name, "method": "fixed_logistic_text_table_ablation", "primary_method": METHODS[0],
                "comparison_method": METHODS[1], "fixed_before_outer_evaluation": True,
                "not_sota_claim": True, "parameter_search": False, "outer_labels_read_before_fit": False,
                "threads": args.threads, "cpus": args.cpus, "hard_timeout_seconds": args.seconds,
                "script_sha256": digest(__file__), "helper_sha256": digest(Path(__file__).with_name("run_external_reference.py")),
                "input_sha256": {str(p.relative_to(case)): digest(p) for p in sorted(case.rglob("*")) if p.is_file()}}
    save(output / "protocol.json", protocol)
    started = time.monotonic()
    command = ["taskset", "-c", args.cpus, sys.executable, str(Path(__file__).resolve()), "--worker", "--case", str(case),
               "--output", str(output), "--threads", str(args.threads), "--seconds", str(args.seconds)]
    with (output / "launch.log").open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try: code = process.wait(timeout=args.seconds)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try: process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL); process.wait()
            code = 124
    result = {"case": case.name, "method": protocol["method"], "primary_method": METHODS[0],
              "returncode": code, "passed": False, "not_sota_claim": True,
              "wall_seconds": time.monotonic() - started, "outer_metrics": {}, "protocol": protocol}
    if code == 0:
        import numpy as np
        from run_external_benchmark import score_values
        meta, train, test, _, _, _ = load_frames(case)
        # Both prespecified models finished before the evaluator sees any targets.
        with np.load(case.parent.parent / "evaluator" / f"{case.name}.npz", allow_pickle=False) as labels:
            truth, expected_ids = labels["y_true"], labels["row_ids"].astype(str)
        if not np.array_equal(expected_ids, test[meta["id_columns"][0]].astype(str).to_numpy()):
            raise ValueError("Evaluator rows do not match test identifiers")
        comparisons = {}
        with np.load(output / "predictions.npz", allow_pickle=False) as predictions:
            for method in METHODS:
                comparisons[method] = score_values(meta, truth, predictions[method], train, test)
                submission = test[meta["id_columns"]].copy()
                submission[meta["target"]] = predictions[method]
                submission.to_csv(output / f"submission_{method}.csv", index=False)
        result.update(passed=True, outer_metrics=comparisons[METHODS[0]], comparison_metrics=comparisons,
                      training=json.loads((output / "training.json").read_text()),
                      outer_labels_loaded_after_both_fits=True,
                      no_selection_based_on_outer_scores=True)
    else: result["error"] = (output / "launch.log").read_text()[-3000:]
    result["wall_seconds"] = time.monotonic() - started
    save(output / "result.json", result)
    print(json.dumps({k: result[k] for k in ("case", "passed", "returncode", "outer_metrics", "wall_seconds")}), flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__": raise SystemExit(main())
