#!/usr/bin/env python3
"""Preregistered independent references: prepare protocol first, run after freeze.

No agent model/feature/selection module is imported. External truth is opened
only after all recipes for a case have fitted and all predictions are saved.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
SEED = 2026
CASES = ("seeds", "mammography", "restaurant")
CLUSTERS = [
    {"name": "kmeans_standard", "family": "kmeans", "scaling": "standard", "log1p": False},
    {"name": "kmeans_robust", "family": "kmeans", "scaling": "robust", "log1p": False},
    {"name": "kmeans_log_standard", "family": "kmeans", "scaling": "standard", "log1p": True},
    {"name": "gmm_diag_standard", "family": "gmm", "scaling": "standard", "covariance_type": "diag"},
    {"name": "gmm_full_standard", "family": "gmm", "scaling": "standard", "covariance_type": "full"},
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False,
                              default=lambda x: x.item() if hasattr(x, "item") else x.tolist()) + "\n")


def input_hashes(base, case):
    directory = base / "cases" / case
    return {name: sha(directory / name) for name in
            ("metadata.json", "task.md", "data/train.csv", "data/test.csv", "data/data_dictionary.csv", "data/sample_submission.csv")}


def protocol(base):
    return {
        "version": 1, "purpose": "Independent preregistered references; not agent predictions or SOTA claims",
        "script_sha256": sha(__file__), "metric_evaluator_sha256": sha(ROOT / "scripts/run_external_benchmark.py"),
        "seed": SEED, "inner_validation_fraction": .25,
        "external_label_policy": "Open only after all case methods fit and predictions are frozen; never choose primary using outer scores",
        "cases": {
            "seeds": {"primary_selection": "Highest inner silhouette; ties keep declared order", "candidates": CLUSTERS,
                      "n_clusters": 3, "kmeans_n_init": 20, "gmm_n_init": 5, "max_iter": 500,
                      "split": "Seeded exact-feature-group 75/25 split, no labels",
                      "selection_geometry": "Common StandardScaler fitted on inner training only",
                      "refit": "All candidates on complete provided train; primary frozen by inner selection"},
            "mammography": {"primary_method": "if_lof_rank", "selection": "none; no anomaly labels in task",
                            "methods": ["isolation_forest", "lof", "ecod_inductive", "if_lof_rank", "if_lof_ecod_rank"],
                            "parameters": {"if_trees": 200, "if_max_samples": 256, "contamination": "auto", "lof_neighbors": 35,
                                           "lof_novelty": True, "preprocessing": "Train-fitted StandardScaler",
                                           "ensemble_weights": "equal; training reference midpercentiles only",
                                           "ecod": "Inductive empirical marginal tails, training CDF and skew fixed"}},
            "restaurant": {"primary_selection": "Highest original inner query-mean NDCG@10, average ties; tie picks LightGBM",
                           "split": "Seeded whole-query 75/25 split; no external labels",
                           "gain": "2**relevance-1", "discount": "log2(rank+1)",
                           "lightgbm": {"n_estimators": 1000, "learning_rate": .05, "num_leaves": 31, "min_child_samples": 20},
                           "catboost": {"iterations": 800, "learning_rate": .05, "depth": 6, "l2_leaf_reg": 3.,
                                        "objective": "YetiRank NDCG mode with Exp gain and LogPosition discount"},
                           "early_stopping_rounds": 80, "refit": "Both on all train, exact inner effective tree count",
                           "features": "Original predictors; no IDs/group/target; train-only categorical vocabularies for LightGBM"},
        },
        "input_sha256": {case: input_hashes(base, case) for case in CASES},
        "limitations": ["One fixed external split; no claim of statistical significance",
                        "Secondary method scores are descriptive, not another selected primary",
                        "No protocol changes after external labels are opened",
                        "References use no LLM and no agent code; equal task data, distinct fixed recipes and search budgets"],
    }


def load_case(base, name):
    import pandas as pd
    case = base / "cases" / name
    meta = json.loads((case / "metadata.json").read_text())
    train = pd.read_csv(case / "data/train.csv", dtype={"row_id": str})
    test = pd.read_csv(case / "data/test.csv", dtype={"row_id": str})
    excluded = set(meta["id_columns"]) | {meta.get("target"), meta.get("group_column")}
    columns = [c for c in test if c not in excluded]
    return meta, train, test, train[columns].copy(), test[columns].copy()


def run_cluster(x, test, meta, spec):
    import numpy as np
    import pandas as pd
    from sklearn.cluster import KMeans
    from sklearn.mixture import GaussianMixture
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler, RobustScaler
    groups = pd.util.hash_pandas_object(x, index=False).to_numpy()
    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=SEED).split(x, groups=groups))
    data, held = x.to_numpy(float), test.to_numpy(float)
    fixed_valid = StandardScaler().fit(data[tr]).transform(data[va])
    methods, records = {}, []
    for candidate in spec["candidates"]:
        start = time.monotonic()
        def prepare(rows):
            transformed = np.log1p(rows) if candidate.get("log1p", False) else rows
            if not np.isfinite(transformed).all():
                raise ValueError("Preregistered clustering transform is undefined")
            return transformed
        def fit(rows):
            scaler = (StandardScaler() if candidate["scaling"] == "standard" else RobustScaler()).fit(prepare(rows))
            prepared = scaler.transform(prepare(rows))
            model = (KMeans(n_clusters=spec["n_clusters"], n_init=20, max_iter=500, random_state=SEED)
                     if candidate["family"] == "kmeans" else
                     GaussianMixture(n_components=spec["n_clusters"], covariance_type=candidate["covariance_type"],
                                     reg_covar=1e-5, n_init=5, max_iter=500, random_state=SEED))
            model.fit(prepared)
            return model, scaler
        model, scale = fit(data[tr])
        labels = model.predict(scale.transform(prepare(data[va])))
        score = float(silhouette_score(fixed_valid, labels)) if 2 <= len(np.unique(labels)) < len(labels) else None
        model, scale = fit(data)
        methods[candidate["name"]] = model.predict(scale.transform(prepare(held)))
        records.append({"method": candidate["name"], "inner_silhouette": score,
                        "seconds": time.monotonic() - start, "recipe": candidate})
    eligible = [r for r in records if r["inner_silhouette"] is not None]
    if not eligible:
        raise ValueError("No cluster reference has a defined inner silhouette")
    primary = max(eligible, key=lambda r: r["inner_silhouette"])["method"]
    return methods, primary, {"candidates": records, "split": {"train_idx": tr.tolist(), "valid_idx": va.tolist(), "label_free": True}}


def _midpercentile(reference, values):
    import numpy as np
    ref = np.sort(np.asarray(reference, dtype=float))
    return (np.searchsorted(ref, values, side="left") + np.searchsorted(ref, values, side="right") + 1.) / (2 * (len(ref) + 1.))


def run_anomaly(x, test, threads):
    import numpy as np
    from scipy.stats import rankdata, skew
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.preprocessing import StandardScaler
    scale = StandardScaler().fit(x)
    train, held = scale.transform(x), scale.transform(test)
    methods, records, percentiles = {}, [], {}
    start = time.monotonic()
    forest = IsolationForest(n_estimators=200, max_samples=256, contamination="auto", n_jobs=threads, random_state=SEED).fit(train)
    methods["isolation_forest"] = -forest.score_samples(held)
    percentiles["isolation_forest"] = _midpercentile(-forest.score_samples(train), methods["isolation_forest"])
    records.append({"method": "isolation_forest", "seconds": time.monotonic() - start})
    start = time.monotonic()
    local = LocalOutlierFactor(n_neighbors=min(35, len(train) - 1), novelty=True, n_jobs=threads).fit(train)
    methods["lof"] = -local.score_samples(held)
    percentiles["lof"] = _midpercentile(-local.negative_outlier_factor_, methods["lof"])
    records.append({"method": "lof", "seconds": time.monotonic() - start})
    start = time.monotonic()
    reference = np.sort(train, axis=0)
    directions = np.sign(np.nan_to_num(skew(train, axis=0)))
    def tail_score(values, fitting=False):
        score = np.zeros(len(values))
        for j in range(train.shape[1]):
            if fitting:
                left, right = rankdata(values[:, j], method="max"), rankdata(-values[:, j], method="max")
            else:
                left = np.searchsorted(reference[:, j], values[:, j], side="right")
                right = len(train) - np.searchsorted(reference[:, j], values[:, j], side="left")
            lsurprise = -np.log(np.maximum(left, 1) / len(train))
            rsurprise = -np.log(np.maximum(right, 1) / len(train))
            directed = lsurprise if directions[j] < 0 else rsurprise if directions[j] > 0 else lsurprise + rsurprise
            score += np.maximum(np.maximum(lsurprise, rsurprise), directed)
        return score
    methods["ecod_inductive"] = tail_score(held)
    percentiles["ecod_inductive"] = _midpercentile(tail_score(train, fitting=True), methods["ecod_inductive"])
    records.append({"method": "ecod_inductive", "seconds": time.monotonic() - start})
    methods["if_lof_rank"] = (percentiles["isolation_forest"] + percentiles["lof"]) / 2
    methods["if_lof_ecod_rank"] = sum(percentiles.values()) / 3
    return methods, "if_lof_rank", {"methods": records, "labels_used_for_fit_or_selection": False,
                                    "calibration": "Train reference midpercentiles; raw score outputs for individual methods"}


class RankingFeatures:
    def fit(self, x):
        import pandas as pd
        self.numeric = list(x.select_dtypes(include="number").columns)
        self.categorical = [c for c in x if c not in self.numeric]
        self.medians = x[self.numeric].median().fillna(0.)
        self.categories = {c: sorted(("V:" + x[c].astype("string")).fillna("M:").unique().tolist()) for c in self.categorical}
        self.columns = list(x.columns)
        return self

    def transform(self, x, family):
        import pandas as pd
        result = x[self.columns].copy()
        result[self.numeric] = result[self.numeric].fillna(self.medians)
        for c in self.categorical:
            strings = ("V:" + result[c].astype("string")).fillna("M:").astype(str)
            result[c] = pd.Categorical(strings, categories=self.categories[c]) if family == "lightgbm" else strings
        return result


def run_ranking(x, test, train_frame, test_frame, meta, evaluator, threads):
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import GroupShuffleSplit
    from lightgbm import LGBMRanker, early_stopping, log_evaluation
    from catboost import CatBoostRanker, Pool
    query = train_frame[meta["group_column"]].astype(str).to_numpy()
    y = train_frame[meta["target"]].to_numpy(dtype=int)
    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=SEED).split(x, groups=query))
    def grouped(indices):
        codes, _ = pd.factorize(query[indices], sort=False)
        return indices[np.argsort(codes, kind="stable")], np.bincount(codes)
    tr, tr_counts = grouped(tr)
    va, va_counts = grouped(va)
    all_rows, all_counts = grouped(np.arange(len(x)))
    feature = RankingFeatures().fit(x.iloc[tr])
    full_feature = RankingFeatures().fit(x)
    methods, records = {}, []
    for family in ("lightgbm", "catboost"):
        start = time.monotonic()
        train_x, valid_x = feature.transform(x.iloc[tr], family), feature.transform(x.iloc[va], family)
        if family == "lightgbm":
            params = dict(objective="lambdarank", n_estimators=1000, num_leaves=31, learning_rate=.05,
                          min_child_samples=20, label_gain=[2. ** i - 1 for i in range(31)],
                          random_state=SEED, n_jobs=threads, verbosity=-1, force_col_wise=True)
            model = LGBMRanker(**params)
            model.fit(train_x, y[tr], group=tr_counts, eval_set=[(valid_x, y[va])], eval_group=[va_counts],
                      eval_at=[10], callbacks=[early_stopping(80, first_metric_only=True, verbose=False), log_evaluation(0)])
            best = int(model.best_iteration_ or model.booster_.current_iteration())
        else:
            params = dict(iterations=800, depth=6, learning_rate=.05, l2_leaf_reg=3., random_seed=SEED,
                          loss_function="YetiRank:mode=NDCG;top=10;dcg_type=Exp;dcg_denominator=LogPosition",
                          eval_metric="NDCG:top=10;type=Exp;denominator=LogPosition", thread_count=threads,
                          task_type="CPU", allow_writing_files=False, verbose=False)
            model = CatBoostRanker(**params)
            model.fit(Pool(train_x, y[tr], group_id=query[tr], cat_features=feature.categorical),
                      eval_set=Pool(valid_x, y[va], group_id=query[va], cat_features=feature.categorical),
                      early_stopping_rounds=80, use_best_model=True)
            best = int(model.tree_count_)
        inner_prediction = model.predict(valid_x)
        inner_score = evaluator.score_values(meta, y[va], inner_prediction, train_frame.iloc[tr], train_frame.iloc[va])["ndcg_at_10"]
        full_x, test_x = full_feature.transform(x.iloc[all_rows], family), full_feature.transform(test, family)
        if family == "lightgbm":
            params["n_estimators"] = best
            refit = LGBMRanker(**params).fit(full_x, y[all_rows], group=all_counts)
        else:
            params["iterations"] = best
            refit = CatBoostRanker(**params).fit(Pool(full_x, y[all_rows], group_id=query[all_rows], cat_features=full_feature.categorical))
        methods[family] = refit.predict(test_x)
        records.append({"method": family, "inner_ndcg_at_10": inner_score, "full_refit_trees": best,
                        "seconds": time.monotonic() - start})
    primary = max(records, key=lambda r: r["inner_ndcg_at_10"])["method"]
    return methods, primary, {"candidates": records, "train_idx": tr.tolist(), "valid_idx": va.tolist(),
                              "training_queries": len(tr_counts), "validation_queries": len(va_counts),
                              "query_overlap": len(set(query[tr]) & set(query[va]))}


def run_one(name, base, output, frozen_protocol, evaluator, archive, threads):
    import numpy as np
    from sklearn.metrics import adjusted_rand_score
    destination = output / name
    destination.mkdir(parents=True, exist_ok=False)
    meta, train, test, x, xtest = load_case(base, name)
    started = time.monotonic()
    if name == "seeds":
        methods, primary, details = run_cluster(x, xtest, meta, frozen_protocol["cases"][name])
    elif name == "mammography":
        methods, primary, details = run_anomaly(x, xtest, threads)
    else:
        methods, primary, details = run_ranking(x, xtest, train, test, meta, evaluator, threads)
    for method, prediction in methods.items():
        if len(prediction) != len(test) or not np.isfinite(prediction).all():
            raise ValueError(f"Invalid reference predictions: {method}")
    prediction_path = destination / "predictions.npz"
    np.savez_compressed(prediction_path, row_ids=test.row_id.to_numpy(str), **methods)
    freeze = {"primary_method": primary, "prediction_sha256": sha(prediction_path), "methods": list(methods),
              "protocol_sha256": sha(output / "special_protocol.json"), "frozen_at_unix": time.time(),
              "holdout_labels_opened": False, "fit_predict_seconds": time.monotonic() - started,
              "details": details}
    write_json(destination / "prediction_freeze.json", freeze)
    # This is the first place the hidden label NPZ is opened.
    truth_path = base / "evaluator" / f"{name}.npz"
    with np.load(truth_path, allow_pickle=False) as archive_truth:
        truth = archive_truth["y_true"]
        ids = archive_truth["row_ids"].astype(str)
    if not np.array_equal(ids, test.row_id.to_numpy(str)):
        raise ValueError("External label row IDs do not match predictions")
    scores = {method: evaluator.score_values(meta, truth, values, train, test) for method, values in methods.items()}
    if name == "seeds" and len(truth) == len(test):
        for method, values in methods.items():
            scores[method]["adjusted_rand_auxiliary_only"] = float(adjusted_rand_score(truth, values))
    result = {"case": name, "reference_only": True, "frozen_agent_result": False,
              "primary_method": primary, "outer_metrics": scores[primary], "all_predeclared_methods": scores,
              "primary_selected_using_outer": False, "holdout_labels_loaded_after_all_fit_and_predict": True,
              "training_rows": len(train), "test_rows": len(test), "threads": threads,
              "seed": SEED, "fit_predict_seconds": freeze["fit_predict_seconds"], "total_seconds": time.monotonic() - started,
              "input_sha256": input_hashes(base, name), "prediction_sha256": sha(prediction_path),
              "protocol_sha256": sha(output / "special_protocol.json"), "script_sha256": sha(__file__),
              "agent_archive_sha256": sha(archive), "external_truth_sha256": sha(truth_path),
              "details": details, "limitations": frozen_protocol["limitations"] + meta.get("limitations", [])}
    write_json(destination / "result.json", result)
    print(json.dumps({"case": name, "primary_method": primary, "outer_metrics": result["outer_metrics"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / ".local_setup/v12_holdout")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/v12_holdout/references")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--run", action="store_true", help="Fit only after the protocol and agent archive are frozen")
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--cpus", default="14,15")
    args = parser.parse_args()
    path = args.output / "special_protocol.json"
    if not args.run:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite preregistered protocol: {path}")
        write_json(path, protocol(args.base))
        print(json.dumps({"protocol": str(path), "sha256": sha(path), "training_started": False}))
        return
    if args.archive is None or not args.archive.is_file():
        raise ValueError("--run requires the already frozen agent --archive path")
    frozen = json.loads(path.read_text())
    if frozen != protocol(args.base):
        raise ValueError("Inputs, script or evaluator changed after protocol freeze")
    if not 1 <= args.threads <= 8:
        raise ValueError("threads must be in 1..8")
    os.sched_setaffinity(0, {int(cpu) for cpu in args.cpus.split(",")})
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = str(args.threads)
    from threadpoolctl import threadpool_limits
    evaluator_path = ROOT / "scripts/run_external_benchmark.py"
    spec = importlib.util.spec_from_file_location("v12_reference_metric_evaluator", evaluator_path)
    evaluator = importlib.util.module_from_spec(spec)
    exec(compile(evaluator_path.read_bytes(), str(evaluator_path), "exec"), evaluator.__dict__)
    with threadpool_limits(limits=args.threads):
        for name in args.cases:
            run_one(name, args.base, args.output, frozen, evaluator, args.archive, args.threads)


if __name__ == "__main__":
    main()
