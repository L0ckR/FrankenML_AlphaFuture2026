#!/usr/bin/env python3
"""Complementary classifiers on a fixed train/validation/audit protocol.

Only supplied training labels are read. Public test rows are not used here.
Audit predictions are saved without scoring until selection is frozen.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key, "4")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from frankenml_features import FeatureBuilder
from frankenml_models import fit_predict
from research_classification import macro, reference_portfolio


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def load_protocol(path):
    raw = pd.read_csv(ROOT / "official/multiclass/participants/train.csv")
    y, classes = pd.factorize(raw.pop("attack_cat"), sort=True)
    X = raw.drop(columns="id")
    with np.load(path / "split.npz", allow_pickle=False) as archive:
        indices = {}
        for name, aliases in {"train": ("train", "train_idx"),
                              "valid": ("valid", "validation", "valid_idx"),
                              "audit": ("audit", "audit_idx")}.items():
            key = next((alias for alias in aliases if alias in archive), None)
            if key is None:
                raise ValueError(f"Missing {name} rows in {path}")
            indices[name] = np.asarray(archive[key], dtype=int)
        for name in ("dev_random", "dev_shift", "audit_random", "audit_shift"):
            if name in archive:
                indices[name] = np.asarray(archive[name], dtype=int)
    groups = pd.util.hash_pandas_object(X, index=False).to_numpy()
    for first, second in (("train", "valid"), ("train", "audit"), ("valid", "audit")):
        if np.intersect1d(groups[indices[first]], groups[indices[second]]).size:
            raise ValueError("Protocol puts exact duplicates on both sides of a boundary")
    return X, y, list(classes), indices, groups


def save_prediction(output, name, valid, audit, metadata):
    np.savez_compressed(output / f"{name}.npz", validation=np.asarray(valid, dtype=np.float32),
                        audit=np.asarray(audit, dtype=np.float32))
    write(output / f"{name}.json", metadata)


def cached(output, name):
    return (output / f"{name}.npz").exists()


def read_prediction(output, name, subset="validation"):
    with np.load(output / f"{name}.npz", allow_pickle=False) as archive:
        return archive[subset].astype(float)


def baseline(output, protocol, X, y, idx, classes, seconds, seed):
    recipes = reference_portfolio()
    names = ("lgb_weighted", "extra_trees")
    for name, candidate in zip(names, (recipes[2], recipes[3])):
        if cached(output, name):
            continue
        # Reuse only predictions explicitly associated with exactly this split.
        source = protocol / f"{name}.npz"
        shared_source = protocol / ("baseline_lgb.npz" if name == "lgb_weighted" else "baseline_et.npz")
        if shared_source.exists():
            with np.load(shared_source, allow_pickle=False) as archive:
                prediction = archive["prediction"]
            if len(prediction) != len(X):
                raise ValueError("Shared baseline does not cover all original rows")
            save_prediction(output, name, prediction[idx["valid"]], prediction[idx["audit"]],
                            {"reused_protocol": str(protocol), "candidate": candidate,
                             "source": str(shared_source)})
            continue
        if source.exists():
            with np.load(source, allow_pickle=False) as archive:
                valid, audit = archive["validation"], archive["audit"]
            if len(valid) != len(idx["valid"]) or len(audit) != len(idx["audit"]):
                raise ValueError("Baseline prediction row count differs from the protocol")
            save_prediction(output, name, valid, audit, {"reused_protocol": str(protocol), "candidate": candidate})
            continue
        started = time.monotonic()
        result = fit_predict(X.iloc[idx["train"]], y[idx["train"]], X.iloc[idx["valid"]], X.iloc[idx["audit"]],
                             task_type="classification", metric="macro_f1", n_classes=len(classes),
                             candidate=candidate, seed=seed, threads=4, max_seconds=seconds,
                             y_valid=y[idx["valid"]])
        meta = {"candidate": candidate, "seconds": time.monotonic() - started,
                "validation_macro_f1": macro(y[idx["valid"]], result["valid_pred"]),
                "best_iteration": result["best_iteration"]}
        save_prediction(output, name, result["valid_pred"], result["test_pred"], meta)
        print(json.dumps({"name": name, **meta}), flush=True)
    # The control is frozen from earlier research, before this protocol exists.
    valid = [read_prediction(output, n) for n in names]
    alpha = .2
    prediction = valid[0] * (1 - alpha) + valid[1] * alpha
    score = macro(y[idx["valid"]], prediction)
    audit = read_prediction(output, names[0], "audit") * (1 - alpha) + read_prediction(output, names[1], "audit") * alpha
    save_prediction(output, "baseline", prediction, audit,
                    {"members": names, "weights": [1 - alpha, alpha], "validation_macro_f1": score})
    return prediction


def fit_neighbors(output, X, y, idx, classes, seed):
    from sklearn.compose import ColumnTransformer
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.neighbors import NearestNeighbors
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, StandardScaler

    if cached(output, "knn_45_distance"):
        return
    started = time.monotonic()
    train = X.iloc[idx["train"]]
    numeric = train.select_dtypes(include="number").columns.tolist()
    categorical = [column for column in train if column not in numeric]
    preprocessor = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                  QuantileTransformer(n_quantiles=256, output_distribution="normal", random_state=seed,
                                                      subsample=100000)), numeric),
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                      OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                                    min_frequency=5, max_categories=128)), categorical)],
        sparse_threshold=0, n_jobs=1)
    train_z = preprocessor.fit_transform(train).astype(np.float32)
    query = preprocessor.transform(pd.concat([X.iloc[idx["valid"]], X.iloc[idx["audit"]]], ignore_index=True)).astype(np.float32)
    # Compress a wide one-hot representation; retain essentially all numeric axes.
    dimensions = min(40, train_z.shape[1], len(train_z) - 1)
    reducer = PCA(n_components=dimensions, random_state=seed)
    train_z = reducer.fit_transform(train_z).astype(np.float32)
    query = reducer.transform(query).astype(np.float32)
    # Fitted training rows only; large distances are computed in bounded batches.
    model = NearestNeighbors(n_neighbors=45, algorithm="brute", metric="euclidean", n_jobs=4).fit(train_z)
    distances, neighbors = model.kneighbors(query)
    neighbor_labels = y[idx["train"]][neighbors]
    counts = np.bincount(y[idx["train"]], minlength=len(classes))
    class_multiplier = (counts.sum() / (len(classes) * np.maximum(counts, 1))) ** .5
    n_valid = len(idx["valid"])
    for k in (5, 15, 45):
        for weighting in ("uniform", "distance"):
            probability = np.zeros((len(query), len(classes)), dtype=float)
            weight = np.ones((len(query), k)) if weighting == "uniform" else 1 / np.maximum(distances[:, :k], 1e-4)
            weight /= weight.sum(axis=1, keepdims=True)
            for c in range(len(classes)):
                probability[:, c] = (weight * (neighbor_labels[:, :k] == c)).sum(axis=1)
            probability *= class_multiplier
            probability += 1e-10
            probability /= probability.sum(axis=1, keepdims=True)
            name = f"knn_{k}_{weighting}"
            meta = {"method": "quantile_onehot_pca_knn", "neighbors": k, "weighting": weighting,
                    "pca_dimensions": dimensions, "seconds_shared": time.monotonic() - started,
                    "class_weight_power": .5, "validation_macro_f1": macro(y[idx["valid"]], probability[:n_valid])}
            save_prediction(output, name, probability[:n_valid], probability[n_valid:], meta)
            print(json.dumps({"name": name, **meta}), flush=True)


def fit_binary_specialists(output, X, y, idx, classes, seed, seconds):
    import lightgbm as lgb

    if cached(output, "binary_specialists"):
        return
    started = time.monotonic()
    builder = FeatureBuilder({}, family="lightgbm")
    train = builder.fit_transform(X.iloc[idx["train"]])
    valid, audit = builder.transform(X.iloc[idx["valid"]]), builder.transform(X.iloc[idx["audit"]])
    yt, yv = y[idx["train"]], y[idx["valid"]]
    n_classes = len(classes)
    counts = np.bincount(yt, minlength=n_classes)
    multipliers = (len(yt) / (n_classes * np.maximum(counts, 1))) ** .5
    # Return baseline probabilities to an unweighted scale before replacing only
    # minority-class coordinates with independently fitted binary probabilities.
    pv, pa = read_prediction(output, "baseline"), read_prediction(output, "baseline", "audit")
    pv /= multipliers; pv /= pv.sum(axis=1, keepdims=True)
    pa /= multipliers; pa /= pa.sum(axis=1, keepdims=True)
    selected = np.flatnonzero((counts / len(yt) <= .12) & (counts >= 20))
    reports = []
    for c in selected:
        fit_y, eval_y = (yt == c).astype(int), (yv == c).astype(int)
        scale = float(np.sqrt((len(yt) - counts[c]) / counts[c]))
        model = lgb.LGBMClassifier(objective="binary", n_estimators=1200, learning_rate=.04,
                                   num_leaves=31, min_child_samples=15, reg_lambda=5., max_bin=255,
                                   colsample_bytree=.9, subsample=.85, subsample_freq=1,
                                   scale_pos_weight=scale, n_jobs=4, random_state=seed + int(c),
                                   deterministic=True, force_col_wise=True, verbosity=-1, metric="None")

        def corrected_logloss(truth, weighted_probability):
            probability = weighted_probability / np.maximum(scale * (1 - weighted_probability) + weighted_probability, 1e-12)
            probability = np.clip(probability, 1e-8, 1 - 1e-8)
            value = -np.mean(truth * np.log(probability) + (1 - truth) * np.log1p(-probability))
            return "corrected_logloss", float(value), False

        model.fit(train, fit_y, eval_set=[(valid, eval_y)], eval_metric=corrected_logloss,
                  callbacks=[lgb.early_stopping(75, first_metric_only=True, verbose=False), lgb.log_evaluation(0)])
        qv, qa = model.predict_proba(valid)[:, 1], model.predict_proba(audit)[:, 1]
        pv[:, c] = qv / np.maximum(scale * (1 - qv) + qv, 1e-12)
        pa[:, c] = qa / np.maximum(scale * (1 - qa) + qa, 1e-12)
        reports.append({"class": classes[c], "support": int(counts[c]), "best_iteration": model.best_iteration_,
                        "positive_weight": scale})
        print(json.dumps({"specialist_complete": reports[-1], "elapsed": time.monotonic() - started}), flush=True)
    for prediction in (pv, pa):
        prediction *= multipliers
        prediction += 1e-10
        prediction /= prediction.sum(axis=1, keepdims=True)
    meta = {"method": "minority_binary_specialists", "models": reports,
            "seconds": time.monotonic() - started, "validation_macro_f1": macro(yv, pv)}
    save_prediction(output, "binary_specialists", pv, pa, meta)
    print(json.dumps(meta), flush=True)


def fit_tree_neighbors(output, X, y, idx, classes, seed):
    """Use supervised tree leaves as a generic local-distance representation."""
    if cached(output, "leaf_knn_45"):
        return
    import lightgbm as lgb
    from sklearn.decomposition import TruncatedSVD
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import OneHotEncoder, normalize
    started = time.monotonic()
    builder = FeatureBuilder({}, family="lightgbm")
    train = builder.fit_transform(X.iloc[idx["train"]])
    query = builder.transform(pd.concat([X.iloc[idx["valid"]], X.iloc[idx["audit"]]], ignore_index=True))
    counts = np.bincount(y[idx["train"]], minlength=len(classes))
    class_weights = (counts.sum() / (len(classes) * np.maximum(counts, 1))) ** .5
    guide = lgb.LGBMClassifier(n_estimators=40, num_leaves=63, learning_rate=.04, min_child_samples=35,
                               reg_lambda=5., colsample_bytree=.9, subsample=.85, subsample_freq=1,
                               reg_alpha=.05, max_bin=255, n_jobs=4, random_state=seed, verbosity=-1,
                               deterministic=True, force_col_wise=True, objective="multiclass")
    guide.fit(train, y[idx["train"]], sample_weight=class_weights[y[idx["train"]]])
    leaves = guide.predict(train, pred_leaf=True)
    query_leaves = guide.predict(query, pred_leaf=True)
    chosen = np.sort(np.random.default_rng(seed).choice(leaves.shape[1], min(128, leaves.shape[1]), replace=False))
    encoder = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)
    sparse_train = encoder.fit_transform(leaves[:, chosen])
    sparse_query = encoder.transform(query_leaves[:, chosen])
    reducer = TruncatedSVD(n_components=64, n_iter=3, random_state=seed)
    train_z = normalize(reducer.fit_transform(sparse_train)).astype(np.float32)
    query_z = normalize(reducer.transform(sparse_query)).astype(np.float32)
    neighbor_model = NearestNeighbors(n_neighbors=45, algorithm="brute", n_jobs=4).fit(train_z)
    distance, neighbors = neighbor_model.kneighbors(query_z)
    labels = y[idx["train"]][neighbors]
    n_valid = len(idx["valid"])
    for k in (15, 45):
        weights = 1 / np.maximum(distance[:, :k], 1e-4)
        weights /= weights.sum(axis=1, keepdims=True)
        probability = np.column_stack([(weights * (labels[:, :k] == c)).sum(axis=1) for c in range(len(classes))])
        probability *= class_weights
        probability += 1e-10
        probability /= probability.sum(axis=1, keepdims=True)
        name = f"leaf_knn_{k}"
        meta = {"method": "supervised_leaf_svd_neighbors", "neighbors": k, "guide_trees": 40,
                "embedding_dimensions": 64, "selected_trees": len(chosen), "seconds_shared": time.monotonic() - started,
                "validation_macro_f1": macro(y[idx["valid"]], probability[:n_valid])}
        save_prediction(output, name, probability[:n_valid], probability[n_valid:], meta)
        print(json.dumps({"name": name, **meta}), flush=True)


def fit_hierarchy(output, X, y, idx, classes, seed):
    if cached(output, "hierarchy"):
        return
    import lightgbm as lgb
    started = time.monotonic()
    builder = FeatureBuilder({}, family="lightgbm")
    train = builder.fit_transform(X.iloc[idx["train"]])
    valid, audit = builder.transform(X.iloc[idx["valid"]]), builder.transform(X.iloc[idx["audit"]])
    yt, yv = y[idx["train"]], y[idx["valid"]]
    counts = np.bincount(yt, minlength=len(classes))
    rare = np.flatnonzero(counts / len(yt) <= .12)
    common = np.setdiff1d(np.arange(len(classes)), rare)
    mapping = np.full(len(classes), len(common), dtype=int)
    mapping[common] = np.arange(len(common))
    common_probabilities = []
    rare_probabilities = []
    metadata = []
    for part in ("coarse", "rare"):
        mask = np.ones(len(yt), dtype=bool) if part == "coarse" else np.isin(yt, rare)
        valid_mask = np.ones(len(yv), dtype=bool) if part == "coarse" else np.isin(yv, rare)
        target = mapping[yt] if part == "coarse" else np.searchsorted(rare, yt[mask])
        valid_target = mapping[yv] if part == "coarse" else np.searchsorted(rare, yv[valid_mask])
        estimator = lgb.LGBMClassifier(n_estimators=1200, num_leaves=31, learning_rate=.04,
                                       min_child_samples=20, reg_lambda=5., colsample_bytree=.9,
                                       subsample=.85, subsample_freq=1, n_jobs=4, random_state=seed,
                                       verbosity=-1, deterministic=True, force_col_wise=True,
                                       objective="multiclass", metric="multi_logloss")
        estimator.fit(train.loc[mask], target, eval_set=[(valid.loc[valid_mask], valid_target)],
                      callbacks=[lgb.early_stopping(75, verbose=False), lgb.log_evaluation(0)])
        predictions = [estimator.predict_proba(valid), estimator.predict_proba(audit)]
        if part == "coarse":
            common_probabilities = predictions
        else:
            rare_probabilities = predictions
        metadata.append({"stage": part, "rows": int(mask.sum()), "best_iteration": estimator.best_iteration_})
    probabilities = []
    for coarse, conditional in zip(common_probabilities, rare_probabilities):
        probability = np.zeros((len(coarse), len(classes)))
        probability[:, common] = coarse[:, :len(common)]
        probability[:, rare] = coarse[:, [-1]] * conditional
        probability *= (len(yt) / (len(classes) * np.maximum(counts, 1))) ** .5
        probability += 1e-10
        probability /= probability.sum(axis=1, keepdims=True)
        probabilities.append(probability)
    meta = {"method": "frequency_derived_hierarchy", "rare_classes": [classes[c] for c in rare],
            "models": metadata, "seconds": time.monotonic() - started,
            "validation_macro_f1": macro(yv, probabilities[0])}
    save_prediction(output, "hierarchy", *probabilities, meta)
    print(json.dumps(meta), flush=True)


def select(output, yv, groups, seed, parts=None):
    baseline_pred = read_prediction(output, "baseline")
    tune, gate = next(StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed + 9)
                      .split(np.zeros(len(yv)), yv, groups))
    base_tune, base_gate, base_full = (macro(yv[index], baseline_pred[index]) for index in (tune, gate, np.arange(len(yv))))
    parts = parts or {}
    base_parts = {name: macro(yv[index], baseline_pred[index]) for name, index in parts.items()}
    alternatives = []
    for path in sorted(output.glob("*.npz")):
        name = path.stem
        if name in {"split", "baseline", "lgb_weighted", "extra_trees"}:
            continue
        probability = read_prediction(output, name)
        choices = []
        for weight in (.1, .2, .35, .5, .65):
            pred = (1 - weight) * baseline_pred + weight * probability
            choices.append((macro(yv[tune], pred[tune]), weight, pred))
        score, weight, pred = max(choices, key=lambda row: row[0])
        gate_score, full = macro(yv[gate], pred[gate]), macro(yv, pred)
        accepted = score > base_tune + .001 and gate_score > base_gate + .002 and full > base_full + .002
        part_scores = {name: macro(yv[index], pred[index]) for name, index in parts.items()}
        part_gains = {name: part_scores[name] - base_parts[name] for name in parts}
        if part_gains and min(part_gains.values()) < -.001:
            accepted = False
        alternatives.append({"name": name, "weight": weight, "tune_score": score, "gate_score": gate_score,
                             "validation_macro_f1": full, "accepted": accepted,
                             "validation_gain": full - base_full, "gate_gain": gate_score - base_gate,
                             "partition_scores": part_scores, "partition_gains": part_gains})
    feasible = [row for row in alternatives if row["accepted"]]
    chosen = max(feasible, key=lambda row: row["validation_macro_f1"]) if feasible else {"name": "baseline", "weight": 0.}
    report = {"baseline_macro_f1": base_full, "baseline_tune": base_tune, "baseline_gate": base_gate,
              "baseline_partitions": base_parts,
              "alternatives": alternatives, "selected": chosen, "audit_used": False,
              "selection_frozen_before_audit": True}
    write(output / "frozen_selection.json", report)
    print(json.dumps(report, indent=2), flush=True)


def joint_hierarchy_probe(output, protocol, y, idx, groups, seed):
    """Check whether hierarchical errors complement the independently adapted control."""
    with np.load(protocol / "domain_conditional.npz", allow_pickle=False) as archive:
        domain = archive["prediction"][idx["valid"]]
    adapted = .8 * domain + .2 * read_prediction(output, "extra_trees")
    hierarchy = read_prediction(output, "hierarchy")
    yv = y[idx["valid"]]
    tune, gate = next(StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed + 9)
                      .split(np.zeros(len(yv)), yv, groups[idx["valid"]]))
    positions = {int(row): pos for pos, row in enumerate(idx["valid"])}
    parts = {name: np.asarray([positions[int(row)] for row in idx[name]], dtype=int)
             for name in ("dev_random", "dev_shift")}
    parts.update(tune=tune, gate=gate, valid=np.arange(len(yv)))
    baseline = {name: macro(yv[rows], adapted[rows]) for name, rows in parts.items()}
    candidates = []
    for weight in (.1, .2, .35, .5):
        prediction = adapted * (1 - weight) + hierarchy * weight
        scores = {name: macro(yv[rows], prediction[rows]) for name, rows in parts.items()}
        gains = {name: scores[name] - baseline[name] for name in parts}
        candidates.append({"weight": weight, "scores": scores, "gains": gains})
    chosen = max(candidates, key=lambda row: row["scores"]["tune"])
    accepted = (chosen["gains"]["tune"] > .001 and chosen["gains"]["gate"] > .002
                and chosen["gains"]["valid"] > .002
                and min(chosen["gains"]["dev_random"], chosen["gains"]["dev_shift"]) >= 0)
    report = {"adapted_control": ".8*domain_conditional+.2*baseline_et", "baseline": baseline,
              "alternatives": candidates, "selected": chosen, "accepted": accepted,
              "audit_used": False}
    write(output / "joint_hierarchy_probe.json", report)
    print(json.dumps(report, indent=2), flush=True)


def train(args):
    if (args.output / "audit.json").exists():
        raise RuntimeError("Audit already opened; use a fresh protocol for additional selection")
    args.output.mkdir(parents=True, exist_ok=True)
    X, y, classes, idx, groups = load_protocol(args.protocol)
    protocol_hash = hashlib.sha256((args.protocol / "split.npz").read_bytes()).hexdigest()
    if (args.output / "protocol.json").exists():
        if json.loads((args.output / "protocol.json").read_text())["split_sha256"] != protocol_hash:
            raise ValueError("Cannot reuse predictions from a different protocol")
    write(args.output / "protocol.json", {"split_directory": str(args.protocol), "split_sha256": protocol_hash,
          "seed": args.seed, "classes": classes, "rows": {k: len(v) for k, v in idx.items()},
          "official_test_labels_used": False, "threads": 4})
    with threadpool_limits(limits=4):
        baseline(args.output, args.protocol, X, y, idx, classes, args.seconds, args.seed)
        if args.method in {"neighbors", "all"}:
            fit_neighbors(args.output, X, y, idx, classes, args.seed)
        if args.method in {"binary", "all"}:
            fit_binary_specialists(args.output, X, y, idx, classes, args.seed, args.seconds)
        if args.method in {"structural", "all"}:
            fit_tree_neighbors(args.output, X, y, idx, classes, args.seed)
            fit_hierarchy(args.output, X, y, idx, classes, args.seed)
        if args.method == "joint":
            joint_hierarchy_probe(args.output, args.protocol, y, idx, groups, args.seed)
            return
        valid_positions = {int(row): pos for pos, row in enumerate(idx["valid"])}
        parts = {name: np.array([valid_positions[int(row)] for row in idx[name]], dtype=int)
                 for name in ("dev_random", "dev_shift") if name in idx}
        select(args.output, y[idx["valid"]], groups[idx["valid"]], args.seed, parts)


def audit(args):
    frozen = json.loads((args.output / "frozen_selection.json").read_text())
    X, y, classes, idx, groups = load_protocol(args.protocol)
    chosen = frozen["selected"]
    baseline = read_prediction(args.output, "baseline", "audit")
    prediction = baseline.copy()
    if chosen["name"] != "baseline":
        prediction = (1 - chosen["weight"]) * baseline + chosen["weight"] * read_prediction(args.output, chosen["name"], "audit")
    result = {"baseline_macro_f1": macro(y[idx["audit"]], baseline),
              "selected_macro_f1": macro(y[idx["audit"]], prediction), "selected": chosen,
              "baseline_per_class": dict(zip(classes, f1_score(y[idx["audit"]], baseline.argmax(axis=1), average=None))),
              "selected_per_class": dict(zip(classes, f1_score(y[idx["audit"]], prediction.argmax(axis=1), average=None))),
              "frozen_sha256": hashlib.sha256((args.output / "frozen_selection.json").read_bytes()).hexdigest()}
    audit_positions = {int(row): pos for pos, row in enumerate(idx["audit"])}
    result["partitions"] = {}
    for name in ("audit_random", "audit_shift"):
        if name in idx:
            positions = np.array([audit_positions[int(row)] for row in idx[name]], dtype=int)
            result["partitions"][name] = {"baseline": macro(y[idx[name]], baseline[positions]),
                                         "selected": macro(y[idx[name]], prediction[positions])}
    write(args.output / "audit.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("train", "audit"))
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/local_v9/classification_diversity")
    parser.add_argument("--method", choices=("neighbors", "binary", "structural", "joint", "all"), default="all")
    parser.add_argument("--seed", type=int, default=20261025)
    parser.add_argument("--seconds", type=float, default=240.)
    args = parser.parse_args()
    train(args) if args.action == "train" else audit(args)
