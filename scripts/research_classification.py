#!/usr/bin/env python3
"""Reproducible grouped classification probe using only provided train labels.

Train/selection/audit rows are separate; audit is revealed only by the explicit
``audit`` command, after the candidate and calibration decisions were saved.
The official test and historical sealed labels are never read.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(variable, "4")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from frankenml_ensemble import apply_postprocess, convex_ensemble, guarded_postprocess
from frankenml_models import fit_predict, _LGBMetric, _LGBDeadline
from frankenml_features import FeatureBuilder


def reference_portfolio():
    """Exact v7 recipes, independent of changes made to the active portfolio."""
    specs = [
        ("lightgbm", {"n_estimators": 1200, "num_leaves": 31, "learning_rate": .05,
                      "min_child_samples": 25, "reg_lambda": 2., "max_bin": 127}, 0.),
        ("catboost", {"iterations": 1200, "depth": 6, "learning_rate": .055,
                      "l2_leaf_reg": 5., "border_count": 128}, .5),
        ("lightgbm", {"n_estimators": 1500, "num_leaves": 63, "learning_rate": .04,
                      "min_child_samples": 35, "reg_lambda": 5., "colsample_bytree": .9}, .5),
        ("extra_trees", {"n_estimators": 400, "min_samples_leaf": 2, "max_features": .85}, .5),
    ]
    return [{"family": family, "params": params, "features": {}, "class_weight_power": power,
             "target_transform": "none"} for family, params, power in specs]


def macro(y, p):
    prediction = p.argmax(axis=1) if np.ndim(p) == 2 else p
    n_classes = p.shape[1] if np.ndim(p) == 2 else int(np.max(y)) + 1
    actual = np.bincount(y, minlength=n_classes)
    predicted = np.bincount(prediction, minlength=n_classes)
    true_positive = np.bincount(y[prediction == y], minlength=n_classes)
    return float(np.mean(2 * true_positive / np.maximum(actual + predicted, 1)))


def optimize_multipliers(y, p, start=None):
    """Bounded coordinate search with shrinkage and a minimum class support."""
    n_classes = p.shape[1]
    factors = np.ones(n_classes) if start is None else np.asarray(start, dtype=float).copy()
    base = factors.copy()
    eligible = np.flatnonzero(np.bincount(y, minlength=n_classes) >= 20)
    best = macro(y, p * factors)
    for _ in range(2):
        improved = False
        for c in eligible:
            chosen = factors[c]
            for delta in (0., -.25, .25, -.5, .5, -.75, .75, -1., 1.):
                proposal = float(np.clip(base[c] * np.exp(delta), .2, 5.))
                trial = factors.copy()
                trial[c] = proposal
                value = macro(y, p * trial)
                if value > best + 1e-5:
                    best, chosen, improved = value, proposal, True
            factors[c] = chosen
        if not improved:
            break
    # Limit variance for classes whose calibration sample is small.
    support = np.bincount(y, minlength=n_classes)
    shrinkage = np.minimum(.8, support / (support + 50.))
    return np.exp(np.log(base) + shrinkage * (np.log(factors) - np.log(base)))


def guarded_coordinates(y, p, counts, groups, seed=2026):
    incumbent = guarded_postprocess(y, p, "macro_f1", counts, seed, groups)
    splitter = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
    tune, gate = next(splitter.split(np.zeros(len(y)), y, groups))
    prior = np.maximum(np.asarray(counts, dtype=float), 1.)
    prior /= prior.sum()
    exponents = (-.2, -.1, 0., .1, .2, .35, .5)
    starts = [np.clip(prior ** (-e), .2, 5.) for e in exponents]
    best_start = max(starts, key=lambda s: macro(y[tune], p[tune] * s))
    factors = optimize_multipliers(y[tune], p[tune], best_start)
    proposal = {"kind": "class_prior", "method": "shrunk_class_coordinates", "multipliers": factors.tolist()}
    baseline = apply_postprocess(p, incumbent)
    changed = apply_postprocess(p, proposal)
    gain = macro(y[gate], changed[gate]) - macro(y[gate], baseline[gate])
    total_gain = macro(y, changed) - macro(y, baseline)
    if gain > .002 and total_gain > .001:
        return {**proposal, "accepted": True, "gate_gain": gain, "validation_gain": total_gain,
                "tune_rows": len(tune), "gate_rows": len(gate)}
    return {**incumbent, "coordinate_accepted": False, "coordinate_gate_gain": gain, "coordinate_validation_gain": total_gain}


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def fit_ovr(train, y_train, valid, y_valid, audit, candidate, seed, max_seconds):
    """Native OVR control with all other options matching fit_predict defaults."""
    import lightgbm as lgb
    from threadpoolctl import threadpool_limits
    started = time.monotonic()
    builder = FeatureBuilder(candidate["features"], family="lightgbm")
    train = builder.fit_transform(train)
    valid, audit = builder.transform(valid), builder.transform(audit)
    params = dict(n_estimators=1200, learning_rate=.04, num_leaves=31, min_child_samples=30,
                  colsample_bytree=.9, subsample=.85, subsample_freq=1, reg_alpha=.05,
                  reg_lambda=3., max_bin=255)
    params.update(candidate["params"])
    params.update(n_jobs=4, random_state=seed, verbosity=-1, deterministic=True,
                  force_col_wise=True, metric="None", device_type="cpu", objective="multiclassova")
    n_classes = len(np.unique(y_train))
    counts = np.bincount(y_train, minlength=n_classes)
    weights = (len(y_train) / (n_classes * np.maximum(counts, 1))) ** candidate["class_weight_power"]
    weights = np.minimum(weights, 100.)[y_train]
    weights /= weights.mean()
    estimator = lgb.LGBMClassifier(**params)
    with threadpool_limits(limits=4):
        estimator.fit(train, y_train, sample_weight=weights, eval_set=[(valid, y_valid)],
                      eval_metric=_LGBMetric("classification", "macro_f1", "none"),
                      callbacks=[lgb.early_stopping(75, first_metric_only=True, verbose=False),
                                 lgb.log_evaluation(0), _LGBDeadline(started + max_seconds * .92)])
        valid_pred, audit_pred = estimator.predict_proba(valid), estimator.predict_proba(audit)
    valid_pred /= valid_pred.sum(axis=1, keepdims=True)
    audit_pred /= audit_pred.sum(axis=1, keepdims=True)
    return {"valid_pred": valid_pred, "test_pred": audit_pred, "best_iteration": estimator.best_iteration_,
            "metadata": {"objective": "multiclassova", "threads": 4, "seconds": time.monotonic() - started,
                         "features": builder.metadata()}}


def train(output, seed, model_seconds, expanded=False, catboost=False, ovr=False):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "audit_results.json").exists():
        raise RuntimeError("Audit was already revealed; use a new seed/output for further development.")
    if (output / "protocol.json").exists():
        previous = json.loads((output / "protocol.json").read_text())
        if previous["seed"] != seed:
            raise ValueError("Cannot reuse cached predictions with a different split seed")
    data_path = ROOT / "official/multiclass/participants/train.csv"
    frame = pd.read_csv(data_path)
    y, classes = pd.factorize(frame.pop("attack_cat"), sort=True)
    frame = frame.drop(columns="id")
    groups = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    development, audit = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
                              .split(frame, y, groups))
    inner_train, inner_valid = next(StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed + 1)
                                    .split(frame.iloc[development], y[development], groups[development]))
    train_idx, valid_idx = development[inner_train], development[inner_valid]
    assert not set(groups[train_idx]) & set(groups[valid_idx])
    assert not set(groups[development]) & set(groups[audit])
    np.savez_compressed(output / "split.npz", train=train_idx, valid=valid_idx, audit=audit)
    save(output / "protocol.json", {
        "seed": seed, "train_csv_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "rows": {"train": len(train_idx), "validation": len(valid_idx), "audit": len(audit)},
        "classes": list(classes), "source": "provided training CSV only",
        "audit_used_for_selection": False, "group_definition": "all 42 non-ID features",
        "recipe_sets": {"expanded": expanded, "catboost": catboost, "ovr": ovr},
        "model_seconds": model_seconds, "threads": 4,
        "source_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                           for f in (ROOT / "src").glob("frankenml_*.py")},
    })
    portfolio = reference_portfolio()
    recipes = [("lgb_unweighted", portfolio[0]), ("lgb_weighted", portfolio[2]), ("extra_trees", portfolio[3])]
    if expanded:
        for name, leaves, child, power in (("lgb_fine", 31, 8, .5), ("lgb_deep", 127, 12, .5),
                                           ("lgb_balanced", 31, 15, 1.)):
            recipe = copy.deepcopy(portfolio[2])
            recipe["params"].update(num_leaves=leaves, min_child_samples=child, reg_lambda=2.)
            recipe["class_weight_power"] = power
            recipes.append((name, recipe))
        recipe = copy.deepcopy(portfolio[3])
        recipe["params"].update(min_samples_leaf=1, max_features=1.)
        recipes.append(("extra_trees_fine", recipe))
        recipe = copy.deepcopy(portfolio[3])
        recipe["features"] = {"log_skew": True, "frequency": True}
        recipes.append(("extra_trees_log", recipe))
    if catboost:
        for name, depth, power in (("catboost6", 6, .5), ("catboost7", 7, .35), ("catboost8", 8, .5)):
            recipe = copy.deepcopy(portfolio[1])
            recipe["params"].update(depth=depth, iterations=1600)
            recipe["class_weight_power"] = power
            recipes.append((name, recipe))
    if ovr:
        for name, power in (("lgb_ovr_half", .5), ("lgb_ovr_high", .8)):
            recipe = copy.deepcopy(portfolio[2])
            recipe["classification_objective"] = "one_vs_rest"
            recipe["class_weight_power"] = power
            recipes.append((name, recipe))
    results, val_predictions, audit_predictions = [], [], []
    for name, recipe in recipes:
        started = time.monotonic()
        prediction_file = output / f"{name}.npz"
        if prediction_file.exists():
            with np.load(prediction_file) as z:
                val_pred, audit_pred = z["validation"], z["audit"]
            metadata = json.loads((output / f"{name}.json").read_text())
            for key in ("family", "params", "features", "class_weight_power", "classification_objective"):
                if metadata["candidate"].get(key) != recipe.get(key):
                    raise ValueError(f"Cached {name} uses different {key}; choose a fresh output path")
        else:
            if recipe.get("classification_objective") == "one_vs_rest":
                result = fit_ovr(frame.iloc[train_idx], y[train_idx], frame.iloc[valid_idx], y[valid_idx],
                                 frame.iloc[audit], recipe, seed, model_seconds)
            else:
                result = fit_predict(frame.iloc[train_idx], y[train_idx], frame.iloc[valid_idx], frame.iloc[audit],
                                     task_type="classification", metric="macro_f1", n_classes=len(classes),
                                     candidate=recipe, seed=seed, threads=4, max_seconds=model_seconds,
                                     y_valid=y[valid_idx])
            val_pred, audit_pred = result["valid_pred"], result["test_pred"]
            metadata = {"name": name, "candidate": recipe, "seconds": time.monotonic() - started,
                        "best_iteration": result["best_iteration"], "metadata": result["metadata"],
                        "validation_macro_f1": macro(y[valid_idx], val_pred)}
            np.savez_compressed(prediction_file, validation=val_pred, audit=audit_pred)
            save(output / f"{name}.json", metadata)
        val_predictions.append(val_pred)
        audit_predictions.append(audit_pred)
        results.append(metadata)
        print(json.dumps({k: metadata[k] for k in ("name", "seconds", "best_iteration", "validation_macro_f1")}), flush=True)
    ensemble = convex_ensemble(y[valid_idx], val_predictions, "macro_f1", max_models=3)
    selected = ensemble["prediction"]
    counts = np.bincount(y[train_idx], minlength=len(classes))
    baseline_ensemble = convex_ensemble(y[valid_idx], val_predictions[:3], "macro_f1", max_models=3)
    baseline_pp = guarded_postprocess(y[valid_idx], baseline_ensemble["prediction"], "macro_f1", counts, seed, groups[valid_idx])
    old = guarded_postprocess(y[valid_idx], selected, "macro_f1", counts, seed, groups[valid_idx])
    new = guarded_coordinates(y[valid_idx], selected, counts, groups[valid_idx], seed)
    frozen = {"weights": ensemble["weights"].tolist(), "baseline": old, "proposal": new,
              "validation_baseline": macro(y[valid_idx], apply_postprocess(selected, old)),
              "validation_proposal": macro(y[valid_idx], apply_postprocess(selected, new)),
              "initial_three_weights": baseline_ensemble["weights"].tolist(), "initial_three_postprocess": baseline_pp,
              "initial_three_validation": macro(y[valid_idx], apply_postprocess(baseline_ensemble["prediction"], baseline_pp)),
              "candidate_names": [name for name, _ in recipes], "frozen_before_audit": True}
    save(output / "frozen_selection.json", frozen)
    print(json.dumps(frozen), flush=True)


def audit(output):
    frozen = json.loads((output / "frozen_selection.json").read_text())
    with np.load(output / "split.npz") as z:
        idx = z["audit"]
    frame = pd.read_csv(ROOT / "official/multiclass/participants/train.csv", usecols=["attack_cat"])
    y, classes = pd.factorize(frame["attack_cat"], sort=True)
    pred = None
    baseline_pred = None
    for i, (name, weight) in enumerate(zip(frozen["candidate_names"], frozen["weights"])):
        with np.load(output / f"{name}.npz") as z:
            component = z["audit"] * weight
            if i < 3:
                initial_component = z["audit"] * frozen["initial_three_weights"][i]
                baseline_pred = initial_component if baseline_pred is None else baseline_pred + initial_component
        pred = component if pred is None else pred + component
    report = {"frozen_selection_sha256": hashlib.sha256((output / "frozen_selection.json").read_bytes()).hexdigest(),
              "audit_rows": len(idx), "official_test_labels_read": False,
              "initial_three_macro_f1": macro(y[idx], apply_postprocess(baseline_pred, frozen["initial_three_postprocess"])),
              "baseline_macro_f1": macro(y[idx], apply_postprocess(pred, frozen["baseline"])),
              "proposal_macro_f1": macro(y[idx], apply_postprocess(pred, frozen["proposal"])),
              "baseline_per_class": dict(zip(classes, f1_score(y[idx], apply_postprocess(pred, frozen["baseline"]).argmax(axis=1), average=None))),
              "proposal_per_class": dict(zip(classes, f1_score(y[idx], apply_postprocess(pred, frozen["proposal"]).argmax(axis=1), average=None)))}
    report["gain"] = report["proposal_macro_f1"] - report["baseline_macro_f1"]
    save(output / "audit_results.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train", "audit"])
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/local_v8/classification/seed20261023")
    parser.add_argument("--seed", type=int, default=20261023)
    parser.add_argument("--model-seconds", type=float, default=240.)
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--catboost", action="store_true")
    parser.add_argument("--ovr", action="store_true")
    args = parser.parse_args()
    train(args.output, args.seed, args.model_seconds, args.expanded, args.catboost, args.ovr) if args.action == "train" else audit(args.output)
