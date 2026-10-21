#!/usr/bin/env python3
"""Label-free domain-shift splits and controlled classification adaptation probes.

The official test contributes features and dataset-membership labels only.
Attack labels are never used to construct partitions or domain weights.
Audit partitions are not scored until all collaborators freeze their choices.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "4"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from frankenml_features import FeatureBuilder
from frankenml_models import fit_predict, _LGBMetric, _LGBDeadline

DEFAULT_OUTPUT = ROOT / "experiments/local_v9/classification_shift"
SOURCE = ROOT / "official/multiclass/participants/train.csv"
TARGET = ROOT / "official/multiclass/participants/test.csv"
SEED = 20261031


def macro(y, p):
    hard = np.asarray(p).argmax(axis=1)
    actual = np.bincount(y, minlength=p.shape[1])
    predicted = np.bincount(hard, minlength=p.shape[1])
    tp = np.bincount(y[y == hard], minlength=p.shape[1])
    return float(np.mean(2. * tp / np.maximum(actual + predicted, 1)))


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def features():
    source = pd.read_csv(SOURCE, usecols=lambda c: c not in {"attack_cat", "id"})
    target = pd.read_csv(TARGET, usecols=lambda c: c != "id")
    return source, target[source.columns]


def prepare(output):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "split.npz").exists():
        print("Prepared split already exists; it remains unchanged.")
        return
    source, target = features()
    combined = pd.concat([source, target], ignore_index=True)
    domain_y = np.r_[np.zeros(len(source), dtype=int), np.ones(len(target), dtype=int)]
    groups = pd.util.hash_pandas_object(combined, index=False).to_numpy()
    oof = np.zeros(len(combined), dtype=float)
    importance = {}
    folds = []
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    for number, (train, valid) in enumerate(splitter.split(combined, domain_y, groups)):
        started = time.monotonic()
        builder = FeatureBuilder({}, family="lightgbm")
        x_train = builder.fit_transform(combined.iloc[train])
        x_valid = builder.transform(combined.iloc[valid])
        model = lgb.LGBMClassifier(n_estimators=500, num_leaves=31, min_child_samples=100,
                                  learning_rate=.05, reg_lambda=5., colsample_bytree=.85,
                                  objective="binary", verbosity=-1, n_jobs=4,
                                  deterministic=True, force_col_wise=True, random_state=SEED + number)
        with threadpool_limits(limits=4):
            model.fit(x_train, domain_y[train], eval_set=[(x_valid, domain_y[valid])],
                      eval_metric="auc", callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
            oof[valid] = model.predict_proba(x_valid)[:, 1]
        gains = model.booster_.feature_importance(importance_type="gain")
        for feature, gain in zip(builder.display_feature_names_, gains):
            importance[feature] = importance.get(feature, 0.) + float(gain)
        folds.append({"fold": number, "auc": roc_auc_score(domain_y[valid], oof[valid]),
                      "iterations": model.best_iteration_, "seconds": time.monotonic() - started})
        print(json.dumps(folds[-1]), flush=True)
    ratio = np.clip(oof[:len(source)], .005, .995)
    ratio = ratio / (1. - ratio) * (len(source) / len(target))
    source_groups = groups[:len(source)]
    table = pd.DataFrame({"group": source_groups, "ratio": ratio}).groupby("group", sort=True).agg(
        rows=("ratio", "size"), ratio=("ratio", "mean")).reset_index()
    rng = np.random.default_rng(SEED)
    remaining = np.arange(len(table))
    partitions = {}
    # These ratios and the assignment sequence were fixed before reading y.
    for name, fraction, weighted in (("audit_random", .15, False), ("audit_shift", .15, True),
                                    ("dev_random", .10, False), ("dev_shift", .10, True)):
        strength = np.clip(table.ratio.to_numpy()[remaining], .1, 10.) if weighted else np.ones(len(remaining))
        race = -np.log(np.maximum(rng.random(len(remaining)), 1e-12)) / strength
        order = remaining[np.argsort(race)]
        count = int(np.searchsorted(np.cumsum(table.rows.to_numpy()[order]), int(len(source) * fraction))) + 1
        chosen = order[:count]
        partitions[name] = np.flatnonzero(np.isin(source_groups, table.group.to_numpy()[chosen]))
        remaining = np.setdiff1d(remaining, chosen)
    partitions["train"] = np.flatnonzero(np.isin(source_groups, table.group.to_numpy()[remaining]))
    partitions["valid"] = np.sort(np.r_[partitions["dev_random"], partitions["dev_shift"]])
    partitions["audit"] = np.sort(np.r_[partitions["audit_random"], partitions["audit_shift"]])
    primitive = [partitions[n] for n in ("train", "dev_random", "dev_shift", "audit_random", "audit_shift")]
    assert len(np.unique(np.concatenate(primitive))) == len(source)
    for i, left in enumerate(primitive):
        for right in primitive[i + 1:]:
            assert not len(np.intersect1d(source_groups[left], source_groups[right]))
    np.savez_compressed(output / "domain.npz", source_probability=oof[:len(source)],
                        target_probability=oof[len(source):], importance_ratio=ratio, groups=source_groups)
    np.savez_compressed(output / "split.npz", **partitions)
    report = {"seed": SEED, "domain_oof_auc": roc_auc_score(domain_y, oof), "folds": folds,
              "domain_target": "dataset membership only; 0=provided train, 1=unlabeled official test",
              "split_uses_attack_labels": False, "ID_is_a_feature": False,
              "source_rows": len(source), "target_rows": len(target),
              "feature_importance_gain": dict(sorted(importance.items(), key=lambda v: -v[1])),
              "ratio_quantiles": dict(zip(map(str, [0, .01, .1, .25, .5, .75, .9, .99, 1]),
                                          np.quantile(ratio, [0, .01, .1, .25, .5, .75, .9, .99, 1]).tolist())),
              "partitions": {name: {"rows": len(idx), "mean_domain_probability": float(oof[idx].mean()),
                                     "mean_density_ratio": float(ratio[idx].mean())} for name, idx in partitions.items()},
              "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
              "target_sha256": hashlib.sha256(TARGET.read_bytes()).hexdigest(),
              "script_sha256_at_prepare": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "cpu_affinity": sorted(os.sched_getaffinity(0)), "threads": 4,
              "audit_status": "unscored; choices must be frozen by both shift and diversity studies before audit"}
    source_id = pd.read_csv(SOURCE, usecols=["id"])["id"]
    report["source_id_domain_probability_spearman"] = float(source_id.corr(pd.Series(oof[:len(source)]), method="spearman"))
    report["unseen_category_fraction"] = {column: float((~target[column].fillna("<missing>").isin(source[column].fillna("<missing>").unique())).mean())
                                            for column in source.select_dtypes(exclude="number")}
    save(output / "domain_profile.json", report)
    print(json.dumps({k: report[k] for k in ("domain_oof_auc", "ratio_quantiles", "partitions", "source_id_domain_probability_spearman")}), flush=True)


def train(output):
    if (output / "audit_results.json").exists():
        raise RuntimeError("Audit is already revealed. This study cannot be tuned further.")
    source, target = features()
    y, classes = pd.factorize(pd.read_csv(SOURCE, usecols=["attack_cat"]).attack_cat, sort=True)
    with np.load(output / "split.npz") as z:
        split = {key: z[key] for key in z.files}
    with np.load(output / "domain.npz") as z:
        ratio = z["importance_ratio"]
    profile = json.loads((output / "domain_profile.json").read_text())
    domain_columns = list(profile["feature_importance_gain"])
    train_idx, valid_idx = split["train"], split["valid"]
    labels = y[train_idx]
    n_classes = len(classes)
    counts = np.bincount(labels, minlength=n_classes)
    assert (counts > 0).all(), "Label-free split lacks a training class"
    class_weights = (len(labels) / (n_classes * counts)) ** .5
    configurations = [
        {"name": "baseline_lgb", "family": "lightgbm", "weighting": "none", "drops": []},
        {"name": "baseline_et", "family": "extra_trees", "weighting": "none", "drops": []},
        {"name": "domain_soft", "family": "lightgbm", "weighting": "sqrt", "drops": []},
        {"name": "domain_full", "family": "lightgbm", "weighting": "full", "drops": []},
        {"name": "domain_conditional", "family": "lightgbm", "weighting": "class_normalized", "drops": []},
        {"name": "drop_domain_top2", "family": "lightgbm", "weighting": "none", "drops": domain_columns[:2]},
        {"name": "drop_domain_top5", "family": "lightgbm", "weighting": "none", "drops": domain_columns[:5]},
    ]
    save(output / "model_protocol.json", {
        "configurations": configurations, "class_weight_power": .5,
        "train_class_counts": dict(zip(classes, counts.tolist())),
        "dev_random_class_counts": dict(zip(classes, np.bincount(y[split["dev_random"]], minlength=n_classes).tolist())),
        "dev_shift_class_counts": dict(zip(classes, np.bincount(y[split["dev_shift"]], minlength=n_classes).tolist())),
        "selection_rule": "Maximum combined-dev MacroF1, improvement >=.003; neither random nor shifted dev may degrade more than .003",
        "source_labels_used_for_domain_or_partition": False, "threads": 4,
        "source_models_sha256": hashlib.sha256((ROOT / "src/frankenml_models.py").read_bytes()).hexdigest(),
    })
    all_features = pd.concat([source, target], ignore_index=True)
    predictions = {}
    params = dict(n_estimators=1500, num_leaves=63, learning_rate=.04,
                  min_child_samples=35, reg_lambda=5., colsample_bytree=.9)
    for config in configurations:
        name = config["name"]
        path = output / f"{name}.npz"
        if path.exists():
            with np.load(path) as z:
                predictions[name] = z["prediction"]
            print(json.dumps(json.loads((output / f"{name}.json").read_text())), flush=True)
            continue
        started = time.monotonic()
        domain_weight = np.ones(len(labels))
        if config["weighting"] in {"sqrt", "full", "class_normalized"}:
            domain_weight = np.clip(ratio[train_idx], .2, 5.)
            if config["weighting"] == "sqrt":
                domain_weight = np.sqrt(domain_weight)
            elif config["weighting"] == "class_normalized":
                means = np.bincount(labels, weights=domain_weight, minlength=n_classes) / counts
                domain_weight /= means[labels]
        if config["family"] == "extra_trees":
            result = fit_predict(source.iloc[train_idx], labels, source.iloc[valid_idx], all_features,
                                 task_type="classification", metric="macro_f1", n_classes=n_classes,
                                 candidate={"family": "extra_trees", "params": {"n_estimators": 400, "min_samples_leaf": 2, "max_features": .85},
                                            "class_weight_power": .5, "features": {}},
                                 seed=SEED, threads=4, max_seconds=180., y_valid=y[valid_idx])
            all_prediction = result["test_pred"]
            iterations = result["best_iteration"]
        else:
            builder = FeatureBuilder({"drop_columns": config["drops"]}, family="lightgbm")
            x_train = builder.fit_transform(source.iloc[train_idx])
            x_valid = builder.transform(source.iloc[valid_idx])
            x_all = builder.transform(all_features)
            effective = domain_weight * class_weights[labels]
            effective /= effective.mean()
            model = lgb.LGBMClassifier(**params, subsample=.85, subsample_freq=1, reg_alpha=.05,
                                       max_bin=255, n_jobs=4, random_state=SEED, verbosity=-1,
                                       deterministic=True, force_col_wise=True, metric="None", objective="multiclass")
            with threadpool_limits(limits=4):
                model.fit(x_train, labels, sample_weight=effective,
                          eval_set=[(x_valid, y[valid_idx])], eval_metric=_LGBMetric("classification", "macro_f1", "none"),
                          callbacks=[lgb.log_evaluation(0), lgb.early_stopping(75, first_metric_only=True, verbose=False),
                                     _LGBDeadline(started + 165.)])
                all_prediction = model.predict_proba(x_all)
            iterations = model.best_iteration_
        np.savez_compressed(path, prediction=all_prediction[:len(source)], test=all_prediction[len(source):])
        predictions[name] = all_prediction[:len(source)]
        result = {"name": name, "config": config, "iterations": iterations, "seconds": time.monotonic() - started,
                  "dev": {part: macro(y[split[part]], predictions[name][split[part]]) for part in ("valid", "dev_random", "dev_shift")},
                  "domain_weight_ess": float(domain_weight.sum() ** 2 / np.sum(domain_weight ** 2)),
                  "domain_weight_quantiles": np.quantile(domain_weight, [0, .1, .5, .9, 1]).tolist()}
        save(output / f"{name}.json", result)
        print(json.dumps(result), flush=True)
    baseline = .8 * predictions["baseline_lgb"] + .2 * predictions["baseline_et"]
    scores = {part: macro(y[split[part]], baseline[split[part]]) for part in ("valid", "dev_random", "dev_shift")}
    choices = []
    for config in configurations[2:]:
        name = config["name"]
        replacement = .8 * predictions[name] + .2 * predictions["baseline_et"]
        for strength in (.5, 1.):
            candidate = baseline * (1 - strength) + replacement * strength
            quality = {part: macro(y[split[part]], candidate[split[part]]) for part in scores}
            gains = {part: quality[part] - scores[part] for part in scores}
            accepted = gains["valid"] >= .003 and min(gains["dev_random"], gains["dev_shift"]) >= -.003
            choices.append({"name": name, "strength": strength, "scores": quality, "gains": gains, "accepted": accepted})
    accepted = [option for option in choices if option["accepted"]]
    best = max(accepted, key=lambda option: option["scores"]["valid"]) if accepted else None
    save(output / "frozen_selection.json", {"selected": best, "baseline_scores": scores, "choices": choices,
                                          "frozen_before_audit": True, "audit_labels_scored": False})
    print(json.dumps({"baseline_scores": scores, "selected": best}), flush=True)


def label_shift(output):
    """EM and regularized soft-confusion estimates using no destination labels."""
    from scipy.optimize import minimize
    if (output / "audit_results.json").exists():
        raise RuntimeError("Audit is already revealed")
    y, classes = pd.factorize(pd.read_csv(SOURCE, usecols=["attack_cat"]).attack_cat, sort=True)
    with np.load(output / "split.npz") as z:
        split = {key: z[key] for key in z.files}
    with np.load(output / "domain.npz") as z:
        groups = z["groups"]
    with np.load(output / "baseline_lgb.npz") as z:
        lgb_source, lgb_test = z["prediction"], z["test"]
    with np.load(output / "baseline_et.npz") as z:
        baseline, baseline_test = .8 * lgb_source + .2 * z["prediction"], .8 * lgb_test + .2 * z["test"]
    n_classes = len(classes)
    prior = np.bincount(y[split["train"]], minlength=n_classes).astype(float)
    prior /= prior.sum()
    class_weights = (1. / (n_classes * prior)) ** .5
    random_dev = split["dev_random"]
    cal_local, gate_local = next(StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=SEED + 17)
                                 .split(np.zeros(len(random_dev)), y[random_dev], groups[random_dev]))
    calibration, gate = random_dev[cal_local], random_dev[gate_local]

    def normalize(p):
        p = np.maximum(np.asarray(p), 1e-12)
        return p / p.sum(axis=1, keepdims=True)

    # Undo only the known training-class cost before posterior calibration.
    source_posterior = normalize(lgb_source / class_weights)
    test_posterior = normalize(lgb_test / class_weights)
    temperatures = (.6, .8, 1., 1.25, 1.5, 2.)
    temperature = min(temperatures, key=lambda t: -float(np.mean(np.log(
        normalize(source_posterior[calibration] ** (1. / t))[np.arange(len(calibration)), y[calibration]]))))
    source_posterior = normalize(source_posterior ** (1. / temperature))
    test_posterior = normalize(test_posterior ** (1. / temperature))
    soft_confusion = np.column_stack([source_posterior[calibration[y[calibration] == c]].mean(axis=0)
                                     if np.any(y[calibration] == c) else np.eye(n_classes)[c]
                                     for c in range(n_classes)])

    def estimate(p, method):
        if method == "em":
            q = prior.copy()
            for _ in range(300):
                next_q = normalize(p * (q / prior)).mean(axis=0)
                if np.max(np.abs(next_q - q)) < 1e-7:
                    break
                q = next_q
            return q
        target_mean = p.mean(axis=0)
        def loss(q):
            return float(np.sum((soft_confusion @ q - target_mean) ** 2) + .01 * np.sum((q - prior) ** 2))
        result = minimize(loss, prior, method="SLSQP", bounds=[(1e-8, 1.)] * n_classes,
                          constraints={"type": "eq", "fun": lambda q: q.sum() - 1.},
                          options={"maxiter": 500, "ftol": 1e-12})
        return result.x if result.success else prior.copy()

    frozen = json.loads((output / "frozen_selection.json").read_text())
    baseline_scores = frozen["baseline_scores"]
    baseline_gate = macro(y[gate], baseline[gate])
    choices = []
    estimates = {}
    for method in ("em", "bbse"):
        priors = {name: estimate(source_posterior[split[name]], method) for name in
                  ("dev_random", "dev_shift", "audit_random", "audit_shift")}
        priors["official_test_unlabeled"] = estimate(test_posterior, method)
        estimates[method] = {name: q.tolist() for name, q in priors.items()}
        for power in (.5, 1.):
            name = f"label_{method}_{'half' if power == .5 else 'full'}"
            prediction = baseline.copy()
            for part in ("dev_random", "dev_shift", "audit_random", "audit_shift"):
                factor = np.clip(priors[part] / prior, .25, 4.) ** power
                prediction[split[part]] = normalize(baseline[split[part]] * factor)
            test = normalize(baseline_test * (np.clip(priors["official_test_unlabeled"] / prior, .25, 4.) ** power))
            np.savez_compressed(output / f"{name}.npz", prediction=prediction, test=test)
            scores = {part: macro(y[split[part]], prediction[split[part]]) for part in baseline_scores}
            gains = {part: scores[part] - baseline_scores[part] for part in baseline_scores}
            gate_gain = macro(y[gate], prediction[gate]) - baseline_gate
            accepted = gains["valid"] >= .003 and gate_gain >= .003 and gains["dev_shift"] >= -.003 and gains["dev_random"] >= -.003
            choices.append({"name": name, "kind": "label_shift", "method": method, "power": power,
                            "scores": scores, "gains": gains, "gate_gain": gate_gain, "accepted": accepted})
    candidate = max((v for v in choices if v["accepted"]), key=lambda v: v["scores"]["valid"], default=None)
    incumbent = frozen["selected"]
    if candidate is not None and (incumbent is None or candidate["scores"]["valid"] > incumbent["scores"]["valid"]):
        frozen["selected"] = candidate
    frozen["label_shift_choices"] = choices
    frozen["label_shift_checked"] = True
    save(output / "frozen_selection.json", frozen)
    save(output / "label_shift_report.json", {"classes": list(classes), "source_train_prior": prior.tolist(),
                                               "temperature": temperature, "soft_confusion": soft_confusion.tolist(),
                                               "confusion_condition_number": float(np.linalg.cond(soft_confusion)),
                                               "prior_estimates": estimates, "choices": choices,
                                               "calibration_rows": len(calibration), "independent_random_gate_rows": len(gate),
                                               "audit_labels_used": False, "test_labels_available": False})
    print(json.dumps({"temperature": temperature, "choices": choices, "selected": frozen["selected"]}), flush=True)


def audit(output):
    """One frozen comparison; bootstrap resamples feature groups, not rows."""
    joint = json.loads((output / "joint_freeze.json").read_text())
    for entry in joint["files"]:
        path = ROOT / entry["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise RuntimeError(f"Frozen artifact changed: {path}")
    frozen = json.loads((output / "frozen_selection.json").read_text())
    y, classes = pd.factorize(pd.read_csv(SOURCE, usecols=["attack_cat"]).attack_cat, sort=True)
    with np.load(output / "split.npz") as z:
        split = {key: z[key] for key in z.files}
    with np.load(output / "domain.npz") as z:
        groups = z["groups"]
    with np.load(output / "baseline_lgb.npz") as z:
        baseline = .8 * z["prediction"]
    with np.load(output / "baseline_et.npz") as z:
        et = z["prediction"]
        baseline += .2 * et
    selected = frozen["selected"]
    if selected is None:
        proposal = baseline
    else:
        with np.load(output / f"{selected['name']}.npz") as z:
            p = z["prediction"]
        proposal = p if selected.get("kind") == "label_shift" else (
            baseline * (1 - selected["strength"]) + (.8 * p + .2 * et) * selected["strength"])
    report = {"selected": selected, "joint_freeze_sha256": hashlib.sha256((output / "joint_freeze.json").read_bytes()).hexdigest(),
              "official_test_labels_used": False, "source_of_audit_labels": "provided training CSV",
              "audits": {}, "limitations": ["Both audits are source-data proxies, not official-test scores.",
                                                  "The broader historical project has already used these training data.",
                                                  "Bootstrap intervals condition on the fitted models and current partition."]}
    def per_class(truth, hard, weight):
        actual = np.bincount(truth, weights=weight, minlength=len(classes))
        predicted = np.bincount(hard, weights=weight, minlength=len(classes))
        tp = np.bincount(truth[truth == hard], weights=weight[truth == hard], minlength=len(classes))
        return 2. * tp / np.maximum(actual + predicted, 1e-15)
    for part in ("audit_random", "audit_shift", "audit"):
        idx = split[part]
        truth, before, after = y[idx], baseline[idx].argmax(axis=1), proposal[idx].argmax(axis=1)
        before_class = per_class(truth, before, np.ones(len(idx)))
        after_class = per_class(truth, after, np.ones(len(idx)))
        _, group_index = np.unique(groups[idx], return_inverse=True)
        n_groups = int(group_index.max()) + 1
        rng = np.random.default_rng(SEED + len(idx))
        gains = []
        for _ in range(400):
            multiplicity = np.bincount(rng.integers(n_groups, size=n_groups), minlength=n_groups)
            weight = multiplicity[group_index].astype(float)
            gains.append(float(np.mean(per_class(truth, after, weight) - per_class(truth, before, weight))))
        counts = np.bincount(truth, minlength=len(classes))
        supported = counts >= 50
        report["audits"][part] = {"rows": len(idx), "groups": n_groups,
            "baseline_macro_f1": float(before_class.mean()), "proposal_macro_f1": float(after_class.mean()),
            "gain": float(np.mean(after_class - before_class)), "paired_group_bootstrap_95ci": np.quantile(gains, [.025, .975]).tolist(),
            "bootstrap_fraction_positive": float(np.mean(np.asarray(gains) > 0)),
            "gain_on_classes_with_at_least_50_examples": float(np.mean((after_class - before_class)[supported])),
            "per_class": {str(label): {"count": int(counts[c]), "baseline_f1": float(before_class[c]),
                                       "proposal_f1": float(after_class[c]), "gain": float(after_class[c] - before_class[c])}
                          for c, label in enumerate(classes)}}
    report["both_distribution_gains_positive"] = all(report["audits"][part]["gain"] > 0 for part in ("audit_random", "audit_shift"))
    save(output / "audit_results.json", report)
    print(json.dumps({part: {k: v for k, v in values.items() if k != "per_class"} for part, values in report["audits"].items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "train", "label-shift", "audit"])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    {"prepare": prepare, "train": train, "label-shift": label_shift, "audit": audit}[args.action](args.output)
