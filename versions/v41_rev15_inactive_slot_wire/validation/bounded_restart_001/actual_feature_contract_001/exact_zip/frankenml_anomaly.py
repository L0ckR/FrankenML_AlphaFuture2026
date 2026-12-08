"""Label-free anomaly research diagnostics, never an estimate of ROC AUC.

Robustness is a feasibility check, not a substitute for missing outcome labels.
The final rule retains a fixed baseline and caps all exploratory influence.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def perturbation_probe(model, X_train, X_valid, prediction, seed=42):
    """Measure score sensitivity to small numeric perturbations on heldout X.

    Fits no model and never receives target labels. Numeric noise scale is fit
    on training features. Inputs are the model frame AFTER generated feature
    code; this does not test that code's end-to-end sensitivity to raw inputs.
    This check cannot establish anomaly-detection quality.
    """
    if X_valid is None or len(X_valid) < 8:
        return {"available": False, "reason": "fewer_than_eight_probe_rows"}
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(X_valid), min(512, len(X_valid)), replace=False))
    probe = X_valid.iloc[indices].copy()
    changed = 0
    for column in X_train.columns.intersection(probe.columns):
        if not pd.api.types.is_numeric_dtype(X_train[column]) or pd.api.types.is_bool_dtype(X_train[column]):
            continue
        values = pd.to_numeric(X_train[column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        finite = values[np.isfinite(values)]
        if len(finite) < 8 or np.unique(finite).size < 8:
            continue
        scale = float(np.quantile(finite, .75) - np.quantile(finite, .25))
        if not scale > 0:
            continue
        current = pd.to_numeric(probe[column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        probe[column] = current + rng.normal(0., .01 * scale, len(probe))
        changed += 1
    if changed == 0:
        return {"available": False, "reason": "no_perturbable_numeric_columns",
                "rows": len(indices), "perturbed_numeric_columns": 0, "labels_used": False,
                "scope": "model_input_after_generated_features"}
    original = np.asarray(prediction, dtype=float)[indices]
    perturbed = np.asarray(model.predict(probe), dtype=float)
    finite = bool(np.isfinite(perturbed).all())
    correlation = (float(spearmanr(original, perturbed).statistic)
                   if finite and np.unique(original).size > 1 and np.unique(perturbed).size > 1 else None)
    return {"available": True, "rows": len(indices), "perturbed_numeric_columns": changed,
            "noise_scale": "0.01 * training_feature_IQR", "rank_correlation": correlation,
            "finite": finite, "labels_used": False, "scope": "model_input_after_generated_features",
            "interpretation": "Model sensitivity to small feature noise only; generated code is not reapplied to perturbed raw inputs. Not AUC, precision, recall or proof of quality."}


def anomaly_diagnostics(X_train, X_valid, prediction, *, baseline=None, probe=None):
    scores = np.asarray(prediction, dtype=float).reshape(-1)
    if len(scores) != len(X_valid) or not np.isfinite(scores).all():
        raise ValueError("Anomaly diagnostics require aligned finite scores")
    unique = int(np.unique(scores).size)
    nondegenerate = len(scores) >= 8 and unique >= 3 and float(np.ptp(scores)) > 1e-10
    result = {"labels_used": False, "external_quality_observable": False,
              "score_direction": "higher_is_more_anomalous", "scores_are_probabilities": False,
              "rows": len(scores), "unique_scores": unique, "nondegenerate": nondegenerate,
              "score_quantiles": dict(zip(["min", "p25", "p50", "p75", "p95", "max"],
                                          map(float, np.quantile(scores, [0, .25, .5, .75, .95, 1])))),
              "perturbation_probe": probe or {"available": False},
              "interpretation": "Descriptions of model scores; the highest-score rows are not known true anomalies."}
    if baseline is not None:
        baseline = np.asarray(baseline, dtype=float)
        if len(baseline) != len(scores):
            raise ValueError("Baseline anomaly scores are not aligned")
        result["baseline_rank_correlation"] = (float(spearmanr(scores, baseline).statistic)
                                               if unique > 1 and np.unique(baseline).size > 1 else None)
    if nondegenerate:
        top = scores >= np.quantile(scores, .95)
        if top.sum() >= 3 and (~top).sum() >= 3:
            contrasts = []
            for column in X_train.columns.intersection(X_valid.columns):
                if not pd.api.types.is_numeric_dtype(X_train[column]):
                    continue
                train = pd.to_numeric(X_train[column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
                valid = pd.to_numeric(X_valid[column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
                clean = train[np.isfinite(train)]
                a, b = valid[top & np.isfinite(valid)], valid[~top & np.isfinite(valid)]
                if len(clean) < 8 or min(len(a), len(b)) < 3:
                    continue
                scale = float(np.quantile(clean, .75) - np.quantile(clean, .25))
                if scale > 0:
                    delta = float((np.median(a) - np.median(b)) / scale)
                    contrasts.append({"feature": str(column), "top_score_median_minus_rest_in_train_IQR": delta})
            result["top_score_feature_contrasts"] = sorted(contrasts, key=lambda x: -abs(x["top_score_median_minus_rest_in_train_IQR"]))[:6]
    return result


def exploratory_anomaly_selection(successes, *, baseline_index=0, max_exploratory=2):
    """Fixed 75% anchor + at most 25% validated LLM exploration, no quality rank.

    Earlier admissible independent proposals are retained; repeated models and
    nearly identical score orderings cannot buy extra ensemble weight. The rule
    is fixed before evaluation, not selected with hidden anomaly labels.
    """
    n = len(successes)
    if not n:
        raise ValueError("No trained anomaly candidates")
    weights = np.zeros(n)
    if baseline_index is None:
        # No initial baseline survived. Preserve a usable trained prediction,
        # but do not disguise the first survivor as the fixed built-in anchor.
        weights[0] = 1.
        return {"weights": weights, "prediction": np.asarray(successes[0][1]), "score": None,
                "single_best_index": 0, "single_best_score": None,
                "guard": {"kind": "emergency_first_successful_model", "labels_used": False,
                          "quality_selected": False, "reason": "no_initial_builtin_anchor_succeeded",
                          "limitation": "Fixed-baseline exploration protection is unavailable."}}
    baseline = np.asarray(successes[baseline_index][1], dtype=float)
    chosen, seen, rejected = [], {successes[baseline_index][0].get("semantic_fingerprint")}, []
    for i, (record, valid, _) in enumerate(successes):
        if i == baseline_index or record.get("origin") != "llm":
            continue
        detail = record.get("diagnostics", {}).get("anomaly", {})
        probe = detail.get("perturbation_probe", {})
        key = record.get("semantic_fingerprint")
        reason = None
        if key in seen:
            reason = "semantic_duplicate"
        elif not detail.get("nondegenerate"):
            reason = "degenerate_scores"
        elif (not probe.get("available") or not probe.get("finite")
              or probe.get("perturbed_numeric_columns", 0) < 1):
            reason = "robustness_not_observed"
        elif (probe.get("rank_correlation") is None or not np.isfinite(probe["rank_correlation"])
              or probe["rank_correlation"] < .8):
            reason = "sensitive_to_small_feature_noise"
        else:
            prior = [baseline] + [successes[j][1] for j in chosen]
            if any(np.array_equal(valid, old) or float(spearmanr(valid, old).statistic) > .9999 for old in prior):
                reason = "duplicate_score_ordering"
        if reason:
            rejected.append({"trial_id": record["trial_id"], "reason": reason})
            continue
        seen.add(key)
        chosen.append(i)
        if len(chosen) >= max_exploratory:
            break
    weights[baseline_index] = .75 if chosen else 1.
    for i in chosen:
        weights[i] = .25 / len(chosen)
    pred = sum(w * valid for w, (_, valid, _) in zip(weights, successes) if w)
    return {"weights": weights, "prediction": pred, "score": None,
            "single_best_index": baseline_index, "single_best_score": None,
            "guard": {"kind": "fixed_bounded_label_free_exploration", "baseline_weight": float(weights[baseline_index]),
                      "exploratory_weight_cap": .25, "admitted_trial_ids": [successes[i][0]["trial_id"] for i in chosen],
                      "rejected": rejected, "labels_used": False, "quality_selected": False,
                      "limitation": "Stability and nondegeneracy do not establish detection quality; exploration may hurt."}}
