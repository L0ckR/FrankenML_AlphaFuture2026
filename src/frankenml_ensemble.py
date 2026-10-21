"""Convex prediction ensembles and guarded low-dimensional postprocessing."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from frankenml_metrics import score_predictions, direction


def _utility(y, p, metric, groups=None):
    s = float(score_predictions(y, p, metric, groups=groups))
    return -s if direction(metric) == "minimize" else s


def _blend(predictions, weights):
    result = np.zeros_like(np.asarray(predictions[0]), dtype=np.float64)
    for prediction, weight in zip(predictions, weights):
        if weight:
            result += weight * np.asarray(prediction)
    return result


def convex_ensemble(y, predictions: list, metric: str, max_models: int = 3, *, groups=None) -> dict:
    """Greedy sparse convex selection; single best is always a feasible solution.

    Predictions must cover exactly the same held-out rows. No metrics from smoke
    runs or a different split can be passed into this function by the engine.
    """
    utilities = [_utility(y, p, metric, groups) for p in predictions]
    best = int(np.argmax(utilities))
    weights = np.zeros(len(predictions), dtype=float)
    weights[best] = 1.
    current = np.asarray(predictions[best], dtype=np.float64)
    best_utility = utilities[best]
    for _ in range(max(1, max_models * 2)):
        move = None
        active = int(np.count_nonzero(weights))
        for i, p in enumerate(predictions):
            if weights[i] == 0 and active >= max_models:
                continue
            for alpha in (.1, .2, .35, .5, .65):
                proposed = current * (1 - alpha) + np.asarray(p) * alpha
                value = _utility(y, proposed, metric, groups)
                if value > best_utility + max(1e-7, abs(best_utility) * 1e-5):
                    move = (i, alpha, proposed, value)
                    best_utility = value
        if move is None:
            break
        i, alpha, current, best_utility = move
        weights *= (1 - alpha)
        weights[i] += alpha
    weights[weights < 1e-8] = 0
    weights /= weights.sum()
    current = _blend(predictions, weights)
    return {"weights": weights, "prediction": current,
            "score": float(score_predictions(y, current, metric, groups=groups)),
            "single_best_index": best,
            "single_best_score": float(score_predictions(y, predictions[best], metric, groups=groups))}


def query_rank_normalize(prediction, groups):
    """Monotone per-query percentile ranks make different ranker scales comparable."""
    import pandas as pd
    p = np.asarray(prediction, dtype=float).reshape(-1)
    if groups is None or len(groups) != len(p):
        raise ValueError("Query normalization requires aligned groups")
    table = pd.DataFrame({"query": np.asarray(groups), "score": p})
    return table.groupby("query", sort=False)["score"].rank(method="average", pct=True).to_numpy()


def apply_postprocess(pred, state: dict | None):
    p = np.asarray(pred, dtype=np.float64).copy()
    if not state or state.get("kind") == "identity":
        return p
    if state.get("kind") == "class_prior":
        p *= np.asarray(state["multipliers"], dtype=float)[None, :]
        p = np.maximum(p, 1e-15)
        p /= p.sum(axis=1, keepdims=True)
        return p
    return p


def guarded_postprocess(y, pred, metric: str, class_counts=None, seed=2026, groups=None) -> dict:
    """A single class-prior exponent, accepted on a separate calibration gate.

    This avoids unconstrained class-by-class threshold search on a small holdout.
    It is still model selection on internal validation, never a test score.
    """
    y, p = np.asarray(y), np.asarray(pred)
    identity = {"kind": "identity", "accepted": False}
    if metric not in {"macro_f1", "balanced_accuracy", "f1"} or p.ndim != 2 or len(y) < 800:
        return identity
    counts = np.bincount(y.astype(int), minlength=p.shape[1])
    if np.count_nonzero(counts) < 2 or counts[counts > 0].min() < 4:
        return identity
    priors = np.asarray(class_counts if class_counts is not None else counts, dtype=float)
    priors = np.maximum(priors, 1.) / max(float(np.maximum(priors, 1.).sum()), 1.)
    if groups is not None and len(np.unique(groups)) < len(y):
        tune, gate = next(StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
                          .split(np.zeros(len(y)), y, groups))
        gate_kind = "grouped"
        if len(np.unique(y[tune])) != len(np.unique(y)) or len(np.unique(y[gate])) != len(np.unique(y)):
            return {**identity, "reason": "A calibration partition lacks a class"}
    else:
        tune, gate = train_test_split(np.arange(len(y)), test_size=.5, stratify=y, random_state=seed)
        gate_kind = "stratified"
    exponents = [-.2, -.1, 0., .1, .2, .35, .5]
    possibilities = []
    for exponent in exponents:
        multipliers = np.clip(priors ** (-exponent), .2, 5.)
        candidate = {"kind": "class_prior", "exponent": exponent, "multipliers": multipliers.tolist()}
        transformed = apply_postprocess(p, candidate)
        possibilities.append((_utility(y[tune], transformed[tune], metric), abs(exponent), candidate, transformed))
    possibilities.sort(key=lambda z: (-z[0], z[1]))
    _, _, candidate, transformed = possibilities[0]
    gain = _utility(y[gate], transformed[gate], metric) - _utility(y[gate], p[gate], metric)
    full_gain = _utility(y, transformed, metric) - _utility(y, p, metric)
    if gain > .0005 and full_gain > .0005 and candidate["exponent"] != 0.:
        return {**candidate, "accepted": True, "gate_gain": float(gain), "validation_gain": float(full_gain),
                "tune_rows": len(tune), "gate_rows": len(gate), "gate_kind": gate_kind}
    return {**identity, "gate_gain": float(gain), "validation_gain": float(full_gain), "gate_kind": gate_kind}

