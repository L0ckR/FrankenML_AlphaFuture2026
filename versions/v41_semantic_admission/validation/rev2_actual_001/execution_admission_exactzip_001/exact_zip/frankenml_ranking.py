"""Query-level ranking evidence and one reserved confirmation comparison.

The unit of uncertainty is a whole query, never an individual document. Bounds
computed on adaptively reused validation predictions are descriptive stability
checks, not independent confirmation or a guarantee of generalisation.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from frankenml_metrics import normalize_metric, score_predictions, validate_predictions


def _query_rows(groups, rows: int) -> list[np.ndarray]:
    query = np.asarray(groups)
    if query.ndim != 1 or len(query) != rows or pd.isna(query).any() or not rows:
        raise ValueError("Ranking evidence needs aligned, nonmissing query groups")
    codes, unique = pd.factorize(query, sort=False)
    order = np.argsort(codes, kind="stable")
    return list(np.split(order, np.cumsum(np.bincount(codes, minlength=len(unique)))[:-1]))


def querywise_ndcg(y, prediction, groups, metric: str) -> dict[str, np.ndarray]:
    """Return private arrays in first-seen query order, using the task contract.

    Equal scores average all tie permutations. Singleton and zero-gain queries
    score one, matching ``score_predictions``; each query has equal final weight.
    """
    metric = normalize_metric(metric)
    if not metric.startswith("ndcg_at_"):
        raise ValueError("Query evidence supports NDCG only")
    truth = np.asarray(y, dtype=float)
    pred = validate_predictions(prediction, len(truth), "ranking")
    if (truth.ndim != 1 or not len(truth) or not np.isfinite(truth).all()
            or np.any(truth < 0) or np.any(truth > 30)):
        raise ValueError("Ranking relevance must be finite and in [0, 30]")
    rows = _query_rows(groups, len(truth))
    scores, sizes, informative, zero_gain = [], [], [], []
    for ix in rows:
        scores.append(score_predictions(truth[ix], pred[ix], metric,
                                        groups=np.zeros(len(ix), dtype=np.int8)))
        sizes.append(len(ix))
        informative.append(len(ix) > 1 and bool(np.ptp(truth[ix]) > 0))
        zero_gain.append(not bool(np.any(truth[ix] > 0)))
    return {"scores": np.asarray(scores, dtype=float), "sizes": np.asarray(sizes, dtype=int),
            "informative": np.asarray(informative, dtype=bool),
            "zero_gain": np.asarray(zero_gain, dtype=bool)}


def _paired_summary(delta, *, confidence: float = .90) -> dict[str, Any]:
    delta = np.asarray(delta, dtype=float)
    if delta.ndim != 1 or not len(delta) or not np.isfinite(delta).all():
        raise ValueError("Query differences must be a nonempty finite vector")
    if not .5 < confidence < 1.:
        raise ValueError("Confidence level must lie strictly between 0.5 and 1")
    n = len(delta)
    mean = float(np.mean(delta))
    standard_error = float(np.std(delta, ddof=1) / np.sqrt(n)) if n > 1 else None
    margin = (float(student_t.ppf((1. + confidence) / 2., n - 1)) * standard_error
              if standard_error is not None else None)
    return {
        "queries": n, "mean_delta": mean, "standard_error": standard_error,
        "confidence_level": confidence,
        "descriptive_interval": [mean - margin, mean + margin] if margin is not None else None,
        "improved_queries": int(np.count_nonzero(delta > 1e-12)),
        "worsened_queries": int(np.count_nonzero(delta < -1e-12)),
        "unchanged_queries": int(np.count_nonzero(np.abs(delta) <= 1e-12)),
        "median_delta": float(np.median(delta)),
        "worst_decile_delta": float(np.quantile(delta, .1)),
    }


def paired_query_comparison(y, candidate, baseline, groups, metric: str, *,
                            confidence: float = .90) -> dict[str, Any]:
    """Aggregate paired differences without exposing labels or query identifiers."""
    child = querywise_ndcg(y, candidate, groups, metric)
    parent = querywise_ndcg(y, baseline, groups, metric)
    delta = child["scores"] - parent["scores"]
    by_size = []
    for low, high in ((1, 1), (2, 5), (6, 10), (11, 25), (26, np.inf)):
        mask = (child["sizes"] >= low) & (child["sizes"] <= high)
        if mask.any():
            by_size.append({"query_size": f"{low}..{int(high) if np.isfinite(high) else 'inf'}",
                            "queries": int(mask.sum()), "mean_delta": float(delta[mask].mean())})
    return {
        "available": True, "metric": normalize_metric(metric),
        "scope": "inner_validation_only", "unit": "whole_query",
        "candidate_score": float(child["scores"].mean()),
        "baseline_score": float(parent["scores"].mean()),
        **_paired_summary(delta, confidence=confidence),
        "informative_queries": int(child["informative"].sum()),
        "zero_gain_queries": int(child["zero_gain"].sum()), "by_query_size": by_size,
        "interpretation": "Paired query variation on reused inner validation; not an independent significance test, causal effect, or outer-quality guarantee.",
    }


def partition_queries(groups, seed: int, *, folds: int = 3) -> np.ndarray:
    """Assign entire queries to deterministic balanced blocks without labels.

    Hash ordering makes assignments invariant to input row order. This partitions
    existing validation predictions; it does not refit models or make them OOF.
    """
    query = np.asarray(groups)
    _query_rows(query, len(query))
    if not 2 <= int(folds) <= 10:
        raise ValueError("Query block count must be in 2..10")
    unique = pd.unique(query)
    if len(unique) < folds:
        raise ValueError("Fewer queries than requested blocks")
    def key(value):
        if isinstance(value, np.generic):
            value = value.item()
        serialized = json.dumps([int(seed), type(value).__name__, value], default=str,
                                ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(serialized.encode()).hexdigest()
    assignments = {q: i % folds for i, q in enumerate(sorted(unique, key=key))}
    return np.asarray([assignments[q] for q in query], dtype=np.int8)



def make_ranking_confirmation_split(train_idx, valid_idx, groups, *, seed: int = 2026,
                                    fraction: float = .2, min_queries: int = 10):
    """Reserve query groups from training before search, without consulting labels.

    Existing search-validation rows stay unchanged. If either validation or the
    remaining training set is too small, return an empty confirmation partition.
    The caller must never reveal confirmation labels, scores or early stopping
    feedback until one final challenger/baseline comparison has been locked.
    """
    query = np.asarray(groups)
    _query_rows(query, len(query))
    train = np.asarray(train_idx, dtype=int)
    valid = np.asarray(valid_idx, dtype=int)
    if (train.ndim != 1 or valid.ndim != 1 or not len(train) or not len(valid)
            or len(np.unique(train)) != len(train) or len(np.unique(valid)) != len(valid)
            or np.any(train < 0) or np.any(valid < 0)
            or np.any(train >= len(query)) or np.any(valid >= len(query))):
        raise ValueError("Invalid row indices for ranking confirmation")
    train_queries, valid_queries = pd.unique(query[train]), pd.unique(query[valid])
    if set(train_queries) & set(valid_queries):
        raise ValueError("Search training and validation queries must be disjoint")
    if not 0 < fraction < .5 or min_queries < 2:
        raise ValueError("Invalid ranking confirmation partition settings")
    reserve_count = max(min_queries, int(np.ceil(len(train_queries) * fraction)))
    info = {"kind": "reserved_query_confirmation", "enabled": False,
            "label_access": "one_final_locked_comparison_only", "seed": int(seed),
            "fraction_of_training_queries": float(fraction), "minimum_queries": int(min_queries),
            "original_train_queries": len(train_queries), "search_validation_queries": len(valid_queries),
            "fit_queries": len(train_queries), "confirmation_queries": 0}
    if len(valid_queries) < min_queries or len(train_queries) - reserve_count < min_queries:
        info["reason"] = "Insufficient disjoint queries; retain the clean baseline at finalization"
        return train.copy(), np.array([], dtype=int), info
    # Stable hash order preserves the reservation when rows are reordered.
    def key(value):
        if isinstance(value, np.generic):
            value = value.item()
        serialized = json.dumps([int(seed), type(value).__name__, value], default=str,
                                ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(serialized.encode()).hexdigest()
    chosen = set(sorted(train_queries, key=key)[:reserve_count])
    mask = np.array([group in chosen for group in query[train]], dtype=bool)
    fit, confirmation = np.sort(train[~mask]), np.sort(train[mask])
    info.update(enabled=True, fit_queries=len(train_queries) - reserve_count,
                confirmation_queries=reserve_count, fit_rows=len(fit), confirmation_rows=len(confirmation),
                confirmation_query_overlap_with_fit=0, confirmation_query_overlap_with_search_validation=0)
    return fit, confirmation, info


def ranking_confirmation_decision(y, candidate, baseline, groups, metric: str, *,
                                  min_queries: int = 10) -> dict[str, Any]:
    """One predeclared comparison of two already locked ranking predictions.

    A positive mean alone is insufficient: the lower endpoint of the paired
    query-level 90% t interval must exceed 1e-5. This is an approximate uncertainty
    guard, conditional on independent query units; no outer-quality guarantee is
    claimed. Do not optimize weights or compare more candidates on these labels.
    """
    evidence = paired_query_comparison(y, candidate, baseline, groups, metric, confidence=.90)
    interval = evidence["descriptive_interval"]
    enough = evidence["informative_queries"] >= min_queries
    accepted = bool(enough and interval is not None and interval[0] > 1e-5)
    if not enough:
        reason = "Insufficient informative confirmation queries"
    elif evidence["mean_delta"] <= 0:
        reason = "Locked challenger did not improve confirmation NDCG"
    elif not accepted:
        reason = "Improvement is smaller than the paired query uncertainty margin"
    else:
        reason = "Locked challenger passes the single confirmation comparison"
    evidence.update(
        accepted=accepted, reason=reason, kind="single_reserved_query_confirmation",
        scope="reserved_confirmation_queries", minimum_informative_queries=int(min_queries),
        comparison_count=1, confidence_level=.90, required_lower_bound=1e-5,
        query_t_interval=evidence.pop("descriptive_interval"),
        interpretation="A single locked comparison on previously unused query groups; approximate paired-query uncertainty assuming independent queries, not an outer-quality guarantee. Confirmation labels must never select new weights, features or trials.")
    return evidence
