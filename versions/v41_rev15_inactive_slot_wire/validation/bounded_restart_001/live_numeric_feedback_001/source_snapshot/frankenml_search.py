"""Original portfolio, greedy and cost-aware experiment-graph policies.

These are lightweight adaptations of published ideas, not implementations copied
from AIDE, MARS, MLEvolve or any existing AutoML/agent package.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import sys
import time
from collections import deque
from frankenml_journal import fingerprint
from frankenml_candidates import effective_config, effective_diff, semantic_fingerprint
from frankenml_tabm import TABM_PARAMS, normalize_tabm_params

FAMILIES = {"llm_ensemble", "tabm", "catboost", "lightgbm", "xgboost", "extra_trees", "linear", "histgb", "text_linear",
            "gaussian_nb", "linear_svm", "knn",
            "kmeans", "minibatch_kmeans", "gaussian_mixture", "anomaly_ensemble", "isolation_forest",
            "ecod", "lof", "lightgbm_ranker", "catboost_ranker"}
# Scheduling priors until this run has usable elapsed-time observations. These
# are neither learned performance estimates nor per-fit time limits. Ensembles
# derive their cost from members and their fixed number of underlying fits.
COLD_COST_SECONDS = {
    "tabm": 120., "lightgbm": 35., "catboost": 110., "xgboost": 70.,
    "gaussian_nb": 5., "linear_svm": 20., "knn": 20.,
    "extra_trees": 65., "histgb": 60., "linear": 20., "text_linear": 25.,
    "kmeans": 5., "minibatch_kmeans": 5., "gaussian_mixture": 10., "anomaly_ensemble": 15.,
    "isolation_forest": 10., "ecod": 5., "lof": 20., "lightgbm_ranker": 25., "catboost_ranker": 50.,
}
PARAMS = {
    "tabm": set(TABM_PARAMS),
    "llm_ensemble": set(),
    "gaussian_nb": {"var_smoothing", "multiclass_strategy"},
    "linear_svm": {"C", "tol", "max_iter", "loss", "epsilon", "multiclass_strategy"},
    "knn": {"n_neighbors", "weights", "p"},
    "catboost": {"iterations", "n_estimators", "depth", "learning_rate", "l2_leaf_reg", "random_strength", "bagging_temperature", "border_count", "rsm", "subsample", "bootstrap_type", "grow_policy", "min_data_in_leaf", "max_leaves", "one_hot_max_size", "leaf_estimation_iterations", "model_size_reg", "early_stopping_rounds", "best_iteration"},
    "lightgbm": {"n_estimators", "iterations", "num_leaves", "learning_rate", "max_depth", "min_child_samples", "min_child_weight", "reg_alpha", "reg_lambda", "colsample_bytree", "subsample", "subsample_freq", "max_bin", "extra_trees", "path_smooth", "min_split_gain", "cat_smooth", "cat_l2", "max_cat_threshold", "max_cat_to_onehot", "min_data_in_bin", "linear_tree", "early_stopping_rounds", "best_iteration", "residual_loss", "objective"},
    "xgboost": {"n_estimators", "iterations", "max_depth", "learning_rate", "min_child_weight", "reg_alpha", "reg_lambda", "subsample", "colsample_bytree", "colsample_bylevel", "max_bin", "gamma", "max_leaves", "grow_policy", "max_cat_to_onehot", "max_cat_threshold", "early_stopping_rounds", "best_iteration"},
    "extra_trees": {"n_estimators", "max_depth", "max_features", "min_samples_leaf", "min_samples_split", "bootstrap", "max_samples", "criterion", "best_iteration"},
    "linear": {"C", "alpha", "max_iter", "tol", "solver", "penalty", "l1_ratio"},
    "histgb": {"max_iter", "n_estimators", "max_leaf_nodes", "learning_rate", "l2_regularization", "min_samples_leaf", "max_depth", "max_bins", "max_features", "early_stopping_rounds", "best_iteration"},
    "text_linear": {"C", "alpha", "max_iter", "tol", "best_iteration"},
    "kmeans": {"n_clusters", "n_init", "max_iter", "tol"},
    "minibatch_kmeans": {"n_clusters", "n_init", "max_iter", "batch_size", "tol"},
    "gaussian_mixture": {"n_clusters", "covariance_type", "reg_covar", "max_iter", "n_init", "tol"},
    "anomaly_ensemble": {"n_estimators", "max_samples", "max_features", "include_lof", "n_neighbors"},
    "isolation_forest": {"n_estimators", "max_samples", "max_features"},
    "ecod": set(), "lof": {"n_neighbors", "p"},
    "lightgbm_ranker": {"n_estimators", "num_leaves", "learning_rate", "max_depth", "min_child_samples", "reg_lambda", "reg_alpha", "colsample_bytree", "subsample", "subsample_freq", "objective", "lambdarank_truncation_level", "lambdarank_norm", "early_stopping_rounds", "best_iteration"},
    "catboost_ranker": {"iterations", "n_estimators", "depth", "learning_rate", "l2_leaf_reg", "random_strength", "border_count", "early_stopping_rounds", "best_iteration"},
}


def _positive_elapsed(value):
    """Ignore absent/corrupt timing metadata without inventing a zero cost."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        seconds = float(value)
    except OverflowError:
        return None
    return seconds if math.isfinite(seconds) and seconds > 0. else None


def _completed_utility(record):
    """Capacity-limited finite predictions are not completed quality evidence."""
    from frankenml_secondary_budget import completed_secondary_fit
    utility = record.get("utility")
    return completed_secondary_fit({**record, "score": utility})


def sanitize(candidate: dict, *, refit: bool = False) -> dict:
    if not isinstance(candidate, dict) or candidate.get("family") not in FAMILIES:
        raise ValueError("Unsupported candidate family")
    from frankenml_candidates import validate_candidate_semantics
    validate_candidate_semantics(candidate)
    c = copy.deepcopy(candidate)
    # These describe one measured execution, never an inheritable recipe.
    # The engine recomputes them after each mutation and before every fit.
    for key in ("effective_config", "semantic_fingerprint", "effective_parent_diff"):
        c.pop(key, None)
    family = c["family"]
    if family == "llm_ensemble":
        from frankenml_candidates import normalize_ensemble_spec
        allowed = {"family", "params", "features", "target_transform", "class_weight_power", "ensemble",
                   "hypothesis", "origin", "parent_id", "reference_ids", "evidence_claims", "evidence_audit",
                   "changed_component", "column_validation", "proposal_provenance",
                   "parent_proposal_provenance_reference"}
        if set(c) - allowed:
            raise ValueError("Unknown or inactive top-level ensemble controls")
        if c.get("params", {}) != {} or c.get("features", {}) != {} or c.get("target_transform", "none") != "none":
            raise ValueError("Ensembles execute only their nested member recipes")
        power = c.get("class_weight_power", 0.)
        if isinstance(power, bool) or not isinstance(power, (int, float)) or not math.isfinite(power) or power != 0:
            raise ValueError("Top-level ensemble class weighting is inactive")
        c["ensemble"] = normalize_ensemble_spec(c.get("ensemble"))
        c.update(params={}, features={}, target_transform="none", class_weight_power=0.)
        ids = [member["trial_id"] for member in c["ensemble"]["members"]]
        c["parent_id"], c["reference_ids"] = ids[0], ids[1:]
        c["hypothesis"] = str(c.get("hypothesis", "Evaluate a fixed ensemble hypothesis"))[:2500]
        origin = c.get("origin", "llm")
        if origin == "builtin":
            if (c["ensemble"]["method"] != "blend" or c["ensemble"].get("weight_mode", "fixed") != "fixed"
                    or any(key in c for key in ("evidence_claims", "evidence_audit", "proposal_provenance"))):
                raise ValueError("An automatic ensemble is a fixed blend without fabricated LLM claims")
        elif origin != "llm":
            raise ValueError("Unknown ensemble origin")
        c["origin"] = origin
        return c
    source = c.get("params", {})
    if not isinstance(source, dict):
        raise ValueError("params must be an object")
    if family == "lightgbm" and "objective" in source:
        if (not isinstance(source["objective"], str)
                or source["objective"] not in {"multiclass", "multiclassova"}):
            raise ValueError("LightGBM objective must be multiclass or multiclassova")
    c["params"] = {k: v for k, v in source.items() if k in PARAMS[family] and isinstance(v, (int, float, str, bool, type(None)))}
    p = c["params"]
    if "residual_loss" in p and p["residual_loss"] not in {"squared", "fair"}:
        raise ValueError("Unsupported historical residual loss")
    if any(isinstance(v, (int, float)) and not math.isfinite(v) for v in p.values()):
        raise ValueError("Model parameters must be finite")
    for key in ("iterations", "n_estimators", "max_iter"):
        if key in p:
            p[key] = min(1200 if family == "extra_trees" else 6000,
                         max(1 if refit else 20, int(p[key])))
    for key in ("depth", "max_depth"):
        if key in p and p[key] is not None:
            if key == "max_depth" and int(p[key]) <= 0:
                p[key] = -1 if family in {"lightgbm", "lightgbm_ranker"} else None
            else:
                limit = 32 if family == "extra_trees" else 10 if family in {"catboost", "catboost_ranker"} else 12
                p[key] = min(limit, max(2, int(p[key])))
    if "num_leaves" in p:
        p["num_leaves"] = min(1024, max(4, int(p["num_leaves"])))
    if "learning_rate" in p and family != "tabm":
        p["learning_rate"] = max(.003, min(.5, float(p["learning_rate"])))
    if family == "tabm":
        c["params"], _ = normalize_tabm_params(p)
    c["features"] = c.get("features", {})
    if not isinstance(c["features"], dict):
        raise ValueError("features must be an object")
    if "cleaning" in c:
        from frankenml_cleaning import normalize_cleaning_config
        cleaning = normalize_cleaning_config(c["cleaning"])
        if cleaning["method"] != "none":
            if family not in {"catboost", "lightgbm", "xgboost", "extra_trees", "linear", "histgb",
                              "text_linear", "gaussian_nb", "linear_svm", "knn", "tabm"}:
                raise ValueError("Training-row cleaning supports supervised classification/regression only")
            c["cleaning"] = cleaning
        else:
            c.pop("cleaning")
    if c["features"].get("domain_weighting", "none") not in ("none", "conditional"):
        raise ValueError("Unsupported domain weighting mode")
    power = float(c.get("class_weight_power", 0.))
    if not math.isfinite(power):
        raise ValueError("Class weight power must be finite")
    c["class_weight_power"] = max(0., min(1., power))
    c["target_transform"] = c.get("target_transform", "none")
    if c["target_transform"] not in {"none", "log1p", "signed_log1p"}:
        c["target_transform"] = "none"
    c["hypothesis"] = str(c.get("hypothesis", "Evaluate a model candidate"))[:2500]
    if c.get("feature_code"):
        if not isinstance(c["feature_code"], str) or len(c["feature_code"]) > 16000:
            raise ValueError("Generated feature module is too large")
    else:
        c.pop("feature_code", None)
    c["reference_ids"] = list(c.get("reference_ids", []))[:4]
    return c


def recipe_lineage(record: dict, records: list[dict]) -> dict:
    """Resolve recipe ancestry; a builtin mutation can descend from an LLM.

    This is structural provenance, not independence of the adaptive search.
    Missing ancestors and cycles are unknown, so cannot enter a pure pool.
    """
    indexed = {r.get("trial_id"): r for r in records if r.get("trial_id")}
    if record.get("trial_id"):
        indexed[record["trial_id"]] = record
    visited, active, origins, unresolved = set(), set(), set(), set()

    # Explicit enter/exit frames preserve depth-first cycle detection without
    # depending on Python's recursion limit for long mutation chains.
    stack = [(record, False)]
    while stack:
        row, exiting = stack.pop()
        identifier = row.get("trial_id")
        if exiting:
            if identifier:
                active.remove(identifier)
                visited.add(identifier)
            continue
        if identifier in active:
            unresolved.add(str(identifier))
            continue
        if identifier in visited:
            continue
        if identifier:
            active.add(identifier)
        candidate = row.get("candidate") or {}
        origin = row.get("origin", candidate.get("origin", "unknown"))
        origins.add(origin if origin in {"builtin", "llm"} else "unknown")
        stack.append((row, True))
        links = [candidate.get("parent_id"), *candidate.get("reference_ids", [])]
        for parent in reversed(links):
            if not parent:
                continue
            if not isinstance(parent, str):
                unresolved.add("invalid_ancestor_reference")
                continue
            if parent not in indexed:
                unresolved.add(str(parent))
            else:
                stack.append((indexed[parent], False))

    return {"pure_builtin": origins == {"builtin"} and not unresolved,
            "contains_llm": "llm" in origins, "origins": sorted(origins),
            "unresolved_ancestor_ids": sorted(unresolved),
            "scope": "recipe ancestry only; adaptive search may have observed LLM experiments"}


def initial_portfolio(task_type: str, metric: str) -> list[dict]:
    if task_type == "clustering":
        recipes = []
        for k in (2, 3, 5, 8):
            for family, params in (("kmeans", {"n_init": 10, "max_iter": 200}),
                                   ("gaussian_mixture", {"covariance_type": "diag", "max_iter": 150, "n_init": 2})):
                recipes.append(sanitize({"family": family, "params": {**params, "n_clusters": k},
                    "features": {"scaling": "standard"}, "hypothesis": "Inductive cluster assignment; compare in one fixed train-fitted metric geometry"}))
        return recipes
    if task_type == "anomaly_detection":
        # Diverse fixed controls support feature-only diagnostics. Their order
        # is declared before fitting; no hidden anomaly labels rank these trials.
        return [sanitize({"family": family, "params": params, "features": {}, "hypothesis": hypothesis})
                for family, params, hypothesis in (
                    ("anomaly_ensemble", {"n_estimators": 200, "max_samples": 256, "include_lof": False},
                     "Fixed anchor: equal-weight training-percentile isolation and empirical-tail scores, without label-based selection"),
                    ("isolation_forest", {"n_estimators": 200, "max_samples": 256},
                     "Fixed isolation control; compare unlabeled score disagreement and stability, not unknown AUC"),
                    ("lof", {"n_neighbors": 35},
                     "Fixed local-density control; compare unlabeled score disagreement and stability, not unknown AUC"))]
    if task_type == "ranking":
        return [sanitize({"family": family, "params": params, "features": {}, "hypothesis": hypothesis})
                for family, params, hypothesis in (
                    ("lightgbm_ranker", {"n_estimators": 800, "learning_rate": .05, "num_leaves": 31, "min_child_samples": 20}, "LambdaRank with whole-query validation and early stopping"),
                    ("catboost_ranker", {"iterations": 700, "learning_rate": .05, "depth": 6, "l2_leaf_reg": 5.}, "Query-aware ranking with categorical features"),
                    ("lightgbm_ranker", {"n_estimators": 1000, "learning_rate": .035, "num_leaves": 15, "min_child_samples": 10, "reg_lambda": 5.}, "Regularized smaller ranking trees"),
                    ("lightgbm_ranker", {"n_estimators": 1000, "learning_rate": .04, "num_leaves": 63, "min_child_samples": 30, "reg_lambda": 3.}, "Higher capacity ranking trees on the same query split"))]
    macro = metric in {"macro_f1", "balanced_accuracy", "f1"} and task_type == "classification"
    weight = .5 if macro else 0.
    recipes = [
        ("lightgbm", {"n_estimators": 1200, "num_leaves": 31, "learning_rate": .05,
                      "min_child_samples": 25, "reg_lambda": 2., "max_bin": 127}, 0.),
        ("catboost", {"iterations": 1200, "depth": 6, "learning_rate": .055,
                      "l2_leaf_reg": 5., "border_count": 128}, weight),
        ("lightgbm", {"n_estimators": 1500, "num_leaves": 63, "learning_rate": .04,
                      "min_child_samples": 35, "reg_lambda": 5., "colsample_bytree": .9}, weight),
        ("extra_trees", {"n_estimators": 400, "min_samples_leaf": 2, "max_features": .85}, weight),
        ("xgboost", {"n_estimators": 1200, "max_depth": 6, "learning_rate": .06,
                     "min_child_weight": 3., "reg_lambda": 5., "subsample": .85,
                     "colsample_bytree": .9, "max_bin": 128}, weight),
        ("lightgbm", {"n_estimators": 1500, "num_leaves": 31, "learning_rate": .04,
                      "min_child_samples": 15, "reg_lambda": 3.}, .8 if macro else 0.),
        ("catboost", {"iterations": 1500, "depth": 7, "learning_rate": .045,
                      "l2_leaf_reg": 8., "border_count": 128}, 0.),
        ("histgb", {"max_iter": 500, "max_leaf_nodes": 31, "learning_rate": .06,
                    "l2_regularization": 2., "min_samples_leaf": 25}, weight),
    ]
    results = []
    for i, (family, params, power) in enumerate(recipes):
        results.append(sanitize({"family": family, "params": params, "features": {},
                                "class_weight_power": power, "target_transform": "none",
                                "hypothesis": f"Diverse initial {family} model; native categorical and missing-value handling where supported",
                                "changed_component": "draft", "parent_id": None}))
    if macro:
        from frankenml_hypotheses import conditional_domain_hypothesis
        results.insert(4, sanitize(conditional_domain_hypothesis(results[2])))
    if task_type == "regression":
        extra = copy.deepcopy(results[0])
        extra.update(target_transform="log1p", hypothesis="Test a log target; select strictly by the original task metric", changed_component="target")
        results.append(extra)
        if metric == "rmsle":
            raw_control = copy.deepcopy(results[0])
            for recipe in results:
                recipe["target_transform"] = "log1p"
                recipe["hypothesis"] += "; fit log1p target for RMSLE, evaluate after inversion"
            results.append(raw_control)
    # Diverse inductive biases are available to both automatic and LLM search.
    # No data-source names or observed benchmark scores select these recipes.
    diverse = [("linear", {}, 0.), ("linear_svm", {}, 0.),
               ("knn", {"n_neighbors": 15, "weights": "distance"}, 0.)]
    if task_type == "classification":
        diverse.insert(1, ("gaussian_nb", {}, 0.))
    for position, (family, params, power) in enumerate(diverse):
        results.insert(min(3 + position * 2, len(results)), sanitize({
            "family": family, "params": params, "features": {}, "class_weight_power": power,
            "target_transform": "log1p" if task_type == "regression" and metric == "rmsle" else "none",
            "hypothesis": "Compare a distinct model family on unchanged validation rows",
            "changed_component": "draft", "parent_id": None}))
    return results


def text_portfolio() -> list[dict]:
    return [sanitize({"family": "text_linear", "params": {"C": c, "alpha": alpha, "max_iter": 300, "tol": 1e-4},
                      "features": {"text_char_ngrams": char, "text_max_features": 40000, "text_char_max_features": 30000},
                      "hypothesis": "Train-only sparse word TF-IDF and structured columns" + (" plus character n-grams" if char else ""),
                      "changed_component": "draft"}) for char, c, alpha in ((False, 4., 3.), (True, 4., 3.), (False, 1., 10.))]


class ExperimentGraph:
    # Bound each expansion scan independently of the total run trial budget.
    # A scan considers finitely many parents; it is not a proposal/retry loop.
    EXPANSION_PARENT_LIMIT = 200

    def __init__(self, task_type: str, metric: str, policy: str, seed: int, llm_loop: str = "legacy",
                 allow_compound_history_features: bool = False, task_metadata: dict | None = None):
        self.task_type, self.metric, self.policy = task_type, metric, policy
        self.random = random.Random(seed)
        self.drafts = initial_portfolio(task_type, metric)
        self.seen: set[str] = set()
        self.records: list[dict] = []
        self.external: list[dict] = []
        self.attempts: dict[str, int] = {}
        self.llm_loop = llm_loop
        self.allow_compound_history_features = bool(allow_compound_history_features)
        self.external_streak = 0
        self._autonomous_mutation_selections = 0
        self._mutation_family_selections = {}
        self._mutation_branch_selections = {}
        self._run_budget_seconds = None
        self._allocation_deferrals = {}
        self._allocation_stats_cache = None
        self._external_rank_dispatches = 0
        self._last_idea_ranking = None
        self.proposal_rejections_by_reason: dict[str, int] = {}
        self.last_enqueue_rejections: list[dict] = []
        self.last_enqueue_deferrals: list[dict] = []
        self.task_metadata = dict(task_metadata or {})
        self._semantic_seen: set[str] = set()
        self._expansion_scans = 0
        self._expansion_selected = 0
        self._expansion_family_selections: dict[str, int] = {}
        self._last_expansion_scan: dict | None = None
        self._expansion_queue = deque()
        self._expansion_known: set[str] = set()
        self._expansion_revision = None
        self._expansion_completed_allowance = None
        self._expansion_rounds = 0
        self._expansion_gate = None
        self._expansion_gate_revision = None
        self._expansion_gate_cache = {}
        self._deferred_parents = {}
        self._feature_profiles = {}
        self._normalized_candidates = {}
        self._seen_candidates = {}
        self._history_parent_binding = None
        self.parameter_tuner = None
        if policy == "optuna":
            from frankenml_tuning import ParameterTuner
            self.parameter_tuner = ParameterTuner(seed, task_type, metric, self.task_metadata)

    def set_expansion_gate(self, callback, *, revision=None) -> None:
        """Defer mutation parents until the engine's validation permits them.

        A deferred parent is not exhausted or marked seen. The engine supplies
        a new revision when validation changes, reopening a finite scan; merely
        asking next() repeatedly never turns deferral into a busy loop.
        """
        changed = (callback is None) != (self._expansion_gate is None) or revision != self._expansion_gate_revision
        self._expansion_gate = callback
        if changed:
            self._expansion_gate_revision = revision
            self._expansion_gate_cache.clear()
            self._deferred_parents.clear()
            self._reset_expansion_scan()

    def _reset_expansion_scan(self):
        self._expansion_queue.clear()
        self._expansion_known.clear()
        self._expansion_revision = None
        self._expansion_completed_allowance = None
        self._last_expansion_scan = None

    def _expansion_receipt(self, record):
        if self._expansion_gate is None:
            return {"allowed": True, "reason": "no_expansion_gate"}
        identity = str(record.get("trial_id", fingerprint(record.get("candidate", {}))))
        if identity not in self._expansion_gate_cache:
            try:
                value = self._expansion_gate(record)
                if isinstance(value, dict):
                    receipt = {"allowed": value.get("allowed") is True,
                               "reason": str(value.get("reason", "validation_required"))}
                else:
                    receipt = {"allowed": value is True, "reason": "validation_gate"}
            except Exception as error:
                receipt = {"allowed": False, "reason": "validation_gate_error:" + type(error).__name__}
            self._expansion_gate_cache[identity] = receipt
        receipt = self._expansion_gate_cache[identity]
        if not receipt["allowed"]:
            self._deferred_parents[identity] = {"trial_id": identity, "reason": receipt["reason"]}
        return receipt

    @staticmethod
    def _feature_context(feature_code=None):
        return hashlib.sha256(feature_code.encode()).hexdigest() if feature_code else "raw"

    def set_feature_profile(self, profile: dict, *, feature_code=None) -> None:
        """Install training-only certificates for raw or materialized code input.

        Profiles for generated programs must describe their actual transformed
        training frame. A raw profile is never applied to unknown generated or
        supervised transformations, which may introduce additional missingness.
        """
        if profile.get("scope") != "training_inputs_only":
            raise ValueError("Feature normalization requires a training-input-only profile")
        key = self._feature_context(feature_code)
        clean = {name: profile[name] for name in ("scope", "rows", "columns",
            "missing_count_informative", "missing_indicators_informative", "frequency_informative",
            "category_interactions_informative") if name in profile}
        if self._feature_profiles.get(key) == clean:
            return
        self._feature_profiles[key] = copy.deepcopy(clean)
        # Learning a code-input profile after its first measured fit must also
        # collapse aliases of that already-seen fit, not just future proposals.
        for candidate in self._seen_candidates.values():
            try:
                self._semantic_seen.add(self.semantic_fingerprint(candidate))
            except (ValueError, TypeError, OverflowError):
                pass  # Failed invalid recipes still retain their raw identity.
        self._reset_expansion_scan()

    def normalize_candidate(self, candidate: dict) -> dict:
        """Remove only controls certified inactive on this training input."""
        features = candidate.get("features", {})
        if (candidate.get("family") in {"llm_ensemble", "text_linear"}
                or (candidate.get("feature_request") and not candidate.get("feature_code"))
                or (candidate.get("feature_code_sha256") and not candidate.get("feature_code"))
                or not features.get("drop_constant", True)
                or (features.get("numeric_coercion", True)
                    and float(features.get("numeric_coercion_threshold", .98)) <= 0)
                or any(features.get(name) for name in ("fitted_transforms", "temporal_history", "parse_datetimes"))):
            return candidate
        profile = self._feature_profiles.get(self._feature_context(candidate.get("feature_code")))
        if not profile or not profile.get("rows", 1):
            return candidate
        removed = []
        normalized = dict(features)
        for certificate, names in (
            ("missing_count_informative", ("missing_count",)),
            ("missing_indicators_informative", ("missing_indicators",)),
            ("frequency_informative", ("frequency", "frequency_encoding")),
            ("category_interactions_informative", ("category_interactions",)),
        ):
            if profile.get(certificate) is False:
                for name in names:
                    if name == "category_interactions" and isinstance(normalized.get(name), (list, tuple)):
                        continue  # Preserve explicit column-reference validation.
                    if normalized.get(name):
                        normalized.pop(name)
                        removed.append(name)
        if not removed:
            return candidate
        clean = {**candidate, "features": normalized}
        self._normalized_candidates[fingerprint(candidate)] = tuple(sorted(removed))
        return clean

    def feature_normalization_summary(self):
        counts = {}
        for reasons in self._normalized_candidates.values():
            for reason in reasons:
                counts[reason] = counts.get(reason, 0) + 1
        return {"scope": "training_inputs_only", "profile_contexts": len(self._feature_profiles),
                "normalized_proposals": len(self._normalized_candidates), "removed_controls": counts}

    def semantic_fingerprint(self, candidate: dict) -> str:
        return semantic_fingerprint(self.normalize_candidate(candidate), task_type=self.task_type, metric=self.metric,
                                    task_metadata=self.task_metadata)

    def effective_config(self, candidate: dict) -> dict:
        return effective_config(self.normalize_candidate(candidate), task_type=self.task_type, metric=self.metric,
                                task_metadata=self.task_metadata)

    def mark_seen(self, candidate: dict) -> None:
        self.seen.add(fingerprint(candidate))
        self._seen_candidates[fingerprint(candidate)] = copy.deepcopy(candidate)
        try:
            self._semantic_seen.add(self.semantic_fingerprint(candidate))
        except (ValueError, TypeError, OverflowError):
            # A worker error is still journaled/seen even when its invalid
            # recipe cannot have a meaningful normalized execution identity.
            pass

    def release_unattempted(self, candidate: dict) -> bool:
        """Undo pre-fit admission only; never reopen an actually attempted fit.

        A reduced-data screening stop is not a primary fit. The controller can
        release its admission identity so a later explicit proposal receives
        the screener's full-fidelity second chance. Failed fits remain seen too.
        """
        raw = fingerprint(candidate)
        try:
            semantic = self.semantic_fingerprint(candidate)
        except (ValueError, TypeError, OverflowError):
            return False
        for record in self.records:
            attempted = record.get("candidate")
            if not isinstance(attempted, dict):
                continue
            if fingerprint(attempted) == raw:
                return False
            try:
                if self.semantic_fingerprint(attempted) == semantic:
                    return False
            except (ValueError, TypeError, OverflowError):
                continue
        changed = raw in self.seen or semantic in self._semantic_seen
        self.seen.discard(raw)
        self._semantic_seen.discard(semantic)
        self._seen_candidates.pop(raw, None)
        # A profile can have normalized an already admitted candidate before a
        # screening deferral. Release its old raw alias as well, otherwise an
        # equivalent explicit proposal cannot receive its full-fit second try.
        for alias, pending in list(self._seen_candidates.items()):
            try:
                matches = self.semantic_fingerprint(pending) == semantic
            except (ValueError, TypeError, OverflowError):
                matches = False
            if matches:
                self.seen.discard(alias)
                self._seen_candidates.pop(alias, None)
        if changed:
            self._expansion_completed_allowance = None
        return changed

    def is_seen(self, candidate: dict) -> bool:
        # Historical callers directly populate the public legacy set. Preserve
        # that API while keeping effective identities separate and unambiguous.
        return (fingerprint(candidate) in self.seen
                or self.semantic_fingerprint(candidate) in self._semantic_seen)

    def observe(self, record: dict) -> None:
        if self.parameter_tuner is not None and record.get("candidate", {}).get("family") != "llm_ensemble":
            self.parameter_tuner.observe(record)
        if record.get("candidate"):
            self.mark_seen(record["candidate"])
        self.records.append(record)
        self._allocation_stats_cache = None
        self.external_streak = self.external_streak + 1 if record.get("origin", record.get("candidate", {}).get("origin")) == "llm" else 0
        parent = record.get("candidate", {}).get("parent_id")
        if parent:
            self.attempts[parent] = self.attempts.get(parent, 0) + 1
        # The next planner request and enqueue duplicate checks must both see
        # the same frozen, measured-parent portfolio. No later result rebinds it.
        if len(self.records) == 3:
            self._materialize_history_parents()

    @staticmethod
    def _pending_history_template(candidate: dict) -> bool:
        binding = candidate.get("history_parent_binding", {})
        return (isinstance(binding, dict)
                and binding.get("policy") == "completed_bootstrap_same_family_v39"
                and binding.get("status") == "pending_bootstrap"
                and candidate.get("origin", "builtin") == "builtin"
                and not candidate.get("parent_id")
                and bool(candidate.get("features", {}).get("temporal_history")))

    @staticmethod
    def _history_parent_compatible(record: dict, template: dict) -> bool:
        candidate = record.get("candidate", {})
        features = candidate.get("features", {})
        history = template["features"]["temporal_history"]
        return (bool(record.get("trial_id")) and _completed_utility(record)
                and record.get("purpose", "primary") in ("primary", "primary_search")
                and record.get("origin", candidate.get("origin", "builtin")) == "builtin"
                and candidate.get("origin", "builtin") == "builtin"
                and not candidate.get("parent_id") and not candidate.get("reference_ids")
                and candidate.get("family") == template.get("family")
                and not any(candidate.get(key) for key in
                            ("feature_code", "feature_code_sha256", "feature_request", "proposal_provenance",
                             "evidence_claims", "evidence_audit", "parent_proposal_provenance_reference"))
                and not any(features.get(key) for key in ("temporal_history", "fitted_transforms"))
                and (history.get("residual_baseline", "none") in (None, "", "none")
                     or candidate.get("target_transform", "none") == "none"))

    def _materialize_history_parents(self) -> None:
        """Freeze a bounded history portfolio from the first three primary fits.

        This is adaptive search, never new validation or an anchor admission.
        Failed/capacity-limited results cannot select parents. Secondary results,
        future trials and fitted iteration counts do not participate.
        """
        if self._history_parent_binding is not None or len(self.records) != 3:
            return
        from frankenml_hypotheses import materialize_history_template
        snapshot = self.records[:3]
        rows, drafts = [], []
        queued = {self.semantic_fingerprint(candidate) for candidate in self.external}
        protected = {self.semantic_fingerprint(candidate) for candidate in self.drafts
                     if not self._pending_history_template(candidate) or self.is_seen(candidate)}
        for template in self.drafts:
            if not self._pending_history_template(template):
                drafts.append(template)
                continue
            row = {"template_fingerprint": fingerprint(template),
                   "template_semantic_fingerprint": self.semantic_fingerprint(template),
                   "family": template["family"], "changed_component": template.get("changed_component")}
            if self.is_seen(template):
                drafts.append(template)
                rows.append({**row, "status": "preserved_already_seen"})
                continue
            eligible = [record for record in snapshot if self._history_parent_compatible(record, template)]
            row["eligible_parent_trial_ids"] = [record["trial_id"] for record in eligible]
            if not eligible:
                rows.append({**row, "status": "omitted", "reason": "no_completed_compatible_bootstrap_parent"})
                continue
            # Stable first-observed tie break; utility is already metric-oriented.
            parent = max(eligible, key=lambda record: record["utility"])
            candidate = sanitize(materialize_history_template(template, parent))
            key = self.semantic_fingerprint(candidate)
            row.update(parent_trial_id=parent["trial_id"], parent_primary_utility=float(parent["utility"]),
                       parent_semantic_fingerprint=self.semantic_fingerprint(parent["candidate"]),
                       materialized_semantic_fingerprint=key,
                       effective_parent_diff=effective_diff(candidate, parent["candidate"],
                           task_type=self.task_type, metric=self.metric, task_metadata=self.task_metadata))
            if self.is_seen(candidate) or key in queued or key in protected:
                reason = ("already_seen_recipe" if self.is_seen(candidate) else
                          "accepted_external_recipe" if key in queued else "existing_builtin_recipe")
                rows.append({**row, "status": "omitted", "reason": reason})
                continue
            drafts.append(candidate)
            protected.add(key)
            rows.append({**row, "status": "materialized"})
        self.drafts = drafts
        self._history_parent_binding = {"policy": "completed_bootstrap_same_family_v39",
            "frozen_after_primary_attempts": 3,
            "source_trial_ids": [record.get("trial_id") for record in snapshot],
            "selection_evidence": "completed_primary_utility_only",
            "secondary_or_confirmation_used": False, "rows": rows}

    def discard(self, candidate: dict, *, reason: str, split_hash: str | None = None) -> dict:
        """Close an unexecuted optimizer ask without inventing a model result."""
        if self.parameter_tuner is None:
            return {"status": "ignored", "reason": "parameter_optimizer_disabled"}
        if candidate.get("family") == "llm_ensemble":
            return {"status": "ignored", "reason": "ensemble_not_optimizable"}
        if split_hash is None:
            parent = next((r for r in reversed(self.records)
                           if r.get("trial_id") == candidate.get("parent_id")), {})
            split_hash = parent.get("split_hash")
        return self.parameter_tuner.discard(candidate, split_hash=split_hash, reason=reason)

    def enqueue(self, candidates: list[dict], *, allowance=None) -> int:
        if allowance is not None and (isinstance(allowance, bool)
                or not isinstance(allowance, (int, float)) or not math.isfinite(allowance)):
            raise ValueError("Queue allowance must be finite seconds")
        cost_limit = .8 * max(0., float(allowance)) if allowance is not None else None
        accepted = 0
        queued = {self.semantic_fingerprint(item) for item in self.external}
        builtin = {self.semantic_fingerprint(item) for item in self.drafts}
        self.last_enqueue_rejections = []
        self.last_enqueue_deferrals = []
        for c in candidates:
            reason = None
            key = None
            try:
                clean = self.normalize_candidate(sanitize(c))
                key = self.semantic_fingerprint(clean)
            except (ValueError, TypeError, OverflowError):
                reason = "invalid_candidate"
            else:
                if key in builtin:
                    reason = "builtin_duplicate"
                elif self.is_seen(clean):
                    reason = "seen_duplicate"
                elif key in queued:
                    reason = "queued_duplicate"
                elif self.llm_loop == "adaptive" and self.pending_count >= 32:
                    reason = "queue_metadata_capacity"
                elif self.llm_loop == "adaptive":
                    # Deferred recipes remain inspectable and eligible if more
                    # time becomes available. They must not occupy all ready
                    # slots and prevent a cheaper LLM hypothesis from running.
                    if allowance is None:
                        if self.pending_count >= 4:
                            reason = "queue_full"
                    elif (self.expected_cost(clean) <= cost_limit
                            and self.candidate_allocation({**clean, "origin": "llm"})["allowed"]
                            and self.pending_affordability(allowance)["affordable_count"] >= 4):
                        reason = "queue_full"
            if reason is None:
                clean["origin"] = "llm"
                self.external.append(clean)
                queued.add(key)
                accepted += 1
                allocation = self.candidate_allocation(clean, record_deferral=True)
                if not allocation["allowed"]:
                    self.last_enqueue_deferrals.append({"semantic_fingerprint": key, "family": clean["family"],
                        "retained_in_queue": True, **allocation})
                elif cost_limit is not None and self.expected_cost(clean) > cost_limit:
                    self.last_enqueue_deferrals.append({"reason": "estimated_cost_exceeds_current_allowance",
                        "semantic_fingerprint": key, "family": clean["family"],
                        "expected_cost_seconds": self.expected_cost(clean), "cost_limit_seconds": cost_limit,
                        "retained_in_queue": True, "training_performed": False})
            else:
                self.proposal_rejections_by_reason[reason] = self.proposal_rejections_by_reason.get(reason, 0) + 1
                rejection = {"reason": reason, "fingerprint": key,
                             "family": c.get("family") if isinstance(c, dict) else None}
                if key is not None:
                    rejection["effective_config"] = self.effective_config(clean)
                    parent = next((r.get("candidate") for r in self.records
                                   if r.get("trial_id") == clean.get("parent_id")), None)
                    if parent is not None:
                        rejection["parent_effective_diff"] = effective_diff(clean, self.normalize_candidate(parent),
                            task_type=self.task_type, metric=self.metric, task_metadata=self.task_metadata)
                self.last_enqueue_rejections.append(rejection)
        return accepted

    def remaining_builtin_recipes(self) -> list[dict]:
        keys = ("family", "params", "features", "target_transform", "class_weight_power")
        return [{"fingerprint": fingerprint(item), "semantic_fingerprint": self.semantic_fingerprint(item),
                 "effective_config": self.effective_config(item), **{key: item[key] for key in keys if key in item}}
                for item in self.drafts if not self.is_seen(item)]

    @property
    def pending_count(self) -> int:
        return len({self.semantic_fingerprint(item) for item in self.external if not self.is_seen(item)})

    @property
    def has_unseen_drafts(self) -> bool:
        return any(not self.is_seen(item) for item in self.drafts)

    def ranked(self) -> list[dict]:
        return sorted((r for r in self.records if _completed_utility(r)),
                      key=lambda r: r["utility"], reverse=True)

    def set_run_budget(self, seconds):
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Run budget must be positive finite seconds")
        self._run_budget_seconds = float(seconds)

    def _allocation_statistics(self):
        """Only measured primary outcomes; no confirmation/outer labels."""
        revision = (id(self.records), len(self.records))
        if self._allocation_stats_cache is not None and self._allocation_stats_cache[0] == revision:
            return self._allocation_stats_cache[1]
        rows = [r for r in self.records if r.get("purpose", "primary_search") == "primary_search"]
        valid = _completed_utility
        anchors = [r for r in rows[:3] if valid(r)]
        reference = max((r["utility"] for r in anchors), default=None)
        families, total = {}, 0.
        for record in rows:
            candidate = record.get("candidate", {})
            family = candidate.get("family")
            if family not in FAMILIES:
                continue
            row = families.setdefault(family, {"attempts": 0, "completed": 0, "wall_seconds": 0.,
                "explicit_llm_wall_seconds": 0., "explicit_llm_attempts": 0,
                "best_utility": None, "representations": set(), "distinct_recipes": set()})
            elapsed = _positive_elapsed(record.get("elapsed_seconds")) or 0.
            row["wall_seconds"] += elapsed; total += elapsed; row["attempts"] += 1
            # A built-in descendant of an LLM proposal is still autonomous
            # work. Only actual explicit-origin fits consume the shared probe
            # allowance, including their failed or incomplete executions.
            if record.get("origin", candidate.get("origin")) == "llm":
                row["explicit_llm_wall_seconds"] += elapsed
                row["explicit_llm_attempts"] += 1
            if valid(record):
                row["completed"] += 1
                row["best_utility"] = max(row["best_utility"] if row["best_utility"] is not None else -math.inf,
                    record["utility"])
            try:
                row["representations"].add(self.representation_fingerprint(candidate))
                row["distinct_recipes"].add(self.semantic_fingerprint(candidate))
            except (ValueError, TypeError, OverflowError):
                pass
        margin = max(1e-8, abs(reference) * .01) if reference is not None else None
        for row in families.values():
            row["negative_primary_evidence"] = bool(reference is not None and row["completed"] >= 2
                and len(row["distinct_recipes"]) >= 2 and row["best_utility"] < reference - margin)
            row["repeated_execution_failure"] = row["attempts"] >= 2 and row["completed"] == 0
        self._allocation_stats_cache = (revision, (families, total, reference))
        return self._allocation_stats_cache[1]

    def candidate_allocation(self, candidate, *, record_deferral=False):
        """Bound expensive weak-family exploration, retaining explicit new ideas.

        Two completed variants establish only adaptive negative evidence. They
        never prohibit a family globally or veto an independently trained blend.
        Cheap weak variants can continue within a measured ten-percent allowance;
        an explicit new LLM recipe gets a separate bounded opportunity.
        """
        families, total, reference = self._allocation_statistics()
        row = families.get(candidate.get("family"))
        expected = self.expected_cost(candidate)
        result = {"allowed": True, "reason": "within_measured_exploration_allowance",
            "expected_cost_seconds": expected, "training_performed": False,
            "scope": "adaptive_primary_allocation_not_final_admission"}
        if row and candidate.get("family") != "llm_ensemble":
            negative = row["negative_primary_evidence"] or row["repeated_execution_failure"]
            budget = max(30., .10 * total)
            new_representation = self.representation_fingerprint(candidate) not in row["representations"]
            # A live planner may challenge a weak built-in result with a new
            # capacity/solver regime as well as a new representation. Semantic
            # identity, not the family label, decides whether that probe is new.
            explicit_new = candidate.get("origin") == "llm" and not self.is_seen(candidate)
            # The normal run deadline also applies. This ceiling only limits
            # additional experiments in a family with adverse observed evidence.
            explicit_budget = max(60., .12 * (self._run_budget_seconds or total))
            limit = explicit_budget if explicit_new else budget
            spent = row["explicit_llm_wall_seconds"] if explicit_new else row["wall_seconds"]
            result.update(measured_family_wall_seconds=row["wall_seconds"],
                measured_explicit_llm_family_wall_seconds=row["explicit_llm_wall_seconds"],
                measured_allocation_wall_seconds=spent,
                allocation_account=("explicit_llm_family" if explicit_new else "total_family"),
                measured_primary_wall_seconds=total, fixed_initial_reference_utility=reference,
                family_best_primary_utility=row["best_utility"], negative_primary_evidence=negative,
                allocation_budget_seconds=limit, explicit_new_recipe=explicit_new,
                untried_representation=new_representation)
            if negative and spent + expected > limit:
                result.update(allowed=False, reason="measured_cost_and_negative_family_evidence")
        if record_deferral and not result["allowed"]:
            key = self.semantic_fingerprint(candidate)
            self._allocation_deferrals[key] = {"semantic_fingerprint": key,
                "family": candidate.get("family"), "retained_unseen": not self.is_seen(candidate), **result}
            while len(self._allocation_deferrals) > 32:
                self._allocation_deferrals.pop(next(iter(self._allocation_deferrals)))
        return result

    def representation_fingerprint(self, candidate: dict) -> str:
        """Identity of requested representation/objective, excluding model capacity.

        Used only to diversify search and estimate cost. It grants no validation
        eligibility and never equates different family execution recipes.
        """
        execution = self.effective_config(candidate)
        return fingerprint({key: value for key, value in execution.items()
                            if key not in {"family", "params", "ensemble"}})

    def _branch_key(self, candidate):
        return (candidate["family"], self.representation_fingerprint(candidate))

    def exploration_frontier(self, limit=8):
        """Measured alternatives for reasoning; rejected quality is still evidence.

        Return actual records so the caller can attach exact recipes and admission
        decisions. This is not a finalist pool. A failed or unscored fit is never
        represented as a measured branch.
        """
        if type(limit) is not int or limit < 0:
            raise ValueError("Frontier limit must be a nonnegative integer")
        ranked = [r for r in self.ranked()
                  if r.get("purpose", "primary_search") == "primary_search"]
        if not ranked or not limit:
            return []
        chosen, identities = [ranked[0]], {ranked[0]["trial_id"]}
        families, branches = {}, {}
        for record in ranked:
            candidate = record["candidate"]
            families.setdefault(candidate["family"], record)
            branches.setdefault(self._branch_key(candidate), record)
        # First retain a strongest representative of every observed family;
        # then expose different feature/objective branches within those families.
        for record in list(families.values()) + list(branches.values()):
            if len(chosen) >= limit:
                break
            if record["trial_id"] not in identities:
                identities.add(record["trial_id"])
                chosen.append(record)
        return chosen

    def search_coverage(self):
        families = {}
        for record in self.records:
            family = record.get("candidate", {}).get("family")
            if family not in FAMILIES:
                continue
            row = families.setdefault(family, {"attempted": 0, "successful": 0,
                "llm_proposed": 0, "representations": set(), "wall_seconds": 0.})
            row["attempted"] += 1
            row["successful"] += _completed_utility(record)
            row["llm_proposed"] += record.get("origin", record["candidate"].get("origin")) == "llm"
            try:
                row["representations"].add(self.representation_fingerprint(record["candidate"]))
            except (ValueError, TypeError, OverflowError):
                pass
            row["wall_seconds"] += _positive_elapsed(record.get("elapsed_seconds")) or 0.
        return {"scope": "observed_primary_search_not_final_admission",
            "families": {key: {**row, "representations": len(row["representations"])}
                         for key, row in sorted(families.items())},
            "autonomous_mutation_selections": self._autonomous_mutation_selections,
            "exploration_schedule": "bounded_measured_cost_and_negative_evidence_family_exploration",
            "family_mutation_selections": dict(self._mutation_family_selections),
            "pending_metadata_limit": 32, "ready_queue_limit": 4,
            "last_enqueue_deferrals": copy.deepcopy(self.last_enqueue_deferrals),
            "idea_scheduling": copy.deepcopy(self._last_idea_ranking),
            "allocation_deferrals": copy.deepcopy(list(self._allocation_deferrals.values())),
            "allocation_policy": {"observations": "primary_only", "negative_reference": "best_first_three_attempts",
                "family_warmup_completed_variants": 2, "adverse_family_measured_wall_fraction": .10,
                "minimum_adverse_family_seconds": 30., "explicit_new_llm_recipe_run_fraction": .12,
                "explicit_llm_allowance_spending": "measured_explicit_origin_primary_fits_shared_per_family",
                "estimated_cost_is_not_measured_runtime": True, "run_budget_seconds": self._run_budget_seconds}}

    def pending_affordability(self, allowance):
        if isinstance(allowance, bool) or not isinstance(allowance, (int, float)) or not math.isfinite(allowance):
            raise ValueError("Pending allowance must be finite seconds")
        limit = .8 * max(0., float(allowance))
        candidates, seen = [], set()
        for candidate in self.external:
            key = self.semantic_fingerprint(candidate)
            if key in seen or self.is_seen(candidate):
                continue
            seen.add(key)
            expected = self.expected_cost(candidate)
            allocation = self.candidate_allocation(candidate)
            affordable = expected <= limit and allocation["allowed"]
            candidates.append({"semantic_fingerprint": key, "family": candidate["family"],
                "expected_cost_seconds": expected, "affordable": affordable,
                "reason": ("ready_for_training" if affordable else allocation["reason"]
                    if not allocation["allowed"] else "estimated_cost_exceeds_current_allowance"),
                "allocation": allocation})
        count = sum(row["affordable"] for row in candidates)
        return {"pending_count": len(candidates), "affordable_count": count,
            "deferred_count": len(candidates) - count, "cost_limit_seconds": limit,
            "candidates": candidates, "queue_mutated": False}

    def prioritized_pending(self, allowance):
        """Rank ready LLM ideas using measured sources and primary cost only.

        A parent's quality is evidence about the parent, never an estimate of
        its untrained child. Unknown/new families retain a bounded FIFO probe:
        every third external dispatch takes the oldest affordable proposal.
        Final eligibility and complete-cycle reservations belong to the Engine.
        """
        indexed = {row.get("trial_id"): row for row in self.records}
        ready, deferred = [], []
        for position, candidate in enumerate(self.external):
            key = self.semantic_fingerprint(candidate)
            if self.is_seen(candidate):
                continue
            cost = self.expected_cost(candidate)
            if cost > .8 * max(0., allowance) or not self.candidate_allocation(candidate)["allowed"]:
                deferred.append(candidate)
                continue
            evidence = {"source_state": "unknown", "source_trial_id": None,
                "source_primary_delta": None, "candidate_expected_gain": None}
            tier = 1
            parent = indexed.get(candidate.get("parent_id"))
            # A whole recipe is not penalized for a weak standalone component.
            # Its own quality remains unknown until measured as a whole.
            if candidate.get("family") != "llm_ensemble" and parent is not None:
                split = parent.get("split_hash")
                anchors = [row for row in self.records[:3] if split and row.get("split_hash") == split
                    and row.get("purpose", "primary_search") == "primary_search" and _completed_utility(row)]
                if (anchors and parent.get("purpose", "primary_search") == "primary_search"
                        and _completed_utility(parent)):
                    anchor = max(anchors, key=lambda row: row["utility"])
                    delta = parent["utility"] - anchor["utility"]
                    margin = max(1e-8, abs(anchor["utility"]) * .01)
                    state = "positive_source" if delta > margin else "negative_source" if delta < -margin else "neutral_source"
                    tier = 0 if state == "positive_source" else 2 if state == "negative_source" else 1
                    evidence.update(source_state=state, source_trial_id=parent["trial_id"],
                        source_primary_delta=delta, reference_trial_id=anchor["trial_id"],
                        source_split_hash=split)
            ready.append((tier, cost, position, candidate, {"semantic_fingerprint": key,
                "estimated_primary_seconds": cost, "priority_tier": tier, **evidence}))
        exploration = self._external_rank_dispatches % 3 == 2
        ready.sort(key=(lambda item: item[2]) if exploration else lambda item: item[:3])
        self._last_idea_ranking = {"policy": "source_evidence_primary_cost_with_fifo_probe_v35",
            "scope": "pending_llm_primary_dispatch_only_not_complete_cycle_or_final_selection",
            "mode": "oldest_affordable_probe" if exploration else "source_evidence_then_primary_cost",
            "external_dispatches": self._external_rank_dispatches,
            "candidate_gains_unmeasured": True, "costs_are_estimates": True,
            "complete_cycle_guard_owner": "Engine", "ready": [item[4] for item in ready],
            "deferred_count": len(deferred)}
        return [item[3] for item in ready] + deferred

    def expected_cost(self, c: dict) -> float:
        if not isinstance(c, dict) or c.get("family") not in FAMILIES:
            raise ValueError("Unsupported candidate family for cost estimation")
        if c["family"] == "llm_ensemble":
            from frankenml_candidates import normalize_ensemble_spec
            spec = normalize_ensemble_spec(c["ensemble"], task_type=self.task_type)
            indexed = {r.get("trial_id"): r for r in self.records}
            costs = []
            for member in spec["members"]:
                measured = _positive_elapsed(indexed.get(member["trial_id"], {}).get("elapsed_seconds"))
                costs.append(measured if measured is not None else self.expected_cost(member["recipe"]))
            return min(sys.float_info.max, sum(costs) * (
                spec["folds"] + 1 if spec["method"] == "stack" or spec.get("weight_mode") == "oof" else 1))
        usable = []
        for record in self.records:
            if record.get("candidate", {}).get("family") != c["family"]:
                continue
            seconds = _positive_elapsed(record.get("elapsed_seconds"))
            # A fast import/schema failure is not evidence that training is cheap.
            status = str(record.get("status", ""))
            if seconds is None or not (status == "ok" or record.get("training_started") is True
                                       or "timeout" in status):
                continue
            usable.append((record, seconds, _completed_utility(record)))
        if not usable:
            return COLD_COST_SECONDS[c["family"]]
        representation = self.representation_fingerprint(c)
        family_rows = [(seconds, ok) for _, seconds, ok in usable]
        matched_rows = [(seconds, ok) for record, seconds, ok in usable
                        if self.representation_fingerprint(record["candidate"]) == representation]
        rows = matched_rows or family_rows
        completed = [seconds for seconds, ok in rows if ok][-3:]
        lower_bounds = [seconds for seconds, ok in rows[-3:] if not ok]
        scale = max(completed, default=0.)
        mean = scale * (math.fsum(value / scale for value in completed) / len(completed)) if completed else 0.
        estimate = max([mean] + lower_bounds)
        if not matched_rows:
            estimate = max(estimate, COLD_COST_SECONDS[c["family"]])
        return estimate

    def _mutation_parents(self, ranked, progress):
        if self._autonomous_mutation_selections % 3 != 2:
            preferred = self._parent(ranked, progress)
            return [preferred] + [r for r in ranked[:5] if r["trial_id"] != preferred["trial_id"]]
        branches = {}
        for record in ranked:
            if record["candidate"].get("family") != "llm_ensemble":
                branches.setdefault(self._branch_key(record["candidate"]), record)
        ordered = sorted(branches.items(), key=lambda pair: (
            self._mutation_family_selections.get(pair[0][0], 0),
            self._mutation_branch_selections.get(pair[0], 0), -pair[1]["utility"]))
        return [record for _, record in ordered[:self.EXPANSION_PARENT_LIMIT]]

    def _record_autonomous_selection(self, candidate):
        if candidate.get("origin") == "llm" or not candidate.get("parent_id"):
            return
        parent = next((r for r in self.records if r["trial_id"] == candidate["parent_id"]), None)
        if parent is None:
            return
        family, branch = self._branch_key(parent["candidate"])
        self._autonomous_mutation_selections += 1
        self._mutation_family_selections[family] = self._mutation_family_selections.get(family, 0) + 1
        key = (family, branch)
        self._mutation_branch_selections[key] = self._mutation_branch_selections.get(key, 0) + 1

    def _parent(self, ranked: list[dict], progress: float) -> dict:
        if self.policy == "greedy" or len(ranked) == 1:
            return ranked[0]
        finalists = ranked[:5]
        best, worst = finalists[0]["utility"], finalists[-1]["utility"]
        scale = max(best - worst, abs(best) * .005, .0001)
        scored = []
        for r in finalists:
            tries = self.attempts.get(r["trial_id"], 0)
            performance = (r["utility"] - worst) / scale
            exploration = math.sqrt(math.log(2 + len(self.records)) / (1 + tries))
            seconds = max(1., _positive_elapsed(r.get("elapsed_seconds"))
                          or self.expected_cost(r["candidate"]))
            value = performance + .55 * (1 - .6 * progress) * exploration - .12 * math.log1p(seconds / 30)
            scored.append((value, r))
        return max(scored, key=lambda x: x[0])[1]

    @staticmethod
    def _inherit_proposal_reference(candidate, parent):
        """A builtin child references intent evidence, never impersonates it."""
        provenance = candidate.pop("proposal_provenance", None)
        if provenance is not None:
            wire = json.dumps(provenance, sort_keys=True, ensure_ascii=False,
                              separators=(",", ":"), allow_nan=False)
            candidate["parent_proposal_provenance_reference"] = {
                "source_trial_id": parent["trial_id"],
                "receipt_sha256": hashlib.sha256(wire.encode()).hexdigest(),
                "scope": "parent_intent_not_child_proposal"}
        return candidate

    def _mutations(self, parent: dict, ranked: list[dict]) -> list[dict]:
        if self.task_type == "anomaly_detection" or not self._expansion_receipt(parent)["allowed"]:
            return []
        base = parent["candidate"]
        if base.get("family") == "llm_ensemble":
            return []
        variants = []

        def separate_residual_categories(candidate):
            # Temporal ablations found that combining frequency fingerprints
            # with categorical crosses can fail under new-category shifts.
            # Keep built-in residual experiments to one of these changes at a
            # time; explicit external proposals are not rewritten here.
            features = candidate.get("features", {})
            history = features.get("temporal_history")
            if candidate.get("params", {}).get("residual_loss") == "fair" and not (
                    isinstance(history, dict) and history.get("residual_baseline")
                    and candidate.get("target_transform", "none") == "none"):
                # Built-in branches that change the target or remove history
                # revert to the ordinary loss. Explicit proposals stay intact.
                candidate["params"].pop("residual_loss")
            if (not self.allow_compound_history_features
                    and isinstance(history, dict) and history.get("residual_baseline")
                    and features.get("category_interactions")):
                features.pop("frequency", None)
                features.pop("frequency_encoding", None)
            return candidate

        def add(component, explanation, params=None, **changes):
            c = self._inherit_proposal_reference(copy.deepcopy(base), parent)
            for key in ("parameter_tuning", "proposal_source", "optimizer"):
                c.pop(key, None)
            c.update(changes)
            if params:
                c["params"].update(params)
            c.update(parent_id=parent["trial_id"], changed_component=component,
                     hypothesis=explanation, reference_ids=[], origin="builtin",
                     parent_origin=parent.get("origin", base.get("origin", "builtin")))
            variants.append(self.normalize_candidate(sanitize(separate_residual_categories(c))))

        family = base["family"]
        p = base["params"]
        if self.task_type in {"classification", "regression"}:
            if not base.get("cleaning"):
                for method, action in (("iqr", "downweight"), ("isolation_forest", "drop")):
                    add("training_cleaning", "Test training-only feature anomaly treatment on unchanged validation rows",
                        cleaning={"method": method, "action": action, "max_fraction": .05})
            else:
                add("training_cleaning", "Ablate training-row cleaning while retaining the model and features", cleaning=None)
        if family == "gaussian_nb":
            for smoothing in (1e-9, 1e-6, 1e-3):
                add("regularization", "Compare Gaussian likelihood smoothing", params={"var_smoothing": smoothing})
        elif family == "linear_svm":
            for strength in (.1, 1., 10.):
                add("regularization", "Compare margin regularization", params={"C": strength})
        elif family == "knn":
            for count in (5, 15, 35):
                add("neighborhood", "Compare local neighborhood size", params={"n_neighbors": count})
        if family in {"gaussian_nb", "linear_svm"} and self.task_type == "classification":
            for strategy in ("native", "ovr", "ovo"):
                add("multiclass_strategy", "Compare native, one-vs-rest and pairwise class decomposition",
                    params={"multiclass_strategy": strategy})
        if self.task_type == "clustering":
            for scaling, log in (("robust", False), ("standard", True), ("robust", True)):
                add("geometry", "Vary fitted model geometry while keeping the evaluator geometry fixed",
                    features={**base.get("features", {}), "scaling": scaling, "log1p": log})
            return variants
        if self.task_type == "ranking":
            if family == "lightgbm_ranker":
                for leaves, child in ((15, 10), (31, 5), (63, 20)):
                    add("capacity", "Ranking capacity measured on held-out complete queries", params={"num_leaves": leaves, "min_child_samples": child})
            elif family == "catboost_ranker":
                for depth in (4, 7):
                    add("capacity", "Ranking tree depth measured on held-out queries", params={"depth": depth})
            return variants
        if family == "text_linear":
            for strength in (.5, 2., 8.):
                add("regularization", "Sparse text model regularization on the same inner split", params={"C": strength, "alpha": 1. / strength})
            add("text_representation", "Compare word-only with word and character features",
                features={**base.get("features", {}), "text_char_ngrams": not base.get("features", {}).get("text_char_ngrams", False)})
            return variants
        if self.task_type == "classification" and self.metric in {"macro_f1", "f1", "balanced_accuracy"}:
            for power in (.35, .65, 0., 1.):
                add("class_balance", "Change class-cost weighting; measure unweighted task metric", class_weight_power=power)
        if family == "lightgbm":
            for leaves, child, reg in [(15, 40, 8.), (63, 20, 2.), (127, 40, 10.), (31, 8, 1.)]:
                add("capacity", "Test capacity/regularization tradeoff at a fixed split", params={"num_leaves": leaves, "min_child_samples": child, "reg_lambda": reg})
            add("randomization", "Test randomized thresholds to diversify prediction errors", params={"extra_trees": True, "num_leaves": 63})
        elif family == "catboost":
            for depth, l2 in [(5, 10.), (7, 6.), (8, 12.)]:
                add("capacity", "Test symmetric-tree capacity and regularization", params={"depth": depth, "l2_leaf_reg": l2})
        elif family == "xgboost":
            for depth, child in [(4, 5), (7, 5), (8, 10)]:
                add("capacity", "Test hist-tree depth and minimum child weight", params={"max_depth": depth, "min_child_weight": child})
        elif family == "extra_trees":
            for leaf, features in [(1, 1.), (3, .65), (5, .9)]:
                add("capacity", "Test randomized-tree leaf size and feature sampling", params={"min_samples_leaf": leaf, "max_features": features})
        history = base.get("features", {}).get("temporal_history")
        residual = (not self.allow_compound_history_features
                    and isinstance(history, dict) and bool(history.get("residual_baseline")))
        for additions, label in [
            ({"frequency": True, "missing_count": True}, "Train-only categorical frequency and row missingness"),
            ({"log_skew": True, "missing_count": True}, "Signed log features for skewed numeric columns"),
            ({"category_interactions": True, **({} if residual else {"frequency": True})},
             "Bounded interactions between categorical variables"),
        ]:
            features = copy.deepcopy(base.get("features", {}))
            if residual and additions.get("frequency"):
                features.pop("category_interactions", None)
                features.pop("frequency_encoding", None)
            if residual and additions.get("category_interactions"):
                features.pop("frequency", None)
                features.pop("frequency_encoding", None)
            features.update(additions)
            add("features", label, features=features)
        if self.task_type == "regression":
            transform = "log1p" if base.get("target_transform") != "log1p" else "none"
            features = copy.deepcopy(base.get("features", {}))
            history = features.get("temporal_history")
            if transform != "none" and isinstance(history, dict):
                # A residual target and a logarithmic target use incompatible
                # scales. Keep the useful history covariates in this branch.
                history.pop("residual_baseline", None)
            add("target", "Compare original and log target while scoring in original units",
                target_transform=transform, features=features)
        if self.policy == "graph":
            for other in ranked[:4]:
                oc = other["candidate"]
                if other["trial_id"] == parent["trial_id"] or not self._expansion_receipt(other)["allowed"]:
                    continue
                c = self._inherit_proposal_reference(copy.deepcopy(base), parent)
                for key in ("parameter_tuning", "proposal_source", "optimizer"):
                    c.pop(key, None)
                c.update(features=copy.deepcopy(oc.get("features", {})),
                         class_weight_power=oc.get("class_weight_power", 0.),
                         target_transform=oc.get("target_transform", "none"),
                         parent_id=parent["trial_id"], reference_ids=[other["trial_id"]],
                         changed_component="cross_branch", hypothesis="Transfer measured preprocessing and objective choices from another branch")
                c["origin"] = "builtin"
                if oc.get("feature_code"):
                    c["feature_code"] = oc["feature_code"]
                else:
                    c.pop("feature_code", None)
                c.pop("feature_request", None)
                variants.append(self.normalize_candidate(sanitize(separate_residual_categories(c))))
        # Rotate hypothesis categories instead of indefinitely tuning one parameter.
        last_categories = [r.get("candidate", {}).get("changed_component") for r in self.records[-3:]]
        self.random.shuffle(variants)
        variants.sort(key=lambda c: last_categories.count(c.get("changed_component")))
        return variants

    def expansion_summary(self) -> dict:
        """Bounded search diagnostics, not a claim of global convergence."""
        reasons = {}
        for receipt in self._deferred_parents.values():
            reasons[receipt["reason"]] = reasons.get(receipt["reason"], 0) + 1
        return {"policy": "resumable_family_then_ranked_observed_parents",
                "max_parents_per_scan": self.EXPANSION_PARENT_LIMIT,
                "scans": self._expansion_scans, "selected": self._expansion_selected,
                "rounds": self._expansion_rounds,
                "pending_parent_count": len(self._expansion_queue),
                "has_pending_expansion": self.has_pending_expansion,
                "validation_gate": {"enabled": self._expansion_gate is not None,
                    "revision": self._expansion_gate_revision,
                    "deferred_parent_count": len(self._deferred_parents),
                    "deferred_reasons": reasons,
                    "deferred_parents": copy.deepcopy(list(self._deferred_parents.values()))},
                "feature_normalization": self.feature_normalization_summary(),
                "history_parent_binding": copy.deepcopy(self._history_parent_binding),
                "family_selections": dict(self._expansion_family_selections),
                "last_scan": copy.deepcopy(self._last_expansion_scan)}

    def _expansion_parents(self, ranked: list[dict]) -> list[dict]:
        """Try each remaining family's strongest parent before deeper branches."""
        primary_ids = {row["trial_id"] for row in ranked[:5]}
        primary_families = {row["candidate"]["family"] for row in ranked[:5]}
        candidates = [row for row in ranked if row["trial_id"] not in primary_ids]
        representatives = {}
        for rank, row in enumerate(candidates):
            representatives.setdefault(row["candidate"]["family"], (rank, row))
        first = sorted(representatives.values(), key=lambda pair: (
            pair[1]["candidate"]["family"] in primary_families,
            self._expansion_family_selections.get(pair[1]["candidate"]["family"], 0),
            pair[0]))
        first_ids = {row["trial_id"] for _, row in first}
        return [row for _, row in first] + [row for row in candidates if row["trial_id"] not in first_ids]

    @property
    def has_pending_expansion(self) -> bool:
        """None from next() is not exhaustion while a bounded scan is pending."""
        return bool(self._expansion_queue) or bool(
            self._last_expansion_scan and self._last_expansion_scan.get("status") == "deadline_pending")

    def _expand(self, ranked: list[dict], remaining: float, *, deadline=None) -> dict | None:
        """Continue a fair finite pass; a tranche cap never implies exhaustion.

        Waiting parents precede newly observed parents. A selected parent goes
        to the tail because it may still have unseen mutations. Cost skips do
        not mark recipes seen; a later larger allowance opens a fresh pass.
        No recipe, score, or raw data is stored in this continuation cursor.
        """
        parents = self._expansion_parents(ranked)
        indexed = {row["trial_id"]: row for row in parents}
        revision = len(self.records)
        reopen = (self._expansion_revision != revision or
                  self._expansion_completed_allowance is None or
                  remaining > self._expansion_completed_allowance)
        if not self._expansion_queue and reopen:
            self._expansion_queue.extend(indexed)
            self._expansion_known = set(indexed)
            self._expansion_revision = revision
            self._expansion_rounds += 1
        elif self._expansion_queue:
            # Do not reset the cursor when new results reorder the leaderboard.
            self._expansion_queue.extend(key for key in indexed if key not in self._expansion_known)
            self._expansion_known.update(indexed)
        self._expansion_scans += 1
        scan = {"reason": "no_affordable_unseen_primary_candidate",
                "observed_records": revision, "available_parent_count": len(parents),
                "parent_limit": self.EXPANSION_PARENT_LIMIT, "parents_considered": 0,
                "parents_skipped_cost": 0, "variants_considered": 0,
                "seen_variants": 0, "cost_skipped_variants": 0,
                "status": "no_affordable_unseen_mutation", "round": self._expansion_rounds}
        self._last_expansion_scan = scan
        limit = min(self.EXPANSION_PARENT_LIMIT, len(self._expansion_queue))
        for _ in range(limit):
            if deadline is not None and time.monotonic() >= deadline:
                scan["status"] = "deadline_pending"
                break
            identity = self._expansion_queue.popleft()
            parent = indexed.get(identity)
            if parent is None:
                continue
            scan["parents_considered"] += 1
            if not self.candidate_allocation(parent["candidate"], record_deferral=True)["allowed"]:
                scan["parents_deferred_allocation"] = scan.get("parents_deferred_allocation", 0) + 1
                continue
            if self.expected_cost(parent["candidate"]) > .8 * remaining:
                scan["parents_skipped_cost"] += 1
                continue
            for candidate in self._mutations(parent, ranked):
                if deadline is not None and time.monotonic() >= deadline:
                    self._expansion_queue.appendleft(identity)
                    scan["status"] = "deadline_pending"
                    break
                scan["variants_considered"] += 1
                if self.is_seen(candidate):
                    scan["seen_variants"] += 1
                    continue
                if self.expected_cost(candidate) > .8 * remaining:
                    scan["cost_skipped_variants"] += 1
                    continue
                if not self.candidate_allocation(candidate, record_deferral=True)["allowed"]:
                    scan["variants_deferred_allocation"] = scan.get("variants_deferred_allocation", 0) + 1
                    continue
                key = self.semantic_fingerprint(candidate)
                self.mark_seen(candidate)
                self._record_autonomous_selection(candidate)
                self.external = [c for c in self.external if self.semantic_fingerprint(c) != key]
                self._expansion_queue.append(identity)
                family = candidate["family"]
                self._expansion_selected += 1
                self._expansion_family_selections[family] = self._expansion_family_selections.get(family, 0) + 1
                scan.update(status="selected", parent_trial_id=identity,
                            family=family, semantic_fingerprint=key,
                            pending_parent_count=len(self._expansion_queue),
                            parent_origin=parent.get("origin", parent["candidate"].get("origin", "builtin")),
                            expected_cost_seconds=self.expected_cost(candidate),
                            cost_limit_seconds=.8 * remaining)
                return candidate
            if scan["status"] == "deadline_pending":
                break
        if scan["status"] != "deadline_pending":
            if self._expansion_queue:
                scan["status"] = "tranche_pending"
            elif not parents:
                scan["status"] = "no_additional_observed_parents"
        if not self._expansion_queue and scan["status"] != "deadline_pending":
            self._expansion_revision = revision
            self._expansion_completed_allowance = remaining
        scan["pending_parent_count"] = len(self._expansion_queue)
        scan["scan_complete"] = not self.has_pending_expansion
        return None

    def next(self, progress: float, remaining: float, *, deadline: float | None = None) -> dict | None:
        if deadline is not None and time.monotonic() >= deadline:
            self._last_expansion_scan = {"status": "deadline_pending", "reason": "scan_deadline",
                "parents_considered": 0, "scan_complete": False}
            return None
        ranked = [record for record in self.ranked() if self._expansion_receipt(record)["allowed"]]
        pool = []
        portfolio_policy = self.policy in {"portfolio", "optuna"}
        if self.llm_loop == "adaptive" and len(self.records) >= 3:
            builtin = list(self.drafts)
            external = self.prioritized_pending(remaining)
            if not portfolio_policy and ranked:
                builtin = self._mutations(self._parent(ranked, progress), ranked) + builtin
            # Two early LLM experiments may run together; then give a remaining
            # built-in candidate a slot so the reference portfolio also progresses.
            pool = (builtin + external if self.external_streak >= 2 else external + builtin)
        elif self.llm_loop == "adaptive":
            pool.extend(self.drafts)
        # A failed initial model must not prevent a different family being tried.
        else:
            initial_count = 3 if not portfolio_policy else len(self.drafts)
            if len(self.records) < initial_count or not ranked:
                pool.extend(self.drafts)
            elif self.external:
                pool.extend(self.external)
            if portfolio_policy:
                pool.extend(self.drafts)
            elif ranked:
                if self.policy == "graph" and (len(self.records) % 4 == 3 or len(ranked) < 3):
                    pool.extend(self.drafts)
                pool.extend(self._mutations(self._parent(ranked, progress), ranked))
                pool.extend(self.drafts)
        if portfolio_policy and ranked and not any(
                not self.is_seen(c) and self.expected_cost(c) <= .8 * remaining
                for c in self.drafts):
            # Exhausted or currently unaffordable drafts must not strand cheap
            # local changes. Keep expensive drafts unseen for a later allowance
            # and preserve external proposals' priority. The engine's trial cap
            # and the cost check below still bound every mutation.
            parents = self._mutation_parents(ranked, progress)
            if self.parameter_tuner is not None and not any(
                    not self.is_seen(c) and self.expected_cost(c) <= .8 * remaining for c in pool):
                for parent in parents:
                    if parent["candidate"].get("family") == "llm_ensemble":
                        continue
                    if self.expected_cost(parent["candidate"]) > .8 * remaining:
                        continue
                    proposal = self.parameter_tuner.propose(parent, self.records, self.is_seen)
                    if proposal is not None:
                        self._inherit_proposal_reference(proposal, parent)
                        try:
                            clean = self.normalize_candidate(sanitize(proposal))
                            if self.semantic_fingerprint(clean) != self.semantic_fingerprint(proposal):
                                raise ValueError("sanitization_changed_optimizer_recipe")
                        except (ValueError, TypeError, OverflowError):
                            self.discard(proposal, reason="optimizer_proposal_sanitization_rejected")
                        else:
                            pool.append(clean)
                            break
            for parent in parents:
                if deadline is not None and time.monotonic() >= deadline:
                    break
                variants = self._mutations(parent, ranked)
                pool.extend(variants)
                # Only one candidate can run now. Do not materialize hundreds
                # of later branch mutations before selecting an available one.
                if any(not self.is_seen(item) and self.expected_cost(item) <= .8 * remaining
                       and self.candidate_allocation(item)["allowed"]
                       for item in variants):
                    break
        for c in pool:
            if deadline is not None and time.monotonic() >= deadline:
                self._last_expansion_scan = {"status": "deadline_pending", "reason": "scan_deadline",
                    "parents_considered": 0, "scan_complete": False}
                return None
            c = self.normalize_candidate(c)
            key = self.semantic_fingerprint(c)
            if self.is_seen(c):
                self.discard(c, reason="optimizer_proposal_already_seen")
                continue
            if ranked and self.expected_cost(c) > .8 * remaining:
                self.discard(c, reason="optimizer_proposal_unaffordable")
                continue
            if not self.candidate_allocation(c, record_deferral=True)["allowed"]:
                self.discard(c, reason="measured_cost_and_negative_family_evidence")
                continue
            self.mark_seen(c)
            self._record_autonomous_selection(c)
            if any(self.semantic_fingerprint(queued) == key for queued in self.external):
                self._external_rank_dispatches += 1
            self.external = [queued for queued in self.external if self.semantic_fingerprint(queued) != key]
            return c
        if portfolio_policy and ranked:
            return self._expand(ranked, remaining, deadline=deadline)
        if self._deferred_parents:
            self._last_expansion_scan = {"status": "validation_deferred", "parents_considered": 0,
                "deferred_parent_count": len(self._deferred_parents), "scan_complete": True}
        return None

