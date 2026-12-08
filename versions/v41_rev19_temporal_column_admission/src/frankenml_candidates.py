"""Effective candidate identity shared by search and evidence consumers.

This is an execution description, not a replacement candidate: it resolves only
executor-proven defaults, aliases and inactive settings. Data-dependent equality
(e.g. a requested feature absent from a frame) still needs measured feature
checks. Dependency defaults not fixed by this repository are kept conservative.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re


_CLASSICAL = {"gaussian_nb", "linear_svm", "knn"}
_SUPERVISED = {"catboost", "lightgbm", "xgboost", "extra_trees", "histgb", "linear", "text_linear", "tabm"} | _CLASSICAL
_DISTANCE = {"kmeans", "minibatch_kmeans", "gaussian_mixture", "isolation_forest", "anomaly_ensemble", "ecod", "lof"}
_COUNT_OR_FRACTION = {"max_features", "max_samples", "min_samples_leaf", "min_samples_split"}
_TREE_DEFAULTS = {
    "catboost": dict(iterations=600, depth=6, learning_rate=.06, l2_leaf_reg=5., random_strength=.5),
    "lightgbm": dict(n_estimators=1200, learning_rate=.04, num_leaves=31, min_child_samples=30,
        colsample_bytree=.9, subsample=.85, subsample_freq=1, reg_alpha=.05, reg_lambda=3., max_bin=255,
        max_depth=-1, min_child_weight=.001, min_split_gain=0.),
    "xgboost": dict(n_estimators=1000, max_depth=6, learning_rate=.05, min_child_weight=3.,
        subsample=.85, colsample_bytree=.9, reg_alpha=.02, reg_lambda=5., max_bin=256),
    "extra_trees": dict(n_estimators=256, min_samples_leaf=2, min_samples_split=2, max_features=.85,
        bootstrap=False, max_depth=None),
    "histgb": dict(max_iter=400, learning_rate=.08, max_leaf_nodes=31, min_samples_leaf=25,
        l2_regularization=1., max_bins=255, max_depth=None, max_features=1.),
    "lightgbm_ranker": dict(n_estimators=600, num_leaves=31, learning_rate=.05, min_child_samples=20,
        max_depth=-1, colsample_bytree=1., subsample=1., subsample_freq=0, reg_alpha=0., reg_lambda=0.),
    "catboost_ranker": dict(iterations=600, depth=6, learning_rate=.05, l2_leaf_reg=3.),
}
_TEXT_DEFAULTS = dict(text_min_df=2, text_max_chars=4096, text_max_features=40000,
    text_char_ngrams=False, text_char_max_features=30000, onehot_min_frequency=2, onehot_max_categories=256)
_TEXT_LIMITS = dict(text_min_df=(1, 50), text_max_chars=(256, 8192), text_max_features=(256, 80000),
    text_char_max_features=(256, 60000), onehot_min_frequency=(1, 1000), onehot_max_categories=(8, 1024))
_TABULAR_KEYS = {"drop_constant", "numeric_coercion", "numeric_coercion_threshold", "parse_datetimes",
    "frequency_encoding", "frequency", "missing_count", "missing_indicators", "row_aggregates",
    "numeric_row_aggregates", "log_skew", "log_skewed", "log_skew_threshold", "max_log_features",
    "max_categories", "min_category_count", "rare_min_count", "category_interactions",
    "max_category_interactions", "interaction_max_cardinality", "pairwise", "numeric_interactions",
    "max_pairwise_features"}


# Ensemble members are immutable execution recipes; provenance belongs to the
# enclosing trial and its explicit ancestry, not to nested estimator arguments.
ENSEMBLE_BASE_FAMILIES = frozenset(_SUPERVISED)
ENSEMBLE_RECIPE_KEYS = frozenset({"family", "params", "features", "target_transform",
    "class_weight_power", "max_class_weight", "cleaning", "feature_code", "feature_code_sha256"})


def validate_temporal_history_config(history: dict) -> None:
    """Check the encoder's data-free contract without changing the recipe.

    Column existence, numeric lag dtype and usable time values still require
    the actual training frame. Structural contradictions are knowable before
    queueing a worker, including when inherited or nested inside an ensemble.
    Local string conversion/deduplication matches TemporalHistoryEncoder; it
    never removes, substitutes or edits a requested model control.
    """
    if not isinstance(history, dict):
        raise ValueError("temporal_history must be an object")
    time_column = str(history.get("time_column", ""))
    smoothing = float(history.get("smoothing", 5.0))
    if not math.isfinite(smoothing) or smoothing < 0:
        raise ValueError("Temporal history smoothing must be finite and nonnegative")
    groups = history.get("keys", [])
    if not isinstance(groups, (list, tuple)) or not 1 <= len(groups) <= 3:
        raise ValueError("Temporal history requires one to three entity keys")
    excluded = {time_column}
    for group in groups:
        if not isinstance(group, (list, tuple)):
            raise ValueError("Each temporal entity key must be a list of columns")
        columns = list(dict.fromkeys(str(column) for column in group))
        if not 2 <= len(columns) <= 5:
            raise ValueError("Each temporal entity key must contain two to five distinct columns")
        if time_column in columns:
            raise ValueError("An entity key must not contain its time column")
        excluded.update(columns)
    requested_lags = history.get("lag_columns", [])
    if isinstance(requested_lags, str):
        if requested_lags != "auto":
            raise ValueError("lag_columns must be a list of numeric columns or 'auto'")
        limit = history.get("lag_max_columns", 1)
        if isinstance(limit, bool):
            raise ValueError("lag_max_columns must be an integer")
        # Match the encoder's established integer conversion and bounded limit.
        max(1, min(4, int(limit)))
    elif isinstance(requested_lags, (list, tuple)):
        columns = list(dict.fromkeys(str(column) for column in requested_lags))
        if len(columns) > 4:
            raise ValueError("Temporal history supports at most four lag columns")
        for column in columns:
            if column in excluded:
                raise ValueError(f"Temporal lag column cannot be a time or entity-key column: {column}")
    else:
        raise ValueError("lag_columns must be a list of numeric columns or 'auto'")


def validate_candidate_semantics(candidate: dict, *, task_type: str | None = None,
                                 metric: str | None = None) -> None:
    """Reject incompatible controls before normalization can hide their intent.

    This is data-free admission, not a replacement for the worker's fit-time
    checks. Unknown task/metric contexts defer only those contextual predicates;
    graph/engine execution identity supplies both before starting any worker.
    Inherited and ensemble recipes obey the same contract as standalone ones.
    """
    if not isinstance(candidate, dict):
        raise ValueError("Candidate must be an object")
    if candidate.get("family") == "llm_ensemble":
        spec = candidate.get("ensemble")
        members = spec.get("members") if isinstance(spec, dict) else None
        if not isinstance(members, list):
            raise ValueError("Ensemble members must be an array")
        for member in members:
            recipe = member.get("recipe") if isinstance(member, dict) else None
            if not isinstance(recipe, dict) or recipe.get("family") == "llm_ensemble":
                raise ValueError("Ensemble members require ordinary execution recipes")
            validate_candidate_semantics(recipe, task_type=task_type, metric=metric)
        return
    params, features = candidate.get("params", {}), candidate.get("features", {})
    if not isinstance(params, dict) or not isinstance(features, dict):
        raise ValueError("Candidate params and features must be objects")
    history = features.get("temporal_history")
    if history and not isinstance(history, dict):
        raise ValueError("temporal_history must be an object")
    if history:
        validate_temporal_history_config(history)
    if history and task_type not in {None, "regression"}:
        raise ValueError("temporal_history requires regression")
    baseline = history.get("residual_baseline", "") if isinstance(history, dict) else ""
    if not isinstance(baseline, str) or baseline not in {"", "mean", "last_mean"}:
        raise ValueError("Historical residual_baseline must be mean, last_mean, or explicitly disabled with an empty string")
    transform = candidate.get("target_transform", "none")
    if baseline and (task_type not in {None, "regression"}
                     or metric not in {None, "rmse", "mae"} or transform != "none"):
        raise ValueError("Historical residuals require rmse/mae regression with target_transform=none; "
                         "explicitly disable the inherited residual_baseline before changing target space")
    if "residual_loss" in params:
        if candidate.get("family") != "lightgbm":
            raise ValueError("residual_loss is supported only by LightGBM; it cannot be silently discarded during family transfer")
        loss = params["residual_loss"]
        if not isinstance(loss, str) or loss not in {"squared", "fair"}:
            raise ValueError("Unsupported historical residual loss")
        if loss == "fair" and (not baseline or task_type not in {None, "regression"}
                               or metric not in {None, "rmse"} or transform != "none"):
            raise ValueError("Fair requires LightGBM residual regression, raw RMSE, and a residual_baseline; "
                             "explicitly disable Fair when removing the baseline or changing target space")


def normalize_ensemble_weights(values, count):
    if (not isinstance(values, list) or len(values) != count
            or any(isinstance(v, bool) or not isinstance(v, (int, float))
                   or not math.isfinite(v) or v <= 0 for v in values)):
        raise ValueError("Ensemble weights must be aligned, positive finite numbers")
    # Scaling avoids overflow for individually finite weights. Fifteen significant
    # digits give stable proportional identities and idempotent JSON round trips.
    largest = max(values)
    scaled = [v / largest for v in values]
    total = math.fsum(scaled)
    result = [float(format(v / total, ".15g")) for v in scaled]
    if any(v <= 0 for v in result):
        raise ValueError("Ensemble weight ratio is too small to represent")
    if largest <= 1. and math.isclose(math.fsum(values), 1., abs_tol=1e-14, rel_tol=0.):
        result = [float(format(v, ".15g")) for v in values]
    return result


def normalize_ensemble_spec(spec: dict, *, task_type: str | None = None,
                            allow_materialized_code: bool = False) -> dict:
    """Strict, idempotent atomic recipe with canonical member/weight order.

    This validates execution structure only. The owner must separately resolve
    every member against successful run history; arbitrary nested recipes from
    an LLM are never an admission path.
    """
    if task_type not in {None, "classification", "regression"}:
        raise ValueError("LLM ensembles support classification/regression only")
    if not isinstance(spec, dict) or spec.get("method") not in {"blend", "stack"}:
        raise ValueError("Ensemble method must be blend or stack")
    method = spec["method"]
    weight_mode = spec.get("weight_mode", "fixed") if method == "blend" else None
    if method == "blend" and weight_mode not in {"fixed", "oof"}:
        raise ValueError("Blend weight_mode must be fixed or oof")
    learned = method == "stack" or weight_mode == "oof"
    allowed = ({"method", "members", "weights", "weight_mode"} | ({"folds"} if learned else set())
               if method == "blend" else {"method", "members", "folds", "meta"})
    if set(spec) - allowed:
        raise ValueError("Unknown or inactive ensemble controls")
    if learned:
        folds = spec.get("folds", 3)
        if isinstance(folds, bool) or not isinstance(folds, int) or not 2 <= folds <= 4:
            raise ValueError("OOF folds must be an integer in 2..4")
    members = spec.get("members")
    if not isinstance(members, list) or not 2 <= len(members) <= 5:
        raise ValueError("An ensemble needs two to five members")
    from frankenml_search import PARAMS, sanitize
    normalized, identities, identifiers = [], set(), set()
    for member in members:
        if not isinstance(member, dict) or set(member) != {"trial_id", "recipe"}:
            raise ValueError("An ensemble member requires only trial_id and recipe")
        identifier, recipe = member["trial_id"], member["recipe"]
        if not isinstance(identifier, str) or not identifier or len(identifier) > 200 or identifier in identifiers:
            raise ValueError("Ensemble member IDs must be distinct observed identifiers")
        identifiers.add(identifier)
        if (not isinstance(recipe, dict) or recipe.get("family") not in ENSEMBLE_BASE_FAMILIES
                or set(recipe) - ENSEMBLE_RECIPE_KEYS):
            raise ValueError("Members require ordinary supervised execution recipes; recursion is forbidden")
        if task_type == "regression" and recipe["family"] == "gaussian_nb":
            raise ValueError("GaussianNB is classification only")
        params = recipe.get("params", {})
        if not isinstance(params, dict) or set(params) - PARAMS[recipe["family"]]:
            raise ValueError("Unknown base-model parameters in ensemble recipe")
        clean = sanitize(recipe, refit=True)
        clean = {k: v for k, v in clean.items() if k in ENSEMBLE_RECIPE_KEYS}
        code = clean.get("feature_code")
        if code:
            digest = hashlib.sha256(code.encode()).hexdigest()
            if clean.get("feature_code_sha256") != digest:
                raise ValueError("Generated ensemble member code requires its verified SHA256")
        elif "feature_code_sha256" in clean:
            if not allow_materialized_code or not isinstance(clean["feature_code_sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", clean["feature_code_sha256"]):
                raise ValueError("A code digest without verified materialized views cannot execute")
        if learned and (code or clean.get("feature_code_sha256") or clean["features"].get("domain_weighting", "none") != "none"):
            raise ValueError("OOF ensembles require fold-local inputs; generated code and domain weighting are unsupported")
        def member_identity(task):
            execution = effective_config(clean, task_type=task)
            if clean.get("feature_code_sha256"):
                execution["feature_code_sha256"] = clean["feature_code_sha256"]
            text = json.dumps(_identity_payload(execution), sort_keys=True, separators=(",", ":"), allow_nan=False)
            return hashlib.sha256(text.encode()).hexdigest()
        identity = member_identity(task_type)
        if identity in identities:
            raise ValueError("Duplicate effective ensemble members are forbidden")
        identities.add(identity)
        # Task-specific inactive settings may change identity but never change
        # the packed frame order between generic sanitizer and typed worker.
        normalized.append((member_identity(None), {"trial_id": identifier, "recipe": clean}))
    if method == "blend":
        weights = normalize_ensemble_weights(spec.get("weights"), len(members))
        ordered = sorted(zip(normalized, weights), key=lambda item: item[0][0])
        result = {"method": method, "members": [item[0][1] for item in ordered],
                  "weights": normalize_ensemble_weights([item[1] for item in ordered], len(members))}
        if learned:
            result.update(weight_mode="oof", folds=folds)
    else:
        meta = spec.get("meta")
        if not isinstance(meta, dict) or meta.get("kind") not in {"ridge", "logistic"}:
            raise ValueError("Stack meta must declare ridge or logistic")
        kind = meta["kind"]
        key = "alpha" if kind == "ridge" else "C"
        if set(meta) != {"kind", key}:
            raise ValueError("Stack meta requires exactly its kind and regularization parameter")
        value = meta[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("Stack regularization must be positive and finite")
        if task_type is not None and kind != ("ridge" if task_type == "regression" else "logistic"):
            raise ValueError("Stack meta learner does not match the task")
        result = {"method": method, "members": [member for _, member in sorted(normalized)],
                  "folds": folds, "meta": {"kind": kind, key: float(value)}}
    return result


def _identity_payload(execution):
    payload = _number(execution)
    def preserve(source, target):
        if isinstance(source, dict):
            if source.get("family") == "extra_trees":
                for key in _COUNT_OR_FRACTION & source.get("params", {}).keys():
                    target["params"][key] = source["params"][key]
            for key, value in source.items():
                preserve(value, target[key])
        elif isinstance(source, list):
            for before, after in zip(source, target):
                preserve(before, after)
    preserve(execution, payload)
    return payload



def temporal_history_feature_names(available_columns, key_count, lag_count, *, include_time_gap=False,
                                   include_target_trend=False):
    """Allocate the encoder's exact output names without data, labels or fitting.

    lag_count is already resolved by the caller: explicit configuration during
    admission, or actual train-only automatic selection in the encoder.
    """
    if type(key_count) is not int or not 1 <= key_count <= 3:
        raise ValueError("Temporal schema requires one to three entity keys")
    if type(lag_count) is not int or not 0 <= lag_count <= 4:
        raise ValueError("Temporal schema requires zero to four lag columns")
    occupied = set(available_columns)
    result = []
    for number in range(key_count):
        statistics = ["mean", "std", "count", "last_mean", "cold_start"]
        for index in range(lag_count):
            statistics.extend(f"lag{index}_{statistic}" for statistic in ["previous", "change", "relative_change", "missing"])
        if include_time_gap:
            statistics.append("time_gap")
        if include_target_trend:
            statistics.extend(["target_delta", "target_slope"])
        names = {}
        for statistic in statistics:
            name = f"__history_{number}_{statistic}"
            while name in occupied:
                name += "_"
            occupied.add(name)
            names[statistic] = name
        result.append(names)
    return result

def feature_column_references(features, *, scopes=("selectors", "fitted", "interactions")):
    """Validate explicit references against the caller's actual representation.

    Call selectors/fitted before selection, then interactions after row-code,
    temporal and fitted outputs exist, before constant/type pruning. This pure
    helper never guesses column names, executes code, or interprets dtypes.
    Automatic interaction selection has no explicit column references.
    """
    if not isinstance(features, dict):
        raise ValueError("features must be an object")
    scopes = tuple(scopes)
    if set(scopes) - {"selectors", "fitted", "interactions", "text"}:
        raise ValueError("Unknown column-validation scope")
    references = []

    def one(value, path):
        if not isinstance(value, str):
            raise ValueError(f"Explicit column at {path} must be a string")
        references.append((path, value))

    def names(values, path):
        if not isinstance(values, (list, tuple)):
            raise ValueError(f"{path} must be a list of column names")
        for index, value in enumerate(values):
            one(value, f"{path}[{index}]")

    if "selectors" in scopes:
        for key in ("selected_columns", "drop_columns"):
            if key in features and features[key] is not None:
                names(features[key], key)
    if "text" in scopes and features.get("text_columns") is not None:
        names(features["text_columns"], "text_columns")
    if "fitted" in scopes and features.get("fitted_transforms"):
        config = features["fitted_transforms"]
        if not isinstance(config, dict):
            raise ValueError("fitted_transforms must be an object")
        for index, spec in enumerate(config.get("numeric", [])):
            one(spec.get("column"), f"fitted_transforms.numeric[{index}].column")
        for index, spec in enumerate(config.get("groups", [])):
            for key in ("by", "columns"):
                names(spec.get(key, []), f"fitted_transforms.groups[{index}].{key}")
    if "interactions" in scopes:
        key = "pairwise" if "pairwise" in features else "numeric_interactions"
        spec = features.get(key)
        if isinstance(spec, (list, tuple)):
            for index, pair in enumerate(spec):
                path = f"{key}[{index}]"
                if isinstance(pair, dict):
                    one(pair.get("left", pair.get("a")), path + ".left")
                    one(pair.get("right", pair.get("b")), path + ".right")
                elif isinstance(pair, (list, tuple)) and len(pair) >= 2:
                    one(pair[0], path + "[0]")
                    one(pair[1], path + "[1]")
                else:
                    raise ValueError(f"Invalid explicit numeric interaction at {path}")
        crosses = features.get("category_interactions")
        if isinstance(crosses, (list, tuple)):
            for index, pair in enumerate(crosses):
                path = f"category_interactions[{index}]"
                if isinstance(pair, dict):
                    pair = pair.get("columns", [pair.get("left"), pair.get("right")])
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    raise ValueError(f"Invalid explicit categorical interaction at {path}")
                one(pair[0], path + "[0]")
                one(pair[1], path + "[1]")
    return references


def validate_feature_column_references(features, available_columns, *, scopes=("selectors", "fitted", "interactions")):
    """Validate exact explicit references against the supplied representation."""
    scopes = tuple(scopes)
    known = {str(c) for c in available_columns}
    references = feature_column_references(features, scopes=scopes)
    missing = [(path, name) for path, name in references if name not in known]
    if missing:
        detail = "; ".join(f"{path}={name!r}" for path, name in missing[:12])
        raise ValueError("Unknown requested feature column(s) in the supplied representation: " + detail)
    return {"status": "validated", "scopes": list(scopes), "reference_count": len(references),
            "available_column_count": len(known), "names_guessed": False}


def normalize_fitted_feature_config(features: dict, family: str) -> dict:
    """Validate the opt-in fitted transform contract before worker admission.

    Other feature controls retain their existing semantics. Empty fitted config
    has the same execution identity as omission; active transforms cannot be
    silently ignored by text or distance builders.
    """
    if not isinstance(features, dict):
        raise ValueError("features must be an object")
    result = copy.deepcopy(features)
    if "fitted_transforms" not in result:
        return result
    from frankenml_fitted_transforms import FittedTransforms
    fitted = FittedTransforms(result["fitted_transforms"]).config
    if not fitted["numeric"] and not fitted["groups"]:
        result.pop("fitted_transforms")
        return result
    supported = {"catboost", "lightgbm", "xgboost", "extra_trees", "histgb", "linear", "tabm",
                 "lightgbm_ranker", "catboost_ranker"} | _CLASSICAL
    if family not in supported:
        raise ValueError(f"fitted_transforms is not supported for family {family!r}")
    required = {s["column"] for s in fitted["numeric"]}
    for spec in fitted["groups"]:
        required.update(spec["by"] + spec["columns"])
    dropped = {str(c) for c in result.get("drop_columns", [])}
    selected = result.get("selected_columns")
    unavailable = required & dropped
    if selected is not None:
        unavailable |= required - {str(c) for c in selected}
    if unavailable:
        raise ValueError(f"fitted_transforms requires excluded source columns: {sorted(unavailable)}")
    result["fitted_transforms"] = fitted
    return result


def _number(value, *, normalize_floats=True):
    # Numeric equivalence is safe only after executor coercion. The fingerprint
    # restores count/fraction union types below; display always retains types.
    if normalize_floats and isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {str(k): _number(v, normalize_floats=normalize_floats) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_number(v, normalize_floats=normalize_floats) for v in value]
    return value


def _bounded_int(value, low, high):
    return min(high, max(low, int(value)))


def _feature_config(candidate, params):
    family = candidate["family"]
    f = normalize_fitted_feature_config(candidate.get("features") or {}, family)
    if family in _DISTANCE:
        # Unknown settings must survive: the executor rejects them, rather than
        # silently treating an invalid candidate as a valid existing recipe.
        f.setdefault("scaling", "standard")
        f["log1p"] = bool(f.get("log1p", False))
        return f
    for key in ("drop_columns", "selected_columns"):
        if f.get(key) is not None:
            f[key] = sorted({str(v) for v in f[key]})
    if not f.get("drop_columns"):
        f.pop("drop_columns", None)
    if f.get("selected_columns", object()) is None:
        f.pop("selected_columns")
    f.setdefault("domain_weighting", "none")
    # Ranking FeatureBuilder does not use supervised weighting/history.
    if family.endswith("_ranker"):
        f.pop("domain_weighting", None)
        f.pop("temporal_history", None)
    elif not f.get("temporal_history"):
        f.pop("temporal_history", None)
    if isinstance(f.get("temporal_history"), dict):
        history = f["temporal_history"]
        for toggle in ("include_time_gap", "include_target_trend"):
            if history.get(toggle):
                history[toggle] = bool(history[toggle])
            else:
                history.pop(toggle, None)
        if not history.get("lag_columns"):
            history.pop("lag_columns", None)
            history.pop("lag_max_columns", None)
        elif history.get("lag_columns") == "auto":
            history["lag_max_columns"] = _bounded_int(history.get("lag_max_columns", 1), 1, 4)
        else:
            history.pop("lag_max_columns", None)
            history["lag_columns"] = list(dict.fromkeys(map(str, history["lag_columns"])))
    if family == "text_linear":
        for key in _TABULAR_KEYS:
            f.pop(key, None)
        for key, default in _TEXT_DEFAULTS.items():
            f.setdefault(key, default)
        for key, bounds in _TEXT_LIMITS.items():
            f[key] = _bounded_int(f[key], *bounds)
        f["text_char_ngrams"] = bool(f["text_char_ngrams"])
        if not f["text_char_ngrams"]:
            f.pop("text_char_max_features", None)
        return f
    for key in set(_TEXT_DEFAULTS) | {"text_columns"}:
        if family not in {"linear", *_CLASSICAL} or not key.startswith("onehot_"):
            f.pop(key, None)
    if family in {"linear", *_CLASSICAL}:
        f["onehot_min_frequency"] = max(1, int(f.get("onehot_min_frequency", 2)))
        f["onehot_max_categories"] = _bounded_int(f.get("onehot_max_categories", 256), 8, 1024)
    for key, alias in (("frequency_encoding", "frequency"), ("row_aggregates", "numeric_row_aggregates")):
        f[key] = bool(f.get(key, f.get(alias, False)))
        f.pop(alias, None)
    for key, default in (("drop_constant", True), ("numeric_coercion", True), ("parse_datetimes", False),
                         ("missing_count", False), ("missing_indicators", False)):
        f[key] = bool(f.get(key, default))
    if f["numeric_coercion"]:
        f["numeric_coercion_threshold"] = float(f.get("numeric_coercion_threshold", .98))
    else:
        f.pop("numeric_coercion_threshold", None)
    f["max_categories"] = _bounded_int(f.get("max_categories", 4096), 8, 16384)
    if family == "histgb":
        f["max_categories"] = max(8, min(f["max_categories"], int(params["max_bins"]) - 3, 252))
    f["min_category_count"] = max(1, int(f.get("min_category_count", f.get("rare_min_count", 1))))
    f.pop("rare_min_count", None)
    f["log_skew"] = f.get("log_skew", f.get("log_skewed", False))
    f.pop("log_skewed", None)
    if f["log_skew"]:
        if isinstance(f["log_skew"], (list, tuple)):
            f["log_skew"] = sorted(set(map(str, f["log_skew"])))
            f.pop("log_skew_threshold", None)
        else:
            f["log_skew"] = True
            f["log_skew_threshold"] = float(f.get("log_skew_threshold", 1.))
        f["max_log_features"] = _bounded_int(f.get("max_log_features", 24), 0, 128)
        if f["max_log_features"] == 0:
            f["log_skew"] = False
            f.pop("log_skew_threshold", None)
            f.pop("max_log_features", None)
    else:
        f["log_skew"] = False
        f.pop("log_skew_threshold", None)
        f.pop("max_log_features", None)
    f["category_interactions"] = f.get("category_interactions", False)
    if f["category_interactions"]:
        if not isinstance(f["category_interactions"], (list, tuple)):
            f["category_interactions"] = True
        f["max_category_interactions"] = _bounded_int(f.get("max_category_interactions", 6), 0, 24)
        f["interaction_max_cardinality"] = _bounded_int(f.get("interaction_max_cardinality", 4096), 16, 65536)
        if f["max_category_interactions"] == 0:
            f["category_interactions"] = False
            f.pop("max_category_interactions", None)
            f.pop("interaction_max_cardinality", None)
    else:
        f["category_interactions"] = False
        f.pop("max_category_interactions", None)
        f.pop("interaction_max_cardinality", None)
    f["pairwise"] = f.get("pairwise", f.get("numeric_interactions", []))
    f.pop("numeric_interactions", None)
    if f["pairwise"]:
        if f["pairwise"] is True:
            f["pairwise"] = {}
        if isinstance(f["pairwise"], dict):
            f["pairwise"] = {"top_n": _bounded_int(f["pairwise"].get("top_n", 4), 2, 16),
                            "ops": f["pairwise"].get("ops", ["ratio", "product"])}
        f["max_pairwise_features"] = _bounded_int(f.get("max_pairwise_features", 12), 0, 64)
        if f["max_pairwise_features"] == 0:
            f["pairwise"] = []
            f.pop("max_pairwise_features", None)
    else:
        f["pairwise"] = []
        f.pop("max_pairwise_features", None)
    return f


def _model_params(candidate, task_type, task_metadata, metric):
    family = candidate["family"]
    raw = copy.deepcopy(candidate.get("params") or {})
    if family in _CLASSICAL:
        from frankenml_classical import normalize_classical_params
        return normalize_classical_params(family, raw, task_type=task_type or "classification")[0]
    if family in _SUPERVISED:
        # Reuse the executor's bounds/types instead of maintaining another set.
        from frankenml_models import _clean_parameters, _boosting_count
        p, _ = _clean_parameters(family, raw, task_type)
        if family == "tabm":
            from dataclasses import asdict
            from frankenml_tabm import TabMConfig, TABM_PARAMS
            defaults = {k: v for k, v in asdict(TabMConfig()).items() if k in TABM_PARAMS}
            defaults.update(p)
            if "best_iteration" in defaults:
                defaults["max_epochs"] = defaults.pop("best_iteration")
            p = defaults
        residual_loss = p.pop("residual_loss", "squared")
        if family in _TREE_DEFAULTS:
            defaults = copy.deepcopy(_TREE_DEFAULTS[family])
            count_key = "iterations" if family == "catboost" else "max_iter" if family == "histgb" else "n_estimators"
            count = _boosting_count(p, family, defaults[count_key])
            defaults.update(p)
            defaults[count_key] = count
            if family != "extra_trees":
                defaults.setdefault("early_stopping_rounds", 75)
            p = defaults
        if family == "catboost":
            if p.get("bootstrap_type", "Bayesian") == "Bayesian":
                p.pop("subsample", None)
            else:
                p.pop("bagging_temperature", None)
            if p.get("grow_policy", "SymmetricTree") != "Lossguide":
                p.pop("max_leaves", None)
        elif family == "xgboost" and p.get("max_depth") is None:
            p["max_depth"] = 6
        elif family == "extra_trees":
            if not p["bootstrap"]:
                p.pop("max_samples", None)
            else:
                p.setdefault("max_samples", None)
            if task_type in {"classification", "regression"}:
                p.setdefault("criterion", "gini" if task_type == "classification" else "squared_error")
        elif family in {"linear", "text_linear"}:
            text = family == "text_linear"
            regression = task_type == "regression"
            if task_type in {"classification", "regression"}:
                if regression:
                    p.pop("C", None)
                    p.pop("penalty", None)
                    p.pop("l1_ratio", None)
                    p.setdefault("alpha", 10.)
                else:
                    p.pop("alpha", None)
                    p.setdefault("C", 4. if text else 1.)
                p.setdefault("tol", 1e-4 if text and not regression else 1e-3)
                p.setdefault("max_iter", 300 if text else 1000 if regression else 350)
                if not text:
                    valid = {"lsqr", "sparse_cg", "auto"} if regression else {"saga", "lbfgs", "liblinear"}
                    p["solver"] = p.get("solver", "lsqr" if regression else "saga")
                    if p["solver"] not in valid:
                        p["solver"] = "lsqr" if regression else "saga"
                    if not regression:
                        p.setdefault("penalty", "l2")
                        if p["penalty"] == "elasticnet":
                            p["solver"] = "saga"
                            p.setdefault("l1_ratio", .5)
                        elif p["penalty"] == "l1" and p["solver"] == "lbfgs":
                            p["solver"] = "saga"
                        if p["penalty"] != "elasticnet":
                            p.pop("l1_ratio", None)
            if text:
                p["max_iter"] = _bounded_int(p.pop("best_iteration", p.get("max_iter", 300)), 1, 2000)
        if family == "lightgbm":
            p["residual_loss"] = residual_loss
    else:
        from frankenml_special_models import _PARAMS, _integer, _number as checked_number
        p = {k: v for k, v in raw.items() if k in _PARAMS[family]}
        if family.endswith("_ranker"):
            count = p.pop("best_iteration", p.get("iterations", p.get("n_estimators", 600)))
            p.pop("iterations", None)
            p.pop("n_estimators", None)
            defaults = copy.deepcopy(_TREE_DEFAULTS[family])
            defaults.update(p)
            defaults["iterations" if family == "catboost_ranker" else "n_estimators"] = _integer(count, 1, 10000, "boosting count")
            defaults.setdefault("early_stopping_rounds", 80)
            p = defaults
            p["early_stopping_rounds"] = _integer(p["early_stopping_rounds"], 1, 1000, "early stopping rounds")
            p["learning_rate"] = checked_number(p["learning_rate"], 1e-4, 1., "learning_rate")
            if family == "lightgbm_ranker":
                for name, low, high in (("num_leaves", 2, 255), ("max_depth", -1, 16),
                                       ("min_child_samples", 1, 10000), ("subsample_freq", 0, 100)):
                    p[name] = _integer(p[name], low, high, name)
                for name in ("subsample", "colsample_bytree"):
                    p[name] = checked_number(p[name], .05, 1., name)
                for name in ("reg_alpha", "reg_lambda"):
                    p[name] = checked_number(p[name], 0., 10000., name)
                p.setdefault("objective", "lambdarank")
                if p["objective"] not in {"lambdarank", "rank_xendcg"}:
                    raise ValueError("Unsupported ranking objective")
                if "lambdarank_truncation_level" in p:
                    p["lambdarank_truncation_level"] = _integer(p["lambdarank_truncation_level"], 1, 10003,
                                                               "lambdarank_truncation_level")
                if "lambdarank_norm" in p and not isinstance(p["lambdarank_norm"], bool):
                    raise ValueError("lambdarank_norm must be boolean")
                if p["objective"] == "lambdarank":
                    match = re.fullmatch(r"ndcg(?:_at_|@)?(\d+)?", str(metric).lower())
                    cutoff = int(match.group(1) or task_metadata.get("ndcg_at", 10)) if match else 10
                    p.setdefault("lambdarank_truncation_level", cutoff + 3)
                    p.setdefault("lambdarank_norm", True)
                elif p["objective"] == "rank_xendcg":
                    p.pop("lambdarank_truncation_level", None)
                    p.pop("lambdarank_norm", None)
            else:
                for name, low, high in (("depth", 2, 10), ("border_count", 2, 255)):
                    if name in p:
                        p[name] = _integer(p[name], low, high, name)
                for name in ("l2_leaf_reg", "random_strength"):
                    if name in p:
                        p[name] = checked_number(p[name], 0., 10000., name)
        elif family in {"kmeans", "minibatch_kmeans", "gaussian_mixture"}:
            if task_metadata.get("n_clusters") is not None:
                p["n_clusters"] = task_metadata["n_clusters"]
            p.setdefault("max_iter", 200)
            p.setdefault("n_init", 10 if family == "kmeans" else 1)
            p.setdefault("tol", 1e-4)
            if family == "minibatch_kmeans":
                p.setdefault("batch_size", 1024)
            if family == "gaussian_mixture":
                p.setdefault("covariance_type", "diag")
                p.setdefault("reg_covar", 1e-5)
                p["tol"] = max(float(p["tol"]), 1e-9)
        elif family in {"isolation_forest", "anomaly_ensemble"}:
            p.setdefault("n_estimators", 200)
            p.setdefault("max_samples", 256)
            if p["max_samples"] == "auto":
                p["max_samples"] = 256
            p["max_samples"] = _integer(p["max_samples"], 2, 100000, "max_samples")
            p.setdefault("max_features", 1.)
            p["max_features"] = checked_number(p["max_features"], .05, 1., "max_features")
            if family == "anomaly_ensemble":
                p["include_lof"] = bool(p.get("include_lof", False))
                if p["include_lof"]:
                    p.setdefault("n_neighbors", 35)
                else:
                    p.pop("n_neighbors", None)
        elif family == "lof":
            p.setdefault("n_neighbors", 35)
            p.setdefault("p", 2)
    if family in {"lightgbm", "lightgbm_ranker"}:
        # Bagging fraction is inactive without bagging frequency, and vice versa.
        if p["subsample_freq"] == 0 or p["subsample"] >= 1.:
            p["subsample"], p["subsample_freq"] = 1., 0
    return p


def effective_config(candidate: dict, *, task_type: str | None = None,
                     metric: str | None = None, task_metadata: dict | None = None) -> dict:
    """Return the normalized execution identity of an already sanitized recipe.

    Does not mutate the proposal. ``task_type`` is needed for task-specific
    inactive settings. ``metric`` supplies the declared ranking cutoff when
    resolving its default truncation level.
    """
    validate_candidate_semantics(candidate, task_type=task_type, metric=metric)
    if candidate.get("family") == "llm_ensemble":
        spec = normalize_ensemble_spec(candidate.get("ensemble"), task_type=task_type)
        members = [{"recipe": effective_config(member["recipe"], task_type=task_type,
            metric=metric, task_metadata=task_metadata)} for member in spec["members"]]
        # Runtime packing has one task-independent canonical order. Execution
        # identity additionally sorts by task-resolved semantics, so changing
        # an inactive base parameter cannot change the ensemble fingerprint.
        order = sorted(range(len(members)), key=lambda i: json.dumps(
            _identity_payload(members[i]), sort_keys=True, separators=(",", ":"), allow_nan=False))
        spec["members"] = [members[i] for i in order]
        if spec["method"] == "blend":
            spec["weights"] = [spec["weights"][i] for i in order]
        return {"family": "llm_ensemble", "ensemble": spec}
    p = _model_params(candidate, task_type, task_metadata or {}, metric)
    result = {"family": candidate["family"], "params": p, "features": _feature_config(candidate, p)}
    if candidate.get("cleaning") is not None:
        from frankenml_cleaning import normalize_cleaning_config
        cleaning = normalize_cleaning_config(candidate["cleaning"])
        if cleaning["method"] != "none":
            result["cleaning"] = cleaning
    transform = candidate.get("target_transform", "none")
    # Supervised classification ignores this setting; special workers reject a
    # non-none transform so it must remain distinguishable for their validation.
    result["target_transform"] = "none" if task_type == "classification" else transform
    if task_type == "classification" or task_type is None:
        power = candidate.get("class_weight_power", 0.)
        result["class_weight_power"] = max(0., min(1., float(power)))
        if result["class_weight_power"] > 0:
            result["max_class_weight"] = float(candidate.get("max_class_weight", 100.))
    if candidate.get("feature_code"):
        result["feature_code_sha256"] = hashlib.sha256(candidate["feature_code"].encode()).hexdigest()
    elif candidate.get("feature_request"):
        # A pending request may produce genuinely new code; do not equate it to
        # the unmodified parent until the coder has resolved the request.
        result["feature_request"] = candidate["feature_request"]
    return _number(result, normalize_floats=False)


def semantic_fingerprint(candidate: dict, **context) -> str:
    execution = effective_config(candidate, **context)
    payload = _identity_payload(execution)
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def effective_diff(candidate: dict, parent: dict | None, **context) -> dict:
    """Measured configuration changes, distinct from an LLM's prose hypothesis."""
    current = effective_config(candidate, **context)
    previous = effective_config(parent, **context) if parent is not None else {}
    changes = []
    typed_paths = ({"params." + key for key in _COUNT_OR_FRACTION}
                   if current.get("family") == previous.get("family") == "extra_trees" else set())
    def visit(before, after, path):
        if isinstance(before, dict) and isinstance(after, dict):
            for key in sorted(set(before) | set(after)):
                child = path + "." + key if path else key
                if key not in before:
                    changes.append({"path": child, "before_present": False, "after": after[key]})
                elif key not in after:
                    changes.append({"path": child, "before": before[key], "after_present": False})
                else:
                    visit(before[key], after[key], child)
        else:
            type_change = (path in typed_paths and isinstance(before, (int, float))
                           and isinstance(after, (int, float)) and type(before) is not type(after))
            if before != after or type_change:
                change = {"path": path, "before": before, "after": after}
                if type_change:
                    change.update(before_kind="count" if isinstance(before, int) else "fraction",
                                  after_kind="count" if isinstance(after, int) else "fraction")
                changes.append(change)
    visit(previous, current, "")
    # Lists contain atomic ensemble member recipes. Python numeric equality
    # alone would hide nested count-versus-fraction executor differences.
    if not changes and _identity_payload(previous) != _identity_payload(current):
        changes.append({"path": "ensemble", "before": previous.get("ensemble"), "after": current.get("ensemble")})
    if not changes and parent is not None and semantic_fingerprint(candidate, **context) != semantic_fingerprint(parent, **context):
        changes.append({"path": "ensemble", "before": previous.get("ensemble"), "after": current.get("ensemble")})
    return {"semantic_change": bool(changes), "changes": changes,
            "candidate_fingerprint": semantic_fingerprint(candidate, **context),
            "parent_fingerprint": semantic_fingerprint(parent, **context) if parent is not None else None}
