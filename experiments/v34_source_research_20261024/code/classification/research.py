"""Generic classification research adapters; orchestration owns every split.

No dataset paths, class names, ID rules, downloads or external labels live here.
All preprocessing and weights are fitted on X_fit/y_fit. The supplied validation
partition is used for early stopping; confirmation must remain outside this API.
Implementations use documented public APIs of the frozen organizer dependencies.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd


FAMILIES = ("lightgbm", "catboost", "xgboost", "extra_trees", "gaussian_nb", "sgd", "tabm")
PARAMETERS = {
    "lightgbm": {"objective", "num_leaves", "min_child_samples", "learning_rate", "n_estimators",
                 "reg_lambda", "reg_alpha", "colsample_bytree", "subsample", "max_bin", "best_iteration"},
    "catboost": {"loss_function", "boosting_type", "depth", "iterations", "learning_rate",
                 "l2_leaf_reg", "random_strength", "border_count", "best_iteration"},
    "xgboost": {"max_depth", "n_estimators", "learning_rate", "min_child_weight", "reg_lambda",
                "reg_alpha", "subsample", "colsample_bytree", "max_bin", "best_iteration"},
    "extra_trees": {"n_estimators", "min_samples_leaf", "max_features", "max_depth", "best_iteration"},
    "gaussian_nb": {"var_smoothing", "best_iteration"},
    "sgd": {"alpha", "penalty", "l1_ratio", "epochs", "best_iteration"},
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def macro_f1(y, p, n_classes=None):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p)
    hard = p.argmax(1) if p.ndim == 2 else p.astype(int)
    k = int(n_classes or (p.shape[1] if p.ndim == 2 else max(y.max(), hard.max()) + 1))
    true = np.bincount(y, minlength=k)
    predicted = np.bincount(hard, minlength=k)
    tp = np.bincount(y[y == hard], minlength=k)
    return float(np.mean(2.0 * tp / np.maximum(true + predicted, 1)))


def probability(values, rows, classes):
    p = np.asarray(values, dtype=np.float64)
    require(p.shape == (rows, classes), "Probability shape/class order mismatch")
    require(np.isfinite(p).all() and (p >= 0).all(), "Invalid probabilities")
    require((p.sum(1) > 0).all(), "Zero probability mass")
    return p / p.sum(1, keepdims=True)


def recipe_id(recipe):
    return hashlib.sha256(json.dumps(recipe, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def initial_candidates():
    """Six finite CPU anchors; neural and OOF treatments are separate stages."""
    base = {"family": "lightgbm", "class_weight_power": .5, "duplicate_weight_power": 0.,
            "features": {}, "patience": 100,
            "params": {"objective": "multiclass", "num_leaves": 63, "min_child_samples": 35,
                       "learning_rate": .05, "n_estimators": 4000, "reg_lambda": 5.,
                       "reg_alpha": .05, "colsample_bytree": .9, "subsample": .85,
                       "max_bin": 127}}
    recipes = []
    for name, objective, power, leaves in (
        ("lgb_reference", "multiclass", .5, 63),
        ("lgb_balanced", "multiclass", 1., 31),
        ("lgb_ova", "multiclassova", .5, 63),
        ("lgb_ova_balanced", "multiclassova", 1., 31)):
        row = copy.deepcopy(base)
        row.update(name=name, class_weight_power=power)
        row["params"].update(objective=objective, num_leaves=leaves)
        recipes.append(row)
    recipes += [
        {"name": "cat_plain_diversity", "family": "catboost", "class_weight_power": .5,
         "features": {}, "patience": 80,
         "params": {"loss_function": "MultiClass", "boosting_type": "Plain", "depth": 6,
                    "iterations": 3500, "learning_rate": .06, "l2_leaf_reg": 8.,
                    "random_strength": .5, "border_count": 128}},
        {"name": "xgb_hist_diversity", "family": "xgboost", "class_weight_power": .5,
         "features": {}, "patience": 80,
         "params": {"max_depth": 5, "n_estimators": 3500, "learning_rate": .06,
                    "min_child_weight": 5., "reg_lambda": 8., "reg_alpha": .05,
                    "subsample": .85, "colsample_bytree": .85, "max_bin": 128}}]
    return recipes


def study_design():
    """Finite slots plus wall budget; controller enforces all process ceilings."""
    return {"schema_version": 1, "task": "classification", "seconds": 7200,
        "threads": 8, "metric": "macro_f1", "target_is_goal_not_guarantee": .68,
        "anchors": initial_candidates(), "anchor_max_seconds": 180,
        "hpo_slots": ["lightgbm", "lightgbm_ova", "xgboost", "catboost",
                      "lightgbm", "lightgbm_ova", "xgboost", "catboost", "lightgbm", "lightgbm_ova"],
        "hpo_max_seconds": 180, "hpo_sampler": "seeded Optuna TPE, one study per slot family",
        "bias_stage": {"slots": 1, "max_seconds": 650, "base": "best successful non-neural single on development",
            "decision_rule": "grouped_oof_bias", "outer_folds": 3, "nested_stop_folds": 3,
            "max_factor": 2., "rounds": 2, "min_support": 20, "label_scope": "fit_only"},
        "neural_stage": {"slots": 1, "max_seconds": 340, "family": "tabm",
            "aggregate_seconds_including_refit": 720, "aggregate_fraction": .10,
            "search_forbidden": True, "add_to_frozen_tree_blend_weights": [0., .05, .10, .20]},
        "selection_and_integrity_seconds": 120, "refit_confirmation_reserve_seconds": 1800,
        "unallocated_guard_seconds": 1410,
        "selection": "whole tree mixture on development; freeze tree mixture before optional bias/TabM; one locked confirmation comparison; no auto retry",
        "same_split": "controller supplies exact fit/valid/confirmation arrays; no replacement outer split",
        "no_public_targets": True, "downloads_inside_fit": False,
        "resource_matched_to_cpu_agent": False,
        "resource_note": "Same8CPU hardware ceiling; manual7200s versus hourly agent3600s is not equal compute"}


def tabm_candidate():
    return {"name": "tabm_fixed_additive_probe", "family": "tabm", "class_weight_power": .5,
        "params": {"k": 8, "d_block": 64, "n_blocks": 2, "dropout": .1,
            "learning_rate": .002, "weight_decay": .0003, "batch_size": 256,
            "max_epochs": 300, "patience": 12, "numeric_transform": "quantile"}}


def suggest_candidate(trial, family, seed=0):
    """Finite caller-owned TPE slots; objective-specific studies avoid drift."""
    require(family in {"lightgbm_softmax", "lightgbm_ova", "lightgbm", "catboost", "xgboost"},
            "Unsupported tunable family")
    actual = "lightgbm" if family.startswith("lightgbm") else family
    recipe = {"family": actual, "seed": int(seed), "class_weight_power":
        trial.suggest_float("class_weight_power", .2, 1.), "duplicate_weight_power":
        trial.suggest_categorical("duplicate_weight_power", [0., .25]), "features": {}, "patience": 100}
    recipe["features"]["frequency_features"] = trial.suggest_categorical("frequency_features", [False, True])
    recipe["features"]["categorical_crosses"] = trial.suggest_categorical("categorical_crosses", [False, True])
    p = recipe["params"] = {}
    if actual == "lightgbm":
        p.update(objective="multiclassova" if family == "lightgbm_ova" else "multiclass", n_estimators=5000,
            learning_rate=trial.suggest_float("learning_rate", .025, .12, log=True),
            num_leaves=trial.suggest_categorical("num_leaves", [15, 31, 63, 95, 127]),
            min_child_samples=trial.suggest_int("min_child_samples", 12, 160, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", .1, 40., log=True),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-4, 8., log=True),
            colsample_bytree=trial.suggest_float("colsample_bytree", .65, 1.),
            subsample=trial.suggest_float("subsample", .7, 1.),
            max_bin=trial.suggest_categorical("max_bin", [63, 127, 255]))
    elif actual == "catboost":
        p.update(loss_function=trial.suggest_categorical("loss_function", ["MultiClass", "MultiClassOneVsAll"]),
            boosting_type="Plain", iterations=4000,
            learning_rate=trial.suggest_float("learning_rate", .035, .12, log=True),
            depth=trial.suggest_int("depth", 5, 8), l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 2., 40., log=True),
            random_strength=trial.suggest_float("random_strength", .05, 2., log=True), border_count=128)
    else:
        p.update(n_estimators=4000, learning_rate=trial.suggest_float("learning_rate", .035, .12, log=True),
            max_depth=trial.suggest_int("max_depth", 4, 7),
            min_child_weight=trial.suggest_float("min_child_weight", 1., 30., log=True),
            reg_lambda=trial.suggest_float("reg_lambda", .5, 40., log=True),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-4, 4., log=True),
            subsample=trial.suggest_float("subsample", .7, 1.),
            colsample_bytree=trial.suggest_float("colsample_bytree", .65, 1.), max_bin=128)
    recipe["name"] = family + "_tpe_" + str(trial.number)
    return recipe


class Preprocessor:
    """Train-only numeric distributions, categories, frequencies and crossings."""
    def __init__(self, family, options=None, seed=0):
        self.family, self.options, self.seed = family, dict(options or {}), seed

    @staticmethod
    def strings(series):
        # Prefixing avoids confusing a real category with a missing-value token.
        return series.astype("string").map(lambda v: "m:" if pd.isna(v) else "v:" + str(v))

    def fit(self, X):
        require(isinstance(X, pd.DataFrame) and X.columns.is_unique, "Unique DataFrame columns required")
        self.columns = list(X.columns)
        self.numeric = [c for c in self.columns if pd.api.types.is_numeric_dtype(X[c])]
        self.categorical = [c for c in self.columns if c not in self.numeric]
        numeric = X[self.numeric].replace([np.inf, -np.inf], np.nan).astype(float)
        self.medians = numeric.median().fillna(0.)
        self.categories = {c: sorted(self.strings(X[c]).unique()) for c in self.categorical}
        self.frequencies = {c: self.strings(X[c]).value_counts(normalize=True).to_dict()
                            for c in self.categorical}
        self.crosses = []
        if self.options.get("categorical_crosses"):
            # Bounded label-free interactions: never enumerate high-cardinality IDs.
            eligible = [c for c in self.categorical if 2 <= len(self.categories[c]) <= 128]
            for i, a in enumerate(eligible[:4]):
                for b in eligible[i + 1:4]:
                    self.crosses.append((a, b))
            self.crosses = self.crosses[:6]
        self.cross_categories = {}
        for a, b in self.crosses:
            values = self.strings(X[a]) + "\x1f" + self.strings(X[b])
            self.cross_categories[(a, b)] = sorted(values.unique())
        self.quantile = None
        if self.options.get("numeric_mode") == "quantile" and self.numeric:
            from sklearn.preprocessing import QuantileTransformer
            self.quantile = QuantileTransformer(n_quantiles=min(256, len(X)), output_distribution="normal",
                                                subsample=None, random_state=self.seed)
            self.quantile.fit(numeric.fillna(self.medians))
        base = self._base(X)
        self.cat_out = [c for c in base.columns if not pd.api.types.is_numeric_dtype(base[c])]
        self.num_out = [c for c in base.columns if c not in self.cat_out]
        self.encoder = None
        if self.family in {"gaussian_nb", "sgd", "extra_trees"}:
            from sklearn.compose import ColumnTransformer
            from sklearn.impute import SimpleImputer
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import OneHotEncoder, StandardScaler
            parts = []
            if self.num_out:
                parts.append(("num", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                               StandardScaler()), self.num_out))
            if self.cat_out:
                parts.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True,
                                                  dtype=np.float32), self.cat_out))
            self.encoder = ColumnTransformer(parts, sparse_threshold=1.)
            self.encoder.fit(base)
        return self

    def _base(self, X):
        require(list(X.columns) == self.columns, "Prediction column/order mismatch")
        numeric = X[self.numeric].replace([np.inf, -np.inf], np.nan).astype(float).fillna(self.medians)
        mode = self.options.get("numeric_mode", "raw")
        require(mode in {"raw", "signed_log", "quantile"}, "Unknown numeric transform")
        if mode == "signed_log":
            numeric = np.sign(numeric) * np.log1p(np.abs(numeric))
        if self.quantile is not None:
            numeric = pd.DataFrame(self.quantile.transform(numeric), columns=self.numeric, index=X.index)
        out = numeric.copy()
        for c in self.categorical:
            values = self.strings(X[c])
            out[c] = pd.Categorical(values, categories=self.categories[c])
            if self.options.get("frequency_features"):
                out["__freq__" + str(c)] = values.map(self.frequencies[c]).fillna(0.).astype(float)
        for i, (a, b) in enumerate(self.crosses):
            out["__cross__" + str(i)] = pd.Categorical(self.strings(X[a]) + "\x1f" + self.strings(X[b]),
                                                       categories=self.cross_categories[(a, b)])
        # Estimators must not receive arbitrary unsafe feature-name punctuation.
        out.columns = ["f" + str(i) for i in range(out.shape[1])]
        return out

    def transform(self, X):
        out = self._base(X)
        if self.encoder is not None:
            out = self.encoder.transform(out)
            if self.family == "gaussian_nb":
                # Explicit bound: refuse a potentially explosive sparse-to-dense copy.
                require(out.shape[0] * out.shape[1] * 8 <= 1024**3, "Naive Bayes dense matrix exceeds 1 GiB")
                if hasattr(out, "toarray"):
                    out = out.toarray()
            return out
        if self.family == "catboost":
            for c in self.cat_out:
                out[c] = out[c].astype("string").fillna("__unseen__").astype(str)
        return out


def training_weights(X, y, classes, class_power=0., duplicate_power=0.):
    require(0. <= class_power <= 1. and 0. <= duplicate_power <= 1., "Invalid weight exponent")
    y = np.asarray(y, dtype=int)
    counts = np.bincount(y, minlength=classes)
    require(counts.shape == (classes,) and (counts > 0).all(), "Training class absent/out of range")
    weight = np.ones(len(y))
    if duplicate_power:
        group = pd.util.hash_pandas_object(X, index=False)
        weight = group.map(group.value_counts()).to_numpy(dtype=float)**(-duplicate_power)
        # Isolate duplicate reweighting from each class's overall influence.
        weight /= (np.bincount(y, weights=weight, minlength=classes) / counts)[y]
    weight *= (len(y) / (classes * counts))[y]**class_power
    return weight / weight.mean()


def _fit_base_predict(X_fit, y_fit, X_stop, y_stop, X_query, *, recipe, n_classes, seed,
                threads, max_seconds, refit=False, task_metadata=None):
    """Train one candidate with a monotonic deadline and publish finite scores.

    The outer worker remains responsible for a hard process deadline and memory
    limit. Refit receives a locked recipe with best_iteration and no stop labels.
    It never derives the number of rounds from query/confirmation labels.
    """
    started = time.monotonic()
    deadline = started + float(max_seconds)
    require(deadline > started + .02, "No remaining training time")
    require(recipe["family"] in FAMILIES, "Unsupported model family")
    require(n_classes >= 2 and len(X_fit) == len(y_fit), "Invalid fit inputs")
    require(not refit or y_stop is None, "Refit cannot use early-stop labels")
    require(refit or (X_stop is not None and y_stop is not None and len(y_stop) == len(X_stop)), "Missing early-stop labels")
    return_valid = X_stop is not None
    stop_frame = X_stop if return_valid else X_fit.iloc[:1]
    y = np.asarray(y_fit, dtype=int)
    family = recipe["family"]
    if family != "tabm":
        require(not (set(recipe.get("params", {})) - PARAMETERS[family]), "Unknown model parameter; no silent drop")
    if family == "tabm":
        # The root controller pins this import directory to an exact agent
        # source snapshot. This anchor is explicitly shared with the agent,
        # unlike the independent native tree/classical adapters below.
        import frankenml_models
        import frankenml_tabm
        require(not recipe.get("duplicate_weight_power"), "Shared TabM anchor does not support duplicate weights")
        require(not recipe.get("features"), "Shared TabM anchor uses its frozen preprocessor")
        declared, ignored = frankenml_tabm.normalize_tabm_params(recipe.get("params", {}))
        require(not ignored and declared == recipe.get("params", {}), "TabM parameters dropped or altered")
        if refit:
            require(int(declared.get("best_iteration", 0)) > 0, "TabM refit requires locked epochs")
        result = frankenml_models.fit_predict(X_fit, y, None if refit else X_stop, X_query,
            task_type="classification", metric="macro_f1", n_classes=n_classes, candidate=recipe,
            seed=seed, threads=threads, max_seconds=max(.001, deadline-time.monotonic()),
            y_valid=None if refit else y_stop, task_metadata=task_metadata)
        require(not result["metadata"].get("ignored_parameters"), "Shared TabM adapter ignored parameters")
        require(result["metadata"].get("tabm", {}).get("neural_model_trained") is not False,
                "TabM did not train a neural model")
        result["metadata"].update({"ignored_params": [], "effective_params": declared,
            "adapter_origin": "shared_frozen_agent_tabm_not_independent_neural_implementation",
            "adapter_source_sha256": hashlib.sha256(Path(frankenml_models.__file__).read_bytes()).hexdigest(),
            "tabm_source_sha256": hashlib.sha256(Path(frankenml_tabm.__file__).read_bytes()).hexdigest(),
            "recipe_sha256": recipe_id(recipe), "refit": bool(refit),
            "wall_seconds": time.monotonic()-started})
        return {"valid_pred": None if refit else probability(result["valid_pred"], len(X_stop), n_classes),
                "test_pred": probability(result["test_pred"], len(X_query), n_classes),
                "best_iteration": int(result["best_iteration"]), "metadata": result["metadata"]}
    transformer = Preprocessor(family, recipe.get("features"), seed).fit(X_fit)
    a = transformer.transform(X_fit)
    b = transformer.transform(stop_frame)
    c = transformer.transform(X_query)
    weight = training_weights(X_fit, y, n_classes, float(recipe.get("class_weight_power", 0.)),
                              float(recipe.get("duplicate_weight_power", 0.)))
    params = copy.deepcopy(recipe.get("params", {}))
    patience = int(recipe.get("patience", 100))
    fit_end = deadline - min(20., max(.02, (deadline - started) * .08))
    locked_rounds = int(params.pop("best_iteration", recipe.get("best_iteration", 0)))
    if refit:
        require(locked_rounds > 0 or family == "gaussian_nb", "Refit requires locked fitted rounds")
    best_iteration = 0
    deadline_hit = False

    if family == "lightgbm":
        import lightgbm as lgb
        if refit:
            params["n_estimators"] = locked_rounds
        params.setdefault("n_estimators", 6000)
        params.setdefault("objective", "multiclass")
        require(params["objective"] in {"multiclass", "multiclassova"}, "Invalid multiclass objective")
        model = lgb.LGBMClassifier(**params, n_jobs=threads, random_state=seed,
            metric="None", verbosity=-1, deterministic=True, force_col_wise=True, subsample_freq=1)
        early = lgb.early_stopping(patience, first_metric_only=True, verbose=False)
        def evaluate(target, p):
            return "macro_f1", macro_f1(target, p, n_classes), True
        def stop(env):
            nonlocal deadline_hit
            if time.monotonic() >= fit_end:
                deadline_hit = True
                if refit:
                    raise TimeoutError("Locked LightGBM refit missed deadline")
                require(early.best_iter and early.best_score_list, "No evaluated checkpoint")
                raise lgb.callback.EarlyStopException(early.best_iter[0], early.best_score_list[0])
        stop.order = 40
        kwargs = {} if refit else {"eval_set": [(b, y_stop)], "eval_metric": evaluate}
        model.fit(a, y, sample_weight=weight, callbacks=[lgb.log_evaluation(0), stop] + ([] if refit else [early]), **kwargs)
        require(model.booster_.params.get("objective") == params["objective"],
                "LightGBM changed requested multiclass objective")
        best_iteration = int(params["n_estimators"] if refit else (model.best_iteration_ or model.n_estimators_))
    elif family == "catboost":
        from catboost import CatBoostClassifier
        params.setdefault("iterations", 6000)
        params.setdefault("loss_function", "MultiClass")
        require(params["loss_function"] in {"MultiClass", "MultiClassOneVsAll"}, "Invalid CatBoost loss")
        if refit:
            params["iterations"] = locked_rounds
        model = CatBoostClassifier(**params, thread_count=threads, random_seed=seed,
            eval_metric="TotalF1:average=Macro;use_weights=false", task_type="CPU",
            allow_writing_files=False, verbose=False)
        class Stop:
            def after_iteration(self, info):
                nonlocal deadline_hit
                deadline_hit = time.monotonic() >= fit_end
                return not deadline_hit
        kwargs = {} if refit else {"eval_set": (b, y_stop), "use_best_model": True,
                                    "early_stopping_rounds": patience}
        model.fit(a, y, sample_weight=weight, cat_features=transformer.cat_out, callbacks=[Stop()], **kwargs)
        actual = model.get_all_params()
        for key in ("boosting_type", "loss_function", "depth", "iterations"):
            if key in params:
                require(actual.get(key) == params[key], "CatBoost changed effective parameter: " + key)
        if refit and model.tree_count_ != locked_rounds:
            raise TimeoutError("Locked CatBoost refit missed deadline")
        best_iteration = int(model.tree_count_)
    elif family == "xgboost":
        import xgboost as xgb
        rounds = int(params.pop("n_estimators", 6000))
        params.update(objective="multi:softprob", num_class=n_classes, tree_method="hist", device="cpu",
                      nthread=threads, seed=seed, disable_default_eval_metric=1)
        dfit = xgb.DMatrix(a, label=y, weight=weight, enable_categorical=True)
        dstop = xgb.DMatrix(b, label=None if refit else y_stop, enable_categorical=True)
        class Stop(xgb.callback.TrainingCallback):
            def after_iteration(self, model, epoch, evals_log):
                nonlocal deadline_hit
                deadline_hit = time.monotonic() >= fit_end
                return deadline_hit
        def evaluate(p, data):
            return "macro_f1", macro_f1(data.get_label(), p, n_classes)
        callbacks = [Stop()]
        if not refit:
            callbacks.append(xgb.callback.EarlyStopping(rounds=patience, metric_name="macro_f1",
                                                        data_name="valid", maximize=True, save_best=True))
        model = xgb.train(params, dfit, num_boost_round=locked_rounds if refit else rounds,
                          evals=[] if refit else [(dstop, "valid")], custom_metric=evaluate,
                          callbacks=callbacks, verbose_eval=False)
        if refit and model.num_boosted_rounds() != locked_rounds:
            raise TimeoutError("Locked XGBoost refit missed deadline")
        best_iteration = int(model.num_boosted_rounds())
        vp = model.predict(dstop)
        qp = model.predict(xgb.DMatrix(c, enable_categorical=True))
    elif family == "extra_trees":
        from sklearn.ensemble import ExtraTreesClassifier
        target = locked_rounds if refit else int(params.pop("n_estimators", 600))
        params.pop("n_estimators", None)
        model = ExtraTreesClassifier(**params, n_estimators=0, warm_start=True, n_jobs=threads,
                                     random_state=seed)
        best_score = -math.inf
        best_trees = None
        stale = 0
        while model.n_estimators < target:
            if time.monotonic() >= fit_end:
                deadline_hit = True
                break
            model.set_params(n_estimators=min(target, model.n_estimators + 32))
            model.fit(a, y, sample_weight=weight)
            if not refit:
                score = macro_f1(y_stop, model.predict_proba(b), n_classes)
                if score > best_score + 1e-10:
                    best_score, best_trees, stale = score, list(model.estimators_), 0
                else:
                    stale += 1
                if stale >= 5:
                    break
        require(model.n_estimators > 0, "Deadline before first forest batch")
        if refit:
            require(model.n_estimators == target, "Locked forest refit missed deadline")
        elif best_trees is not None:
            model.estimators_ = best_trees
            model.n_estimators = len(best_trees)
        best_iteration = int(model.n_estimators)
    elif family == "gaussian_nb":
        from sklearn.naive_bayes import GaussianNB
        model = GaussianNB(**params)
        model.fit(a, y, sample_weight=weight)
        best_iteration = 1
    elif family == "sgd":
        from sklearn.linear_model import SGDClassifier
        epochs = locked_rounds if refit else int(params.pop("epochs", 150))
        params.pop("epochs", None)
        model = SGDClassifier(**params, loss="log_loss", random_state=seed, n_jobs=threads,
                              fit_intercept=True, average=True, shuffle=True)
        rng = np.random.default_rng(seed)
        best_score, best_model, stale = -math.inf, None, 0
        for epoch in range(epochs):
            if time.monotonic() >= fit_end:
                deadline_hit = True
                break
            order = rng.permutation(len(y))
            model.partial_fit(a[order], y[order], classes=np.arange(n_classes), sample_weight=weight[order])
            best_iteration = epoch + 1
            if not refit:
                score = macro_f1(y_stop, model.predict_proba(b), n_classes)
                if score > best_score + 1e-10:
                    best_score, best_model, stale = score, copy.deepcopy(model), 0
                    best_model._research_best_epoch = epoch + 1
                else:
                    stale += 1
                if stale >= 15:
                    break
        require(best_iteration > 0, "Deadline before first SGD epoch")
        if refit:
            require(best_iteration == epochs, "Locked SGD refit missed deadline")
        else:
            model = best_model
            best_iteration = int(model._research_best_epoch)

    if family != "xgboost":
        require(np.array_equal(model.classes_, np.arange(n_classes)), "Fitted class order mismatch")
        vp, qp = model.predict_proba(b), model.predict_proba(c)
    require(time.monotonic() < deadline, "Prediction publication exceeded deadline")
    return {"valid_pred": probability(vp, len(stop_frame), n_classes) if return_valid else None,
            "test_pred": probability(qp, len(X_query), n_classes), "best_iteration": best_iteration,
            "metadata": {"family": family, "recipe_sha256": recipe_id(recipe), "refit": bool(refit),
                         "class_order": list(range(n_classes)), "train_rows": len(X_fit),
                         "stop_rows": 0 if refit else len(X_stop), "fit_on": "fit_only",
                         "sample_weight_sha256": hashlib.sha256(weight.astype("<f8").tobytes()).hexdigest(),
                         "deadline_hit": deadline_hit, "wall_seconds": time.monotonic() - started,
                         "multiclass_strategy": params.get("objective", params.get("loss_function",
                             "ovr" if family == "sgd" else "native")),
                         "features": dict(recipe.get("features", {})), "ignored_params": [],
                         "effective_params": copy.deepcopy(params)}}


def diagnostics(y, p, names=None):
    """Unweighted multiclass metrics with uncertainty-support and confusion."""
    from sklearn.metrics import confusion_matrix, log_loss, precision_recall_fscore_support
    y = np.asarray(y, dtype=int)
    p = probability(p, len(y), np.asarray(p).shape[1])
    k = p.shape[1]
    names = names or [str(i) for i in range(k)]
    precision, recall, f1, support = precision_recall_fscore_support(y, p.argmax(1),
                                        labels=np.arange(k), zero_division=0)
    return {"macro_f1": float(f1.mean()), "log_loss": float(log_loss(y, p, labels=np.arange(k))),
            "accuracy": float(np.mean(y == p.argmax(1))),
            "confusion": confusion_matrix(y, p.argmax(1), labels=np.arange(k)).tolist(),
            "per_class": {str(names[i]): {"support": int(support[i]), "precision": float(precision[i]),
                          "recall": float(recall[i]), "f1": float(f1[i]),
                          "low_support": bool(support[i] < 30)} for i in range(k)}}


def class_bias_fit(y_calibration, p_calibration, *, max_factor=2., rounds=2, min_support=20):
    """Optional bounded decision rule fitted only on an explicitly separate fold.

    This optimizes MacroF1, not probability calibration. Never fit it on the
    validation fold subsequently used to claim improvement. The caller records
    calibration indices/provenance and compares on an untouched selection fold.
    """
    y = np.asarray(y_calibration, dtype=int)
    p = probability(p_calibration, len(y), np.asarray(p_calibration).shape[1])
    require(1. <= max_factor <= 3. and 1 <= rounds <= 3, "Unbounded decision adjustment")
    bias = np.zeros(p.shape[1])
    support = np.bincount(y, minlength=p.shape[1])
    score = macro_f1(y, p)
    grid = np.linspace(-math.log(max_factor), math.log(max_factor), 9)
    for _ in range(rounds):
        for c in np.argsort(-support, kind="stable"):
            if support[c] < min_support:
                continue
            winner, win_score = bias[c], score
            for value in grid:
                proposal = bias.copy()
                proposal[c] = value
                trial_score = macro_f1(y, class_bias_apply(p, proposal))
                if trial_score > win_score + 1e-12:
                    winner, win_score = value, trial_score
            bias[c], score = winner, win_score
    return {"log_bias": bias.tolist(), "fit_macro_f1": score, "support": support.tolist(),
            "max_factor": max_factor, "kind": "decision_adjustment_not_probability_calibration"}


def class_bias_apply(p, log_bias):
    p = np.asarray(p, dtype=float)
    bias = np.asarray(log_bias, dtype=float)
    require(bias.shape == (p.shape[1],) and np.isfinite(bias).all(), "Bad decision bias")
    values = p * np.exp(bias - bias.max())
    return probability(values, len(p), p.shape[1])


def _array_sha(value, dtype):
    return hashlib.sha256(np.asarray(value, dtype=dtype).tobytes()).hexdigest()


def _bias_recipe_sha(recipe):
    value = copy.deepcopy(recipe)
    value.pop("best_iteration", None)
    value.get("params", {}).pop("best_iteration", None)
    return recipe_id(value)


def grouped_oof_splits(X_fit, y_fit, *, n_classes, seed):
    """Exactly three group-disjoint OOF folds, each with a nested stop split.

    All rows and labels supplied here are from the controller's fit partition.
    The OOF held-out labels never choose that fold's model or stopping round.
    No split reseeding/search is performed if rare classes are unsupported.
    """
    from sklearn.model_selection import StratifiedGroupKFold
    require(isinstance(X_fit, pd.DataFrame) and X_fit.columns.is_unique, "Unique DataFrame required")
    y = np.asarray(y_fit, dtype=int)
    require(len(X_fit) == len(y) and len(y) > 0 and ((0 <= y) & (y < n_classes)).all(), "Invalid fit labels")
    groups = pd.util.hash_pandas_object(X_fit, index=False).to_numpy(dtype=np.uint64)
    require(len(np.unique(groups)) >= 9, "Too few distinct feature groups for nested grouped OOF")
    splits, covered = [], np.zeros(len(y), dtype=int)
    outer = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=int(seed))
    for number, (train, held) in enumerate(outer.split(np.zeros(len(y)), y, groups)):
        inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=int(seed) + number + 1)
        fit_local, stop_local = next(inner.split(np.zeros(len(train)), y[train], groups[train]))
        fit, stop = train[fit_local], train[stop_local]
        for indexes in (fit, stop, held):
            require(len(indexes) > 0 and (np.bincount(y[indexes], minlength=n_classes) > 0).all(),
                    "A fixed nested OOF fold lacks a class; bias treatment unavailable")
        require(not (set(groups[fit]) & set(groups[stop]) or set(groups[fit]) & set(groups[held])
                     or set(groups[stop]) & set(groups[held])), "OOF duplicate group overlap")
        covered[held] += 1
        splits.append({"fold": number, "fit": fit, "stop": stop, "held": held})
    require(np.array_equal(covered, np.ones(len(y), dtype=int)), "Incomplete/overlapping OOF coverage")
    return splits, groups


def bias_candidate(base_recipe):
    require(base_recipe.get("family") in {"lightgbm", "catboost", "xgboost"}, "Bias requires a tree base")
    require(not base_recipe.get("decision_rule"), "Nested decision adjustment unsupported")
    return {"name": "grouped_oof_bias_" + str(base_recipe.get("name", "tree")),
        "family": base_recipe["family"], "decision_rule": "grouped_oof_bias",
        "base_recipe": copy.deepcopy(base_recipe), "params": {}}


def fit_predict(X_fit, y_fit, X_stop, y_stop, X_query, *, recipe, n_classes, seed,
                threads, max_seconds, refit=False, task_metadata=None):
    """Exact common-controller interface, including optional fit-only OOF bias.

    No paths or labels for confirmation enter the adapter. The controller owns
    process ceilings, finite slots, locking, confirmation and every final refit.
    """
    if not recipe.get("decision_rule"):
        require(not recipe.get("base_recipe") and not recipe.get("locked_decision_bias"),
                "Unexpected decision adjustment fields")
        return _fit_base_predict(X_fit, y_fit, X_stop, y_stop, X_query, recipe=recipe,
            n_classes=n_classes, seed=seed, threads=threads, max_seconds=max_seconds,
            refit=refit, task_metadata=task_metadata)
    require(recipe["decision_rule"] == "grouped_oof_bias", "Unknown decision adjustment")
    require(set(recipe.get("params", {})) <= {"best_iteration"}, "Bias wrapper has unknown parameters")
    started, deadline = time.monotonic(), time.monotonic() + float(max_seconds)
    base = copy.deepcopy(recipe.get("base_recipe"))
    require(isinstance(base, dict) and base.get("family") in {"lightgbm", "catboost", "xgboost"}
            and recipe.get("family") == base["family"] and not base.get("decision_rule"), "Invalid bias base recipe")
    base_sha = _bias_recipe_sha(base)
    fold_metadata = []
    if refit:
        require(y_stop is None, "Refit cannot use stopping labels")
        locked = copy.deepcopy(recipe.get("locked_decision_bias"))
        require(isinstance(locked, dict) and locked.get("schema_version") == 1
                and locked.get("label_scope") == "fit_only_nested_grouped_oof"
                and locked.get("base_recipe_sha256") == base_sha
                and locked.get("n_classes") == n_classes,
                "Missing or mismatched locked fit-only decision bias")
        expected = locked.pop("receipt_sha256", None)
        require(expected == recipe_id(locked), "Locked bias receipt hash mismatch")
        locked["receipt_sha256"] = expected
        bias = np.asarray(locked.get("log_bias"), dtype=float)
        require(bias.shape == (n_classes,) and np.isfinite(bias).all()
                and (np.abs(bias) <= math.log(2.) + 1e-12).all(), "Unbounded locked bias")
        rounds = int(recipe.get("params", {}).get("best_iteration", 0))
        require(rounds > 0, "Bias refit requires locked fitted rounds")
        base.setdefault("params", {})["best_iteration"] = rounds
    else:
        require(not recipe.get("locked_decision_bias"), "A search trial cannot inject a fitted bias")
        require(not base.get("best_iteration") and not base.get("params", {}).get("best_iteration"),
                "OOF base cannot inherit validation-selected stopping rounds")
        splits, groups = grouped_oof_splits(X_fit, y_fit, n_classes=n_classes, seed=seed)
        oof = np.full((len(X_fit), n_classes), np.nan, dtype=float)
        oof_end = started + .60 * float(max_seconds)
        y = np.asarray(y_fit, dtype=int)
        for number, indexes in enumerate(splits):
            allowance = (oof_end - time.monotonic()) / (len(splits) - number)
            require(allowance > .05, "No remaining OOF budget")
            fit, stop, held = indexes["fit"], indexes["stop"], indexes["held"]
            result = _fit_base_predict(X_fit.iloc[fit], y[fit], X_fit.iloc[stop], y[stop],
                X_fit.iloc[held], recipe=base, n_classes=n_classes, seed=int(seed) + number,
                threads=threads, max_seconds=allowance, refit=False, task_metadata=task_metadata)
            oof[held] = probability(result["test_pred"], len(held), n_classes)
            fold_metadata.append({"fold": number,
                "indices": {k: indexes[k].tolist() for k in ("fit", "stop", "held")},
                "indices_sha256": {k: _array_sha(indexes[k], "<i8") for k in ("fit", "stop", "held")},
                "best_iteration": int(result["best_iteration"]), "worker": result["metadata"]})
        require(np.isfinite(oof).all(), "Incomplete OOF predictions cannot fit a decision rule")
        adjusted = class_bias_fit(y, oof, max_factor=2., rounds=2, min_support=20)
        locked = {"schema_version": 1, "label_scope": "fit_only_nested_grouped_oof",
            "base_recipe_sha256": base_sha, "n_classes": int(n_classes), "fit_rows": len(y),
            "fit_features_group_sha256": _array_sha(groups, "<u8"),
            "fit_target_sha256": _array_sha(y, "<i8"), "oof_predictions_sha256": _array_sha(oof, "<f8"),
            "folds_sha256": recipe_id(fold_metadata), "log_bias": adjusted["log_bias"],
            "support": adjusted["support"], "max_factor": 2.,
            "oof_unadjusted_macro_f1": macro_f1(y, oof, n_classes),
            "oof_bias_fitting_macro_f1": adjusted["fit_macro_f1"],
            "oof_bias_gain_is_training_diagnostic_only": True}
        locked["receipt_sha256"] = recipe_id(locked)
        bias = np.asarray(locked["log_bias"], dtype=float)
    require(deadline - time.monotonic() > .05, "No remaining final-base fit budget")
    result = _fit_base_predict(X_fit, y_fit, X_stop, y_stop, X_query, recipe=base,
        n_classes=n_classes, seed=seed, threads=threads, max_seconds=deadline-time.monotonic(),
        refit=refit, task_metadata=task_metadata)
    result["valid_pred"] = (None if result["valid_pred"] is None
                            else class_bias_apply(result["valid_pred"], bias))
    result["test_pred"] = class_bias_apply(result["test_pred"], bias)
    require(time.monotonic() < deadline, "Decision adjustment publication exceeded deadline")
    result["metadata"].update(decision_rule="grouped_oof_bias", locked_decision_bias=locked,
        oof_folds=fold_metadata, oof_training_performed=not refit,
        recipe_sha256=recipe_id(recipe), wall_seconds=time.monotonic()-started)
    return result


def select_tree_blend(records, y_valid, *, max_members=3, steps=12):
    """Bounded whole-mixture search; individual weakness never vetoes a member."""
    require(1 <= max_members <= 3 and 1 <= steps <= 12, "Unbounded mixture search")
    require(records and all(r["recipe"].get("family") in {"lightgbm", "catboost", "xgboost"}
        and not r["recipe"].get("decision_rule") for r in records.values()), "Plain tree records only")
    ordered = sorted(records, key=lambda k: (-macro_f1(y_valid, records[k]["valid"]), str(k)))
    families = {}
    for key in ordered:
        families.setdefault(records[key]["recipe"]["family"], key)
    pool = list(dict.fromkeys(ordered[:6] + list(families.values())))
    audits = []
    def evaluate(weights, kind):
        pred = sum(float(w) * records[k]["valid"] for k, w in weights.items())
        value = macro_f1(y_valid, pred)
        audits.append({"kind": kind, "weights": weights, "macro_f1": value,
                       "prediction_sha256": _array_sha(pred, "<f8")})
        return value
    best = {"weights": {ordered[0]: 1.}, "score": macro_f1(y_valid, records[ordered[0]]["valid"]), "kind": "single"}
    candidates = [{k: 1. / len(families) for k in families.values()}]
    counts = {ordered[0]: 1}
    for step in range(1, steps + 1):
        options = []
        for key in pool:
            if key not in counts and len(counts) == max_members:
                continue
            proposal = dict(counts); proposal[key] = proposal.get(key, 0) + 1
            weights = {k: n / (step + 1) for k, n in proposal.items()}
            value = evaluate(weights, "tree_greedy_with_replacement")
            options.append((value, str(key), proposal))
            if value > best["score"] + 1e-12:
                best = {"weights": weights, "score": value, "kind": "tree_greedy_with_replacement"}
        counts = max(options, key=lambda row: (row[0], row[1]))[2]
    for weights in candidates:
        value = evaluate(weights, "fixed_equal_family_vote")
        if value > best["score"] + 1e-12:
            best = {"weights": weights, "score": value, "kind": "fixed_equal_family_vote"}
    return {**best, "audit": audits, "pool": pool, "label_scope": "development_only",
        "tree_mixture_must_be_frozen_before_neural_probe": True}


def fixed_tree_tabm_probe(tree_prediction, tabm_prediction, y_valid):
    """Add TabM to one already frozen tree mixture; never reoptimise its trees."""
    tree = probability(tree_prediction, len(y_valid), np.asarray(tree_prediction).shape[1])
    neural = probability(tabm_prediction, len(y_valid), tree.shape[1])
    rows = [{"tabm_weight": alpha, "macro_f1": macro_f1(y_valid, (1-alpha)*tree + alpha*neural),
             "tree_prediction_sha256": _array_sha(tree, "<f8"),
             "tabm_prediction_sha256": _array_sha(neural, "<f8")}
            for alpha in (0., .05, .10, .20)]
    best = max(rows, key=lambda row: (row["macro_f1"], -row["tabm_weight"]))
    return {"rows": rows, "selected_tabm_weight": best["tabm_weight"],
        "dev_gain": best["macro_f1"] - rows[0]["macro_f1"],
        "tree_recipe_reoptimized": False, "confirmation_required": True,
        "tabm_individual_macro_f1": macro_f1(y_valid, neural)}
