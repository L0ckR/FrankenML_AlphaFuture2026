"""Independent, budgeted adaptation of the nd265 WiDS 2022 approach.

The public notebook has no declared license; no notebook code is copied here.
Its useful ideas are reimplemented: correlated-feature PCA, learned X-only
imputation, diverse regressors, and blending. Its globally computed target
means, dataset-specific row exclusions, and GPU requirement are not retained.
All column roles are supplied by the caller. No dataset names occur in recipes.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time
import warnings

import numpy as np
import pandas as pd

FAMILIES = ("catboost", "lightgbm", "xgboost", "mlp")


def check_deadline(deadline, reserve=0.):
    if time.monotonic() + reserve >= deadline:
        raise TimeoutError("Regression trial time budget exhausted")


def rmse(y, pred):
    target, predicted = np.asarray(y, float), np.asarray(pred, float)
    if target.shape != predicted.shape or not np.isfinite(predicted).all():
        raise ValueError("Finite aligned regression predictions required")
    return float(np.sqrt(np.mean(np.square(target - predicted))))


def fingerprint(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def initial_candidates(schema=None):
    """Paired simple/adapted seeds before TPE; parameters are not dataset-tuned."""
    schema = schema or {}
    history = bool(schema.get("temporal_history"))
    specs = []
    for family in FAMILIES:
        for adapted in (False, True):
            specs.append(dict(family=family, features=dict(history=history,
                              target_encoding=adapted, pca=adapted,
                              learned_imputation=adapted),
                              target_transform="identity", params={}))
    # The initial schedule interleaves strong cheap baselines before the MLP.
    return specs


def suggest_candidate(trial, schema=None, family=None):
    """An unbounded Optuna ask/tell space; only the caller's clock stops it."""
    schema = schema or {}
    family = family or trial.suggest_categorical("family", list(FAMILIES))
    p = {}
    if family == "catboost":
        p = dict(depth=trial.suggest_int("cat_depth", 4, 9),
                 learning_rate=trial.suggest_float("cat_lr", .015, .12, log=True),
                 l2_leaf_reg=trial.suggest_float("cat_l2", 1., 30., log=True),
                 random_strength=trial.suggest_float("cat_random", .01, 2., log=True))
    elif family == "lightgbm":
        p = dict(num_leaves=trial.suggest_int("lgb_leaves", 15, 127, log=True),
                 learning_rate=trial.suggest_float("lgb_lr", .015, .12, log=True),
                 min_child_samples=trial.suggest_int("lgb_min_child", 15, 150, log=True),
                 reg_lambda=trial.suggest_float("lgb_l2", .1, 30., log=True),
                 colsample_bytree=trial.suggest_float("lgb_cols", .6, 1.))
    elif family == "xgboost":
        p = dict(max_depth=trial.suggest_int("xgb_depth", 3, 8),
                 learning_rate=trial.suggest_float("xgb_lr", .015, .12, log=True),
                 min_child_weight=trial.suggest_float("xgb_child", 1., 30., log=True),
                 reg_lambda=trial.suggest_float("xgb_l2", .1, 30., log=True),
                 colsample_bytree=trial.suggest_float("xgb_cols", .6, 1.))
    else:
        width = trial.suggest_categorical("mlp_width", [64, 128, 256])
        p = dict(hidden_layer_sizes=[width] * trial.suggest_int("mlp_layers", 1, 3),
                 learning_rate_init=trial.suggest_float("mlp_lr", .0002, .006, log=True),
                 alpha=trial.suggest_float("mlp_alpha", .00001, .1, log=True),
                 batch_size=trial.suggest_categorical("mlp_batch", [128, 256, 512]))
    features = dict(history=bool(schema.get("temporal_history")) and
                    trial.suggest_categorical("history", [False, True]),
                    target_encoding=trial.suggest_categorical("target_encoding", [False, True]),
                    pca=trial.suggest_categorical("pca", [False, True]),
                    learned_imputation=trial.suggest_categorical("learned_imputation", [False, True]))
    features["residual_baseline"] = "last_mean" if features["history"] and trial.suggest_categorical(
        "historical_residual", [False, True]) else None
    return dict(family=family, params=p, features=features,
                target_transform=trial.suggest_categorical("target_transform", ["identity", "signed_log1p"]))


def new_study(seed):
    import optuna
    return optuna.create_study(direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=int(seed), n_startup_trials=12,
                                          multivariate=False))


class PastTargetMeans:
    """Target means for categoricals from strictly earlier TRAIN periods.

    Same-period labels never enter either group or global priors. Unknowns use
    the available historical global mean; no history becomes zero plus a flag.
    A temporal role is mandatory: random out-of-fold encoding is not silently
    substituted when the task cannot safely support historical encoding.
    """
    def __init__(self, time_column, columns, smoothing=10.):
        self.time_column = time_column
        self.columns = list(columns)
        self.smoothing = float(smoothing)

    @staticmethod
    def _key(s):
        return ("V:" + s.astype("string")).fillna("M:").astype(str)

    def fit(self, frame, y):
        times = pd.to_numeric(frame[self.time_column], errors="raise").to_numpy(float)
        y = np.asarray(y, float)
        if not np.isfinite(times).all() or len(times) != len(y) or not np.isfinite(y).all():
            raise ValueError("Target encoding requires aligned finite time/labels")
        base = pd.DataFrame({"t": times, "s": y, "n": np.ones(len(y))})
        self.global_ = base.groupby("t")[["s", "n"]].sum().cumsum()
        self.maps_ = {}
        for column in self.columns:
            work = base.assign(key=self._key(frame[column]).to_numpy())
            groups = {}
            for key, part in work.groupby("key", sort=False):
                groups[key] = part.groupby("t")[["s", "n"]].sum().cumsum()
            self.maps_[column] = groups
        return self

    @staticmethod
    def _past(table, times):
        idx = np.searchsorted(table.index.to_numpy(float), times, side="left") - 1
        result = np.zeros((len(times), 2), float)
        valid = idx >= 0
        if valid.any():
            result[valid] = table.to_numpy(float)[idx[valid]]
        return result

    def transform(self, frame):
        out = pd.DataFrame(index=frame.index)
        times = pd.to_numeric(frame[self.time_column], errors="raise").to_numpy(float)
        if not np.isfinite(times).all():
            raise ValueError("Target encoding requires finite prediction times")
        gp = self._past(self.global_, times)
        prior = np.divide(gp[:, 0], gp[:, 1], out=np.zeros(len(times)), where=gp[:, 1] > 0)
        for ci, column in enumerate(self.columns):
            stats = np.zeros((len(frame), 2), float)
            keys = self._key(frame[column]).to_numpy()
            for key in pd.unique(keys):
                mask = keys == key
                if key in self.maps_[column]:
                    stats[mask] = self._past(self.maps_[column][key], times[mask])
            den = stats[:, 1] + self.smoothing
            val = np.divide(stats[:, 0] + self.smoothing * prior, den,
                            out=prior.copy(), where=den > 0)
            out[f"__past_mean_{ci}"] = val
            out[f"__past_count_{ci}"] = stats[:, 1]
            out[f"__past_unknown_{ci}"] = (stats[:, 1] == 0).astype("int8")
        return out


class WidsFeatures:
    """Fit-only transformations; original features and missingness are retained."""
    def __init__(self, config, schema, seed, threads):
        self.config, self.schema = dict(config), dict(schema)
        self.seed, self.threads = int(seed), int(threads)

    def fit_transform(self, X, y, deadline=math.inf):
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler
        from sklearn.decomposition import PCA
        a = X.copy().reset_index(drop=True)
        self.columns_ = list(a.columns)
        self.history_ = self.te_ = self.imputer_ = None
        self.pca_groups_ = []
        self.evidence_ = {"fit_rows": len(a), "fit_scope": "training_partition_only",
                          "original_columns_retained": True}
        numeric = [c for c in a if pd.api.types.is_numeric_dtype(a[c]) and
                   c != self.schema.get("time_column")]
        usable = [c for c in numeric if np.isfinite(pd.to_numeric(a[c], errors="coerce")).sum() >= 10]
        self.numeric_ = usable
        # Imputation sees only raw predictors, never supervised/history outputs.
        if self.config.get("learned_imputation") and usable:
            missing = [c for c in usable if (~np.isfinite(a[c].to_numpy(float))).any()]
            self.impute_columns_ = usable[:64]
            if len(self.impute_columns_) >= 2 and any(c in self.impute_columns_ for c in missing):
                check_deadline(deadline, 5.)
                from sklearn.experimental import enable_iterative_imputer  # noqa: F401
                from sklearn.impute import IterativeImputer
                from sklearn.ensemble import ExtraTreesRegressor
                limits = self.schema.get("imputation_limits", {})
                estimators = max(2, min(32, int(limits.get("trees", 32))))
                iterations = max(1, min(3, int(limits.get("iterations", 3))))
                nearest = max(1, min(12, int(limits.get("nearest_features", 12))))
                self.imputer_ = IterativeImputer(
                    estimator=ExtraTreesRegressor(n_estimators=estimators, max_depth=10,
                        min_samples_leaf=10, max_features=.8, n_jobs=self.threads,
                        random_state=self.seed),
                    max_iter=iterations, n_nearest_features=min(nearest, len(self.impute_columns_) - 1),
                    initial_strategy="median", skip_complete=True, random_state=self.seed,
                    keep_empty_features=True)
                raw = a[self.impute_columns_].replace([np.inf, -np.inf], np.nan)
                self.imputer_.fit(raw)
                self.imputed_output_ = [c for c in self.impute_columns_ if c in missing]
                check_deadline(deadline, 2.)
                self.evidence_["imputation"] = dict(columns=self.imputed_output_,
                    predictors=self.impute_columns_, training_target="raw_input_features_only",
                    actual_limits=dict(trees=estimators, iterations=iterations, nearest_features=nearest))
        if self.config.get("pca") and len(usable) >= 3:
            # Correlation graph groups use inputs only, including selection of
            # numerical columns. No source-specific weather-column names.
            corr = a[usable].replace([np.inf, -np.inf], np.nan).corr(method="spearman").abs().fillna(0.)
            remaining = set(usable)
            for col in usable:
                if col not in remaining:
                    continue
                group = [c for c in usable if c in remaining and corr.loc[col, c] >= .75]
                if len(group) < 3:
                    continue
                group = group[:16]
                im = SimpleImputer(strategy="median", keep_empty_features=True)
                scale = StandardScaler()
                mat = scale.fit_transform(im.fit_transform(a[group].replace([np.inf, -np.inf], np.nan)))
                pca = PCA(n_components=min(2, len(group), len(a)), svd_solver="full")
                pca.fit(mat)
                self.pca_groups_.append((group, im, scale, pca))
                remaining.difference_update(group)
                if len(self.pca_groups_) == 4:
                    break
            self.evidence_["pca"] = [dict(columns=g, explained_variance_ratio=p.explained_variance_ratio_.tolist())
                for g, _, _, p in self.pca_groups_]
        if self.config.get("history") and self.schema.get("temporal_history"):
            from frankenml_supervised_features import TemporalHistoryEncoder
            self.history_ = TemporalHistoryEncoder(self.schema["temporal_history"]).fit(a, np.asarray(y))
            self.evidence_["history"] = dict(self.schema["temporal_history"])
        if self.config.get("target_encoding"):
            tcol = self.schema.get("time_column")
            cats = [c for c in self.schema.get("categorical_columns", []) if c in a and c != tcol]
            if tcol and cats:
                self.te_ = PastTargetMeans(tcol, cats[:12]).fit(a, y)
                self.evidence_["target_encoding"] = {"columns": cats[:12], "scope": "strictly_earlier_train_periods"}
            else:
                self.evidence_["target_encoding_skipped"] = "No explicit temporal role or categorical predictors"
        return self.transform(a, deadline)

    def transform(self, X, deadline=math.inf):
        check_deadline(deadline)
        if list(X.columns) != self.columns_:
            raise ValueError("Prediction schema differs from fitted predictor schema")
        raw = X.copy().reset_index(drop=True)
        a = self.history_.transform(raw) if self.history_ is not None else raw.copy()
        additions = []
        if self.imputer_ is not None:
            imputed = self.imputer_.transform(raw[self.impute_columns_].replace([np.inf, -np.inf], np.nan))
            cols = {}
            for c in self.imputed_output_:
                j = self.impute_columns_.index(c)
                cols[f"__input_fill_{j}"] = imputed[:, j]
                cols[f"__input_missing_{j}"] = ~np.isfinite(raw[c].to_numpy(float))
            additions.append(pd.DataFrame(cols))
        for gi, (cols, im, scale, pca) in enumerate(self.pca_groups_):
            values = pca.transform(scale.transform(im.transform(raw[cols].replace([np.inf, -np.inf], np.nan))))
            additions.append(pd.DataFrame(values, columns=[f"__correlation_pca_{gi}_{j}" for j in range(values.shape[1])]))
        if self.te_ is not None:
            additions.append(self.te_.transform(raw))
        occupied = set(a.columns)
        for part in additions:
            if occupied.intersection(part.columns):
                raise ValueError("Generated feature name collision")
            occupied.update(part.columns)
        check_deadline(deadline)
        return pd.concat([a, *additions], axis=1)


class TargetScale:
    def __init__(self, method, standardize=False):
        if method not in ("identity", "signed_log1p"):
            raise ValueError("Unknown target transform")
        self.method, self.standardize = method, standardize

    def fit(self, y):
        val = self._forward(np.asarray(y, float))
        self.mean_ = float(val.mean()) if self.standardize else 0.
        self.std_ = max(float(val.std()), 1e-8) if self.standardize else 1.
        return self

    def _forward(self, y):
        return np.sign(y) * np.log1p(np.abs(y)) if self.method == "signed_log1p" else y

    def transform(self, y):
        return (self._forward(np.asarray(y, float)) - self.mean_) / self.std_

    def inverse(self, p):
        val = np.asarray(p, float) * self.std_ + self.mean_
        if self.method == "signed_log1p":
            val = np.sign(val) * np.expm1(np.minimum(np.abs(val), 40.))
        return val


def fit_predict(spec, X_train, y_train, X_valid, y_valid_stop, X_predict,
                schema, seed, threads, deadline_monotonic, refit=False):
    """One real model fit. Only supplied stop labels can affect early stopping.

    X_predict may be a dictionary of dev/confirmation/outer frames. Their labels
    are never accepted. The caller must reserve a final fit budget and use an
    external watchdog because library preprocessing is not always interruptible.
    """
    from threadpoolctl import threadpool_limits
    from frankenml_features import FeatureBuilder
    started = time.monotonic()
    if spec["family"] not in FAMILIES:
        raise ValueError("Unknown regression family")
    if len(X_train) != len(y_train) or (not refit and len(X_valid) != len(y_valid_stop)):
        raise ValueError("Misaligned training/stopping labels")
    if not len(X_train) or not np.isfinite(y_train).all() or (not refit and
            (not len(X_valid) or not np.isfinite(y_valid_stop).all())):
        raise ValueError("Nonempty finite train and stop partitions required")
    family = spec["family"]
    requested_device = str(schema.get("execution_device", "cpu"))
    if requested_device not in ("cpu", "cuda", "cuda:0"):
        raise ValueError("Only explicit cpu or first CUDA device is supported")
    gpu = requested_device != "cpu" and family in ("catboost", "xgboost", "mlp")
    gpu_evidence = {"requested_device": requested_device,
                    "effective_training_device": "cuda:0" if gpu else "cpu",
                    "cpu_reference_family": requested_device != "cpu" and not gpu,
                    "automatic_cpu_fallback": False}
    params = dict(spec.get("params", {}))
    fixed_rounds = int(params.pop("best_iteration", 0))
    if refit and fixed_rounds < 1:
        raise ValueError("Refit needs positive recipe.params.best_iteration")
    if refit and (X_valid is not None or y_valid_stop is not None):
        raise ValueError("Refit does not accept stopping or confirmation labels")
    predictions_are_dict = isinstance(X_predict, dict)
    predict_frames = X_predict if predictions_are_dict else {"predict": X_predict}
    f = WidsFeatures(spec.get("features", {}), schema, seed, threads)
    with threadpool_limits(limits=threads):
        a = f.fit_transform(X_train, y_train, deadline_monotonic)
        b = f.transform(X_valid, deadline_monotonic) if not refit else a.iloc[:1].copy()
        extra = {k: f.transform(v, deadline_monotonic) for k, v in predict_frames.items()}
        residual = spec.get("features", {}).get("residual_baseline")
        if residual and f.history_ is not None:
            offa = f.history_.prediction_baseline(a, residual)
            offb = f.history_.prediction_baseline(b, residual)
            offextra = {k: f.history_.prediction_baseline(v, residual) for k, v in extra.items()}
        else:
            offa, offb = np.zeros(len(a)), np.zeros(len(b))
            offextra = {k: np.zeros(len(v)) for k, v in extra.items()}
        builder = FeatureBuilder({"missing_indicators": True, "frequency_encoding": True},
                                 family=family if family != "mlp" else "linear")
        aa, bb = builder.fit_transform(a), builder.transform(b)
        ee = {k: builder.transform(v) for k, v in extra.items()}
        residual_target = np.asarray(y_train, float) - offa
        ys = TargetScale(spec.get("target_transform", "identity"), standardize=family == "mlp").fit(residual_target)
        yy = ys.transform(residual_target)
        vv = ys.transform(np.asarray(y_valid_stop, float) - offb) if not refit else None
        check_deadline(deadline_monotonic, 3.)
        fit_start = time.monotonic()
        if family == "catboost":
            from catboost import CatBoostRegressor
            class Stop:
                def after_iteration(self, info):
                    return time.monotonic() < deadline_monotonic - 4.
            cfg = dict(iterations=6000, learning_rate=.035, depth=7,
                       l2_leaf_reg=5., loss_function="RMSE", verbose=False,
                       allow_writing_files=False, random_seed=seed, thread_count=threads)
            cfg.update(params)
            if refit: cfg["iterations"] = fixed_rounds
            if gpu:
                cfg.update(task_type="GPU", devices="0", gpu_ram_part=.65)
            model = CatBoostRegressor(**cfg)
            cats = [c for c in aa if not pd.api.types.is_numeric_dtype(aa[c])]
            fit_kwargs = dict(cat_features=cats)
            if not gpu: fit_kwargs["callbacks"] = [Stop()]
            if not refit: fit_kwargs.update(eval_set=(bb, vv), early_stopping_rounds=120)
            if gpu and not refit and cfg["iterations"] > 64:
                # GPU CatBoost cannot run Python callbacks/init_model. A small
                # measured pilot controls the fresh fit's iteration cap. Its
                # labels are the same fit/stop labels; query labels never enter.
                pilot_cfg = dict(cfg, iterations=64)
                pilot = CatBoostRegressor(**pilot_cfg)
                pilot_start = time.monotonic()
                pilot.fit(aa, yy, cat_features=cats, use_best_model=False)
                pilot_seconds = time.monotonic() - pilot_start
                check_deadline(deadline_monotonic, 6.)
                estimated = int(max(1., deadline_monotonic - time.monotonic() - 6.) * .65 * 64 /
                                max(pilot_seconds, .01))
                requested_rounds = cfg["iterations"]
                cfg["iterations"] = max(1, min(requested_rounds, estimated))
                gpu_evidence["catboost_timing_pilot"] = dict(rounds=64, seconds=pilot_seconds,
                    planned_rounds=cfg["iterations"], requested_rounds=requested_rounds,
                    warm_start=False, discarded=True)
                del pilot
                model = CatBoostRegressor(**cfg)
            model.fit(aa, yy, **fit_kwargs)
            rounds = int(model.tree_count_)
            if gpu:
                actual = model.get_all_params().get("task_type")
                if actual != "GPU":
                    raise RuntimeError("CatBoost failed to confirm requested GPU training")
                gpu_evidence["native_task_type"] = actual
        elif family == "lightgbm":
            import lightgbm as lgb
            def deadline_callback(env):
                if time.monotonic() >= deadline_monotonic - 4.:
                    if refit:
                        raise TimeoutError("Fixed LightGBM refit exceeded reserved time")
                    raise lgb.callback.EarlyStopException(env.iteration, env.evaluation_result_list)
            cfg = dict(n_estimators=6000, learning_rate=.035, num_leaves=31,
                       min_child_samples=35, reg_lambda=5., verbosity=-1,
                       deterministic=True, force_col_wise=True, random_state=seed, n_jobs=threads)
            cfg.update(params)
            if refit: cfg["n_estimators"] = fixed_rounds
            model = lgb.LGBMRegressor(**cfg)
            fit_kwargs = dict(callbacks=[deadline_callback])
            if not refit:
                fit_kwargs.update(eval_set=[(bb, vv)], eval_metric="rmse",
                                  callbacks=[lgb.early_stopping(120, verbose=False), deadline_callback])
            model.fit(aa, yy, **fit_kwargs)
            rounds = int(model.best_iteration_ or model.n_estimators_)
        elif family == "xgboost":
            import xgboost as xgb
            class Stop(xgb.callback.TrainingCallback):
                def after_iteration(self, model, epoch, evals_log):
                    return time.monotonic() >= deadline_monotonic - 4.
            cfg = dict(n_estimators=6000, learning_rate=.035, max_depth=6,
                       min_child_weight=5., reg_lambda=5., tree_method="hist", enable_categorical=True,
                       random_state=seed, n_jobs=threads, early_stopping_rounds=120,
                       callbacks=[Stop()])
            cfg.update(params)
            if gpu: cfg["device"] = "cuda:0"
            if refit:
                cfg["n_estimators"] = fixed_rounds
                cfg.pop("early_stopping_rounds")
            model = xgb.XGBRegressor(**cfg)
            fit_kwargs = {} if refit else dict(eval_set=[(bb, vv)])
            model.fit(aa, yy, verbose=False, **fit_kwargs)
            if gpu:
                actual = json.loads(model.get_booster().save_config())["learner"]["generic_param"]["device"]
                if not str(actual).startswith("cuda"):
                    raise RuntimeError("XGBoost silently fell back from CUDA; GPU trial rejected")
                gpu_evidence["native_device"] = actual
            rounds = int(model.get_booster().num_boosted_rounds() if refit else model.best_iteration + 1)
        else:
            from sklearn.neural_network import MLPRegressor
            from sklearn.preprocessing import StandardScaler, OneHotEncoder
            from sklearn.compose import ColumnTransformer
            nums = [c for c in aa if pd.api.types.is_numeric_dtype(aa[c])]
            cats = [c for c in aa if c not in nums]
            steps = []
            if nums: steps.append(("numeric", StandardScaler(), nums))
            if cats: steps.append(("category", OneHotEncoder(handle_unknown="infrequent_if_exist",
                min_frequency=5, max_categories=64, sparse_output=False, dtype=np.float32), cats))
            scale = ColumnTransformer(steps, remainder="drop", sparse_threshold=0., n_jobs=1)
            aa, bb = scale.fit_transform(aa), scale.transform(bb)
            ee = {k: scale.transform(v) for k, v in ee.items()}
            cfg = dict(hidden_layer_sizes=(128, 128), learning_rate_init=.001,
                       alpha=.001, batch_size=256, random_state=seed,
                       max_iter=1, early_stopping=False, shuffle=True)
            requested_epochs = int(params.pop("max_epochs", 5000))
            max_epochs = fixed_rounds if refit else requested_epochs
            cfg.update(params)
            cfg["hidden_layer_sizes"] = tuple(cfg["hidden_layer_sizes"])
            if gpu:
                from gpu_mlp import fit_gpu_mlp
                model, rounds, evidence = fit_gpu_mlp(aa, yy, bb if not refit else None,
                    y_valid_stop if not refit else None, cfg=cfg, target_inverse=ys.inverse,
                    valid_offset=offb if not refit else None, max_epochs=max_epochs,
                    refit=refit, deadline=deadline_monotonic, threads=threads)
                gpu_evidence.update(evidence)
            else:
                model = MLPRegressor(**cfg)
                best, best_state, stale, rounds = math.inf, None, 0, 0
                for epoch in range(max_epochs):
                    if time.monotonic() >= deadline_monotonic - 4. and best_state is not None:
                        break
                    check_deadline(deadline_monotonic, 1.)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        model.partial_fit(aa, yy)
                    if refit:
                        best_state, rounds = model, epoch + 1
                        continue
                    score = rmse(y_valid_stop, ys.inverse(model.predict(bb)) + offb)
                    if score < best - max(1e-9, abs(best) * 1e-6) or best_state is None:
                        best, best_state, stale, rounds = score, copy.deepcopy(model), 0, epoch + 1
                    else:
                        stale += 1
                    if stale >= 25:
                        break
                model = best_state
        if model is None:
            raise RuntimeError("No fitted regression model")
        if refit and rounds != fixed_rounds:
            raise TimeoutError("Fixed refit stopped before planned iteration count")
        check_deadline(deadline_monotonic)
        pvalid = ys.inverse(model.predict(bb)).reshape(-1) + offb if not refit else np.array([], float)
        pp = {k: ys.inverse(model.predict(v)).reshape(-1) + offextra[k] for k, v in ee.items()}
        if not np.isfinite(pvalid).all() or any(not np.isfinite(v).all() for v in pp.values()):
            raise ValueError("Nonfinite model prediction")
        check_deadline(deadline_monotonic)
    effective_params = {k: v for k, v in cfg.items() if k != "callbacks"}
    if family == "mlp" and gpu:
        effective_params.pop("max_iter", None)
        effective_params.update(max_epochs=max_epochs, early_stopping=not refit,
                                patience=25 if not refit else None, optimizer="torch.optim.Adam")
    return dict(valid_prediction=pvalid, predictions=pp if predictions_are_dict else pp["predict"],
                metadata=dict(spec=copy.deepcopy(spec), fingerprint=fingerprint(spec),
                    family=family, best_rounds=rounds,
                    stop_rmse=rmse(y_valid_stop, pvalid) if not refit else None,
                    fit_rows=len(X_train), stop_rows=len(X_valid) if not refit else 0,
                    refit=refit, effective_params=effective_params, ignored_params=[],
                    preprocessing_seconds=fit_start - started,
                    fit_and_predict_seconds=time.monotonic() - fit_start,
                    seconds=time.monotonic() - started, features=f.evidence_,
                    target_transform_scope="fit_labels_only",
                    device=gpu_evidence["effective_training_device"], execution=gpu_evidence))


def fixed_blend_specs(available_families):
    """Declared ensemble hypotheses, not a claim of OOF or independent gain."""
    families = [f for f in FAMILIES if f in available_families]
    choices = []
    if len(families) >= 2:
        choices.append(dict(kind="equal_all_available", families=families,
                            weights=[1. / len(families)] * len(families)))
    tree = [f for f in families if f != "mlp"]
    if len(tree) >= 2:
        choices.append(dict(kind="equal_trees", families=tree, weights=[1. / len(tree)] * len(tree)))
    if "mlp" in families and tree:
        choices.append(dict(kind="trees_80_mlp_20", families=tree + ["mlp"],
                            weights=[.8 / len(tree)] * len(tree) + [.2]))
    return choices
