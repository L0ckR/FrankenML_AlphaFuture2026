"""Independent X-only blocks inspired by the WiDS imputer/PCA idea.

No code from the unlicensed notebook is copied. This narrows the repository's
previous independent WidsFeatures implementation to separately testable blocks.
Raw predictors remain present; the learner receives extra features, not targets
imputed using other targets. No query distribution is used during fitting.
"""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np
import pandas as pd


def _check(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("Fit-only feature block exceeded the caller's deadline")


class InputBlocks:
    def __init__(self, *, pca=False, imputation=False, seed=20261028,
                 threads=1, time_column=None):
        self.pca = bool(pca)
        self.imputation = bool(imputation)
        self.seed = int(seed)
        self.threads = int(threads)
        self.time_column = time_column

    def fit(self, X, *, deadline=float("inf")):
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler
        from sklearn.decomposition import PCA
        _check(deadline)
        self.columns_ = list(X.columns)
        if not X.columns.is_unique or not len(X):
            raise ValueError("Unique predictor columns and nonempty fit rows required")
        if any(str(c).startswith("__v34_") for c in X):
            raise ValueError("Reserved feature namespace collision")
        self.imputer_ = None
        self.pca_groups_ = []
        # Fit-only raw predictors. Time never becomes an imputation target.
        numeric = sorted((c for c in X if c != self.time_column
            and pd.api.types.is_numeric_dtype(X[c])
            and np.isfinite(X[c].to_numpy(dtype=float, na_value=np.nan)).sum() >= 10), key=str)
        self.evidence_ = {"fit_rows": len(X), "fit_scope": "fit_predictors_only",
            "target_labels_used": False, "query_statistics_used": False,
            "raw_predictors_retained": True, "requested_blocks": {
                "pca": self.pca, "learned_imputation": self.imputation},
            "numeric_candidates": list(numeric)}
        if self.imputation:
            missing = [c for c in numeric if not np.isfinite(
                X[c].to_numpy(dtype=float, na_value=np.nan)).all()]
            # Missing columns come first; bounded work must not silently leave
            # all missing features outside an arbitrary first-64-column slice.
            self.impute_columns_ = (missing + [c for c in numeric if c not in missing])[:64]
            self.imputed_columns_ = [c for c in missing if c in self.impute_columns_]
            if len(self.impute_columns_) < 2 or not self.imputed_columns_:
                raise ValueError("Imputation block unavailable: no eligible missing numeric predictor")
            from sklearn.experimental import enable_iterative_imputer  # noqa: F401
            from sklearn.impute import IterativeImputer
            from sklearn.ensemble import ExtraTreesRegressor
            self.imputer_ = IterativeImputer(estimator=ExtraTreesRegressor(
                n_estimators=24, max_depth=10, min_samples_leaf=10,
                max_features=.8, n_jobs=self.threads, random_state=self.seed),
                max_iter=2, n_nearest_features=min(12, len(self.impute_columns_) - 1),
                initial_strategy="median", skip_complete=True,
                random_state=self.seed, keep_empty_features=True)
            self.imputer_.fit(X[self.impute_columns_].replace([np.inf, -np.inf], np.nan))
            self.evidence_["imputation"] = {"predictors": self.impute_columns_,
                "filled_feature_outputs": self.imputed_columns_,
                "target_kind": "raw_input_features_only", "trees": 24,
                "max_iter": 2, "nearest_features": min(12, len(self.impute_columns_) - 1),
                "omitted_missing_columns": [c for c in missing if c not in self.impute_columns_]}
            _check(deadline)
        if self.pca:
            raw = X[numeric].replace([np.inf, -np.inf], np.nan)
            corr = raw.corr(method="spearman").abs().fillna(0.)
            remaining = set(numeric)
            for anchor in numeric:
                if anchor not in remaining:
                    continue
                group = [c for c in numeric if c in remaining and corr.loc[anchor, c] >= .75][:16]
                if len(group) < 3:
                    continue
                fill = SimpleImputer(strategy="median", keep_empty_features=True)
                scale = StandardScaler()
                matrix = scale.fit_transform(fill.fit_transform(raw[group]))
                reducer = PCA(n_components=min(2, len(group), len(X)), svd_solver="full").fit(matrix)
                self.pca_groups_.append((group, fill, scale, reducer))
                remaining.difference_update(group)
                _check(deadline)
                if len(self.pca_groups_) == 4:
                    break
            if not self.pca_groups_:
                raise ValueError("PCA block unavailable: no fit-only correlated group with three numeric predictors")
            self.evidence_["pca"] = [{"columns": g,
                "explained_variance_ratio": p.explained_variance_ratio_.tolist()}
                for g, _, _, p in self.pca_groups_]
        self.evidence_["configuration_sha256"] = hashlib.sha256(json.dumps(
            self.evidence_, sort_keys=True, allow_nan=False).encode()).hexdigest()
        return self

    def transform(self, X, *, deadline=float("inf")):
        _check(deadline)
        if list(X.columns) != self.columns_:
            raise ValueError("Query predictor schema differs from the fitted schema")
        raw = X.copy().reset_index(drop=True)
        result = raw.copy()
        if self.imputer_ is not None:
            matrix = self.imputer_.transform(raw[self.impute_columns_].replace([np.inf, -np.inf], np.nan))
            for column in self.imputed_columns_:
                index = self.impute_columns_.index(column)
                result[f"__v34_imputed_{index}"] = matrix[:, index]
                result[f"__v34_missing_{index}"] = ~np.isfinite(raw[column].to_numpy(dtype=float, na_value=np.nan))
        for index, (columns, fill, scale, reducer) in enumerate(self.pca_groups_):
            matrix = reducer.transform(scale.transform(fill.transform(
                raw[columns].replace([np.inf, -np.inf], np.nan))))
            for component in range(matrix.shape[1]):
                result[f"__v34_pca_{index}_{component}"] = matrix[:, component]
        _check(deadline)
        return result

    def fit_transform(self, X, *, deadline=float("inf")):
        return self.fit(X, deadline=deadline).transform(X, deadline=deadline)
