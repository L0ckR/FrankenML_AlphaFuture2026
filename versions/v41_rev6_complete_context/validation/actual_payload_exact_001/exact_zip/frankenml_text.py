"""Train-only sparse representations for mixed text and tabular features.

No pretrained models or external resources are loaded. Vocabulary fitting,
per-document length, feature counts and materialized sparse entries are capped.
The worker remains responsible for the hard process time and memory limits.
"""
from __future__ import annotations

import time
import warnings
import os

import numpy as np
import pandas as pd
from scipy import sparse

from frankenml_features import _canonical_frame, _categorical, _numeric


def _integer(config, key, default, low, high):
    value = float(config.get(key, default))
    if not np.isfinite(value):
        raise ValueError(f"{key} must be finite")
    return min(high, max(low, int(value)))


def detect_text_columns(frame: pd.DataFrame, explicit=None) -> list[str]:
    """Detect free text from training features only, with optional declarations.

    Explicit declarations (or DataFrame attrs) take precedence over heuristics.
    Automatic detection samples at most 2,048 values per nonnumeric column and
    requires varied, mostly alphabetic multiword content or long CJK content.
    This intentionally leaves short category names and identifier strings alone.
    """
    declared = explicit if explicit is not None else (frame.attrs.get("text_columns") or None)
    if declared is not None:
        if isinstance(declared, str):
            declared = [declared]
        allowed = {str(c) for c in declared}
        return [str(c) for c in frame if str(c) in allowed]
    found = []
    for column in frame:
        values = frame[column]
        if pd.api.types.is_numeric_dtype(values.dtype) or pd.api.types.is_datetime64_any_dtype(values.dtype):
            continue
        values = values.dropna()
        if not len(values):
            continue
        if len(values) > 2048:
            values = values.iloc[np.linspace(0, len(values) - 1, 2048, dtype=int)]
        values = values.astype(str).str.slice(0, 4096).str.strip()
        values = values[values.str.len() > 0]
        if not len(values):
            continue
        unique = int(values.nunique())
        if unique < min(8, max(2, int(np.ceil(len(values) * .1)))):
            continue
        length = values.str.len()
        words = values.str.count(r"\S+")
        alpha_fraction = values.str.count(r"[^\W\d_]").div(length.clip(lower=1))
        long_multiword = (length >= 24) & (words >= 4) & (alpha_fraction >= .5)
        cjk_fraction = values.str.count(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]").div(length.clip(lower=1))
        if float(long_multiword.mean()) >= .5 or float(((length >= 24) & (cjk_fraction >= .5)).mean()) >= .5:
            found.append(str(column))
    return found


class TextFrameBuilder:
    """Retain raw strings for a later train-fitted sparse encoder in ModelBundle."""

    def __init__(self, config=None):
        self.config = dict(config or {})

    def fit(self, X):
        declared = self.config.get("text_columns", X.attrs.get("text_columns") or None)
        frame = _canonical_frame(X)
        if os.environ.get("FRANKEN_LLM_TOOLKIT", "1") != "0":
            from frankenml_candidates import validate_feature_column_references
            validate_feature_column_references(self.config, frame.columns, scopes=("selectors", "text"))
        drops = {str(c) for c in self.config.get("drop_columns", [])}
        requested = self.config.get("selected_columns")
        selected = set(str(c) for c in requested) if requested is not None else set(frame.columns)
        eligible = [c for c in frame if c in selected and c not in drops]
        detected = detect_text_columns(frame[eligible], explicit=declared)
        self.text_columns_ = detected[:8]
        # Prefer declared/detected text when a very wide input needs a cap.
        self.source_columns_ = (self.text_columns_ + [c for c in eligible if c not in detected])[:256]
        self.dropped_columns_ = [c for c in frame if c not in self.source_columns_]
        self.output_feature_names_ = list(self.source_columns_) or ["__text_empty_input__"]
        self.display_feature_names_ = list(self.output_feature_names_)
        self.categorical_feature_names_, self.categorical_indices_ = [], []
        return self

    def transform(self, X):
        frame = _canonical_frame(X)
        result = frame.reindex(columns=self.source_columns_).copy(deep=False)
        if not len(result.columns):
            result = pd.DataFrame({"__text_empty_input__": np.ones(len(frame), dtype=np.float32)})
        result.attrs["text_columns"] = self.text_columns_
        return result

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def metadata(self):
        return {"text_columns": list(self.text_columns_), "source_columns": list(self.source_columns_),
                "dropped_columns": list(self.dropped_columns_), "output_features": len(self.output_feature_names_),
                "transformation": "Raw selected columns retained for train-only sparse text/tabular encoding"}


class SparseTextEncoder:
    """Bounded word/optional-character TF-IDF plus numeric and one-hot blocks."""

    def __init__(self, config=None, *, deadline=None):
        self.config = dict(config or {})
        self.deadline = deadline

    def _check_deadline(self):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise TimeoutError("Text feature construction exhausted its cooperative deadline")

    def _documents(self, frame):
        # Slicing each value before joining prevents an input document from
        # expanding the tokenizer's work without bound.
        if not self.text_columns_:
            return pd.Series([""] * len(frame), index=frame.index, dtype=str)
        per_column = max(64, self.max_chars_ // len(self.text_columns_))
        columns = [frame[c].astype("string").fillna("").str.slice(0, per_column) for c in self.text_columns_]
        result = columns[0]
        for column in columns[1:]:
            result = result.str.cat(column, sep=" \n ")
        return result.str.slice(0, self.max_chars_).astype(str)

    def _numeric_values(self, frame):
        if not self.numeric_columns_:
            return np.zeros((len(frame), 0), dtype=np.float32)
        arrays = []
        for column in self.numeric_columns_:
            if column in self.datetime_columns_:
                dates = pd.to_datetime(frame[column], errors="coerce", utc=True)
                values = dates.astype("int64").to_numpy(dtype=np.float64) / 86400e9
                values[dates.isna().to_numpy()] = np.nan
            else:
                values = _numeric(frame[column])
            arrays.append(values)
        return np.column_stack(arrays).astype(np.float32)

    def _categories(self, frame):
        return pd.DataFrame({c: _categorical(frame[c]).str.slice(0, 256).to_numpy() for c in self.categorical_columns_})

    def fit(self, X):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        self._check_deadline()
        self.columns_ = list(X.columns)
        self.text_columns_ = detect_text_columns(X, self.config.get("text_columns"))[:8]
        self.numeric_columns_, self.categorical_columns_, self.datetime_columns_ = [], [], []
        for column in self.columns_:
            if column in self.text_columns_:
                continue
            values = X[column]
            if pd.api.types.is_datetime64_any_dtype(values.dtype):
                self.datetime_columns_.append(column)
                self.numeric_columns_.append(column)
            elif pd.api.types.is_numeric_dtype(values.dtype):
                self.numeric_columns_.append(column)
            else:
                self.categorical_columns_.append(column)
        self.max_chars_ = _integer(self.config, "text_max_chars", 4096, 256, 8192)
        self.max_nnz_ = 20_000_000
        self.vectorizers_, self.empty_vocabulary_blocks_ = [], []
        self.feature_origins_ = []
        self.vocabulary_fit_rows_, self.vocabulary_fit_characters_ = 0, 0
        if self.text_columns_:
            # Uniform positional sampling uses no labels. Bound the *intermediate*
            # vocabulary too: max_features alone only prunes after tokenization.
            indices = np.linspace(0, len(X) - 1, min(len(X), 50_000), dtype=int)
            documents = self._documents(X.iloc[indices])
            sizes = documents.str.len().to_numpy(dtype=np.int64) + 1
            chosen = np.flatnonzero(np.cumsum(sizes) <= 8_000_000)
            corpus = documents.iloc[chosen if len(chosen) else [0]].tolist()
            self.vocabulary_fit_rows_ = len(corpus)
            self.vocabulary_fit_characters_ = sum(len(s) for s in corpus)
            min_df = min(len(corpus), _integer(self.config, "text_min_df", 2, 1, 50))
            modes = [("word", (1, 2), _integer(self.config, "text_max_features", 40_000, 256, 80_000))]
            if bool(self.config.get("text_char_ngrams", False)):
                modes.append(("char_wb", (3, 5), _integer(self.config, "text_char_max_features", 30_000, 256, 60_000)))
            for analyzer, ngram_range, max_features in modes:
                self._check_deadline()
                options = {"token_pattern": r"(?u)\b\w+\b"} if analyzer == "word" else {}
                vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range, max_features=max_features,
                    min_df=min_df, sublinear_tf=True, dtype=np.float32, strip_accents="unicode",
                    norm="l2", **options)
                try:
                    vectorizer.fit(corpus)
                except ValueError as exc:
                    if "empty vocabulary" not in str(exc) and "After pruning" not in str(exc):
                        raise
                    self.empty_vocabulary_blocks_.append(analyzer)
                    continue
                self.vectorizers_.append((analyzer, vectorizer))
                # Text is joined for shared vocabulary; importance reports this
                # as one text block rather than pretending token ownership.
                self.feature_origins_.extend([self.columns_.index(self.text_columns_[0])] * len(vectorizer.vocabulary_))
        self.imputer_, self.scaler_, self.onehot_ = None, None, None
        self._check_deadline()
        if self.numeric_columns_:
            self.imputer_ = SimpleImputer(strategy="median", keep_empty_features=True)
            numeric = self.imputer_.fit_transform(self._numeric_values(X))
            self.scaler_ = StandardScaler(with_mean=False).fit(numeric)
            self.feature_origins_.extend(self.columns_.index(c) for c in self.numeric_columns_)
        self.category_fit_rows_ = min(len(X), 100_000)
        if self.categorical_columns_:
            indices = np.linspace(0, len(X) - 1, self.category_fit_rows_, dtype=int)
            self.onehot_ = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32,
                min_frequency=_integer(self.config, "onehot_min_frequency", 2, 1, 1000),
                max_categories=_integer(self.config, "onehot_max_categories", 256, 8, 1024))
            self.onehot_.fit(self._categories(X.iloc[indices]))
            for column, count in zip(self.categorical_columns_, self.onehot_._n_features_outs):
                self.feature_origins_.extend([self.columns_.index(column)] * int(count))
        self.empty_input_ = not len(self.feature_origins_)
        if self.empty_input_:
            self.feature_origins_ = [0]
        self.n_features_out_ = len(self.feature_origins_)
        self._check_deadline()
        return self

    def _transform_batch(self, frame):
        documents = self._documents(frame)
        blocks = [vectorizer.transform(documents) for _, vectorizer in self.vectorizers_]
        if self.numeric_columns_:
            numeric = self.scaler_.transform(self.imputer_.transform(self._numeric_values(frame)))
            blocks.append(sparse.csr_matrix(np.clip(numeric, -1.e5, 1.e5), dtype=np.float32))
        if self.categorical_columns_:
            blocks.append(self.onehot_.transform(self._categories(frame)))
        if not blocks:
            return sparse.csr_matrix(np.ones((len(frame), 1), dtype=np.float32))
        return sparse.hstack(blocks, format="csr", dtype=np.float32)

    def transform(self, X):
        # Inference after fitting is not tied to the old training deadline.
        frame = X.reindex(columns=self.columns_)
        blocks, nonzeros = [], 0
        for start in range(0, len(frame), 1024):
            block = self._transform_batch(frame.iloc[start:start + 1024])
            nonzeros += block.nnz
            if nonzeros > self.max_nnz_:
                raise MemoryError("Text sparse matrix exceeds the 20-million-entry resource cap")
            blocks.append(block)
        return sparse.vstack(blocks, format="csr", dtype=np.float32) if blocks else sparse.csr_matrix((0, self.n_features_out_), dtype=np.float32)

    def fit_transform(self, X):
        self.fit(X)
        result = self.transform(X)
        self._check_deadline()
        self.training_nnz_ = int(result.nnz)
        # A persisted bundle must remain usable after its original deadline.
        self.deadline = None
        return result

    def get_feature_names_out(self):
        return np.array([f"f{origin:05d}__sparse_{i}" for i, origin in enumerate(self.feature_origins_)], dtype=object)

    def metadata(self):
        return {"text_columns": self.text_columns_, "numeric_columns": self.numeric_columns_,
                "categorical_columns": self.categorical_columns_, "word_ngrams": [1, 2],
                "char_ngrams": [3, 5] if any(a == "char_wb" for a, _ in self.vectorizers_) else None,
                "vocabulary_sizes": {a: len(v.vocabulary_) for a, v in self.vectorizers_},
                "vocabulary_fit_rows": self.vocabulary_fit_rows_, "vocabulary_fit_characters": self.vocabulary_fit_characters_,
                "vocabulary_and_idf_source": "Training features only; deterministic bounded subset if needed",
                "category_fit_rows": self.category_fit_rows_, "numeric_fit_source": "All training features only",
                "max_document_characters": self.max_chars_, "max_sparse_entries": self.max_nnz_,
                "training_sparse_entries": getattr(self, "training_nnz_", None), "output_features": self.n_features_out_,
                "empty_vocabulary_blocks": self.empty_vocabulary_blocks_, "empty_input_fallback": self.empty_input_,
                "text_importance_aggregation": "Shared text vocabulary attributed to the first text column as a combined block"}


def fit_sparse_linear(encoded, y, *, task_type, params, weights, seed, deadline):
    """Fit fixed linear objectives; stop classification between short chunks."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression, Ridge

    iterations = int(params.get("best_iteration", params.get("max_iter", 300)))
    iterations = min(2000, max(1, iterations))
    if task_type == "regression":
        estimator = Ridge(alpha=float(params.get("alpha", 10.)), solver="lsqr", max_iter=iterations,
                          tol=float(params.get("tol", 1.e-3)))
        estimator.fit(encoded, y, sample_weight=weights)
        used = int(np.max(estimator.n_iter_))
        return estimator, used, {"solver": "lsqr", "iteration_cap": iterations, "converged": bool(used < iterations), "deadline_checks": "Bounded iterations and outer worker hard deadline"}
    estimator = LogisticRegression(C=float(params.get("C", 4.)), solver="lbfgs", penalty="l2",
        max_iter=min(20, iterations), tol=float(params.get("tol", 1.e-4)), warm_start=True, random_state=int(seed))
    used, converged = 0, False
    while used < iterations:
        chunk = min(20, iterations - used)
        estimator.set_params(max_iter=chunk)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            estimator.fit(encoded, y, sample_weight=weights)
        actual = max(1, int(np.max(estimator.n_iter_)))
        used += actual
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        if converged or time.monotonic() >= deadline:
            break
    estimator.set_params(warm_start=False)
    return estimator, used, {"solver": "lbfgs", "iteration_cap": iterations, "converged": converged,
                             "deadline_checks": "Between at most 20 optimizer iterations; outer worker hard deadline"}
