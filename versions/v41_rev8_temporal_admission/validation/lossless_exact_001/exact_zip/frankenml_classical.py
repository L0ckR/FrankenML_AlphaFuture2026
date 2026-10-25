"""Bounded conventional sklearn backends with explicit score semantics.

The worker owns the hard deadline. Preprocessing fits training features only;
OvR/OvO fitting is sequential and checks its deadline between base learners.
No calibration set or extra model-selection split is created here.
"""
from __future__ import annotations

import time
import warnings
import numpy as np
from scipy import sparse
from scipy.special import expit, softmax

CLASSICAL_PARAMS = {
    'gaussian_nb': {'var_smoothing', 'multiclass_strategy'},
    'linear_svm': {'C', 'tol', 'max_iter', 'loss', 'epsilon', 'multiclass_strategy'},
    'knn': {'n_neighbors', 'weights', 'p'},
}
MAX_CLASSES = 32
MAX_OVO_MODELS = 45
MAX_DENSE_CELLS = 8_000_000
MAX_ENCODED_FEATURES = 4096
MAX_ENCODED_NNZ = 8_000_000
MAX_KNN_TRAIN_ROWS = 50_000


def _bounded(value, low, high, *, integer=False):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError('Classical numeric parameters cannot be Boolean')
    number = float(value)
    if not np.isfinite(number) or (integer and number != int(number)):
        raise ValueError('Classical model parameters must be finite with valid integer counts')
    number = min(high, max(low, number))
    return int(number) if integer else float(number)


def normalize_classical_params(family, provided, task_type='classification'):
    task_type = task_type or 'classification'
    if family not in CLASSICAL_PARAMS or not isinstance(provided, dict):
        raise ValueError('Unsupported classical family/parameter object')
    if task_type not in {'classification', 'regression'}:
        raise ValueError('Classical families support supervised tasks only')
    if family == 'gaussian_nb' and task_type != 'classification':
        raise ValueError('GaussianNB is a classifier, not a regression model')
    ignored = sorted(str(k) for k in provided if k not in CLASSICAL_PARAMS[family])
    if family == 'knn':
        result = {'n_neighbors': _bounded(provided.get('n_neighbors', 5), 1, 512, integer=True),
                  'weights': provided.get('weights', 'uniform'),
                  'p': _bounded(provided.get('p', 2), 1, 2, integer=True)}
        if result['weights'] not in {'uniform', 'distance'}:
            raise ValueError('kNN weights must be uniform or distance')
        return result, ignored
    strategy = provided.get('multiclass_strategy', 'native')
    if strategy not in {'native', 'ovr', 'ovo'}:
        raise ValueError('multiclass_strategy must be native, ovr, or ovo')
    if task_type == 'regression' and strategy != 'native':
        raise ValueError('OvR/OvO strategies apply only to classification')
    if family == 'gaussian_nb':
        return {'var_smoothing': _bounded(provided.get('var_smoothing', 1e-9), 1e-12, 1e-2),
                'multiclass_strategy': strategy}, ignored
    result = {'C': _bounded(provided.get('C', 1.), 1e-5, 1e5),
              'tol': _bounded(provided.get('tol', 1e-4), 1e-8, .1),
              'max_iter': _bounded(provided.get('max_iter', 1000), 1, 6000, integer=True),
              'multiclass_strategy': strategy}
    if task_type == 'classification':
        result['loss'] = provided.get('loss', 'squared_hinge')
        if result['loss'] not in {'hinge', 'squared_hinge'}:
            raise ValueError('LinearSVC loss must be hinge or squared_hinge')
        if 'epsilon' in provided:
            ignored.append('epsilon')
    else:
        result['loss'] = provided.get('loss', 'epsilon_insensitive')
        if result['loss'] not in {'epsilon_insensitive', 'squared_epsilon_insensitive'}:
            raise ValueError('LinearSVR loss must be epsilon_insensitive or squared_epsilon_insensitive')
        result['epsilon'] = _bounded(provided.get('epsilon', 0.), 0., 1e6)
    return result, ignored


def _check_deadline(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError('Classical backend cooperative deadline exhausted')


def _check_matrix(X):
    if X.shape[1] > MAX_ENCODED_FEATURES:
        raise ValueError('Classical encoding exceeds4096 feature resource cap')
    count = X.nnz if sparse.issparse(X) else X.size
    if count > MAX_ENCODED_NNZ:
        raise ValueError('Classical encoding exceeds8000000 stored-value resource cap')
    values = X.data if sparse.issparse(X) else np.asarray(X)
    if not np.isfinite(values).all():
        raise ValueError('Classical encoding contains nonfinite values')
    return X


class ClassicalPreprocessor:
    """Pickleable, fitted-once numeric and categorical preprocessing."""
    def __init__(self, categorical, feature_config):
        self.categorical = list(categorical)
        self.feature_config = dict(feature_config)

    def fit_transform(self, X):
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
        numeric = [c for c in X.columns if c not in self.categorical]
        if len(X.columns) > MAX_ENCODED_FEATURES or len(X) * len(numeric) > MAX_ENCODED_NNZ:
            raise ValueError('Classical input exceeds encoded matrix resource cap before allocation')
        transformers = []
        if numeric:
            transformers.append(('numeric', Pipeline([
                ('impute', SimpleImputer(strategy='median', keep_empty_features=True)),
                ('scale', StandardScaler())]), numeric))
        if self.categorical:
            transformers.append(('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=True,
                min_frequency=max(1, int(self.feature_config.get('onehot_min_frequency', 2))),
                max_categories=min(1024, max(8, int(self.feature_config.get('onehot_max_categories', 256)))),
                dtype=np.float64), self.categorical))
        self.transformer_ = ColumnTransformer(transformers, sparse_threshold=1., n_jobs=1)
        encoded = self.transformer_.fit_transform(X)
        self.output_features_ = encoded.shape[1]
        self.training_rows_ = len(X)
        return _check_matrix(encoded)

    def transform(self, X):
        return _check_matrix(self.transformer_.transform(X))

    def metadata(self):
        return {'fitted_on': 'training_features_only', 'training_rows': self.training_rows_,
                'numeric': 'training_median_then_standard_scaling',
                'categorical': 'training_onehot_unknown_ignored',
                'output_features': self.output_features_, 'max_encoded_features': MAX_ENCODED_FEATURES,
                'max_encoded_stored_values': MAX_ENCODED_NNZ}


def _dense(X):
    if X.shape[0] * X.shape[1] > MAX_DENSE_CELLS:
        raise ValueError('GaussianNB dense matrix exceeds8000000 cell resource cap')
    return X.toarray() if sparse.issparse(X) else np.asarray(X)


def _weights(sample_weight, n):
    if sample_weight is None:
        return None
    value = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
    mass = value.sum()
    if len(value) != n or not np.isfinite(value).all() or np.any(value < 0) or not np.isfinite(mass) or mass <= 0:
        raise ValueError('Training weights must be aligned, finite, nonnegative, with positive mass')
    return value


class _ConstantPrior:
    """Explicit NB fallback when a particular binary subproblem is constant."""
    def __init__(self, y, weights):
        self.classes_ = np.unique(y)
        self.class_count_ = np.bincount(y, weights=weights, minlength=len(self.classes_)).astype(float)
        self.priors_ = self.class_count_ / self.class_count_.sum()
        self.n_iter_ = 0

    def predict_proba(self, X):
        return np.tile(self.priors_, (X.shape[0], 1))


class ClassicalClassifier:
    """Explicit native/OvR/OvO estimator ensemble, with bounded fit count."""
    def __init__(self, family, params, seed):
        self.family, self.params, self.seed = family, dict(params), int(seed)

    def _new(self, index):
        if self.family == 'gaussian_nb':
            from sklearn.naive_bayes import GaussianNB
            return GaussianNB(var_smoothing=self.params['var_smoothing'])
        from sklearn.svm import LinearSVC
        return LinearSVC(C=self.params['C'], tol=self.params['tol'], max_iter=self.params['max_iter'],
            loss=self.params['loss'], dual='auto', multi_class='ovr', random_state=self.seed + index)

    def fit(self, X, y, sample_weight=None, *, deadline):
        y = np.asarray(y, dtype=np.int64)
        self.classes_ = np.unique(y)
        count = len(self.classes_)
        if count < 2 or not np.array_equal(self.classes_, np.arange(count)):
            raise ValueError('Classical classifier requires contiguous local class indices and at least2 classes')
        if count > MAX_CLASSES:
            raise ValueError('Classical multiclass class cap is32')
        weight = _weights(sample_weight, len(y))
        if weight is not None and np.any(np.bincount(y, weights=weight, minlength=count) <= 0):
            raise ValueError('Every training class needs positive weight mass')
        strategy = self.params['multiclass_strategy']
        expected = count * (count-1)//2 if strategy == 'ovo' else count if strategy == 'ovr' else 1
        if strategy == 'ovo' and expected > MAX_OVO_MODELS:
            raise ValueError('OvO would exceed45 binary fits')
        self.estimators_, self.pairs_, self.iterations_, self.convergence_warnings_ = [], [], [], 0
        self.constant_prior_subproblems_ = []
        encoded = _dense(X) if self.family == 'gaussian_nb' else X
        cases = [(None, y)] if strategy == 'native' else ([(None, (y == c).astype(int)) for c in range(count)]
            if strategy == 'ovr' else [((a,b), y) for a in range(count) for b in range(a+1,count)])
        from sklearn.exceptions import ConvergenceWarning
        for i, (pair, target) in enumerate(cases):
            _check_deadline(deadline)
            if pair is None:
                features, fit_y, fit_weight = encoded, target, weight
            else:
                mask = np.isin(y, pair)
                features, fit_y = encoded[mask], (y[mask] == pair[1]).astype(int)
                fit_weight = weight[mask] if weight is not None else None
            if self.family == 'gaussian_nb' and not np.any(np.ptp(features, axis=0) > 0):
                # GaussianNB's smoothing is global variance times var_smoothing;
                # a constant OvO pair therefore has zero variance and NaN scores.
                estimator = _ConstantPrior(fit_y, fit_weight)
                self.constant_prior_subproblems_.append(i)
            else:
                estimator = self._new(i)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always', ConvergenceWarning)
                    estimator.fit(features, fit_y, sample_weight=fit_weight)
                self.convergence_warnings_ += sum(issubclass(w.category, ConvergenceWarning) for w in caught)
            self.estimators_.append(estimator); self.pairs_.append(pair)
            self.iterations_.append(int(np.max(getattr(estimator, 'n_iter_', 1))))
        _check_deadline(deadline)
        self.base_fits_ = len(self.estimators_) - len(self.constant_prior_subproblems_)
        self.binary_problems_ = (count if self.family == 'linear_svm' and strategy == 'native' and count > 2
                                 else len(self.estimators_))
        return self

    def _probability_like(self, estimator, X):
        if self.family == 'gaussian_nb':
            return estimator.predict_proba(_dense(X))
        margins = np.asarray(estimator.decision_function(X), dtype=float)
        if margins.ndim == 1:
            positive = expit(np.clip(margins, -80, 80))
            return np.column_stack((1.-positive, positive))
        return softmax(np.clip(margins, -80, 80), axis=1)

    def predict_proba(self, X):
        count, strategy = len(self.classes_), self.params['multiclass_strategy']
        if strategy == 'native':
            return self._probability_like(self.estimators_[0], X)
        scores = np.zeros((X.shape[0], count), dtype=np.float64)
        if strategy == 'ovr':
            for c, estimator in enumerate(self.estimators_):
                scores[:,c] = self._probability_like(estimator, X)[:,1]
        else:
            for pair, estimator in zip(self.pairs_, self.estimators_):
                probability = self._probability_like(estimator, X)
                scores[:,pair[0]] += probability[:,0]; scores[:,pair[1]] += probability[:,1]
        return scores / np.maximum(scores.sum(axis=1, keepdims=True), 1e-300)


class WeightedKNN:
    """Nearest-neighbor votes/means including explicit training sample weights."""
    def __init__(self, task_type, params, threads):
        self.task_type, self.params, self.threads = task_type, dict(params), int(threads)

    def fit(self, X, y, sample_weight=None):
        from sklearn.neighbors import NearestNeighbors
        if X.shape[0] > MAX_KNN_TRAIN_ROWS:
            raise ValueError('kNN full-training index exceeds50000-row resource cap')
        weight = _weights(sample_weight, X.shape[0])
        weight = np.ones(X.shape[0]) if weight is None else weight
        keep = weight > 0
        self.zero_weight_rows_excluded_ = int((~keep).sum())
        self.targets_, self.weights_ = np.asarray(y)[keep], weight[keep]
        self.n_neighbors_ = min(self.params['n_neighbors'], len(self.targets_))
        self.index_ = NearestNeighbors(n_neighbors=self.n_neighbors_, algorithm='brute',
            metric='minkowski', p=self.params['p'], n_jobs=self.threads).fit(X[keep])
        if self.task_type == 'classification':
            self.classes_ = np.unique(np.asarray(y, dtype=int))
            if not np.array_equal(self.classes_, np.arange(len(self.classes_))):
                raise ValueError('kNN requires contiguous local class indices')
            if np.any(np.bincount(self.targets_.astype(int), minlength=len(self.classes_)) == 0):
                raise ValueError('Every kNN class needs positive-weight training rows')
        return self

    def _predict(self, X):
        from sklearn import config_context
        result = np.zeros((X.shape[0], len(self.classes_))) if self.task_type == 'classification' else np.zeros(X.shape[0])
        batch = max(1, min(256, 1_000_000 // len(self.targets_)))
        for start in range(0, X.shape[0], batch):
            stop = min(start + batch, X.shape[0])
            with config_context(working_memory=64):
                distances, indices = self.index_.kneighbors(X[start:stop])
            if self.params['weights'] == 'distance':
                zero = distances == 0
                kernel = 1. / np.maximum(distances, 1e-300)
                exact = zero.any(axis=1)
                kernel[exact] = zero[exact].astype(float)
            else:
                kernel = np.ones_like(distances)
            weights = kernel * self.weights_[indices]
            weights /= weights.sum(axis=1, keepdims=True)
            targets = self.targets_[indices]
            if self.task_type == 'classification':
                for c in range(len(self.classes_)):
                    result[start:stop,c] = np.sum(weights * (targets == c), axis=1)
            else:
                result[start:stop] = np.sum(weights * targets, axis=1)
        return result

    def predict_proba(self, X):
        if self.task_type != 'classification':
            raise ValueError('Regression kNN has no probability output')
        return self._predict(X)

    def predict(self, X):
        value = self._predict(X)
        return self.classes_[np.argmax(value, axis=1)] if self.task_type == 'classification' else value


def fit_classical(X, y, *, family, task_type, params, weights, seed, threads, deadline):
    _check_deadline(deadline)
    X = _check_matrix(X)
    metadata = {'training_weights_supported': True, 'calibration_fitted': False,
        'hard_deadline_owner': 'isolated_worker', 'partial_multiclass_publish_allowed': False}
    if family == 'knn':
        estimator = WeightedKNN(task_type, params, threads).fit(X, y, sample_weight=weights)
        iterations = 1
        metadata.update(base_model_fits=1, n_neighbors_requested=params['n_neighbors'],
            n_neighbors_effective=estimator.n_neighbors_, zero_weight_rows_excluded=estimator.zero_weight_rows_excluded_,
            classification_scores='weighted_neighbor_class_frequencies_not_calibrated' if task_type == 'classification' else None)
    elif task_type == 'classification':
        estimator = ClassicalClassifier(family, params, seed).fit(X, y, weights, deadline=deadline)
        iterations = max(1, max(estimator.iterations_))
        metadata.update(base_model_fits=estimator.base_fits_, binary_problems=estimator.binary_problems_,
            constant_prior_subproblems=list(estimator.constant_prior_subproblems_),
            multiclass_strategy=params['multiclass_strategy'], convergence_warnings=estimator.convergence_warnings_,
            classification_scores=('normalized_sigmoid_or_softmax_margins_uncalibrated' if family == 'linear_svm'
                else 'native_naive_bayes_probabilities_not_calibrated' if params['multiclass_strategy'] == 'native'
                else 'normalized_binary_probability_votes_uncalibrated'))
    else:
        if family != 'linear_svm':
            raise ValueError('Only linear_svm and knn support classical regression')
        from sklearn.svm import LinearSVR
        from sklearn.exceptions import ConvergenceWarning
        estimator = LinearSVR(**{key:params[key] for key in ('C','tol','max_iter','epsilon','loss')},
                              dual='auto', random_state=int(seed))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            estimator.fit(X, y, sample_weight=_weights(weights, len(y)))
        iterations = int(estimator.n_iter_)
        metadata.update(base_model_fits=1, convergence_warnings=sum(issubclass(w.category, ConvergenceWarning) for w in caught))
    _check_deadline(deadline)
    return estimator, iterations, metadata
