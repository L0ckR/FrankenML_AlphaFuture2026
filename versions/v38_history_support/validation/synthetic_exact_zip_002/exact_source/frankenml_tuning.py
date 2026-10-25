"""Bounded ask/tell parameter proposals; fitting stays in the ordinary worker.

This is an optional numerical optimizer, not an LLM reasoning loop. Each study
locks the representation, untouched parameters, task and primary split. It uses
only observed inner utilities; it never reads targets or creates model fits.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
import math

from frankenml_candidates import effective_config, semantic_fingerprint

MAX_ASKS_PER_PROPOSAL = 8
MAX_TOTAL_ASKS = 200
MAX_HISTORY = 200
MAX_WARM_STARTS = 64
STARTUP_TRIALS = 8


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def _hash(value):
    return hashlib.sha256(_json(value).encode('utf-8')).hexdigest()


def _finite(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _space(family, task_type):
    """Fixed task/family distributions. Resource/iteration counts stay locked."""
    if task_type not in {'classification', 'regression', 'ranking'}:
        return None
    spaces = {
        'lightgbm': {'num_leaves': ('int', 8, 127, True), 'min_child_samples': ('int', 5, 100, True),
                     'learning_rate': ('float', .01, .2, True), 'reg_lambda': ('float', .01, 100., True)},
        'catboost': {'depth': ('int', 3, 9, False), 'learning_rate': ('float', .01, .2, True),
                    'l2_leaf_reg': ('float', .1, 100., True)},
        'xgboost': {'max_depth': ('int', 2, 10, False), 'learning_rate': ('float', .01, .2, True),
                   'min_child_weight': ('float', .1, 100., True), 'reg_lambda': ('float', .01, 100., True)},
        'extra_trees': {'min_samples_leaf': ('int', 1, 32, True), 'max_features': ('float', .25, 1., False)},
        'histgb': {'max_leaf_nodes': ('int', 8, 127, True), 'min_samples_leaf': ('int', 5, 100, True),
                   'learning_rate': ('float', .01, .2, True), 'l2_regularization': ('float', .01, 100., True)},
        'linear': {('alpha' if task_type == 'regression' else 'C'): ('float', .001, 100., True)},
        'text_linear': {('alpha' if task_type == 'regression' else 'C'): ('float', .001, 100., True)},
        'gaussian_nb': {'var_smoothing': ('float', 1e-12, 1e-2, True)},
        'linear_svm': {'C': ('float', 1e-4, 1000., True)},
        'knn': {'n_neighbors': ('int', 1, 128, True), 'weights': ('categorical', ('uniform', 'distance')),
                'p': ('categorical', (1, 2))},
    }
    if task_type == 'ranking':
        return spaces.get(family.removesuffix('_ranker')) if family in {'lightgbm_ranker', 'catboost_ranker'} else None
    if family.endswith('_ranker') or (family == 'gaussian_nb' and task_type != 'classification'):
        return None
    return spaces.get(family)


def _within(value, spec):
    if spec[0] == 'categorical':
        return any(type(value) is type(item) and value == item for item in spec[1])
    if not _finite(value) or not spec[1] <= value <= spec[2]:
        return False
    # Counts cannot warm-start fraction-valued sklearn union parameters.
    return spec[0] != 'int' or (isinstance(value, int) and not isinstance(value, bool))


class ParameterTuner:
    """Optional parameter proposer with explicit, single-use execution receipts.

    ``propose`` accepts a successful primary *record*, not a bare candidate.
    ``observe`` accepts an ordinary worker record. An exact pending fingerprint
    and split identify the association even if a transport drops the optional
    token; an inherited token on a changed recipe is never credited. Unscheduled
    proposals may be abandoned with ``discard`` without inventing an objective.
    """
    def __init__(self, seed, task_type, metric, task_metadata=None):
        self.seed, self.task_type, self.metric = int(seed), str(task_type), str(metric)
        self.task_metadata = copy.deepcopy(task_metadata or {})
        self.context = {'task_type': self.task_type, 'metric': self.metric, 'task_metadata': self.task_metadata}
        self._backend = None
        self._backend_failed = False
        self._studies = {}
        self._pending = {}
        self._pending_fingerprints = {}
        self._closed = set()
        self.asked = self.duplicates = self.observed = self.failed = self.warm_started = 0
        self.last_status = {'status': 'inactive', 'reason': 'no_proposal_requested'}

    def _status(self, status, reason, **details):
        self.last_status = {'status': status, 'reason': reason, **details}

    def _load(self):
        if self._backend_failed:
            return None
        if self._backend is None:
            try:
                self._backend = importlib.import_module('optuna')
            except ImportError as exc:
                self._backend_failed = True
                self._status('unavailable', 'optuna_backend_unavailable', error_type=type(exc).__name__)
        return self._backend

    def _identity(self, candidate, split_hash):
        effective = effective_config(candidate, **self.context)
        space = _space(effective['family'], self.task_type)
        if space is None:
            raise ValueError('unsupported_task_or_family')
        fixed = copy.deepcopy(effective)
        fixed['params'] = {k: v for k, v in effective['params'].items() if k not in space}
        locked = {'execution': fixed, 'task': self.context, 'primary_split_hash': split_hash, 'space': space}
        return _hash(locked), space, effective

    @staticmethod
    def _primary(record):
        return isinstance(record, dict) and record.get('purpose', 'primary_search') == 'primary_search'

    def _valid_parent(self, parent):
        return (self._primary(parent) and parent.get('status') == 'ok' and _finite(parent.get('utility'))
                and isinstance(parent.get('candidate'), dict) and isinstance(parent.get('trial_id'), str)
                and bool(parent['trial_id']) and isinstance(parent.get('split_hash'), str) and bool(parent['split_hash'])
                and (not parent['candidate'].get('feature_request')
                     or (isinstance(parent['candidate'].get('feature_code'), str)
                         and bool(parent['candidate']['feature_code'].strip()))))

    def _distributions(self, specs):
        d = self._backend.distributions
        result = {}
        for name, spec in sorted(specs.items()):
            if spec[0] == 'categorical':
                result[name] = d.CategoricalDistribution(spec[1])
            else:
                cls = d.IntDistribution if spec[0] == 'int' else d.FloatDistribution
                result[name] = cls(spec[1], spec[2], log=spec[3])
        return result

    def _study(self, key, specs):
        if key not in self._studies:
            derived_seed = (self.seed + int(key[:8], 16)) % (2**32)
            study = self._backend.create_study(direction='maximize',
                sampler=self._backend.samplers.TPESampler(seed=derived_seed, n_startup_trials=STARTUP_TRIALS))
            self._studies[key] = {'study': study, 'specs': copy.deepcopy(specs),
                'distributions': self._distributions(specs), 'history_ids': set(), 'warm_count': 0}
        return self._studies[key]

    def _warm(self, state, key, history, split_hash):
        # No defaults are invented for missing history parameters. A record must
        # supply every sampled value and the same exact locked representation.
        for record in list(history or [])[-MAX_HISTORY:]:
            if state['warm_count'] >= MAX_WARM_STARTS:
                break
            if not self._valid_parent(record) or record['split_hash'] != split_hash:
                continue
            record_id = record['trial_id']
            if record_id in state['history_ids']:
                continue
            try:
                other_key, _, _ = self._identity(record['candidate'], split_hash)
                raw = record['candidate'].get('params', {})
                if other_key != key or any(name not in raw or not _within(raw[name], spec)
                                          for name, spec in state['specs'].items()):
                    continue
                if record['candidate']['family'] == 'extra_trees' and not isinstance(raw['max_features'], float):
                    # This dimension samples fractions. Integer 1 is one feature,
                    # not the all-features endpoint represented by float 1.0.
                    continue
                fingerprint = semantic_fingerprint(record['candidate'], **self.context)
                if (split_hash, fingerprint) in self._pending_fingerprints:
                    continue
                frozen = self._backend.trial.create_trial(params={n: raw[n] for n in state['specs']},
                    distributions=state['distributions'], value=float(record['utility']))
                state['study'].add_trial(frozen)
                state['history_ids'].add(record_id)
                state['warm_count'] += 1
                self.warm_started += 1
            except (TypeError, ValueError, OverflowError):
                continue

    def propose(self, parent, history, is_seen):
        if not self._valid_parent(parent):
            self._status('unavailable', 'successful_primary_parent_with_split_required')
            return None
        if self.asked >= MAX_TOTAL_ASKS:
            self._status('exhausted', 'total_ask_cap')
            return None
        try:
            key, specs, _ = self._identity(parent['candidate'], parent['split_hash'])
        except (TypeError, ValueError, OverflowError) as exc:
            self._status('unavailable', 'unsupported_or_invalid_parent_recipe', error_type=type(exc).__name__)
            return None
        if self._load() is None:
            return None
        state = self._study(key, specs)
        self._warm(state, key, history, parent['split_hash'])
        for _ in range(min(MAX_ASKS_PER_PROPOSAL, MAX_TOTAL_ASKS-self.asked)):
            completed_before = len(state['study'].get_trials(deepcopy=False,
                states=(self._backend.trial.TrialState.COMPLETE,)))
            sampling_phase = 'startup_random' if completed_before < STARTUP_TRIALS else 'tpe'
            trial = state['study'].ask(fixed_distributions=state['distributions'])
            self.asked += 1
            candidate = copy.deepcopy(parent['candidate'])
            # Observation-only annotations must not be inherited by a new fit.
            for name in ('parameter_tuning', 'effective_config', 'semantic_fingerprint', 'effective_parent_diff',
                         'evidence_audit', 'trial_id', 'score', 'utility'):
                candidate.pop(name, None)
            candidate.setdefault('params', {}).update(trial.params)
            candidate.update(origin='builtin', proposal_source='optuna', optimizer='optuna_tpe',
                parent_id=parent['trial_id'], changed_component='parameters',
                hypothesis='Bounded Optuna parameter proposal with the parent representation held fixed')
            try:
                actual_key, _, _ = self._identity(candidate, parent['split_hash'])
                fp = semantic_fingerprint(candidate, **self.context)
                duplicate = actual_key != key or (parent['split_hash'], fp) in self._pending_fingerprints or is_seen(candidate)
            except (TypeError, ValueError, OverflowError):
                duplicate = True
            if duplicate:
                state['study'].tell(trial, state=self._backend.trial.TrialState.FAIL)
                self.duplicates += 1
                continue
            token = _hash({'study_key': key, 'trial_number': trial.number, 'semantic_fingerprint': fp})
            association = {'association_id': token, 'study_key': key, 'trial_number': trial.number,
                'sampling_phase': sampling_phase, 'completed_observations_before_ask': completed_before}
            candidate['parameter_tuning'] = association
            self._pending[token] = {'key': key, 'trial': trial, 'fingerprint': fp,
                'split_hash': parent['split_hash'], 'parent_id': parent['trial_id']}
            self._pending_fingerprints[(parent['split_hash'], fp)] = token
            self._status('proposed', 'ordinary_worker_evaluation_required', **association)
            return candidate
        self._status('exhausted', 'duplicate_or_invalid_ask_limit', study_key=key)
        return None

    def _association(self, record):
        candidate = record.get('candidate')
        if not self._primary(record) or not isinstance(candidate, dict):
            return None
        try:
            fp = semantic_fingerprint(candidate, **self.context)
        except (TypeError, ValueError, OverflowError):
            return None
        token = self._pending_fingerprints.get((record.get('split_hash'), fp))
        if token is None:
            return None
        supplied = candidate.get('parameter_tuning')
        pending = self._pending[token]
        if supplied is not None and (not isinstance(supplied, dict) or supplied.get('association_id') != token
            or supplied.get('study_key') != pending['key'] or supplied.get('trial_number') != pending['trial'].number):
            return None
        # An exact recipe cannot claim a different originating experiment.
        if candidate.get('parent_id') != pending['parent_id']:
            return None
        return token

    def observe(self, record):
        token = self._association(record) if isinstance(record, dict) else None
        if token is None:
            return {'status': 'ignored', 'reason': 'no_exact_pending_primary_association'}
        pending = self._pending[token]
        state = self._studies[pending['key']]
        success = record.get('status') == 'ok' and _finite(record.get('utility'))
        if success:
            state['study'].tell(pending['trial'], float(record['utility']))
        else:
            state['study'].tell(pending['trial'], state=self._backend.trial.TrialState.FAIL)
            self.failed += 1
        state['history_ids'].add(record.get('trial_id'))
        self._pending.pop(token)
        self._pending_fingerprints.pop((pending['split_hash'], pending['fingerprint']))
        self._closed.add(token)
        self.observed += 1
        receipt = {'status': 'observed', 'optimizer_state': 'complete' if success else 'fail',
                   'association_id': token, 'study_key': pending['key'], 'trial_number': pending['trial'].number}
        self._status('observed', 'successful_inner_utility' if success else 'failed_or_invalid_inner_execution',
                     **{k:v for k,v in receipt.items() if k != 'status'})
        return receipt

    def discard(self, candidate, *, split_hash, reason='not_scheduled'):
        record = {'candidate': candidate, 'split_hash': split_hash, 'purpose': 'primary_search', 'status': 'failed'}
        result = self.observe(record)
        if result['status'] == 'observed':
            self._status('discarded', str(reason)[:160], model_fit_performed=False,
                         **{k:v for k,v in result.items() if k != 'status'})
        return {**result, 'reason': str(reason)[:160], 'model_fit_performed': False}

    def diagnostics(self):
        return {'optimizer': 'optuna_tpe', 'sampler': 'TPESampler', 'reasoner': False,
                'startup_random_trials_per_study': STARTUP_TRIALS,
                'adaptive_sampling_requires': 'at_least_8_completed_observations_in_the_same_locked_study',
                'completed_observations_include_valid_warm_starts': True,
                'study_count': len(self._studies),
                'asked': self.asked, 'duplicate_or_invalid_asks': self.duplicates,
                'observed': self.observed, 'failed_or_discarded': self.failed,
                'warm_started': self.warm_started, 'pending': len(self._pending),
                'max_total_asks': MAX_TOTAL_ASKS, 'max_asks_per_proposal': MAX_ASKS_PER_PROPOSAL,
                'model_fits_performed_by_tuner': 0, 'last_status': copy.deepcopy(self.last_status)}
