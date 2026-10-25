#!/usr/bin/env python3
"""Bounded real learner contracts; synthetic rows only, no provider/evaluation.

Accept --source-dir or --candidate-zip, never reuse an output directory. Each
physical learner call stores metadata and a reloadable model; failed runs keep
their receipt. This does not qualify live-LLM selection or original-data quality.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time
import traceback
import unittest
import zipfile

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

P = argparse.ArgumentParser()
G = P.add_mutually_exclusive_group(required=True)
G.add_argument('--source-dir', type=Path)
G.add_argument('--candidate-zip', type=Path)
P.add_argument('--output', type=Path, required=True)
ARGS = P.parse_args()
OUT = ARGS.output.resolve()
OUT.mkdir(parents=True, exist_ok=False)
if ARGS.candidate_zip:
    SOURCE = OUT / 'exact_source'
    SOURCE.mkdir()
    with zipfile.ZipFile(ARGS.candidate_zip) as z:
        assert all('/' not in n and n.endswith('.py') for n in z.namelist())
        z.extractall(SOURCE)
else:
    SOURCE = ARGS.source_dir.resolve()
sys.path.insert(0, str(SOURCE))
os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
os.nice(10)
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
def denied(*args, **kwargs):
    raise RuntimeError('Network prohibited by synthetic validation contract')
socket.socket.connect = denied
socket.create_connection = denied

import joblib
import numpy as np
import pandas as pd
from frankenml_models import fit_predict, predict_bundle
from frankenml_supervised_features import TemporalHistoryEncoder
from frankenml_context import decision_record
from frankenml_research import make_observed_facts
from frankenml_stacking import pack_ensemble_views
from frankenml_candidates import normalize_ensemble_spec

FITS = []
START = time.monotonic()
SOURCE_HASHES = {p.name: sha(p) for p in sorted(SOURCE.glob('*.py'))}

def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n')

def data(periods=(1,), *, disjoint=False):
    rows = []
    for period in periods:
        for entity in range(80):
            rows.append({'period': period, 'entity': entity + (period * 100 if disjoint else 0),
                         'kind': entity % 3, 'signal': np.sin(entity / 8),
                         'cohort': entity % 4, 'zone': entity % 2})
    x = pd.DataFrame(rows)
    y = 75. + 25. * x.signal.to_numpy() + 2. * x.period.to_numpy() + x.kind.to_numpy()
    return x, y

def recipe(loss='squared', baseline='last_mean'):
    return {'family': 'lightgbm', 'target_transform': 'none',
            'params': {'n_estimators': 32, 'num_leaves': 7, 'min_child_samples': 5,
                       'learning_rate': .15, 'residual_loss': loss},
            'features': {'temporal_history': {'time_column': 'period',
                'keys': [['entity', 'kind']], 'smoothing': 5., 'residual_baseline': baseline}}}

def query():
    x, y = data((3,))
    x.loc[x.index[-10:], 'entity'] += 10000
    return x, y

def fit(label, x, y, config, *, validation=True, refit=False, metric='rmse'):
    q, qy = query()
    if config['family'] == 'llm_ensemble':
        x = pack_ensemble_views(x, [x.copy(), x.copy()])
        q = pack_ensemble_views(q, [q.copy(), q.copy()])
    at = time.monotonic()
    r = fit_predict(x, y, q if validation else None, q,
        task_type='regression', metric=metric, n_classes=0,
        candidate=copy.deepcopy(config), seed=20261028, threads=1,
        max_seconds=30., y_valid=qy if validation else None)
    assert r['best_iteration'] > 0 or config['family'] == 'llm_ensemble'
    path = OUT / (label+'.joblib')
    joblib.dump(r['model'], path)
    loaded = joblib.load(path)
    np.testing.assert_array_equal(predict_bundle(loaded, q), r['test_pred'])
    if validation:
        np.testing.assert_array_equal(predict_bundle(loaded, q), r['valid_pred'])
    meta_path = OUT / (label+'.json')
    write(meta_path, {'candidate': config, 'metadata': r['metadata'],
                     'best_iteration': r['best_iteration'], 'train_rows': len(y),
                     'full_refit': refit, 'model_sha256': sha(path),
                     'reload_exact_prediction_match': True,
                     'prediction_sha256': hashlib.sha256(r['test_pred'].tobytes()).hexdigest()})
    member_calls = r['metadata'].get('ensemble', {}).get('actual_full_base_fits', 1)
    if config['family'] == 'llm_ensemble':
        member_calls = len(r['model'].bases)
    FITS.append({'name': label, 'physical_base_fits': member_calls,
                 'full_refit': refit, 'elapsed_seconds': time.monotonic()-at,
                 'metadata': str(meta_path), 'metadata_sha256': sha(meta_path),
                 'model': str(path), 'model_sha256': sha(path)})
    return r

class HistorySupport(unittest.TestCase):
    def test_one_period_squared_matches_raw_fit(self):
        x, y = data()
        r = fit('single_squared', x, y, recipe())
        cfg = recipe(); cfg['features']['temporal_history'].pop('residual_baseline')
        raw = fit('single_raw_equivalent', x, y, cfg)
        self.assertEqual(r['model'].target_baseline, '')
        np.testing.assert_array_equal(r['test_pred'], raw['test_pred'])
        s = r['model'].history_support
        self.assertEqual((s['warm_training_rows'], s['effective_baseline']), (0, 'none'))
        self.assertTrue(s['fallback_applied'])
        # Later known rows DO have nonzero history; it must not become an offset.
        q, _ = query(); encoded = r['model'].supervised_features.transform(q)
        offset = r['model'].supervised_features.prediction_baseline(encoded, 'last_mean')
        self.assertGreater(np.count_nonzero(offset), 0)
        direct = r['model'].estimator.predict(r['model'].features.transform(encoded))
        np.testing.assert_array_equal(r['test_pred'], direct)

    def test_one_period_fair_is_explicit_raw_fair(self):
        x, y = data()
        r = fit('single_fair', x, y, recipe('fair'))
        self.assertEqual(r['model'].estimator.get_params()['objective'], 'fair')
        self.assertAlmostEqual(r['metadata']['fair_c'], max(float(np.median(abs(y-np.median(y)))),1.))
        self.assertEqual(r['metadata']['fair_c_source'], 'training_raw_target_mad')
        self.assertEqual(r['model'].history_support['training_target_scale'], 'original_target')
        self.assertEqual(r['model'].target_baseline, '')
        q, _ = query(); encoded = r['model'].supervised_features.transform(q)
        np.testing.assert_array_equal(r['test_pred'], r['model'].estimator.predict(r['model'].features.transform(encoded)))

    def test_two_periods_keep_supported_fair_residual(self):
        x, y = data((1,2))
        r = fit('two_period_fair', x, y, recipe('fair'))
        self.assertEqual(r['model'].target_baseline, 'last_mean')
        self.assertEqual(r['model'].history_support['warm_training_rows'], 80)
        self.assertEqual(r['metadata']['fair_c_source'], 'training_residual_mad')
        train = r['model'].supervised_features.transform(x)
        residual = y - r['model'].supervised_features.prediction_baseline(train, 'last_mean')
        self.assertAlmostEqual(r['metadata']['fair_c'], max(float(np.median(abs(residual-np.median(residual)))),1.))
        q, _ = query(); encoded = r['model'].supervised_features.transform(q)
        direct = r['model'].estimator.predict(r['model'].features.transform(encoded))
        offset = r['model'].supervised_features.prediction_baseline(encoded, 'last_mean')
        np.testing.assert_array_equal(r['test_pred'], direct+offset)

    def test_full_refit_recomputes_support(self):
        x, y = data()
        old = fit('refit_primary_single', x, y, recipe('fair'))
        x, y = data((1,2))
        cfg = recipe('fair'); cfg['params']['best_iteration'] = old['best_iteration']
        r = fit('refit_expanded_supported', x, y, cfg, validation=False, refit=True)
        self.assertEqual(old['model'].target_baseline, '')
        self.assertEqual(r['model'].target_baseline, 'last_mean')
        self.assertEqual(r['model'].history_support['training_rows'], 160)
        self.assertFalse(r['model'].history_support['fallback_applied'])
        # A refit with no warm rows remains raw rather than inheriting a previous mode.
        x, y = data()
        again = fit('refit_single_fallback', x, y, cfg, validation=False, refit=True)
        self.assertEqual(again['model'].target_baseline, '')

    def test_support_is_first_key_rows_not_period_count(self):
        x, y = data((1,2), disjoint=True)
        cfg = recipe(); cfg['features']['temporal_history']['keys'].append(['cohort','zone'])
        r = fit('disjoint_first_key', x, y, cfg)
        self.assertEqual(r['model'].history_support['training_periods'], 2)
        self.assertEqual(r['model'].history_support['warm_training_rows'], 0)
        self.assertEqual(r['model'].target_baseline, '')
        encoder = r['model'].supervised_features
        encoded = encoder.transform(x)
        self.assertTrue((encoded[encoder.groups_[1].feature_names['count']] > 0).any())

    def test_zero_baseline_values_still_have_warm_support(self):
        x, _ = data((1,2))
        enc = TemporalHistoryEncoder(recipe()['features']['temporal_history'])
        enc.fit_transform(x, np.zeros(len(x)))
        self.assertEqual(enc.training_support_['warm_training_rows'], 80)
        self.assertEqual(enc.training_support_['nonzero_training_baseline_rows'], 0)
        self.assertEqual(enc.training_support_['effective_baseline'], 'last_mean')

    def test_selection_metric_does_not_invent_nonboosting_loss(self):
        x, y = data()
        cfg = recipe(); cfg['family'] = 'histgb'
        cfg['params'] = {'max_iter':16, 'max_leaf_nodes':7, 'min_samples_leaf':5}
        r = fit('histgb_mae_loss_scope', x, y, cfg, metric='mae')
        self.assertEqual(r['model'].estimator.get_params()['loss'], 'squared_error')
        self.assertEqual(r['model'].history_support['effective_loss'], 'family_defined')
        self.assertEqual(r['model'].target_baseline, '')

    def test_nested_members_fit_and_refit_reload(self):
        a, b = recipe('fair'), recipe()
        b['params']['num_leaves'] = 9
        spec = normalize_ensemble_spec({'method':'blend', 'weights':[.6,.4],
            'members':[{'trial_id':'fair_member','recipe':a}, {'trial_id':'squared_member','recipe':b}]}, task_type='regression')
        cfg = {'family':'llm_ensemble','ensemble':spec}
        x, y = data()
        r = fit('nested_single', x, y, cfg)
        self.assertTrue(all(m.target_baseline == '' for m in r['model'].bases))
        x, y = data((1,2))
        r = fit('nested_refit_two_period', x, y, cfg, validation=False, refit=True)
        self.assertTrue(all(m.target_baseline == 'last_mean' for m in r['model'].bases))
        self.assertTrue(all(m.history_support['warm_training_rows'] == 80 for m in r['model'].bases))

    def test_normal_feedback_has_typed_fit_support(self):
        x, y = data()
        r = fit('normal_feedback_fair', x, y, recipe('fair'))
        rec = {'trial_id':'measured_t001', 'status':'ok', 'candidate':recipe('fair'),
               'metadata':r['metadata'], 'score':float(np.sqrt(np.mean((query()[1]-r['valid_pred'])**2)))}
        for narrow in (False, True):
            compact = decision_record(rec, narrow=narrow)
            facts = {v['fact_id']:v['value'] for v in make_observed_facts({'evidence':[compact]})}
            prefix = 'measured_t001:temporal_history.training_support.'
            self.assertEqual(facts[prefix+'warm_training_rows'], 0)
            self.assertIs(facts[prefix+'fallback_applied'], True)
            self.assertEqual(facts[prefix+'requested_baseline'], 'last_mean')
            self.assertEqual(facts[prefix+'effective_baseline'], 'none')
            self.assertEqual(facts[prefix+'effective_loss'], 'fair')
            self.assertEqual(facts[prefix+'training_target_scale'], 'original_target')
            self.assertEqual(facts[prefix+'fair_c_source'], 'training_raw_target_mad')
        self.assertEqual(make_observed_facts({'evidence':[]}), [])
        write(OUT/'normal_feedback.json', {'record':compact,'facts':facts})

    def test_invalid_requested_fair_semantics_rejected(self):
        x, y = data(); q, qy = query()
        for metric, transform, baseline in [('mae','none','last_mean'), ('rmse','log1p','last_mean'), ('rmse','none','')]:
            cfg = recipe('fair', baseline); cfg['target_transform'] = transform
            with self.assertRaisesRegex(ValueError, 'Fair residual loss requires'):
                fit_predict(x,y,q,q,task_type='regression',metric=metric,n_classes=0,
                    candidate=cfg,seed=1,threads=1,max_seconds=10,y_valid=qy)

if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(HistorySupport)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    summary = {'status':'PASS' if result.wasSuccessful() else 'FAIL',
        'candidate_sha256':sha(ARGS.candidate_zip) if ARGS.candidate_zip else None,
        'source_hashes':SOURCE_HASHES, 'source_files_unchanged':SOURCE_HASHES == {p.name:sha(p) for p in sorted(SOURCE.glob('*.py'))},
        'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
        'physical_model_fits':sum(r['physical_base_fits'] for r in FITS),
        'full_refit_calls':sum(r['full_refit'] for r in FITS),
        'full_refit_model_fits':sum(r['physical_base_fits'] for r in FITS if r['full_refit']),
        'live_provider_calls':0, 'network_denied':True, 'original_task_data_read':False,
        'external_labels_read':False, 'prediction_inputs':'synthetic_only',
        'elapsed_seconds':time.monotonic()-START, 'fits':FITS,
        'test_source':str(Path(__file__).resolve()), 'test_source_sha256':sha(__file__),
        'limitations':['No original-task quality evidence','No live-LLM selection qualification',
                        'Generic V37 34-fit/10-refit evidence is not claimed for V38']}
    write(OUT/'summary.json', summary)
    raise SystemExit(0 if result.wasSuccessful() else 1)
