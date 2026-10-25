"""Real constructor/research/selection contracts with synthetic, mocked fit evidence.

No estimator, provider, external task or holdout file is used. A mocked worker
supplies its outcome; split construction, paired records and selection are real.
"""
from __future__ import annotations

import copy
import hashlib
from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'tests')]
import test_confirmation_engine_v20 as fixture
import test_engine_temporal_v26 as temporal_fixture
from frankenml_config import Config
from frankenml_data import _build_profile, _metadata, make_split
from frankenml_engine import Engine
from frankenml_llm import compact_profile


def task_with_periods(directory, periods=4):
    task = fixture.synthetic_task(Path(directory))
    task.X['period'] = np.arange(len(task.X)) * periods // len(task.X) + 1
    task.X_test['period'] = periods + 1
    task.train['period'] = task.X['period']
    task.test['period'] = periods + 1
    task.dictionary = pd.concat([task.dictionary, pd.DataFrame([
        {'feature': 'period', 'role': 'time', 'dtype': 'numeric'}])], ignore_index=True)
    task.profile = _build_profile(task, _metadata(task.dictionary))
    return task


def construct(task, *, split=make_split):
    writes = []
    with patch('frankenml_engine.Config.from_env', return_value=Config(
            seconds=3600, threads=1, memory_mb=8192, llm=True, refit=False, seed=20261028)), \
            patch('frankenml_engine.load_task', return_value=task), \
            patch('frankenml_engine.Planner', fixture._QuietPlanner), \
            patch('frankenml_engine.Journal', return_value=Mock()), \
            patch('frankenml_engine.make_split', side_effect=split), \
            patch.object(Engine, '_write', side_effect=lambda p, source, *a, **k: writes.append((p.copy(), source))):
        engine = Engine(task.task_path, time.monotonic())
    engine.test_initial_writes = writes
    return engine


def populate(engine, *, code=False):
    temporal_fixture.populate(engine, code=code)
    # These are measured-primary metadata contracts, not evidence from fits in
    # this test. The simulated outcome is supplied explicitly and transparently.
    for record in engine.records:
        record.update(worker_started=True, training_completed=True, purpose='primary_search')


class SequentialReserveIntegrationTests(unittest.TestCase):
    def test_four_periods_preserve_original_fit_and_valid_with_llm_enabled(self):
        with tempfile.TemporaryDirectory() as directory:
            task = task_with_periods(directory)
            train, valid, info = make_split(copy.deepcopy(task), seed=20261028)
            engine = construct(task)
            np.testing.assert_array_equal(engine.train_idx, train)
            np.testing.assert_array_equal(engine.valid_idx, valid)
            self.assertEqual(engine.split_hash, hashlib.sha256(
                np.asarray(train, dtype=np.int64).tobytes() + np.asarray(valid, dtype=np.int64).tobytes()).hexdigest())
            self.assertEqual(engine.split_info['split_hash'], info['split_hash'])
            self.assertEqual(set(task.X.period.iloc[engine.train_idx]), {1, 2, 3})
            self.assertEqual(set(task.X.period.iloc[engine.valid_idx]), {4})
            self.assertEqual(len(engine.confirmation_idx), 0)
            self.assertTrue(engine.config.llm)
            self.assertTrue(engine.planner.enabled)
            reserve = engine.split_info['confirmation']
            self.assertFalse(reserve['enabled'])
            self.assertEqual(reserve['reason'], 'insufficient_training_period_retention')
            self.assertEqual(reserve['selection_evidence'], 'adaptive_development_only_no_independent_confirmation')
            self.assertFalse(reserve['retention_policy']['reserved_labels_used'])
            self.assertFalse(reserve['retention_policy']['model_scores_used'])
            self.assertEqual(engine.task.profile['target_summary']['scope'], 'search_training_only')

    def test_adequate_iid_and_temporal_reserves_remain_target_isolated(self):
        for temporal in (False, True):
            with self.subTest(temporal=temporal), tempfile.TemporaryDirectory() as directory:
                task = (fixture.synthetic_task(Path(directory), temporal=True) if temporal
                        else fixture.synthetic_task(Path(directory), 'classification'))
                first = construct(copy.deepcopy(task))
                self.assertGreater(len(first.confirmation_idx), 0)
                self.assertTrue(first.split_info['confirmation']['retention_policy']['use_reserve'])
                changed = copy.deepcopy(task)
                changed.y[first.confirmation_idx] = (1_000_000. if temporal else
                    (changed.y[first.confirmation_idx] + 1) % 3)
                changed.train['target'] = changed.y
                changed.profile = _build_profile(changed, _metadata(changed.dictionary))
                second = construct(changed)
                for field in ('train_idx', 'valid_idx', 'confirmation_idx'):
                    np.testing.assert_array_equal(getattr(first, field), getattr(second, field))
                self.assertEqual(first.split_info, second.split_info)
                self.assertEqual(compact_profile(first.task.profile), compact_profile(second.task.profile))
                self.assertEqual(first.planner.task, second.planner.task)
                np.testing.assert_array_equal(first.test_initial_writes[0][0], second.test_initial_writes[0][0])
                if temporal:
                    values = task.X.when
                    self.assertLess(values.iloc[first.train_idx].max(), values.iloc[first.valid_idx].min())
                    self.assertLess(values.iloc[first.valid_idx].max(), values.iloc[first.confirmation_idx].min())

    def test_infeasible_prospective_split_preserves_exact_original_without_disabling_llm(self):
        with tempfile.TemporaryDirectory() as directory:
            task = fixture.synthetic_task(Path(directory))
            original_train, original_valid, _ = make_split(copy.deepcopy(task), seed=20261028)
            calls = []
            def split(view, **kwargs):
                calls.append(len(view.X))
                if len(calls) == 2:
                    raise ValueError('synthetic infeasible prospective split')
                return make_split(view, **kwargs)
            engine = construct(task, split=split)
            self.assertEqual(len(calls), 2, 'No retry or alternate seed is permitted')
            np.testing.assert_array_equal(engine.train_idx, original_train)
            np.testing.assert_array_equal(engine.valid_idx, original_valid)
            self.assertEqual(len(engine.confirmation_idx), 0)
            self.assertTrue(engine.config.llm)
            self.assertTrue(engine.planner.enabled)
            self.assertEqual(engine.split_info['confirmation']['reason'], 'infeasible_prospective_development_split')

    def test_two_actual_earlier_pairs_authorize_adaptive_selection_and_one_lock_only(self):
        for code in (False, True):
            with self.subTest(code=code), tempfile.TemporaryDirectory() as directory:
                engine = construct(task_with_periods(directory))
                populate(engine, code=code)
                calls = temporal_fixture.measure(engine, code=code)
                self.assertEqual(len(calls), 4, 'Two windows each compare candidate and baseline')
                self.assertEqual(engine.secondary_fits_attempted, 4)
                self.assertEqual(len(engine.records), 2, 'Secondary fits never become primary recipes')
                for fold in calls:
                    fit, valid = fold['train_idx'], fold['valid_idx']
                    self.assertTrue(np.isin(fit, engine.train_idx).all())
                    self.assertTrue(np.isin(valid, engine.train_idx).all())
                    self.assertFalse(np.intersect1d(valid, engine.valid_idx).size)
                    self.assertLess(engine.task.X.period.iloc[fit].max(), engine.task.X.period.iloc[valid].min())
                with patch('frankenml_engine.supervised_confirmation_decision') as confirmation:
                    selected = engine.select(final=True)
                    again = engine.select(final=True)
                self.assertFalse(confirmation.called)
                decision = selected['selection_guard']['decision']
                self.assertTrue(decision['accepted'], decision)
                self.assertEqual(decision['kind'], 'adaptive_validated_primary_selection')
                self.assertFalse(decision['independent_confirmation'])
                self.assertFalse(decision['bootstrap_performed'])
                self.assertIsNone(decision['utility_delta_interval'])
                self.assertEqual(decision['checked_recipes'][0]['earlier_rolling_evidence'][0]['actual_windows'], 2)
                self.assertEqual([m['trial_id'] for m in selected['members']], ['child'])
                self.assertEqual(selected['members'], again['members'])
                self.assertEqual(selected['selection_guard'], again['selection_guard'])
                np.testing.assert_array_equal(selected['weights'], again['weights'])
                self.assertTrue(engine._supervised_confirmation_consumed)
                with self.assertRaises(RuntimeError):
                    engine._ask(idle=True)
                with self.assertRaises(RuntimeError):
                    engine._research_action({'tool': 'inspect_trial', 'trial_id': 'child'})

    def test_one_earlier_window_is_not_presented_as_sufficient_adaptive_confirmation(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = construct(task_with_periods(directory, periods=3))
            populate(engine)
            calls = temporal_fixture.measure(engine)
            self.assertEqual(len(calls), 2)
            self.assertEqual(len(engine.confirmation_idx), 0)
            with patch('frankenml_engine.supervised_confirmation_decision') as confirmation:
                selected = engine.select(final=True)
            self.assertFalse(confirmation.called)
            self.assertEqual([m['trial_id'] for m in selected['members']], ['base'])
            decision = selected['selection_guard']['decision']
            self.assertFalse(decision['accepted'])
            self.assertEqual(decision['reason'], 'at_least_two_verified_earlier_rolling_windows_required')

    def test_primary_gain_cannot_override_negative_or_different_rolling_evidence(self):
        for change in ('negative', 'wrong_hash', 'no_ablation'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                engine = construct(task_with_periods(directory))
                populate(engine, code=True)
                temporal_fixture.measure(engine, code=(change != 'no_ablation'), negative=(change == 'negative'))
                if change == 'wrong_hash':
                    temporal_fixture.replace_fold_hashes(engine.research_results[0])
                with patch('frankenml_engine.supervised_confirmation_decision') as confirmation:
                    selected = engine.select(final=True)
                self.assertFalse(confirmation.called)
                self.assertFalse(selected['selection_guard']['decision']['accepted'])
                self.assertEqual([m['trial_id'] for m in selected['members']], ['base'])


if __name__ == '__main__':
    unittest.main()
