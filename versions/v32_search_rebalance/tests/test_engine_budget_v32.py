"""Engine/search integration at actual admission boundaries; no API/model fits."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'tests')]
import test_controller_v29 as fixtures
from frankenml_secondary_budget import plan_secondary_fits, remember_secondary_fit

CODE = "def transform(X):\n    return X.assign(square=X['feature']**2)\n"


class EngineAdmissionBudgetTests(unittest.TestCase):
    def engine(self, directory):
        e, folds, metadata = fixtures.ControllerContracts().engine(directory)
        self.assertEqual(e.config.trial_seconds, 720)
        e.max_secondary_fits = 40
        e._admission_anchor_id = 'base'
        e._search_phase_accounting = {'seconds': {'primary_fit': 100., 'secondary_validation': 0.}}
        return e, folds, metadata

    @staticmethod
    def fit(candidate, trial_id, allowance, *, evaluation):
        return {'trial_id': trial_id, 'candidate': copy.deepcopy(candidate), 'status': 'ok',
            'score': 1. if candidate.get('parent_id') else 2.,
            'training_completed': True,
            'metadata': {'cooperative_deadline_reached': False}}, None, None

    @staticmethod
    def add_success(e, trial_id, *, score, elapsed=1., leaves=9):
        record = copy.deepcopy(e.records[1])
        record.update(trial_id=trial_id, score=score, utility=-score, elapsed_seconds=elapsed)
        record['candidate']['params']['num_leaves'] = leaves
        e.records.append(record)
        e.successes.append((record, e.y_valid + score, np.full(2, score)))
        e.graph.observe(record)
        return record

    def test_reserve_edge_is_reachable_before_affordability_falls_off(self):
        with tempfile.TemporaryDirectory() as directory:
            e, _, _ = self.engine(directory)
            base = e.reserve() + e._review_wall_reserve()
            plan = e._recipe_check_budget(e.records[1])
            needed = plan['dispatch_seconds'] + max(5., .1 * plan['estimated_seconds'])
            # At +16 and +15 bookkeeping seconds the complete action is still
            # dispatchable AND the controller reaches its force-validation edge.
            for margin in (16., 15., 14.):
                with self.subTest(margin=margin):
                    e.remaining = lambda margin=margin: base + needed + margin
                    reserve = e._search_reserve()
                    if margin >= 15:
                        self.assertAlmostEqual(reserve, base + needed + 15.)
                        self.assertLessEqual(e.remaining(), reserve + 8.)
                        self.assertIsNotNone(e._next_admission_budget)
                    else:
                        self.assertEqual(reserve, base)
                        self.assertIsNone(e._next_admission_budget)

    def test_strongest_attainable_contender_accounts_for_cached_anchor(self):
        with tempfile.TemporaryDirectory() as directory:
            e, folds, _ = self.engine(directory)
            slow = self.add_success(e, 'slow_strongest', score=.01, elapsed=1000., leaves=63)
            # Cache precisely the two successful anchor fits, preserving source
            # identity. No arbitrary numeric reduction of the reservation.
            initial = plan_secondary_fits(e, e.records[1], e.records[0], folds)
            for entry in initial['entries']:
                if entry['side'] == 'baseline':
                    remember_secondary_fit(e, entry, {'trial_id': 'anchor_' + entry['fold']['fold_id'],
                        'status': 'ok', 'score': 2., 'metadata': {'cooperative_deadline_reached': False}})
            e.remaining = lambda: 1200.
            expensive = e._recipe_check_budget(slow)
            cheap = e._recipe_check_budget(e.records[1])
            self.assertGreater(expensive['dispatch_seconds'], 1200. - e.reserve())
            self.assertEqual(cheap['required_new_fits'], 2)
            self.assertEqual(cheap['cached_fits'], 2)
            self.assertEqual(cheap['estimated_seconds'], 20.)
            reserve = e._search_reserve()
            self.assertEqual(e._next_admission_budget['trial_id'], 'child')
            self.assertLess(reserve, e.remaining())

    def test_dominated_initial_singletons_defer_admission_but_can_be_explored(self):
        with tempfile.TemporaryDirectory() as directory:
            e, _, _ = self.engine(directory)
            self.assertEqual([r['trial_id'] for r in e._pending_final_recipe_checks()], ['child'])
            e.records[1].update(score=2.5, utility=-2.5)
            self.assertEqual(e._pending_final_recipe_checks(), [])
            e._refresh_expansion_gate()
            self.assertTrue(e.graph._expansion_receipt(e.records[1])['allowed'])
            self.assertTrue(e.graph._expansion_receipt(e.records[2])['allowed'])
            with patch.object(e, 'run_trial') as worker:
                self.assertFalse(e._automatic_recipe_checks(final=True))
            worker.assert_not_called()

    def test_valid_unconfirmed_primary_can_explore_but_cannot_publish(self):
        with tempfile.TemporaryDirectory() as directory:
            e, _, _ = self.engine(directory)
            e._refresh_expansion_gate()
            self.assertTrue(e.graph._expansion_receipt(e.records[1])['allowed'])
            self.assertNotIn(1, e._selection_pools()[1])
            with patch('frankenml_engine.supervised_confirmation_decision') as confirmation:
                selected = e.select(final=True)
            confirmation.assert_not_called()
            self.assertEqual([m['trial_id'] for m in selected['members']], ['base'])

    def test_explicit_invalid_execution_is_neither_explored_nor_publishable(self):
        with tempfile.TemporaryDirectory() as directory:
            e, _, _ = self.engine(directory)
            e.records[1]['validity'] = {'valid': False}
            e._refresh_expansion_gate()
            self.assertFalse(e.graph._expansion_receipt(e.records[1])['allowed'])
            self.assertNotIn(1, e._selection_pools()[1])

    def test_failed_anchor_pair_skips_automatic_code_ablation(self):
        with tempfile.TemporaryDirectory() as directory:
            e, folds, metadata = self.engine(directory)
            e.records[1]['candidate']['feature_code'] = CODE
            e.remaining = lambda: 3600.
            def worse(candidate, trial_id, allowance, *, evaluation):
                row, valid, test = self.fit(candidate, trial_id, allowance, evaluation=evaluation)
                row['score'] = 3. if candidate.get('feature_code') else 2.
                return row, valid, test
            with patch('frankenml_engine.secondary_splits', return_value=(folds, metadata)), \
                    patch.object(e, 'run_trial', side_effect=worse) as worker:
                self.assertTrue(e._automatic_recipe_checks(final=True))
            self.assertEqual(worker.call_count, 4)
            self.assertEqual([r['tool'] for r in e.research_results], ['validate_recipe_pair'])
            self.assertNotIn(1, e._selection_pools()[1])

    def test_delayed_midsearch_checks_are_forced_at_reserve_edge(self):
        with tempfile.TemporaryDirectory() as directory:
            e, folds, metadata = self.engine(directory)
            e._search_phase_accounting['seconds']['secondary_validation'] = 900.
            e.remaining = lambda: 3600.
            # Only three primary attempts and the exploratory phase budget is
            # spent: defer now, but do not strand the best contender at the end.
            with patch.object(e, 'run_trial') as worker:
                self.assertFalse(e._automatic_recipe_checks(final=False))
            worker.assert_not_called()
            plan = e._recipe_check_budget(e.records[1])
            needed = plan['dispatch_seconds'] + max(5., .1 * plan['estimated_seconds'])
            e.remaining = lambda: e.reserve() + e._review_wall_reserve() + needed + 16.
            with patch('frankenml_engine.secondary_splits', return_value=(folds, metadata)), \
                    patch.object(e, 'run_trial', side_effect=self.fit) as worker:
                self.assertTrue(e._automatic_recipe_checks(final=False))
            self.assertEqual(worker.call_count, 4)
            self.assertIn(1, e._selection_pools()[1])

    def test_unavailable_decision_state_does_not_crash_or_authorize(self):
        with tempfile.TemporaryDirectory() as directory:
            e, folds, metadata = self.engine(directory)
            e.remaining = lambda: 3600.
            # Exact-evidence construction can fail closed on malformed input;
            # final checking must preserve that outcome rather than crash.
            with patch.object(e, '_cached_decision_state', return_value=None), \
                    patch('frankenml_engine.secondary_splits', return_value=(folds, metadata)), \
                    patch.object(e, 'run_trial', side_effect=self.fit):
                self.assertTrue(e._automatic_recipe_checks(final=True))
                self.assertEqual(e._selection_pools()[1], set())

    def test_unaffordable_final_action_does_not_loop_or_partially_train(self):
        with tempfile.TemporaryDirectory() as directory:
            e, folds, metadata = self.engine(directory)
            e.remaining = lambda: 100.
            with patch('frankenml_engine.secondary_splits', return_value=(folds, metadata)), \
                    patch.object(e, 'run_trial') as worker:
                self.assertTrue(e._automatic_recipe_checks(final=True))
                self.assertFalse(e._automatic_recipe_checks(final=True))
            worker.assert_not_called()
            self.assertEqual(len(e.research_results), 1)
            self.assertEqual(e.research_results[0]['status'], 'unavailable')
            self.assertEqual(e._selection_pools()[1], {0})


if __name__ == '__main__':
    unittest.main()
