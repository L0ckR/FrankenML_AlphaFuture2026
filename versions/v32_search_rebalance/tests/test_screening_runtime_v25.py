"""Screening integration guards with real split/metric helpers and fake fits."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_config import Config
from frankenml_context import compact_tool_result
from frankenml_research import make_observed_facts, validate_evidence_claims
from frankenml_screening_runtime import HypothesisScreening
from frankenml_evidence_memory import sha256


class ScreeningRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.clock = 0.
        self.calls = []
        rng = np.random.default_rng(15)
        X = pd.DataFrame(rng.normal(size=(1000, 3)), columns=list('abc'))
        y = X.a.to_numpy()
        recipe = {"family": "linear", "params": {"alpha": 1.}}
        parent = {"trial_id": "parent", "candidate": recipe, "status": "ok", "elapsed_seconds": 100.}
        self.e = SimpleNamespace(
            config=Config(seconds=3600, screening=True), directory=Path(self.tmp.name),
            task=SimpleNamespace(X=X, y=y, classes=[], groups=None, task_type="regression", metric="rmse"),
            train_idx=np.arange(800), valid_idx=np.arange(800, 1000)[::-1],
            split_info={"kind": "random"}, records=[parent], successes=["untouched"], research_results=[],
            y_valid=y[np.arange(800, 1000)[::-1]],
            graph=SimpleNamespace(effective_config=lambda r: copy.deepcopy(r), expected_cost=lambda r: 100.),
            remaining=lambda: 3600-self.clock, journal=SimpleNamespace(emit=lambda *a, **k: None))
        self.e.run_trial = self.fit
        self.screen = HypothesisScreening(self.e)

    def tearDown(self):
        self.tmp.cleanup()

    def fit(self, recipe, identifier, cap, *, evaluation):
        self.calls.append((recipe, identifier, cap, copy.deepcopy(evaluation)))
        self.clock += 2.
        self.assertEqual(evaluation['purpose'], 'hypothesis_screening')
        self.assertLess(len(evaluation['train_idx']), len(self.e.train_idx))
        np.testing.assert_array_equal(evaluation['valid_idx'], self.e.valid_idx)
        self.assertTrue(set(evaluation['train_idx']) <= set(self.e.train_idx))
        pred = self.e.y_valid + (5. if recipe.get('origin') == 'llm' else 0.)
        return {'trial_id': identifier, 'status': 'ok', 'training_completed': True,
                'purpose': 'hypothesis_screening', 'actual_training_rows': len(evaluation['train_idx'])}, pred, pred

    def candidate(self, alpha=2.):
        return {"family": "linear", "params": {"alpha": alpha}, "parent_id": "parent", "origin": "llm"}

    def evaluate(self, candidate=None, protected=500.):
        with patch('frankenml_screening_runtime.time.monotonic', side_effect=lambda: self.clock):
            return self.screen.evaluate(candidate or self.candidate(), protected_seconds=protected)

    def test_negative_curve_is_not_primary_or_secondary_evidence(self):
        before = copy.deepcopy(self.e.records)
        r = self.evaluate()
        self.assertEqual(r['action'], 'stop_screening')
        self.assertEqual(r['physical_fit_attempts'], 4)
        self.assertEqual(self.e.records, before)
        self.assertEqual(self.e.successes, ['untouched'])
        self.assertFalse(r['secondary_confirmed'])
        self.assertFalse(r['publication_authorized'])
        self.assertEqual(len(r['observations']), 2)
        self.assertEqual(self.screen.summary()['successful_fits'], 4)
        self.assertEqual(len(self.e.research_results), 1)
        self.assertNotIn('diagnostics', self.e.research_results[0])

    def test_repeated_recipe_gets_full_fidelity_second_chance(self):
        self.evaluate()
        r = self.evaluate()
        self.assertEqual(r['action'], 'promote_full')
        self.assertEqual(r['reason'], 'previously_screened_full_fidelity_second_chance')
        self.assertEqual(r['physical_fit_attempts'], 0)
        self.screen.record_full_result(r['trial_id'], {'trial_id': 't999', 'status': 'ok',
            'training_completed': True, 'actual_training_rows': 800})
        saved = json.loads((self.e.directory/'screening_results.json').read_text())[-1]
        self.assertEqual(saved['full_trial_id'], 't999')
        self.assertEqual(saved['full_training_rows'], 800)

    def test_fourth_hypothesis_protects_full_data_exploration(self):
        self.screen.seen.update({'a', 'b', 'c'})
        r = self.evaluate()
        self.assertEqual(r['reason'], 'protected_full_fidelity_exploration')
        self.assertFalse(self.calls)

    def test_spare_budget_cannot_borrow_reserved_full_cycle(self):
        r = self.evaluate(protected=3590.)
        self.assertEqual(r['action'], 'promote_full')
        self.assertEqual(r['reason'], 'insufficient_spare_screening_budget')
        self.assertFalse(self.calls)

    def test_total_screening_budget_cannot_be_reset_by_next_hypothesis(self):
        self.screen.spent_seconds = self.screen.budget_seconds + 1.
        r = self.evaluate()
        self.assertEqual(r['reason'], 'insufficient_spare_screening_budget')
        self.assertFalse(self.calls)

    def test_cheap_full_fits_skip_screen_overhead(self):
        self.e.records[0]['elapsed_seconds'] = 2.
        r = self.evaluate()
        self.assertEqual(r['reason'], 'measured_full_fit_already_cheap')
        self.assertFalse(self.calls)

    def test_cache_requires_exact_rows_recipe_and_resource_cap(self):
        self.evaluate()
        self.calls.clear()
        r = self.evaluate(self.candidate(3.))
        self.assertEqual(r['physical_fit_attempts'], 2)
        self.assertTrue(all(o['baseline_cached'] for o in r['observations']))
        self.e.records[0]['elapsed_seconds'] = 80.
        r = self.evaluate(self.candidate(4.))
        self.assertEqual(r['physical_fit_attempts'], 4)
        self.assertFalse(any(o['baseline_cached'] for o in r['observations']))

    def test_failed_subset_fit_is_not_a_quality_rejection(self):
        original = self.e.run_trial
        def fail(recipe, identifier, cap, *, evaluation):
            if recipe.get('origin') == 'llm':
                return {'trial_id': identifier, 'status': 'timeout'}, None, None
            return original(recipe, identifier, cap, evaluation=evaluation)
        self.e.run_trial = fail
        r = self.evaluate()
        self.assertEqual(r['action'], 'promote_full')
        self.assertEqual(r['reason'], 'incomplete_pair_promote_uncertain')

    def test_disabled_screening_is_an_exact_no_fit_path(self):
        self.screen.enabled = False
        r = self.evaluate()
        self.assertEqual(r['action'], 'promote_full')
        self.assertFalse(self.calls)
        self.assertFalse(self.screen.results)

    def test_validation_units_preserve_transitive_links_through_excluded_rows(self):
        # Two validation groups are linked through an X-only excluded bridge:
        # its group matches row800, while its exact features match row801.
        # Rebuilding components on validation rows alone would split them.
        from frankenml_validation import _components
        self.e.task.X = pd.concat([self.e.task.X, self.e.task.X.iloc[[801]]], ignore_index=True)
        self.e.task.y = np.r_[self.e.task.y, 0.]
        self.e.task.groups = np.arange(1001)
        self.e.task.groups[1000] = 800
        self.screen._plan()
        self.assertTrue(self.screen.plan['available'])
        a = int(np.flatnonzero(self.e.valid_idx == 800)[0])
        b = int(np.flatnonzero(self.e.valid_idx == 801)[0])
        self.assertEqual(self.screen.rungs[0]['valid_units'][a], self.screen.rungs[0]['valid_units'][b])
        np.testing.assert_array_equal(self.screen.valid_units, self.screen.rungs[0]['valid_units'])
        local_units, _ = _components(self.e.task.X.iloc[self.e.valid_idx],
                                    self.e.task.groups[self.e.valid_idx])
        self.assertNotEqual(local_units[a], local_units[b])
        self.assertFalse(self.calls)

    def test_llm_can_cite_visible_curves_but_not_missing_full_scores(self):
        self.evaluate()
        compact = compact_tool_result(self.e.research_results[-1])
        facts = make_observed_facts({'research_results': [compact]})
        indexed = {r['fact_id']: r['value'] for r in facts}
        self.assertIn('screen_0000:screening.rung.0.utility_gain', indexed)
        self.assertNotIn('screen_0000:score', indexed)
        self.assertFalse(indexed['screen_0000:screening.publication_authorized'])
        self.assertTrue(indexed['screen_0000:screening.full_promotion_required'])
        self.assertLess(len(json.dumps(compact)), 3200)


if __name__ == '__main__':
    unittest.main()
