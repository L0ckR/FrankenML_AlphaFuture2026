"""Reproduce measured duplicate secondary work without model/API fits."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'tests')]
import test_research_tools_v16 as fixtures
from frankenml_secondary_budget import plan_secondary_fits

CODE = "def transform(X):\n    return X.assign(square=X['x']**2)\n"


class CanonicalSecondaryCacheTests(unittest.TestCase):
    def engine(self, directory):
        e = fixtures.EngineResearchTests().engine(directory)
        e.config.trial_seconds = 30
        e.max_secondary_fits = 40
        e.remaining.return_value = 3600.
        e.records[0]['elapsed_seconds'] = 340.123
        e.records[1]['elapsed_seconds'] = 170.992
        e.records[2]['elapsed_seconds'] = 96.001
        return e

    @staticmethod
    def fit(candidate, trial_id, allowance, *, evaluation):
        return {'trial_id': trial_id, 'status': 'ok', 'candidate': copy.deepcopy(candidate),
                'score': 1.2 if candidate.get('feature_code') else 1.,
                'metadata': {'cooperative_deadline_reached': False},
                'elapsed_seconds': 2.}, None, None

    def pair(self, e, candidate, baseline='t2'):
        return e._research_action({'tool': 'validate_recipe_pair', 'trial_id': candidate,
                                   'baseline_trial_id': baseline}, automatic=True)

    def test_classification_pattern_sixteen_physical_fits_becomes_eight_exact_fits(self):
        with tempfile.TemporaryDirectory() as directory:
            e = self.engine(directory)
            coded = copy.deepcopy(e.records[2]); coded['trial_id'] = 't3'
            coded['candidate']['feature_code'] = CODE
            coded['elapsed_seconds'] = 140.555
            e.records.append(coded)
            with patch.object(e, 'run_trial', side_effect=self.fit) as worker:
                self.pair(e, 't0')
                self.pair(e, 't1')
                self.pair(e, 't3')
                e._research_action({'tool': 'ablate_feature_code', 'trial_id': 't3'}, automatic=True)
            self.assertEqual(worker.call_count, 8)
            self.assertEqual([r['actual_model_fits'] for r in e.research_results], [4, 2, 2, 0])
            self.assertEqual([r['reused_model_fits'] for r in e.research_results], [0, 2, 2, 4])
            self.assertEqual({call.args[2] for call in worker.call_args_list}, {30.})
            final = e.research_results[-1]
            self.assertEqual(final['status'], 'ok')
            self.assertFalse(final['new_training_performed'])
            source = e.research_results[-2]['evaluations']['candidate']
            self.assertEqual([r['fit_trial_id'] for r in final['evaluations']['candidate']],
                             [r['fit_trial_id'] for r in source])
            self.assertTrue(all(r['source_record_sha256'] for rows in final['evaluations'].values() for r in rows))

    def test_complete_action_is_preflighted_before_first_fit(self):
        with tempfile.TemporaryDirectory() as directory:
            e = self.engine(directory)
            e.remaining.return_value = 40.
            with patch.object(e, 'run_trial') as worker:
                self.pair(e, 't0')
            worker.assert_not_called()
            self.assertEqual(e.research_results[-1]['status'], 'unavailable')
            self.assertIn('complete canonical', e.research_results[-1]['reason'])

    def test_fit_slots_preflight_prevents_half_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            e = self.engine(directory); e.max_secondary_fits = 3
            with patch.object(e, 'run_trial') as worker:
                self.pair(e, 't0')
            worker.assert_not_called()
            self.assertIn('fit slots', e.research_results[-1]['reason'])

    def test_failure_is_terminal_across_different_actions(self):
        with tempfile.TemporaryDirectory() as directory:
            e = self.engine(directory)
            def failed(candidate, trial_id, allowance, *, evaluation):
                return {'trial_id': trial_id, 'status': 'timeout', 'score': None}, None, None
            with patch.object(e, 'run_trial', side_effect=failed) as worker:
                self.pair(e, 't0')
                self.pair(e, 't1')
            self.assertEqual(worker.call_count, 4)
            self.assertEqual(e.research_results[-1]['status'], 'unavailable')
            self.assertIn('no automatic retry', e.research_results[-1]['reason'])

    def test_cooperative_or_neural_deadline_output_is_not_reused_or_admitted(self):
        for metadata in ({'cooperative_deadline_reached': True},
                         {'cooperative_deadline_reached': False, 'tabm': {'stop_reason': 'deadline'}}):
            with self.subTest(metadata=metadata), tempfile.TemporaryDirectory() as directory:
                e = self.engine(directory)
                def limited(candidate, trial_id, allowance, *, evaluation):
                    row, a, b = self.fit(candidate, trial_id, allowance, evaluation=evaluation)
                    row['metadata'] = metadata
                    return row, a, b
                with patch.object(e, 'run_trial', side_effect=limited) as worker:
                    self.pair(e, 't0'); self.pair(e, 't1')
                self.assertEqual(worker.call_count, 4)
                self.assertFalse(getattr(e, 'research_fit_cache', {}))
                self.assertEqual(e.research_results[0]['status'], 'unavailable')
                self.assertTrue(all(r['status'] == 'capacity_limited'
                    for rows in e.research_results[0]['evaluations'].values() for r in rows))

    def test_configured_resource_or_cap_change_does_not_reuse(self):
        for field, value in [('trial_seconds', 25), ('threads', 2), ('memory_mb', 3072), ('seed', 8)]:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                e = self.engine(directory)
                with patch.object(e, 'run_trial', side_effect=self.fit) as worker:
                    self.pair(e, 't0')
                    setattr(e.config, field, value)
                    self.pair(e, 't1')
                self.assertEqual(worker.call_count, 8)

    def test_cache_identity_and_source_record_are_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            e = self.engine(directory)
            with patch.object(e, 'run_trial', side_effect=self.fit) as worker:
                self.pair(e, 't0')
                for item in e.research_fit_cache.values():
                    item['score'] += .1
                self.pair(e, 't1')
            self.assertEqual(worker.call_count, 4)
            self.assertEqual(e.research_results[-1]['status'], 'unavailable')
            self.assertGreater(e.research_results[-1]['blocked_terminal_fits'], 0)

    def test_reservation_counts_only_uncached_physical_fits(self):
        with tempfile.TemporaryDirectory() as directory:
            e = self.engine(directory)
            with patch.object(e, 'run_trial', side_effect=self.fit):
                self.pair(e, 't0')
            folds, _ = e._secondary_plan()
            plan = plan_secondary_fits(e, e.records[1], e.records[2], folds)
            self.assertEqual(plan['required_new_fits'], 2)
            self.assertEqual(plan['cached_fits'], 2)
            self.assertEqual(plan['required_seconds'], 60.)
            self.assertEqual(plan['hard_next_cap'], 30.)


if __name__ == '__main__':
    unittest.main()
