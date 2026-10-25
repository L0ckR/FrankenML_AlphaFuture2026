"""A screened-out idea still receives feedback and can earn a full-data retry."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'src'), str(Path(__file__).resolve().parent)]
import frankenml_async as module
import test_async_time_budget_v24 as fixtures


class CoordinatorScreeningTests(unittest.TestCase):
    def test_rejection_does_not_consume_full_trial_and_feedback_can_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock = fixtures.Clock()
            e = fixtures.Engine(Path(tmp)/'engine', clock, seconds=150., drafts=[])
            candidate = fixtures.fixture.recipe(43, parent='base')
            evaluated, promoted, feedback_evidence = [], [], []

            def evaluate(value, *, protected_seconds):
                self.assertGreater(e.remaining(), protected_seconds)
                evaluated.append(value)
                clock.advance(1.)
                if len(evaluated) == 1:
                    self.assertNotIn(e.graph.semantic_fingerprint(value), e.graph._semantic_seen)
                    e.research_results.append({'trial_id': 'screen_0000', 'tool': 'screen_hypothesis',
                        'status': 'ok', 'screening': {'decision': 'stop_screening'}})
                    return {'trial_id': 'screen_0000', 'action': 'stop_screening'}
                return {'trial_id': 'screen_0001', 'action': 'promote_full'}

            e.screening = SimpleNamespace(evaluate=evaluate, context=lambda: {'enabled': True},
                record_full_result=lambda identifier, record: promoted.append((identifier, record)))

            def propose(call, args, context):
                if call == 2:
                    feedback_evidence.extend(context['context']['research_results'])
                    self.assertEqual(len(e.records), 1)
                    self.assertEqual(e.secondary_fits_attempted, 0)
                return [candidate] if call <= 2 else []

            e.planner.response_factory = propose
            with patch.object(module.time, 'sleep', side_effect=clock.advance):
                e.async_search.run()
            self.assertEqual(len(evaluated), 2)
            self.assertEqual(len(e.records), 2)
            self.assertEqual(e.secondary_fits_attempted, 4)
            self.assertTrue(feedback_evidence)
            self.assertEqual(promoted[0][0], 'screen_0001')
            self.assertEqual(promoted[0][1]['trial_id'], e.records[-1]['trial_id'])
            self.assertIn(e.graph.semantic_fingerprint(candidate), e.graph._semantic_seen)
            self.assertTrue(all(v == 0 for v in e.async_search._held().values()))
            self.assertGreaterEqual(e.async_search.completed_feedback, 2)


if __name__ == '__main__':
    unittest.main()
