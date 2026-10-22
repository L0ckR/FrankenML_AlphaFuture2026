"""Independent lazy-memory contracts: synthetic evidence and mocked HTTP only."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'src'), str(Path(__file__).resolve().parent)]
from frankenml_context import bound_payload
import frankenml_evidence_memory as memory_module
from frankenml_evidence_memory import research_memory, research_memory_archive, sha256
from frankenml_research import make_observed_facts
from test_decisions_v20 import records, paired
from test_decision_context_v20 import environment, fixture, planner, review_reply
from test_evidence_wire_v19 import sdk_response


def size(value):
    return len(json.dumps(value, ensure_ascii=False, allow_nan=False))


class MemoryContractsTests(unittest.TestCase):
    def test_memory_factory_is_lazy_without_actual_pressure(self):
        calls = []
        def optional_view():
            calls.append(True)
            raise AssertionError('Unused fallback must not run')
        payload = {'task': {'task_type': 'regression', 'metric': 'rmse'},
                   'research_memory': research_memory(records(), [], limit=4000)}
        expected = copy.deepcopy(payload['research_memory'])
        result = bound_payload(payload, 18000, make_observed_facts, memory_fallback=optional_view)
        self.assertEqual(calls, [])
        self.assertEqual(result['research_memory'], expected)
        self.assertLessEqual(size(result), 18000)

    def test_memory_factory_runs_once_under_pressure_and_keeps_archive_binding(self):
        history, results = fixture(pressure=True)
        broad = research_memory(history, results, ['child'], limit=4000)
        narrow = research_memory(history, results, ['child'], limit=1600)
        broad.update(archive_file='synthetic_archive.json', archive_persisted=True)
        original = copy.deepcopy((history, results, broad, narrow))
        calls = []
        def optional_view():
            calls.append(True)
            return narrow
        result = bound_payload({'research_memory': broad}, 3000, make_observed_facts,
                               memory_fallback=optional_view)
        self.assertEqual(len(calls), 1)
        memory = result['research_memory']
        self.assertEqual(memory['archive_file'], 'synthetic_archive.json')
        self.assertTrue(memory['archive_persisted'])
        self.assertEqual(memory['archive_sha256'], sha256(research_memory_archive(history, results)))
        self.assertEqual(memory['adverse_comparisons_total'], 20)
        self.assertEqual(memory['adverse_comparisons_visible'] + memory['omitted_adverse']['count'], 20)
        self.assertEqual(memory['negative_secondary_comparisons'][0]['acceptance']['evaluation'], 'failed')
        self.assertEqual((history, results, broad, narrow), original)
        memory['negative_secondary_comparisons'][0]['acceptance']['evaluation'] = 'synthetic mutation'
        self.assertEqual(narrow, original[-1])

    def test_unused_secondary_view_is_not_constructed_in_planner_or_final_review(self):
        history, results = records(), [paired(gains=(-.1, .2))]
        for role in ('planner', 'review'):
            with self.subTest(role=role), tempfile.TemporaryDirectory() as directory, \
                    patch.dict(os.environ, environment(18000), clear=True):
                p = planner(directory)
                captured = []
                with patch.object(memory_module, 'research_memory', wraps=research_memory) as views:
                    if role == 'planner':
                        payload = p._compact_payload({}, history, history[:2], 30., {'research_results': results})
                        with patch.object(p, '_sdk_chat', new=AsyncMock(return_value=sdk_response('{"candidates":[]}'))) as sdk:
                            p._chat('planner', payload, remaining_seconds=30.)
                        captured.append(json.loads(sdk.call_args.args[0]['messages'][-1]['content']))
                    else:
                        with patch.object(p, '_sdk_chat', side_effect=review_reply(captured)):
                            outcome = p.review({}, history, history[:2], 30., results)
                        self.assertEqual(outcome['status'], 'accepted')
                # A comfortably fitting main view is the only requested view.
                self.assertEqual([call.kwargs['limit'] for call in views.call_args_list], [4000])
                self.assertLessEqual(size(captured[0]), 18000)
                memory = captured[0]['research_memory']
                self.assertEqual(memory['adverse_comparisons_total'], 1)
                self.assertEqual(memory['negative_secondary_comparisons'][0]['acceptance']['evaluation'], 'not_structured')

    def test_source_serialization_errors_are_not_relabelled_capacity_omissions(self):
        for bad, expected_error in ((float('nan'), ValueError), (object(), TypeError)):
            with self.subTest(error=expected_error.__name__), tempfile.TemporaryDirectory() as directory, \
                    patch.dict(os.environ, environment(18000), clear=True):
                history = records()
                history[1]['diagnostics'] = {'source_producer_value': bad}
                p = planner(directory)
                with patch.object(p, '_sdk_chat', new=AsyncMock()) as sdk:
                    with self.assertRaises(expected_error):
                        p._compact_payload({}, history, history[:2], 30., {'research_results': []})
                sdk.assert_not_called()
                self.assertEqual(p.calls, 0)
                self.assertFalse(list(Path(directory).glob('research_memory_*.json')))

    def test_fallback_producer_error_propagates_instead_of_silently_erasing_memory(self):
        calls = []
        def malformed_producer():
            calls.append(True)
            raise ValueError('Malformed evidence from producer, unrelated to capacity')
        history, results = fixture(pressure=True)
        broad = research_memory(history, results, ['child'], limit=4000)
        with self.assertRaisesRegex(ValueError, 'Malformed evidence from producer'):
            bound_payload({'research_memory': broad}, 3000, make_observed_facts,
                          memory_fallback=malformed_producer)
        self.assertEqual(calls, [True])

    def test_toolkit_off_does_not_build_either_memory_view(self):
        history, results = records(), [paired(gains=(-.1, .2))]
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, environment(18000, False), clear=True):
            p = planner(directory)
            captured = []
            with patch.object(memory_module, 'research_memory', side_effect=AssertionError('Toolkit-off memory call')) as views, \
                    patch.object(memory_module, 'research_memory_archive', side_effect=AssertionError('Toolkit-off archive call')) as archives, \
                    patch.object(p, '_sdk_chat', side_effect=review_reply(captured)):
                outcome = p.review({}, history, history[:2], 30., results)
            views.assert_not_called()
            archives.assert_not_called()
        self.assertEqual(outcome['status'], 'accepted')
        self.assertNotIn('research_memory', captured[0])


if __name__ == '__main__':
    unittest.main()
