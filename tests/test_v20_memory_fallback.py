"""Model-free regression contracts for optional, capacity-aware evidence memory."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from frankenml_context import bound_payload
from frankenml_evidence_memory import (MemoryCapacityError, compact_research_memory,
    inspect_generated_code, research_memory, research_memory_archive, sha256)
from frankenml_llm import Planner
from frankenml_research import make_observed_facts


def fixture():
    parent_id = 'parent_' + 'p' * 30
    child_id = 'child_' + 'c' * 30
    code = 'def transform(X):\n    # ' + 'bounded example ' * 45 + '\n    return X.copy()\n'
    parent = {'trial_id': parent_id, 'origin': 'builtin', 'status': 'ok', 'score': .9027429378820302,
        'utility': .9027429378820302, 'split_hash': 'fixed-development-split',
        'candidate': {'family': 'lightgbm', 'params': {'num_leaves': 31}, 'features': {}},
        'diagnostics': {'metric': 'macro_f1'}}
    child = copy.deepcopy(parent)
    child.update(trial_id=child_id, origin='llm', score=.9008165225744477, utility=.9008165225744477)
    child['candidate'].update(parent_id=parent_id, feature_code=code,
        feature_code_sha256=hashlib.sha256(code.encode()).hexdigest())
    research = {'trial_id': 'research_000', 'tool': 'ablate_feature_code', 'status': 'ok',
        'baseline_record_id': 'research_000_without_code_' + 'b' * 30,
        'baseline_source_kind': 'generated_code_removed_from_locked_candidate',
        'action': {'trial_id': child_id, 'acceptance_criterion': {'minimum_utility_gain': 0., 'require_all_folds': True}},
        'diagnostics': {'validation_audit': {'available': True, 'paired_folds': 2,
            'missing_or_failed_folds': 0, 'stability': 'mixed',
            'min_utility_gain': -.006982676441368185, 'mean_utility_gain': -.0034913382206840926,
            'folds': [{'fold_id': 'fold_a', 'utility_gain': -.006982676441368185,
                       'candidate_status': 'ok', 'parent_status': 'ok'},
                      {'fold_id': 'fold_b', 'utility_gain': 0., 'candidate_status': 'ok', 'parent_status': 'ok'}]}}}
    inspected = {'trial_id': 'inspect_latest', 'tool': 'inspect_trial', 'status': 'ok',
        'retrieved_trial_id': child_id, 'experiment': copy.deepcopy(child),
        'generated_code': inspect_generated_code(child, chars=900)}
    return [parent, child], [research, inspected]


def response(value):
    return {'choices': [{'message': {'content': json.dumps(value)}, 'finish_reason': 'stop'}],
        'usage': {'prompt_tokens': 10, 'completion_tokens': 10}, 'model': 'synthetic'}


class MemoryFallbackTests(unittest.TestCase):
    def test_capacity_exception_is_specific_and_feasible_view_keeps_exact_evidence(self):
        history, research = fixture()
        originals = copy.deepcopy((history, research))
        with self.assertRaises(MemoryCapacityError) as caught:
            research_memory(history, research, limit=1600)
        self.assertGreater(caught.exception.required_characters, 1600)
        current = research_memory(history, research, limit=4000)
        compact = compact_research_memory(history, research, current=current)
        self.assertLessEqual(len(json.dumps(compact)), len(json.dumps(current)))
        self.assertEqual(compact['archive_sha256'], current['archive_sha256'])
        latest = compact['latest_llm_parent_comparison']
        self.assertEqual(latest['utility_delta'], history[1]['utility'] - history[0]['utility'])
        negative = compact['negative_secondary_comparisons'][0]
        self.assertEqual(negative['min_utility_gain'], -.006982676441368185)
        self.assertEqual(negative['acceptance']['evaluation'], 'failed')
        self.assertEqual(compact['adverse_comparisons_visible'] + compact['omitted_adverse']['count'], 1)
        self.assertEqual((history, research), originals)

    def test_no_pressure_does_not_construct_optional_fallback(self):
        factory = Mock(side_effect=AssertionError('optional view was constructed'))
        bound_payload({'task': {}, 'research_memory': {'retained': True}}, 18000,
                      lambda payload: [], memory_fallback=factory)
        factory.assert_not_called()

    def test_capacity_fallback_returns_copy_if_current_cannot_be_reduced(self):
        current = {'archive_sha256': 'a' * 64, 'exact': ['protected']}
        with patch('frankenml_evidence_memory.research_memory', side_effect=MemoryCapacityError('full', 10000)) as build:
            result = compact_research_memory([], [], current=current)
        self.assertEqual(result, current)
        self.assertIsNot(result, current)
        self.assertLessEqual(build.call_count, 8)

    def test_invalid_source_is_not_capacity_or_silently_discarded(self):
        history, research = fixture()
        current = research_memory(history, research, limit=4000)
        for invalid in (float('nan'), float('inf'), object()):
            bad = copy.deepcopy(history)
            bad[0]['invalid_source'] = invalid
            with self.subTest(value=type(invalid).__name__):
                with self.assertRaises((ValueError, TypeError)) as caught:
                    compact_research_memory(bad, research, current=current)
                self.assertNotIsInstance(caught.exception, MemoryCapacityError)
        with self.assertRaises(ValueError) as caught:
            research_memory(history, research, limit=1599)
        self.assertNotIsInstance(caught.exception, MemoryCapacityError)

    def test_actual_planner_and_review_wire_preserve_evidence_and_code(self):
        for cap in (8000, 18000):
            for toolkit in ('0', '1'):
                for purpose in ('planner', 'review'):
                    with self.subTest(cap=cap, toolkit=toolkit, purpose=purpose), tempfile.TemporaryDirectory() as directory:
                        history, research = fixture()
                        before = copy.deepcopy((history, research))
                        seen = []
                        async def reply(body, timeout):
                            payload = json.loads(body['messages'][-1]['content'])
                            seen.append(payload)
                            if purpose == 'planner':
                                return response({'candidates': []})
                            requirements = payload['review_requirements']
                            claims = [next(f for f in payload['observed_facts'] if f['fact_id'].startswith(identity + ':'))
                                for identity in requirements['reviewed_trial_ids'] + requirements['reviewed_research_ids']]
                            return response({'summary': 'Measured adverse evidence remains unresolved.',
                                'reviewed_trial_ids': requirements['reviewed_trial_ids'],
                                'reviewed_research_ids': requirements['reviewed_research_ids'], 'evidence_claims': claims})
                        env = {'OPENAI_API_KEY': 'synthetic', 'OPENAI_MODEL': 'synthetic',
                            'OPENAI_BASE_URL': 'https://example.invalid/v1', 'FRANKEN_LLM_TOOLKIT': toolkit,
                            'FRANKEN_LLM_CONTEXT_CHARS': str(cap)}
                        with patch.dict(os.environ, env, clear=True):
                            planner = Planner({'task_type': 'classification', 'metric': 'macro_f1'},
                                Path(directory), time.monotonic() + 60, enabled=True, loop='adaptive')
                            with patch.object(planner, '_sdk_chat', side_effect=reply):
                                if purpose == 'review':
                                    result = planner.review({}, history, history[:1], 30, research)
                                    self.assertEqual(result['status'], 'accepted')
                                    self.assertEqual(result['required_evidence_unavailable'], [])
                                else:
                                    planner.propose({}, history, history[:1], 30, {'research_results': research})
                        self.assertEqual(len(seen), 1)
                        payload = seen[0]
                        self.assertLessEqual(len(json.dumps(payload, ensure_ascii=False)), cap)
                        if toolkit == '1':
                            memory = payload['research_memory']
                            self.assertEqual(memory['latest_llm_parent_comparison']['utility_delta'],
                                             history[1]['utility'] - history[0]['utility'])
                            self.assertEqual(memory['negative_secondary_comparisons'][0]['min_utility_gain'],
                                             -.006982676441368185)
                            saved = json.loads((Path(directory) / memory['archive_file']).read_text())
                            self.assertEqual(memory['archive_sha256'], sha256(saved))
                            code = payload['research_results'][-1]['generated_code']
                            source = history[1]['candidate']['feature_code']
                            self.assertEqual(code['source_sha256'], hashlib.sha256(source.encode()).hexdigest())
                            self.assertEqual(code['code'], source[code['start_offset']:code['end_offset']])
                        self.assertEqual((history, research), before)


if __name__ == '__main__':
    unittest.main()
