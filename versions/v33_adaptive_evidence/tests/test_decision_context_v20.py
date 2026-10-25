"""Decision hints at the actual wire boundary; synthetic metadata, no fits/API."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'src'), str(Path(__file__).resolve().parent)]
from frankenml_context import bound_payload
from frankenml_decisions import build_decision_state, decision_options
from frankenml_evidence_memory import inspect_generated_code, sha256
from frankenml_llm import Planner
from frankenml_research import make_observed_facts
from test_decisions_v20 import CONTEXT, paired, records
from test_evidence_wire_v19 import sdk_response


def environment(cap, toolkit=True):
    return {'FRANKEN_LLM_CONTEXT_CHARS': str(cap), 'FRANKEN_LLM_TOOLKIT': str(int(toolkit)),
            'OPENAI_API_KEY': 'synthetic', 'OPENAI_MODEL': 'synthetic',
            'OPENAI_BASE_URL': 'https://example.invalid/v1'}


def planner(directory):
    return Planner({'task_type': 'regression', 'metric': 'rmse'}, Path(directory),
                   time.monotonic() + 60, enabled=True, loop='adaptive')


def fixture(*, pressure=False, later_positive=True):
    history = records()
    history[1]['candidate']['feature_code'] = (
        'def transform(X):\r\n    # exact source ' + ('x' * (2500 if pressure else 20))
        + '\r\n    return X.copy()\r\n')
    if pressure:
        history[1]['candidate']['features']['selected_columns'] = ['field_%04d' % i for i in range(300)]
        for i in range(2, 12):
            extra = copy.deepcopy(history[0])
            extra['trial_id'] = 'builtin_%02d' % i
            extra['candidate']['params']['num_leaves'] += i
            history.append(extra)
    results = []
    for i in range(20 if pressure else 1):
        result = paired(history, gains=(-.10, .20), identity='negative_%02d' % i)
        result['action']['acceptance_criterion'] = {'minimum_utility_gain': 0., 'require_all_folds': True}
        results.append(result)
    if later_positive:
        results.append(paired(history, identity='later_positive'))
    results.append({'trial_id': 'inspect_latest', 'tool': 'inspect_trial', 'status': 'ok',
                    'retrieved_trial_id': 'child', 'experiment': copy.deepcopy(history[1]),
                    'generated_code': inspect_generated_code(history[1], start_line=2, start_column=4)})
    return history, results


def review_reply(captured):
    async def reply(body, timeout):
        wire = json.loads(body['messages'][-1]['content'])
        captured.append(wire)
        requirements = wire['review_requirements']
        facts = wire['observed_facts']
        claims = []
        for identity in requirements['reviewed_trial_ids'] + requirements['reviewed_research_ids']:
            matches = [fact for fact in facts if fact['fact_id'].startswith(identity + ':')]
            if matches:
                claims.append(matches[0])
        return sdk_response(json.dumps({'summary': 'Mixed secondary evidence remains unresolved.',
            **{key: requirements[key] for key in ('reviewed_trial_ids', 'reviewed_research_ids')},
            'evidence_claims': claims}))
    return reply


class DecisionContextTests(unittest.TestCase):
    def assert_delivered_references(self, payload):
        facts = {row['fact_id'] for row in payload['observed_facts']}
        for item in payload.get('decision_options', {}).get('items', []):
            self.assertLessEqual(set(item['delivered_fact_ids']), facts)
            self.assertEqual(item['evidence_available'], bool(item['delivered_fact_ids']))
            self.assertFalse(item['publication_authorized'])
            if not item['evidence_available']:
                self.assertEqual(item['options'], ['inspect', 'retain_baseline'])

    def assert_protected_evidence(self, wire, history, expected_adverse):
        memory = wire['research_memory']
        self.assertEqual(memory['adverse_comparisons_total'], expected_adverse)
        self.assertEqual(memory['adverse_comparisons_visible'] + memory['omitted_adverse']['count'], expected_adverse)
        self.assertEqual(memory['all_adverse_comparisons_visible'], memory['omitted_adverse']['count'] == 0)
        self.assertGreaterEqual(len(memory['negative_secondary_comparisons']), 1)
        negative = memory['negative_secondary_comparisons'][0]
        self.assertAlmostEqual(negative.get('min_utility_gain', negative.get('validation_audit', {}).get('min_utility_gain')), -.10)
        self.assertEqual(negative['acceptance']['evaluation'], 'failed')
        self.assertEqual(memory['latest_llm_parent_comparison']['trial_id'], 'child')
        self.assertEqual(memory['latest_llm_parent_comparison']['parent_id'], 'base')
        self.assertEqual(memory['latest_llm_parent_comparison']['utility_delta'], 1.)
        code = wire['research_results'][-1]['generated_code']
        source = history[1]['candidate']['feature_code']
        self.assertTrue(code['available'])
        self.assertTrue(code['code'])
        self.assertEqual(code['code'], source[code['start_offset']:code['end_offset']])
        self.assertEqual(code['source_sha256'], hashlib.sha256(source.encode()).hexdigest())
        self.assertEqual(code['page_sha256'], hashlib.sha256(code['code'].encode()).hexdigest())

    def test_actual_planner_wire_rejects_exact_negative_recipe_despite_later_positive(self):
        history, results = fixture()
        original = copy.deepcopy((history, results))
        state = build_decision_state(history, results, **CONTEXT)
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, environment(18000), clear=True):
            p = planner(directory)
            payload = p._compact_payload({}, history, history[:2], 30., {'research_results': results})
            with patch.object(p, '_sdk_chat', new=AsyncMock(return_value=sdk_response('{"candidates":[]}'))) as sdk:
                p._chat('planner', payload, remaining_seconds=30.)
            wire = json.loads(sdk.call_args.args[0]['messages'][-1]['content'])
            archive = json.loads((Path(directory) / wire['research_memory']['archive_file']).read_text())
        self.assertEqual((history, results), original)
        self.assertLessEqual(len(json.dumps(wire, ensure_ascii=False)), 18000)
        options = wire['decision_options']
        self.assertEqual(options['source_sha256'], state['source_sha256'])
        self.assertEqual(len(options['items']) + options['omitted_count'], len(state['recipes']))
        child = next(item for item in options['items'] if item['recipe_fingerprint'] == state['trials']['child'])
        self.assertEqual(child['state'], 'rejected')
        self.assertFalse(child['eligible_for_final_comparison'])
        self.assertIn('revise', child['options'])
        self.assert_delivered_references(wire)
        self.assert_protected_evidence(wire, history, 1)
        self.assertEqual(wire['research_memory']['archive_sha256'], sha256(archive))
        self.assertEqual(len(archive['secondary_comparisons']), 2)

    def test_options_use_post_compaction_facts_and_explicit_omissions(self):
        history, results = fixture(pressure=True)
        state = build_decision_state(history, results, **CONTEXT)
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, environment(18000), clear=True):
            p = planner(directory)
            payload = p._compact_payload({}, history, history[:2], 30., {'research_results': results})
        self.assert_delivered_references(payload)
        if 'decision_options' in payload:
            options = payload['decision_options']
            self.assertEqual(options['source_sha256'], state['source_sha256'])
            self.assertEqual(len(options['items']) + options['omitted_count'], len(state['recipes']))
            expected = decision_options(state, payload['observed_facts'], maximum=2)
            self.assertEqual(options['items'], expected['items'][:len(options['items'])])
        self.assertGreater(payload['research_memory']['omitted_adverse']['count'], 0)
        self.assert_protected_evidence(payload, history, 20)

    def test_initial_hints_never_evict_existing_evidence_even_when_huge(self):
        for cap in (8000, 18000):
            with self.subTest(cap=cap), tempfile.TemporaryDirectory() as directory, \
                    patch.dict(os.environ, environment(cap), clear=True):
                history, results = fixture(pressure=True)
                p = planner(directory)
                real_options = decision_options
                def no_options(state, facts, **kwargs):
                    value = real_options(state, facts, **kwargs)
                    value['omitted_count'] += len(value['items'])
                    value['items'] = []
                    return value
                def huge_options(state, facts, **kwargs):
                    value = real_options(state, facts, **kwargs)
                    for item in value['items']:
                        item['synthetic_hint_pressure'] = 'x' * 20000
                    return value
                with patch('frankenml_decisions.decision_options', side_effect=no_options):
                    baseline = p._compact_payload({}, history, history[:2], 30., {'research_results': results})
                with patch('frankenml_decisions.decision_options', side_effect=huge_options):
                    pressured = p._compact_payload({}, history, history[:2], 30., {'research_results': results})
                self.assertEqual(pressured, baseline)
                self.assertNotIn('decision_options', pressured)
                self.assert_protected_evidence(pressured, history, 20)

    def test_source_identity_covers_omitted_evidence_and_does_not_depend_on_cap(self):
        history, results = fixture(pressure=True)
        original = copy.deepcopy((history, results))
        state = build_decision_state(history, results, **CONTEXT)
        archive_hashes = []
        for cap in (8000, 18000):
            with self.subTest(cap=cap), tempfile.TemporaryDirectory() as directory, \
                    patch.dict(os.environ, environment(cap), clear=True):
                payload = planner(directory)._compact_payload({}, history, history[:2], 30., {'research_results': results})
            memory = payload['research_memory']
            archive_hashes.append(memory['archive_sha256'])
            self.assertGreater(memory['omitted_adverse']['count'], 0)
            if payload.get('decision_options'):
                self.assertEqual(payload['decision_options']['source_sha256'], state['source_sha256'])
                self.assertEqual(payload['decision_options']['omitted_count'] + len(payload['decision_options']['items']),
                                 len(state['recipes']))
            # Mutating a delivered view must not mutate the source evidence.
            memory['negative_secondary_comparisons'][0]['acceptance']['evaluation'] = 'synthetic mutation'
            self.assertEqual((history, results), original)
        self.assertEqual(archive_hashes[0], archive_hashes[1])
        amended = copy.deepcopy(results)
        amended[0]['unseen_audit_note'] = 'Evidence outside the visible tail still contributes to source identity.'
        changed = build_decision_state(history, amended, **CONTEXT)
        self.assertNotEqual(changed['source_sha256'], state['source_sha256'])

    def test_actual_review_wire_preserves_negative_code_and_required_facts_under_pressure(self):
        for cap in (8000, 18000):
            with self.subTest(cap=cap), tempfile.TemporaryDirectory() as directory, \
                    patch.dict(os.environ, environment(cap), clear=True):
                history, results = fixture(pressure=True)
                before = copy.deepcopy((history, results))
                captured = []
                p = planner(directory)
                with patch.object(p, '_sdk_chat', side_effect=review_reply(captured)):
                    outcome = p.review({}, history, history[:2], 30., results)
                wire = captured[0]
                self.assertEqual(outcome['status'], 'accepted')
                self.assertEqual(outcome['required_evidence_unavailable'], [])
                self.assertEqual((history, results), before)
                self.assertLessEqual(len(json.dumps(wire, ensure_ascii=False)), cap)
                # Exercise the second review pack with live hints, not just a
                # pressure case where hints were omitted before review began.
                self.assertTrue(wire.get('decision_options', {}).get('items'))
                self.assert_delivered_references(wire)
                self.assert_protected_evidence(wire, history, 20)
                self.assertIn('No new experiments', wire['request'])
                facts = {fact['fact_id'] for fact in wire['observed_facts']}
                self.assertIn('child:parent_comparison.utility_delta', facts)
                self.assertIn('inspect_latest:status', facts)
                for identity in wire['review_requirements']['reviewed_trial_ids'] + wire['review_requirements']['reviewed_research_ids']:
                    self.assertTrue(any(fact.startswith(identity + ':') for fact in facts))

    def test_second_pack_reconciles_stale_references_without_inventing_facts(self):
        state = build_decision_state(records(), [paired(gains=(-.1, -.2))], **CONTEXT)
        options = decision_options(state, [{'fact_id': 'child:score', 'value': 9.}], maximum=1)
        before = copy.deepcopy(options)
        payload = {'decision_options': copy.deepcopy(options)}
        result = bound_payload(payload, 8000, lambda _: [])
        item = result['decision_options']['items'][0]
        self.assertEqual(item['state'], 'rejected')
        self.assertEqual(item['delivered_fact_ids'], [])
        self.assertFalse(item['evidence_available'])
        self.assertEqual(item['options'], ['inspect', 'retain_baseline'])
        self.assertEqual(item['omitted_fact_ids'], 1)
        self.assertEqual(result['decision_options']['source_sha256'], before['source_sha256'])
        self.assertEqual(options, before)
        second = bound_payload(result, 8000, lambda _: [])
        self.assertEqual(second['decision_options']['items'][0]['omitted_fact_ids'], 1)

    def test_final_failure_code_and_negative_evidence_share_strict_8k_wire_budget(self):
        history, results = fixture(pressure=True)
        failed = copy.deepcopy(history[1])
        failed.update(trial_id='failed', status='error', score=None, utility=None,
            error='RuntimeError: synthetic execution failure', failure={'category': 'worker_execution'})
        failed['candidate']['params']['num_leaves'] = 17
        history.append(failed)
        before = copy.deepcopy((history, results))
        captured = []
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, environment(8000), clear=True):
            p = planner(directory)
            with patch.object(p, '_sdk_chat', side_effect=review_reply(captured)):
                outcome = p.review({}, history, history[:2], 30., results)
        wire = captured[0]
        self.assertEqual((history, results), before)
        self.assertEqual(outcome['status'], 'accepted')
        self.assertEqual(outcome['required_evidence_unavailable'], [])
        facts = {row['fact_id']: row['value'] for row in wire['observed_facts']}
        self.assertEqual(facts['failed:status'], 'error')
        self.assertEqual(facts['failed:failure.category'], 'worker_execution')
        self.assertEqual(facts['inspect_latest:status'], 'ok')
        failure = wire['latest_execution_failure']
        self.assertFalse(failure['quality_measured'])
        self.assertEqual(failure['error_sha256'], hashlib.sha256(failed['error'].encode()).hexdigest())
        memory = wire['research_memory']
        self.assertEqual(memory['adverse_comparisons_total'], 20)
        self.assertEqual(memory['negative_secondary_comparisons'][0]['acceptance']['evaluation'], 'failed')
        self.assertIsNone(memory['latest_llm_parent_comparison']['utility_delta'])
        code = wire['research_results'][-1]['generated_code']
        self.assertTrue(code['available'])
        self.assertEqual(code['code'], history[1]['candidate']['feature_code'][code['start_offset']:code['end_offset']])
        self.assertEqual(code['page_sha256'], hashlib.sha256(code['code'].encode()).hexdigest())
        self.assert_delivered_references(wire)
        self.assertLessEqual(len(json.dumps(wire, ensure_ascii=False)), 8000)

    def test_toolkit_disabled_does_not_add_decision_hints_or_policy_claims(self):
        history, results = fixture()
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, environment(18000, False), clear=True):
            p = planner(directory)
            payload = p._compact_payload({}, history, history[:2], 30., {'research_results': results})
            with patch.object(p, '_sdk_chat', new=AsyncMock(return_value=sdk_response('{"candidates":[]}'))) as sdk:
                p._chat('planner', payload, remaining_seconds=30.)
            body = sdk.call_args.args[0]
        self.assertNotIn('decision_options', json.loads(body['messages'][-1]['content']))
        self.assertNotIn('Primary gains are exploratory.', body['messages'][0]['content'])


if __name__ == '__main__':
    unittest.main()
