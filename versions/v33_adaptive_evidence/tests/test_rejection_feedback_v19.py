"""Synthetic admission/context tests; no real models, API or dataset access."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from frankenml_llm import Planner
from frankenml_search import ExperimentGraph
from frankenml_engine import Engine
from frankenml_context import rejection_intent
from frankenml_evidence_memory import inspect_generated_code
from test_evidence_wire_v19 import records, secondary, sdk_response


def environment(cap=18000, toolkit=True):
    return {'FRANKEN_LLM_CONTEXT_CHARS': str(cap), 'FRANKEN_LLM_TOOLKIT': str(int(toolkit)),
            'OPENAI_API_KEY': 'synthetic', 'OPENAI_MODEL': 'synthetic',
            'OPENAI_BASE_URL': 'https://example.invalid/v1'}


def planner(directory, task_type='classification', metric='macro_f1'):
    return Planner({'task_type': task_type, 'metric': metric}, Path(directory),
                   time.monotonic() + 60, enabled=True, loop='adaptive')


def queue_feedback(p, call=3, inherited_call=1):
    graph = ExperimentGraph('classification', 'macro_f1', 'portfolio', 42, 'adaptive')
    proposal = copy.deepcopy(graph.drafts[0])
    parent = copy.deepcopy(proposal)
    parent['params']['num_leaves'] = int(parent['params'].get('num_leaves', 31)) + 1
    # Distinct effective parent; the child remains an existing built-in recipe.
    proposal.update(parent_id='parent_1', evidence_audit={'call': inherited_call})
    graph.records = [{'trial_id': 'parent_1', 'candidate': parent}]
    graph.mark_seen(proposal)
    graph.enqueue([proposal])
    request = {'call': call, 'request_sha256': f'{call:064x}'}
    p.record_proposal_rejections(graph.last_enqueue_rejections, [proposal], request)
    return graph, proposal, request


class RejectionFeedbackTests(unittest.TestCase):
    def test_fresh_queue_boundary_identity_dedups_event_not_repeated_calls(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, environment(), clear=True):
            p = planner(d)
            graph, proposal, request = queue_feedback(p, call=4, inherited_call=1)
            p.record_proposal_rejections(graph.last_enqueue_rejections, [proposal], request)
            self.assertEqual(len(p._proposal_rejection_ids), 1)
            row = p._recent_proposal_rejections[-1]
            self.assertEqual(row['proposal_call'], 4)
            self.assertEqual(row['parent_id'], 'parent_1')
            self.assertEqual(row['fingerprint'], graph.semantic_fingerprint(proposal))
            self.assertEqual(row['stage'], 'queue')
            p.record_proposal_rejections(graph.last_enqueue_rejections, [proposal],
                                        {'call': 5, 'request_sha256': '5' * 64})
            self.assertEqual(len(p._proposal_rejection_ids), 2)
            self.assertEqual([r['proposal_call'] for r in p._recent_proposal_rejections], [4, 5])
            p.record_proposal_rejections(graph.last_enqueue_rejections, [proposal], request=None,
                                        stage='post_codegen')
            self.assertIsNone(p._recent_proposal_rejections[-1]['proposal_call'])
            self.assertIsNone(p._recent_proposal_rejections[-1]['request_sha256'])

    def test_engine_queue_hook_preserves_admission_and_fresh_call(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, environment(), clear=True):
            p = planner(d, 'regression', 'rmse')
            g = ExperimentGraph('regression', 'rmse', 'portfolio', 42, 'adaptive')
            for i, c in enumerate(g.drafts[:3]):
                g.observe({'trial_id': f't{i}', 'candidate': copy.deepcopy(c), 'origin': 'builtin',
                           'status': 'ok', 'score': float(i+1), 'utility': -float(i+1)})
            proposal = copy.deepcopy(g.drafts[0]); proposal['parent_id'] = 't1'
            proposal['evidence_audit'] = {'call': 1}
            def propose(*args, **kwargs):
                p._last_successful_request = {'call': 4, 'request_sha256': '4' * 64}
                return [proposal]
            p.propose = Mock(side_effect=propose)
            e = Engine.__new__(Engine)
            e.planner, e.graph, e.records = p, g, g.records
            from frankenml_config import Config
            e.config = Config(max_trials=72, llm_loop='adaptive', policy='portfolio', llm_features=False)
            e.task = SimpleNamespace(profile={}); e.journal = SimpleNamespace(emit=Mock())
            e._coding_phase_attempted = True; e._last_plan_record_count = 0
            e._supervised_guard_enabled = False
            e._planning_rounds = e._proposals_enqueued = e._planning_skipped_pending = 0
            e.remaining = lambda: 1000.; e.reserve = lambda: 100.; e._review_wall_reserve = lambda: 0.
            e._llm_allowance = lambda: 60.; e._release_unaffordable_coding_phase = lambda: None
            records_before, seen_before = copy.deepcopy(g.records), set(g.seen)
            self.assertFalse(e._ask(idle=True))
            self.assertEqual(g.pending_count, 0)
            self.assertEqual(g.records, records_before)
            self.assertEqual(g.seen, seen_before)
            row = p._recent_proposal_rejections[-1]
            self.assertEqual((row['stage'], row['reason'], row['proposal_call'], row['parent_id']),
                             ('queue', 'builtin_duplicate', 4, 't1'))
            self.assertNotIn('recent_proposal_rejections', p.propose.call_args.kwargs['context'])

    def test_parser_and_queue_share_tail_with_exact_omission_accounting(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, environment(), clear=True):
            p = planner(d)
            for call in range(1, 10):
                p._last_successful_request = {'call': call, 'request_sha256': f'{call:064x}'}
                p._reject_proposal('feature_request_schema', 'invalid request',
                    {'parent_id': 'p', 'overrides': {'target_transform': 'none'}})
            queue_feedback(p, call=10)
            payload = p._compact_payload({}, [], [], 30., {})
            self.assertEqual(len(p._recent_proposal_rejections), 5)
            self.assertEqual(payload['proposal_rejection_feedback']['observed_count'], 10)
            self.assertEqual(payload['proposal_rejection_feedback']['omitted_count'],
                             10-len(payload['recent_proposal_rejections']))
            self.assertEqual(payload['recent_proposal_rejections'][-1]['proposal_call'], 10)
            self.assertEqual(payload['recent_proposal_rejections'][-2]['stage'], 'parser')
            self.assertEqual(payload['recent_proposal_rejections'][-2]['intent']['changes'][0],
                             {'path': 'target_transform', 'requested': 'none'})

    def test_code_intent_is_hash_only_and_large_lists_explicitly_truncated(self):
        code = 'def transform(X):\n    return X.copy() # UNIQUE_SOURCE_SENTINEL'
        intent = rejection_intent({'feature_code': code, 'features': {'selected_columns': ['long_'*30]*100},
                                  'params': {'a': 1, 'b': 2, 'c': 3}})
        self.assertNotIn('UNIQUE_SOURCE_SENTINEL', json.dumps(intent))
        self.assertIn(hashlib.sha256(code.encode()).hexdigest(), json.dumps(intent))
        self.assertGreater(intent['omitted_changes'], 0)
        self.assertIn('truncated', json.dumps(intent))

    def test_unmatched_fingerprint_does_not_invent_parent_or_request(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, environment(), clear=True):
            p = planner(d)
            p.record_proposal_rejections([{'reason': 'seen_duplicate', 'fingerprint': 'a'*16}],
                [{'family':'lightgbm', 'params':{}, 'features':{}, 'parent_id':'wrong_parent',
                  'evidence_audit':{'call':99, 'request_sha256':'b'*64}}])
            row = p._recent_proposal_rejections[-1]
            self.assertIsNone(row['parent_id'])
            self.assertIsNone(row['proposal_call'])
            self.assertIsNone(row['request_sha256'])
            self.assertEqual(row['fingerprint'], 'a'*16)

    def test_legacy_batch_preserves_occurrences_without_guessing_ambiguous_parent(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, environment(), clear=True):
            p = planner(d)
            graph = ExperimentGraph('classification','macro_f1','portfolio',42,'legacy')
            candidates = [{**copy.deepcopy(graph.drafts[0]), 'parent_id':name} for name in ('A','B')]
            graph.records = [{'trial_id':c['parent_id'],'candidate':copy.deepcopy(c)} for c in candidates]
            self.assertEqual(graph.enqueue(candidates),0)
            request = {'call':3,'request_sha256':'3'*64}
            p.record_proposal_rejections(graph.last_enqueue_rejections,candidates,request)
            p.record_proposal_rejections(graph.last_enqueue_rejections,candidates,request)
            self.assertEqual(len(p._proposal_rejection_ids),2)
            self.assertEqual([r['rejection_index'] for r in p._recent_proposal_rejections],[0,1])
            self.assertTrue(all(r['parent_id'] is None and r['proposal_match']=='ambiguous'
                                for r in p._recent_proposal_rejections))

    def test_legacy_parser_preserves_separate_response_item_indexes(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, environment(), clear=True):
            p = planner(d); p.loop = 'legacy'
            malformed = {'parent_id':'missing_parent','overrides':{'target_transform':'none'}}
            with patch.object(p,'_sdk_chat',return_value=sdk_response(json.dumps({'candidates':[malformed]*2}))):
                self.assertEqual(p.propose({},[],[],30.),[])
            self.assertEqual(len(p._proposal_rejection_ids),2)
            self.assertEqual([r['rejection_index'] for r in p._recent_proposal_rejections],[0,1])

    def test_actual_parser_rejection_reaches_next_planner_wire(self):
        for cap in (8000, 18000):
            for toolkit in (False, True):
                with self.subTest(cap=cap, toolkit=toolkit), tempfile.TemporaryDirectory() as d:
                    captured = []
                    bad = {'parent_id':'trial_01', 'overrides':{'target_transform':'none', 'unknown':1}}
                    async def reply(body, timeout):
                        captured.append(json.loads(body['messages'][-1]['content']))
                        return sdk_response(json.dumps({'candidates':[bad] if len(captured)==1 else []}))
                    with patch.dict(os.environ, environment(cap, toolkit), clear=True):
                        p = planner(d)
                        with patch.object(p, '_sdk_chat', side_effect=reply):
                            self.assertEqual(p.propose({}, records(), records()[-2:], 30.), [])
                            first_request = copy.deepcopy(p._last_successful_request)
                            self.assertEqual(p.propose({}, records(), records()[-2:], 30.), [])
                    wire = captured[-1]
                    self.assertLessEqual(len(json.dumps(wire, ensure_ascii=False)), cap)
                    row = wire['recent_proposal_rejections'][-1]
                    self.assertEqual((row['stage'],row['reason'],row['parent_id']),
                                     ('parser','feature_request_schema','trial_01'))
                    self.assertIsNone(row['fingerprint'])
                    self.assertEqual(row['proposal_call'],first_request['call'])
                    self.assertEqual(row['request_sha256'],first_request['request_sha256'])
                    self.assertIn({'path':'target_transform','requested':'none'}, row['intent']['changes'])

    def test_actual_review_wire_survives_8k_18k_with_existing_protected_evidence(self):
        for cap in (8000, 18000):
            for toolkit in (False, True):
                for long_rejection in (False, True):
                    with self.subTest(cap=cap, toolkit=toolkit, long_rejection=long_rejection), tempfile.TemporaryDirectory() as d:
                        h = records()
                        h.append({'trial_id': 'bad', 'status': 'error', 'origin': 'llm',
                            'candidate': {'family': 'lightgbm', 'params': {'max_depth': 'bad'}, 'parent_id': 'trial_02'},
                            'error': 'ValueError: invalid setting', 'failure': {'category': 'worker_execution'}})
                        r = [secondary(i) for i in range(20)] + [{'trial_id': 'inspect_latest', 'tool': 'inspect_trial',
                            'status': 'ok', 'retrieved_trial_id': 'trial_02', 'experiment': h[2],
                            'generated_code': inspect_generated_code(h[2])}]
                        captured = []
                        async def reply(body, timeout):
                            wire = json.loads(body['messages'][-1]['content']); captured.append(wire)
                            req = wire['review_requirements']
                            claims = [next(f for f in wire['observed_facts'] if f['fact_id'] == ident + ':status')
                                      for ident in req['reviewed_trial_ids'] + req['reviewed_research_ids']]
                            return sdk_response(json.dumps({'summary': 'Recorded failure and queue admission only.',
                                **{k:req[k] for k in ('reviewed_trial_ids','reviewed_research_ids')}, 'evidence_claims':claims}))
                        with patch.dict(os.environ, environment(cap, toolkit), clear=True):
                            p = planner(d)
                            for call in range(1, 9): queue_feedback(p, call=call)
                            if long_rejection:
                                p._last_successful_request = {'call':8,'request_sha256':'8'*64}
                                p._reject_proposal('candidate_schema', 'E'*1000,
                                    {'parent_id':'p'*160,'overrides':{'params':{
                                        'a'*120:'x'*1000,'b'*120:'y'*1000,'c'*120:'z'*1000}}})
                            p.calls = 8
                            with patch.object(p, '_sdk_chat', side_effect=reply):
                                outcome = p.review({}, h, h[-3:-1], 30., r)
                        self.assertEqual(outcome['status'], 'accepted')
                        wire = captured[0]
                        self.assertLessEqual(len(json.dumps(wire, ensure_ascii=False)), cap)
                        latest = wire['recent_proposal_rejections'][-1]
                        self.assertEqual((latest['stage'],latest['reason'],latest['parent_id'],latest['proposal_call']),
                                         (('parser','candidate_schema','p'*160,8) if long_rejection else ('queue','builtin_duplicate','parent_1',8)))
                        self.assertTrue(latest['intent']['changes'])
                        meta = wire['proposal_rejection_feedback']
                        self.assertEqual(meta['observed_count'], 9 if long_rejection else 8)
                        self.assertEqual(meta['omitted_count'], meta['observed_count']-len(wire['recent_proposal_rejections']))
                        facts = {f['fact_id']:f['value'] for f in wire['observed_facts']}
                        self.assertEqual(facts['bad:status'], 'error')
                        self.assertEqual(facts['inspect_latest:status'], 'ok')
                        if toolkit:
                            self.assertEqual(facts['research_019:validation_audit.min_utility_gain'], -.02)


if __name__ == '__main__':
    unittest.main()
