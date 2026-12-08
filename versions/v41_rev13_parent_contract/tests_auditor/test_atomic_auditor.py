"""Exact-archive request/envelope/latch metadata tests; no network, models or data."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[3]
spec=importlib.util.spec_from_file_location('_atomic_auditor',ROOT/'scripts/audit_v41_rev13_tools.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)

class AtomicAuditorTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.module=audit.consumer_module().archive_modules(audit.ARCHIVE_PATH,audit.ARCHIVE_SHA256['v41'])
        _,self.llm=self.module.__enter__();self.addCleanup(self.module.__exit__,None,None,None)
        self.env=patch.dict(os.environ,{'OPENAI_API_KEY':'synthetic-only','OPENAI_MODEL':'mimo-v2.6-flash',
            'OPENAI_BASE_URL':'https://opencode.ai/inference/go/openai/v1','FRANKEN_LLM_WIRE_POLICY':'fast_json'},clear=True)
        self.env.start();self.addCleanup(self.env.stop)
        self.net=patch('socket.socket.connect',side_effect=AssertionError('network forbidden'));self.net.start();self.addCleanup(self.net.stop)
        self.net_ex=patch('socket.socket.connect_ex',side_effect=AssertionError('network forbidden'));self.net_ex.start();self.addCleanup(self.net_ex.stop)
        self.task={'task_type':'regression','metric':'rmse','research_contract':'verified_evidence_v1'}

    def fixture(self, response='{"candidates":[]}', maximum=1, later_role=None):
        planner=self.llm.Planner(self.task,Path(self.temp.name)/str(time.monotonic_ns()),time.monotonic()+10800,loop='adaptive')
        calls=[]
        async def reply(body, timeout):
            calls.append(body)
            return {'model':'mimo-v2.6-flash','choices':[{'message':{'content':response},'finish_reason':'stop'}],
                'usage':{'prompt_tokens':2,'completion_tokens':2}}
        payload={'task':self.task,'observed_facts':[],'budget':{'max_new_candidates':maximum}}
        payload['response_constraints']=self.llm._planner_response_constraints(payload)
        payload=planner._bound_context_payload(payload,'planner')
        with patch.object(planner,'_sdk_chat',side_effect=reply),patch.object(self.llm,'_http_request',side_effect=AssertionError('network forbidden')):
            planner._chat('planner',payload)
            if later_role:planner._chat(later_role,payload)
        events=[json.loads(s) for s in (planner.work_dir/'llm_events.jsonl').read_text().splitlines()]
        return events,planner.summary(),calls

    def proof(self, events, usage=None):
        return audit.atomic_planner_request_audit(events,self.llm) if usage is None else audit.native_json_wire_audit(events,self.llm,task=self.task,usage=usage)

    def test_empty_single_candidate_and_single_tool_are_atomic(self):
        for raw in ('{"candidates":{"family":"lightgbm"}}', '{"research_actions":{"tool":"inspect_trial","trial_id":"t000"}}','{"candidates":[]}','{"candidates":[{"family":"lightgbm"}]}',
                '{"research_actions":[{"tool":"inspect_trial","trial_id":"t000"}]}'):
            events,usage,calls=self.fixture(raw);self.assertEqual(len(calls),1)
            proof=self.proof(events,usage);self.assertTrue(proof['passed'],proof)
            self.assertEqual(len(audit.REQUIRED_CHECKS),19)

    def test_zero_requested_candidates_preserved(self):
        events,usage,_=self.fixture(maximum=0)
        self.assertTrue(self.proof(events,usage)['passed'])
        response=next(e for e in events if e.get('event')=='response')
        response['response']='{"candidates":[{}]}'
        self.assertFalse(self.proof(events)['passed'])

    def test_malformed_batch_fails_whole_response_and_latches_every_role(self):
        for role in ('planner','review','feature_coder','repair','feature_hypothesis'):
            events,usage,calls=self.fixture('{"candidates":[{},"bad-item"]}',later_role=role)
            self.assertEqual(len(calls),1)
            self.assertEqual(next(e for e in events if e.get('event')=='response')['status'],'error')
            proof=self.proof(events,usage);self.assertTrue(proof['passed'],proof)
            self.assertIsNotNone(proof['atomic_planner_contract']['terminal_failure'])
            self.assertFalse(proof['atomic_planner_contract']['failed_requests_reclassified_as_success'])

    def test_resealed_success_cannot_admit_two_or_malformed_or_mixed_decisions(self):
        bad=('{}','{"child":{}}','{"candidates":[{},{}]}','{"candidates":[{},null]}',
            '{"candidates":[{}],"research_actions":[{}]}','{"research_actions":[{},{}]}')
        for raw in bad:
            events,_,_=self.fixture();next(e for e in events if e.get('event')=='response')['response']=raw
            self.assertFalse(self.proof(events)['passed'],raw)

    def test_missing_loosened_or_inconsistent_delivered_constraints_fail(self):
        for change in (lambda p:p.pop('response_constraints'),
                lambda p:p['response_constraints'].update(max_candidates=2),
                lambda p:p['response_constraints'].update(max_candidates=True),
                lambda p:p['response_constraints'].update(max_research_actions=2),
                lambda p:p['response_constraints'].update(response_unit='batch'),
                lambda p:p['budget'].update(max_new_candidates=0)):
            events,_,_=self.fixture();change(next(e for e in events if e.get('event')=='request_context')['payload'])
            self.assertFalse(self.proof(events)['passed'])

    def test_any_retry_index_other_than_exact_integer_zero_fails(self):
        for retry in (1,2,False,None):
            events,_,_=self.fixture();next(e for e in events if e.get('event')=='request')['retry']=retry
            self.assertFalse(self.proof(events)['passed'])

    def test_request_after_failure_fails_even_with_new_call_and_purpose(self):
        events,_,_=self.fixture('{"candidates":["bad"]}')
        request=copy.deepcopy(next(e for e in events if e.get('event')=='request'))
        request.update(call=2,purpose='review',retry=0);events.append(request)
        proof=self.proof(events);self.assertFalse(proof['passed'])
        self.assertIn('atomic_request_after_terminal_failure',[r['reason'] for r in proof['errors']])

    def test_terminal_receipt_requires_exact_request_and_no_retry(self):
        for change in (lambda e:e.pop('terminal_request_failure'),
                lambda e:e['terminal_request_failure'].update(automatic_retry=True),
                lambda e:e['terminal_request_failure'].update(call=2),
                lambda e:e['terminal_request_failure'].update(request_sha256='wrong'),
                lambda e:e['terminal_request_failure'].update(purpose='repair'),
                lambda e:e['terminal_request_failure'].update(extra='forged')):
            events,_,_=self.fixture('{"candidates":["bad"]}')
            change(next(e for e in events if e.get('event')=='response'))
            self.assertFalse(self.proof(events)['passed'])

    def test_failed_response_prefix_never_counts_as_candidate_or_tool(self):
        for row in ({'event':'proposals','accepted':[{'proposal_provenance':{'call':1}}]},
                {'event':'research_action_proposed','action':{'evidence_audit':{'call':1}}}):
            events,_,_=self.fixture('{"candidates":[{},"bad"]}');events.append(row)
            self.assertFalse(self.proof(events)['passed'])

    def test_guard_quality_rejection_is_not_a_terminal_request_error(self):
        events,_,_=self.fixture();events.append({'event':'proposal_rejected','reason':'incompatible_recipe_semantics','call':1})
        request=copy.deepcopy(next(e for e in events if e.get('event')=='request'))
        request.update(call=2,purpose='review');events.append(request)
        proof=self.proof(events);self.assertTrue(proof['passed'],proof)

    def test_failed_outcome_without_response_latch_is_unbound(self):
        events,_,_=self.fixture('{"candidates":["bad"]}')
        events=[e for e in events if e.get('event')!='response']
        self.assertFalse(self.proof(events)['passed'])

if __name__=='__main__':unittest.main()
