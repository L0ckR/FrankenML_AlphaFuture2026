"""Actual sync Planner paths with fake SDK; no API or model fits."""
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
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import frankenml_llm as m

CANDIDATE={'family':'linear','params':{'alpha':1.},'features':{},'target_transform':'none',
           'class_weight_power':0.,'hypothesis':'Fix execution error','origin':'llm'}
FAILURE={'trial_id':'failed_trial','status':'error','candidate':CANDIDATE,
         'error':'ValueError: invalid parameter','failure':{'category':'execution'}}

def response(value):
    return {'model':'fake','choices':[{'message':{'content':json.dumps(value)},'finish_reason':'stop'}],
            'usage':{'prompt_tokens':50,'completion_tokens':100}}


class SequentialPlannerTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.env=patch.dict(os.environ,{'OPENAI_API_KEY':'fake-key','OPENAI_MODEL':'fake',
            'OPENAI_BASE_URL':'https://invalid.example/v1','FRANKEN_LLM_MAX_CALLS':'30',
            'FRANKEN_LLM_MAX_TOKENS':'100000','FRANKEN_LLM_TOOLKIT':'1'},clear=True)
        self.env.start()
        self.planner=m.Planner({'task_type':'regression','metric':'rmse','research_contract':'verified_evidence_v1'},
            Path(self.tmp.name),time.monotonic()+600,loop='adaptive')

    def tearDown(self):
        self.env.stop();self.tmp.cleanup()

    def events(self):
        return [json.loads(line) for line in (Path(self.tmp.name)/'llm_events.jsonl').read_text().splitlines()]

    def test_failed_role_can_retry_same_evidence_once_then_stops(self):
        # Parser-valid responses with invalid candidates exercise two distinct
        # role invocations, not any fabricated additional observation.
        bad=response({'candidates':[{'family':'not-a-family'}]})
        with patch.object(self.planner,'_sdk_chat',new=AsyncMock(return_value=bad)) as sdk:
            for _ in range(3): self.assertEqual(self.planner.propose({},[],[],30.,evidence_key='0:0'),[])
        self.assertEqual(sdk.await_count,2)
        status=self.planner.planning_attempt_status()
        self.assertEqual(status['status'],'blocked')
        self.assertEqual(status['attempts_for_evidence'],2)
        self.assertFalse(status['retry_allowed'])
        self.assertFalse(status['new_evidence_created'])
        with patch.object(self.planner,'_sdk_chat',new=AsyncMock(return_value=response({'candidates':[]}))):
            self.planner.propose({},[],[],30.,evidence_key='1:0')
        self.assertEqual(self.planner.planning_attempt_status()['attempts_for_evidence'],1)

    def test_transient_http_failure_followed_by_same_evidence_recovery(self):
        sdk=AsyncMock(side_effect=[TimeoutError('fake'),response({'candidates':[]})])
        now=[time.monotonic()]
        with patch.object(self.planner,'_sdk_chat',new=sdk),patch.object(m.time,'monotonic',side_effect=lambda:now[0]), \
                patch.object(m.time,'sleep',side_effect=AssertionError('owner slept')):
            self.planner.propose({},[],[],30.,evidence_key='0:0')
            status=self.planner.planning_attempt_status()
            self.assertEqual(status['api_attempts'],1)
            self.assertFalse(status['retry_allowed'])
            now[0]+=61
            self.assertTrue(self.planner.planning_attempt_status()['retry_allowed'])
            self.planner.propose({},[],[],30.,evidence_key='0:0')
            self.assertEqual(self.planner.planning_attempt_status()['status'],'empty')
            self.assertFalse(self.planner.planning_attempt_status()['retry_allowed'])
            self.planner.propose({},[],[],30.,evidence_key='0:0')
        self.assertEqual(sdk.await_count,2)
        self.assertEqual(self.planner.summary()['calls'],2)

    def test_successful_empty_does_not_spin_and_status_distinguishes_http_and_action(self):
        with patch.object(self.planner,'_sdk_chat',new=AsyncMock(return_value=response({'candidates':[]}))) as sdk:
            self.planner.propose({},[],[],30.,evidence_key='0:0')
            status=self.planner.planning_attempt_status()
            self.planner.propose({},[],[],30.,evidence_key='0:0')
        self.assertEqual(sdk.await_count,1)
        self.assertEqual((status['status'],status['http_successes'],status['parsed_responses'],status['accepted_candidates']),('empty',1,1,0))
        self.assertIsNotNone(status['last_request']['request_sha256'])

    def test_retry_does_not_bypass_review_reserve_or_unknown_usage_charges(self):
        self.planner.max_calls=4
        now=[time.monotonic()]
        with patch.object(self.planner,'_sdk_chat',new=AsyncMock(side_effect=TimeoutError('fake'))) as sdk, \
                patch.object(m.time,'monotonic',side_effect=lambda:now[0]), \
                patch.object(m.time,'sleep',side_effect=AssertionError('owner slept')):
            for evidence in ('0:0','0:0','1:0','1:0'):
                self.planner.propose({},[],[],30.,evidence_key=evidence)
                now[0]+=61
        self.assertEqual(sdk.await_count,3)
        self.assertEqual(self.planner.unknown_usage_calls,3)
        self.assertEqual(self.planner.budget_tokens,9600)
        self.assertFalse(self.planner.planning_attempt_status()['retry_allowed'])
        self.assertEqual(self.planner.budget_status()['calls_reserved_for_review'],1)

    def test_repair_audit_uses_actual_fresh_request_and_delivered_failure_facts(self):
        candidate=copy.deepcopy(CANDIDATE)
        candidate.update(evidence_audit={'call':999,'request_sha256':'x'*64},
                         evidence_claims=[{'fact_id':'old:score','value':100}])
        original=copy.deepcopy(candidate)
        def answer(body,timeout):
            payload=json.loads(body['messages'][-1]['content'])
            self.assertNotIn('evidence_audit',payload['candidate'])
            self.assertNotIn('evidence_claims',payload['candidate'])
            facts={r['fact_id']:r['value'] for r in payload['observed_facts']}
            self.assertEqual(facts['failed_trial:status'],'error')
            self.assertEqual(facts['failed_trial:failure.category'],'execution')
            return response({**CANDIDATE,'params':{'alpha':2.},'evidence_audit':{'call':999},
                'evidence_claims':[{'fact_id':'failed_trial:status','value':'error'}]})
        with patch.object(self.planner,'_sdk_chat',new=AsyncMock(side_effect=answer)):
            result=self.planner.repair(candidate,FAILURE['error'],{},30.,failure_record=FAILURE)
        self.assertEqual(candidate,original)
        self.assertTrue(result['evidence_audit']['passed'])
        self.assertEqual(result['evidence_audit']['call'],1)
        req=next(e for e in self.events() if e['event']=='request')
        self.assertEqual(result['evidence_audit']['request_sha256'],req['request_sha256'])
        self.assertEqual(result['evidence_audit']['observed_facts_sha256'],req['evidence_summary']['observed_facts_sha256'])
        self.assertTrue(req['context_budget']['fits'])
        self.assertEqual(req['context_budget']['window_tokens'],65536)

    def test_repair_rejects_old_claims_missing_record_and_wrong_record(self):
        with patch.object(self.planner,'_sdk_chat',new=AsyncMock(return_value=response({**CANDIDATE,
             'evidence_claims':[{'fact_id':'old:score','value':100}]}))) as sdk:
            self.assertIsNone(self.planner.repair(CANDIDATE,FAILURE['error'],{},30.,failure_record=FAILURE))
            self.assertIsNone(self.planner.repair(CANDIDATE,FAILURE['error'],{},30.))
            with self.assertRaises(ValueError):
                self.planner.repair(CANDIDATE,'different',{},30.,failure_record=FAILURE)
        self.assertEqual(sdk.await_count,1)
        self.assertEqual(self.planner.repairs_accepted,0)

    def test_repair_two_attempt_limit_is_per_actual_failed_trial(self):
        def answer(body,timeout):
            payload=json.loads(body['messages'][-1]['content']);f=payload['observed_facts'][0]
            return response({**CANDIDATE,'evidence_claims':[{'fact_id':f['fact_id'],'value':f['value']}]})
        with patch.object(self.planner,'_sdk_chat',new=AsyncMock(side_effect=answer)) as sdk:
            for _ in range(2): self.assertIsNotNone(self.planner.repair(CANDIDATE,FAILURE['error'],{},30.,failure_record=FAILURE))
            self.assertIsNone(self.planner.repair(CANDIDATE,FAILURE['error'],{},30.,failure_record=FAILURE))
            other={**FAILURE,'trial_id':'other_failure'}
            self.assertIsNotNone(self.planner.repair(CANDIDATE,other['error'],{},30.,failure_record=other))
        self.assertEqual(sdk.await_count,3)

    def test_no_harness_or_async_coordinator_imports(self):
        import ast
        path=Path(m.__file__)
        names=[]
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node,ast.ImportFrom): names.append(node.module or '')
            if isinstance(node,ast.Import): names.extend(a.name for a in node.names)
        self.assertNotIn('frankenml_harness',names)
        self.assertNotIn('frankenml_async',names)


if __name__=='__main__': unittest.main()
