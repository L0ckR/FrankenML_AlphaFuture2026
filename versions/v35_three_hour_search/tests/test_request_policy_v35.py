"""Measured fake-clock request lifecycle: no API calls, training or credentials."""
import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import frankenml_llm as llm
from frankenml_request_policy import RequestPolicy


def response(text='{"candidates":[]}', finish='stop'):
    return {'model':'mimo-v2.6-flash','choices':[{'message':{'content':text},'finish_reason':finish}],
        'usage':{'prompt_tokens':100,'completion_tokens':300}}


class FailureAllowanceTests(unittest.TestCase):
    def test_three_hour_allowance_and_two_timeouts_do_not_add_cooldown(self):
        p=RequestPolicy(100.,global_deadline=10720.)
        self.assertEqual(p.summary('planner',100.)['ordinary_failed_wall_budget_seconds'],1593.)
        self.assertEqual(p.summary('review',100.)['review_failed_wall_budget_seconds'],120.)
        for i in range(1,7):
            now=100.+i*125.
            p.record('planner',now,120.,failed=True,failure_kind='transient')
            self.assertIsNone(p.block_reason('planner',now))
            self.assertEqual(p.next_retry_seconds('planner',now),0.)
            self.assertEqual(p.request_seconds('planner',now,now+150.),120.)
        summary=p.summary('planner',now)
        self.assertEqual(summary['failure_categories'],{'transient':{'calls':6,'wall_seconds':720.}})
        self.assertEqual(summary['failed_wall_seconds'],720.)

    def test_budget_depletion_is_explicit_and_late_recovery_is_reserved(self):
        p=RequestPolicy(0.,global_deadline=10620.)
        p.record('planner',2000.,1320.,failed=True,failure_kind='transient')
        self.assertEqual(p.block_reason('planner',2000.),'failed_wall_budget_deferred')
        self.assertEqual(p.next_retry_seconds('planner',2000.),3310.)
        self.assertEqual(p.request_seconds('planner',2000.,2150.),0.)
        self.assertEqual(p.request_seconds('planner',5310.,5460.),120.)
        p.record('planner',5430.,120.,failed=True,failure_kind='transient')
        self.assertEqual(p.block_reason('planner',5430.),'failed_wall_budget_deferred')
        self.assertEqual(p.request_seconds('planner',8496.,8646.),120.)
        p.record('planner',8616.,120.,failed=True,failure_kind='transient')
        self.assertEqual(p.block_reason('planner',8616.),'failed_wall_budget_exhausted')
        self.assertEqual(p.request_seconds('review',8616.,8736.),120.)
        p.record('review',8736.,120.,failed=True,failure_kind='transient')
        self.assertEqual(p.block_reason('review',8736.),'review_failed_wall_budget_exhausted')
        self.assertEqual(p.failed_wall_seconds,1680.)
        self.assertLessEqual(p.failed_wall_seconds,1593.+120.)
        json.dumps(p.summary('planner',8736.),allow_nan=False)

    def test_slow_success_preserves_failed_budget_and_records_actual_latency(self):
        p=RequestPolicy(0.,global_deadline=10800.)
        p.record('planner',120.,120.,failed=True,failure_kind='transient')
        before=p.summary('planner',125.)['currently_available_failed_wall_seconds']
        p.record('planner',241.,116.,failed=False)
        p.record('planner',341.,100.,failed=False)
        after=p.summary('planner',341.)
        self.assertEqual(after['currently_available_failed_wall_seconds'],before)
        self.assertEqual(after['successful_wall_seconds'],216.)
        self.assertEqual(after['successful_calls'],2)
        self.assertEqual(after['measured_calls'],3)
        self.assertEqual(after['last_elapsed_seconds'],100.)
        self.assertEqual(after['maximum_elapsed_seconds'],120.)
        self.assertEqual(after['failed_wall_seconds'],120.)

    def test_owner_role_and_global_deadlines_never_extend(self):
        p=RequestPolicy(10.,global_deadline=10810.)
        for now,end,allowance in ((10.,100.,15.),(10000.,10040.,900.),(10808.,10810.,900.)):
            role=p.role_deadline('planner',now,end,allowance)
            timeout=p.request_seconds('planner',now,role)
            self.assertLessEqual(role,end-1.)
            self.assertLessEqual(role,now+allowance)
            self.assertLessEqual(now+timeout,min(end-1.,now+150.))
        self.assertEqual(p.role_deadline('planner',10.,900.,float('nan')),10.)
        self.assertEqual(p.request_seconds('planner',10810.,11000.),0.)

    def test_elapsed_overrun_and_cancel_are_measured_not_forgiven(self):
        p=RequestPolicy(0.,global_deadline=10800.)
        p.record('planner',200.,200.,failed=True,cancelled=True)
        s=p.summary('planner',200.)
        self.assertEqual(s['cancelled_wall_seconds'],200.)
        self.assertEqual(s['failed_wall_seconds'],200.)
        self.assertEqual(s['failure_categories'],{'cancelled':{'calls':1,'wall_seconds':200.}})
        for value in (float('nan'),float('inf'),-1.):
            with self.assertRaises(ValueError):p.record('planner',200.,value,failed=True)
        self.assertEqual(p.failed_wall_seconds,200.)
        with self.assertRaises(ValueError):RequestPolicy(0.,global_deadline=float('inf'))


class PlannerWirePolicyTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        env=patch.dict(os.environ,{'OPENAI_API_KEY':'synthetic-key','OPENAI_MODEL':'mimo-v2.6-flash',
            'OPENAI_BASE_URL':'https://opencode.ai/inference/go/openai/v1'},clear=True)
        env.start();self.addCleanup(env.stop)
        self.now=100.
        clock=patch.object(llm.time,'monotonic',side_effect=lambda:self.now)
        clock.start();self.addCleanup(clock.stop)
        self.planner=llm.Planner({'task_type':'classification','metric':'macro_f1'},Path(self.temp.name),10720.,loop='adaptive')

    def events(self):
        return [json.loads(line) for line in (Path(self.temp.name)/'llm_events.jsonl').read_text().splitlines()]

    def test_timeouts_retry_after_bounded_transport_cadence_then_116_second_success(self):
        seen=[]
        async def exchange(body,timeout):
            seen.append(timeout)
            self.assertEqual(body['max_completion_tokens'],8192)
            self.assertEqual(body['model'],'mimo-v2.6-flash')
            if len(seen)<=3:
                self.now+=timeout
                raise TimeoutError('synthetic outage')
            self.now+=116.
            return response()
        with patch.object(self.planner,'_sdk_chat',exchange),patch.object(llm.time,'sleep',side_effect=AssertionError('owner sleep')):
            for i in range(3):
                self.assertIsNone(self.planner._chat('planner',{},system='JSON',remaining_seconds=180.))
                delay=self.planner.recovery_status()['next_retry_seconds']
                self.assertGreater(delay,0.);self.assertLessEqual(delay,60.)
                self.assertIsNone(self.planner._chat('planner',{},system='JSON',remaining_seconds=180.))
                self.assertEqual(len(seen),i+1)
                self.now+=delay+.01
            self.assertEqual(self.planner._chat('planner',{},system='JSON',remaining_seconds=180.),{'candidates':[]})
        self.assertEqual(len(seen),4)
        for value in seen:self.assertAlmostEqual(value,120.)
        self.assertFalse(self.planner._provider_rejected_configuration)
        policy=self.planner.recovery_status()['request_policy']
        self.assertEqual(policy['failed_wall_seconds'],360.)
        self.assertEqual(policy['successful_wall_seconds'],116.)
        self.assertEqual(policy['failure_categories'],{'transient':{'calls':3,'wall_seconds':360.}})
        outcomes=[e for e in self.events() if e['event']=='request_outcome']
        self.assertEqual(len(outcomes),4)
        self.assertAlmostEqual(outcomes[-1]['elapsed_seconds'],116.)
        self.assertEqual(outcomes[-1]['recovery']['next_retry_seconds'],0.)
        self.assertNotIn('synthetic-key',json.dumps(self.events()))

    def test_expensive_schema_repair_shares_role_deadline_and_not_transport_backoff(self):
        seen=[]
        async def exchange(body,timeout):
            seen.append(timeout)
            self.now+=100. if len(seen)==1 else 20.
            return response('invalid' if len(seen)==1 else '{"candidates":[]}')
        with patch.object(self.planner,'_sdk_chat',exchange):
            self.assertEqual(self.planner._chat('planner',{},system='JSON',remaining_seconds=600.),{'candidates':[]})
        self.assertEqual(seen,[120.,50.])
        summary=self.planner._request_policy.summary('planner',self.now)
        self.assertEqual(summary['failure_categories'],{'schema':{'calls':1,'wall_seconds':100.}})
        self.assertEqual(summary['successful_wall_seconds'],20.)
        self.assertEqual(self.planner.recovery_status()['next_retry_seconds'],0.)

    def test_repeated_fast_schema_failures_are_three_attempts_then_role_cooldown(self):
        calls=[]
        async def exchange(body,timeout):
            calls.append(timeout);self.now+=1.;return response('invalid')
        with patch.object(self.planner,'_sdk_chat',exchange):
            self.assertIsNone(self.planner._chat('planner',{},system='JSON',remaining_seconds=180.))
            self.assertEqual(len(calls),3)
            self.assertIsNone(self.planner._chat('planner',{},system='JSON',remaining_seconds=180.))
            self.assertEqual(len(calls),3)
        state=self.planner.recovery_status()
        self.assertGreater(state['next_retry_seconds'],0.)
        self.assertLessEqual(state['next_retry_seconds'],30.)
        self.assertEqual(state['request_policy']['failure_categories'],{'schema':{'calls':3,'wall_seconds':3.}})
        self.assertFalse(self.planner._provider_rejected_configuration)

    def test_budget_wait_is_not_permanent_provider_failure_and_review_keeps_own_reserve(self):
        p=self.planner._request_policy
        p.record('planner',self.now,1320.,failed=True,failure_kind='transient')
        self.assertEqual(self.planner._call_block_reason('planner'),'failed_wall_budget_deferred')
        self.assertIsNone(self.planner._call_block_reason('review'))
        self.assertFalse(self.planner._provider_rejected_configuration)
        self.now=5410.
        self.assertIsNone(self.planner._call_block_reason('planner'))
        p.record('planner',self.now,120.,failed=True,failure_kind='transient')
        self.now=8596.
        p.record('planner',self.now,120.,failed=True,failure_kind='transient')
        self.assertEqual(self.planner._call_block_reason('planner'),'failed_wall_budget_exhausted')
        seen=[]
        async def review(body,timeout):
            seen.append(timeout);self.now+=3.;return response('{"summary":"Synthetic","evidence_claims":[]}')
        with patch.object(self.planner,'_sdk_chat',review):
            self.assertIsNotNone(self.planner._chat('review',{},system='JSON',remaining_seconds=25.))
        self.assertEqual(seen,[25.])
        self.assertFalse(self.planner._provider_rejected_configuration)

    def test_final_owner_allowance_cancels_without_overrunning_shutdown(self):
        self.now=10708.;seen=[]
        async def timeout(body,allowance):
            seen.append(allowance);self.now+=allowance;raise TimeoutError('synthetic total deadline')
        with patch.object(self.planner,'_sdk_chat',timeout):
            self.assertIsNone(self.planner._chat('planner',{},system='JSON',remaining_seconds=600.))
            self.assertIsNone(self.planner._chat('review',{},system='JSON',remaining_seconds=600.))
        self.assertEqual(seen,[11.])
        self.assertLessEqual(self.now,self.planner.deadline-1.)


class TransportDeadlineTests(unittest.TestCase):
    def test_absolute_deadline_and_zero_sdk_retries_are_unchanged(self):
        cancelled=[];kwargs=[]
        class Client:
            def __init__(self,**values):
                kwargs.append(values)
                self.chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))
            async def __aenter__(self):return self
            async def __aexit__(self,*args):return False
            async def create(self,**values):
                try:
                    while True:await asyncio.sleep(.005)
                finally:cancelled.append(True)
        request=llm._HTTPRequest('{}','synthetic','https://invalid.example','{}',llm.time.monotonic()+.03,'synthetic')
        with patch.dict(sys.modules,{'openai':types.SimpleNamespace(AsyncOpenAI=Client)}):
            with self.assertRaises(TimeoutError):asyncio.run(llm._http_request(request))
        self.assertEqual(cancelled,[True]);self.assertEqual(kwargs[0]['max_retries'],0)


if __name__=='__main__':unittest.main()
