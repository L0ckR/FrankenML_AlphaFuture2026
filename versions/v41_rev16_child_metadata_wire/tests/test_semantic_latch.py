"""No-network/no-fit semantic rejection and cross-role request latch tests."""
from pathlib import Path
import copy
import ast
import hashlib
import json
import os
import socket
import sys
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, patch

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / 'src'))
import frankenml_llm as llm

ENV = {'OPENAI_API_KEY': 'OFFLINE_SECRET_SENTINEL', 'OPENAI_MODEL': 'mimo-v2.6-flash',
       'OPENAI_BASE_URL': 'https://opencode.ai/inference/go/openai/v1',
       'FRANKEN_LLM_WIRE_POLICY': 'fast_json'}
TASK = {'task_type': 'regression', 'metric': 'rmse'}
ROLES = ('planner', 'review', 'feature_hypothesis', 'feature_coder', 'feature_code_repair', 'repair')
WORK = ROOT / ('experiments/v41_rev6_three_hour_20261025/comparison_three_hour/runs/'
    's20261028/v41/original_regression/task/frankenml_runs/'
    '20261025T140449_f3b7371473db4b49b54d89c130edb147')


def reply(value):
    return {'id': 'offline', 'model': 'mimo-v2.6-flash', 'choices': [{'message': {'content':
        json.dumps(value), 'reasoning_content': 'PRIVATE_REASONING_SENTINEL'}, 'finish_reason': 'stop'}],
        'usage': {'prompt_tokens': 20, 'completion_tokens': 12}}


def candidate(**changes):
    return {'family': 'lightgbm', 'params': {'n_estimators': 50}, 'features': {},
        'target_transform': 'none', 'class_weight_power': 0., 'parent_id': None, 'hypothesis': 'A fixed executable recipe.', **changes}


def events(p):
    return [json.loads(x) for x in (p.work_dir / 'llm_events.jsonl').read_text().splitlines()]


class SemanticLatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.env = patch.dict(os.environ, ENV, clear=True); self.env.start(); self.addCleanup(self.env.stop)
        self.socket = patch.object(socket.socket, 'connect', side_effect=AssertionError('Network forbidden'))
        self.socket.start(); self.addCleanup(self.socket.stop)
        self.p = llm.Planner(TASK, Path(self.tmp.name), time.monotonic()+10800, loop='adaptive', enabled=True)
        self.payload = {'task': TASK, 'profile': {}, 'observed_facts': [],
            'budget': {'max_new_candidates': 1}, 'response_constraints': {'max_candidates': 1}}

    def propose(self, raw, *, history=None, payload=None, task=None):
        if task is not None: self.p.task = task
        mock = AsyncMock(return_value=reply(raw))
        with patch.object(self.p, '_compact_payload', return_value=payload or self.payload), \
                patch.object(self.p, '_sdk_chat', new=mock):
            result = self.p.propose({}, history or [], history or [], 120,
                {'max_new_candidates': 1}, evidence_key='before')
        self.assertEqual(mock.await_count, 1)
        return result

    def assert_all_roles_closed(self, reason):
        failure = copy.deepcopy(self.p._terminal_admission_failure)
        self.assertEqual(failure['reason'], reason)
        self.assertTrue(failure['request_bound']); self.assertFalse(failure['automatic_retry'])
        before = self.p.calls
        with patch.object(self.p, '_sdk_chat', new=AsyncMock(side_effect=AssertionError('Unexpected second transport'))) as mock:
            for role in ROLES:
                self.assertEqual(self.p._call_block_reason(role), 'terminal_admission_failure')
                self.assertIsNone(self.p._chat(role, {'task': TASK}, remaining_seconds=120))
            with patch.object(self.p, '_compact_payload', return_value=self.payload):
                self.assertEqual(self.p.propose({}, [], [], 120, {'max_new_candidates': 1}, evidence_key='new-evidence'), [])
            self.assertEqual(mock.await_count, 0)
        self.assertEqual(self.p.calls, before)
        self.assertEqual(self.p._terminal_admission_failure, failure)
        self.assertFalse(self.p.planning_attempt_status()['retry_allowed'])
        self.assertEqual(self.p.summary()['terminal_admission_failure'], failure)
        logs = events(self.p)
        self.assertEqual(len([e for e in logs if e['event']=='semantic_admission_failure']), 1)
        self.assertNotIn(ENV['OPENAI_API_KEY'], json.dumps(logs))
        self.assertNotIn('PRIVATE_REASONING_SENTINEL', json.dumps(logs))

    def test_captured_call12_fair_catboost_rejects_without_call13(self):
        path = WORK/'llm_events.jsonl'
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
            '1ff118d564af8627faf111b460d83223a4ec6f82976e2a6c3275365544093bb9')
        captured = [json.loads(x) for x in path.read_text().splitlines()]
        response = next(e for e in captured if e['event']=='response' and e.get('call')==12)
        payload = next(e['payload'] for e in captured if e['event']=='request_context' and e.get('call')==12)
        self.assertEqual(hashlib.sha256(response['response'].encode()).hexdigest(),
            '2ccb0103b1e4a069c3ef6fcd1bd8a8bd3cab1943872f57c38b3ff8b7dbd6bd5d')
        history = json.loads((WORK/'trials.json').read_text())
        self.p.calls=11
        self.assertEqual(self.propose(llm._extract_json(response['response']), history=history,
            payload=payload, task=payload['task']), [])
        self.assertEqual(self.p._terminal_admission_failure['call'], 12)
        self.assert_all_roles_closed('feature_request_schema')
        logs = events(self.p)
        self.assertEqual([e['call'] for e in logs if e['event']=='request'], [12])
        # HTTP/schema was successful; the distinct semantic receipt preserves it.
        self.assertEqual([e['status'] for e in logs if e['event']=='response'], ['ok'])
        self.assertEqual([e['status'] for e in logs if e['event']=='request_outcome'], ['ok'])
        self.assertIsNone(self.p._terminal_request_failure)

    def test_unknown_research_action_latches_before_followup(self):
        self.assertEqual(self.propose({'research_actions': [{'tool': 'invented_tool'}]}), [])
        self.assertEqual(self.p.pending_research_actions, [])
        self.assert_all_roles_closed('research_action_schema')

    def test_research_citation_rejection_latches(self):
        task={**TASK, 'research_contract': 'verified_evidence_v1'}
        hist=[{'trial_id':'t0', 'status':'ok','candidate':candidate(),'score':1.,'utility':-1.}]
        raw={'research_actions':[{'tool':'inspect_trial','trial_id':'t0',
            'evidence_claims':[{'fact_id':'missing:score','value':1.}]}]}
        self.assertEqual(self.propose(raw,history=hist,task=task), [])
        self.assert_all_roles_closed('research_action_evidence')

    def test_candidate_citation_rejection_latches(self):
        raw={'candidates':[candidate(evidence_claims=[{'fact_id':'missing:score','value':1.}])]}
        self.assertEqual(self.propose(raw,task={**TASK,'research_contract':'verified_evidence_v1'}), [])
        self.assert_all_roles_closed('ungrounded_evidence')

    def test_queue_invalid_candidate_latches_original_planner_request(self):
        with patch.object(self.p,'_sdk_chat',new=AsyncMock(return_value=reply({'candidates':[]}))):
            self.p._chat('planner', self.payload,remaining_seconds=120)
        req=copy.deepcopy(self.p._last_successful_request)
        self.p.record_proposal_rejections([{'reason':'invalid_candidate'}],[candidate()],req)
        self.assertEqual(self.p._terminal_admission_failure['stage'],'queue')
        self.assert_all_roles_closed('invalid_candidate')

    def test_nonfatal_queue_budget_and_quality_feedback_does_not_latch(self):
        for reason in ('builtin_duplicate','seen_duplicate','queued_duplicate','queue_metadata_capacity',
                       'queue_full','secondary_quality_rejected','confirmation_worse'):
            self.p.record_proposal_rejections([{'reason':reason}],[candidate()],{})
        for reason in ('research_followup_budget','codegen_followup_budget',
                       'repair_evidence_unavailable'):
            self.p._reject_proposal(reason,'No current protected resource')
        self.assertIsNone(self.p._terminal_admission_failure)
        with patch.object(self.p,'_sdk_chat',new=AsyncMock(return_value=reply({'candidates':[]}))) as mock:
            self.assertEqual(self.p._chat('planner',self.payload,remaining_seconds=120),{'candidates':[]})
        self.assertEqual(mock.await_count,1)

    def test_actual_empty_budget_guard_is_nonfatal(self):
        with patch.object(self.p,'budget_status',return_value={'calls_remaining':0,
                'calls_reserved_for_review':0,'additional_reserved_calls':0,'output_tokens_remaining':0}):
            gen=self.p._propose_steps({},[],[],120,{'max_new_candidates':1})
            with patch.object(self.p,'_compact_payload',return_value=self.payload):next(gen)
            with self.assertRaises(StopIteration) as done:
                gen.send({'research_actions':[{'tool':'invented_tool'}]})
        self.assertEqual(done.exception.value,[])
        self.assertIsNone(self.p._terminal_admission_failure)
        self.assertEqual(self.p.candidate_rejections_by_reason,{'research_followup_budget':1})

    def test_valid_candidate_and_later_response_still_work(self):
        out=self.propose({'candidates':[candidate()]});self.assertEqual(len(out),1)
        self.assertIsNone(self.p._terminal_admission_failure)
        with patch.object(self.p,'_sdk_chat',new=AsyncMock(return_value=reply({'candidates':[]}))) as mock:
            self.p._chat('planner',self.payload,remaining_seconds=120)
        self.assertEqual(mock.await_count,1);self.assertEqual(self.p.calls,2)

    def test_coder_ast_failure_does_not_issue_automatic_repair(self):
        raw={'feature_code':'import os\ndef transform(X):\n    return X'}
        with patch.object(self.p,'_compact_role_payload',side_effect=lambda p,*a,**k:p), \
                patch.object(self.p,'_sdk_chat',new=AsyncMock(return_value=reply(raw))) as mock:
            result=self.p.code_features(candidate(feature_request='A row-wise feature.'),{},120)
        self.assertEqual(mock.await_count,1);self.assertNotIn('feature_code',result)
        self.assertIn('feature_code_rejected',result)
        self.assert_all_roles_closed('feature_ast_validation')

    def test_repair_invalid_candidate_latches(self):
        invalid=candidate(family='catboost',params={'residual_loss':'fair'})
        with patch.object(self.p,'_compact_role_payload',side_effect=lambda p,*a,**k:p), \
                patch.object(self.p,'_sdk_chat',new=AsyncMock(return_value=reply(invalid))) as mock:
            result=self.p.repair(candidate(),'fixed historical error',{},120)
        self.assertIsNone(result);self.assertEqual(mock.await_count,1)
        self.assert_all_roles_closed('repair_candidate_schema')

    def test_monitor_fatal_taxonomy_is_a_subset_of_local_latch(self):
        path=ROOT/'scripts/v41_rev6_monitor_safety.py'
        module=ast.parse(path.read_text())
        value=next(node.value for node in module.body if isinstance(node,ast.Assign)
            and any(isinstance(t,ast.Name) and t.id=='PLANNER_CONTRACT_REJECTIONS' for t in node.targets))
        frozen_fatal=ast.literal_eval(value.args[0])
        self.assertTrue(frozen_fatal <= llm._FATAL_ADMISSION_REASONS)

    def test_delivered_zero_candidate_allowance_breach_is_fatal(self):
        payload=copy.deepcopy(self.payload);payload['budget']['max_new_candidates']=0
        payload['response_constraints']['max_candidates']=0
        with patch.object(self.p,'_compact_payload',return_value=payload), \
                patch.object(self.p,'_sdk_chat',new=AsyncMock(return_value=reply({'candidates':[candidate()]}))) as mock:
            self.assertEqual(self.p.propose({},[],[],120,{'max_new_candidates':0},evidence_key='zero'),[])
        self.assertEqual(mock.await_count,1)
        self.assert_all_roles_closed('planner_batch_budget')

    def test_invalid_review_citations_are_terminal_without_changing_selection(self):
        payload=copy.deepcopy(self.payload);payload['evidence']=[{'trial_id':'t0','score':1.,'utility':-1.}]
        payload['observed_facts']=[{'fact_id':'t0:score','value':1.}]
        self.p.toolkit_enabled=False
        raw={'summary':'A review.','reviewed_trial_ids':['t0'],
             'evidence_claims':[{'fact_id':'not_delivered:score','value':1.}]}
        with patch.object(self.p,'_compact_payload',return_value=payload), \
                patch.object(self.p,'_bound_context_payload',side_effect=lambda p,*a,**k:p), \
                patch.object(self.p,'_sdk_chat',new=AsyncMock(return_value=reply(raw))) as mock:
            result=self.p.review({},[],[],120)
        self.assertEqual(result['status'],'rejected_evidence');self.assertFalse(result['selection_changed'])
        self.assertEqual(mock.await_count,1)
        self.assert_all_roles_closed('review_evidence_invalid')

    def test_first_semantic_failure_not_overwritten_by_later_report(self):
        self.propose({'research_actions':[{'tool':'invented_tool'}]})
        initial=copy.deepcopy(self.p._terminal_admission_failure)
        self.p._reject_proposal('candidate_schema','Another invalid value',candidate())
        self.assertEqual(self.p._terminal_admission_failure,initial)

    def test_transport_failure_does_not_gain_a_fake_semantic_failure(self):
        with patch.object(self.p,'_sdk_chat',new=AsyncMock(side_effect=TimeoutError('controlled timeout'))) as mock:
            self.assertIsNone(self.p._chat('planner',self.payload,remaining_seconds=120))
        self.p._reject_proposal('candidate_schema','Missing response is not a new response')
        self.assertIsNone(self.p._terminal_admission_failure)
        self.assertEqual(mock.await_count,1);self.assertIsNotNone(self.p._terminal_request_failure)

if __name__ == '__main__':unittest.main(verbosity=2)
