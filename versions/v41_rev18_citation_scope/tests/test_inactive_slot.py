"""Exact incident replay and narrow inactive-null compatibility, offline only."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, patch

HERE=Path(__file__).resolve().parents[1];ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE/'src'))
import frankenml_llm as llm
import frankenml_fitted_transforms as transforms
spec=importlib.util.spec_from_file_location('inactive_parent_llm',ROOT/'versions/v41_rev14_feature_contract/src/frankenml_llm.py')
prior=importlib.util.module_from_spec(spec);sys.modules[spec.name]=prior;spec.loader.exec_module(prior)
ENV={'OPENAI_API_KEY':'OFFLINE_ONLY','OPENAI_MODEL':'mimo-v2.6-flash',
    'OPENAI_BASE_URL':'https://opencode.ai/inference/go/openai/v1',
    'FRANKEN_LLM_WIRE_POLICY':'fast_json','FRANKEN_LLM_TOOLKIT':'1','FRANKEN_BUDGET_MODE':'time'}
LOG=ROOT/'experiments/v41_rev9_three_hour_20261025/comparison_three_hour/runs/s20261028/v41/original_classification_shift/task/frankenml_runs/20261025T183336_0589f41817db4cc8ad9e8bd02a3aaf9b/llm_events.jsonl'
LOG_SHA='b6f0d8b8d7584b413d31d5f79e32874f3036225acc4af2f18d7c632a37d8f5d3'
def digest(v):return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def captured():
    assert hashlib.sha256(LOG.read_bytes()).hexdigest()==LOG_SHA
    rows=[json.loads(line) for line in LOG.read_text().splitlines()]
    response=next(r for r in rows if r.get('event')=='response' and r.get('call')==2)
    payload=next(r['payload'] for r in rows if r.get('event')=='request_context' and r.get('call')==2)
    return response,llm._extract_json(response['response_excerpt']),payload,json.loads((LOG.parent/'trials.json').read_text())
def reply(raw):return {'choices':[{'message':{'content':json.dumps(raw)},'finish_reason':'stop'}],
    'usage':{'prompt_tokens':20,'completion_tokens':100}}

class InactiveSlotTests(unittest.TestCase):
    def setUp(self):
        for guard in (patch.dict(os.environ,ENV,clear=True),
            patch.object(socket.socket,'connect',side_effect=AssertionError('No network')),
            patch.object(transforms.FittedTransforms,'fit',side_effect=AssertionError('No fit'))):
            guard.start();self.addCleanup(guard.stop)
    def test_exact_incident_is_valid_json_but_old_envelope_rejected(self):
        response,raw,_,_=captured()
        self.assertEqual(response['status'],'error');self.assertIsNone(raw['candidates'])
        self.assertEqual(raw['research_actions']['tool'],'inspect_data')
        with self.assertRaises(ValueError):prior.validate_planner_envelope(raw)
        values,actions=llm.validate_planner_envelope(raw)
        self.assertEqual(values,[]);self.assertEqual(actions,[raw['research_actions']])
    def test_symmetric_singleton_normalization_preserves_every_active_value(self):
        item={'field':None,'nested':{'x':[1,False,None,{'p':'value'}]},'empty':{}}
        for active_key,inactive_key in [('candidates','research_actions'),('research_actions','candidates')]:
            for container in (item,[item]):
                raw={inactive_key:None,active_key:copy.deepcopy(container)};before=copy.deepcopy(raw)
                result=llm.validate_planner_envelope(raw)
                self.assertEqual(result[0 if active_key=='candidates' else 1],[item]);self.assertEqual(raw,before)
                self.assertEqual(result,llm.validate_planner_envelope({inactive_key:[],active_key:container}))
    def test_reject_null_only_and_partial_empty_or_malformed_active_containers(self):
        for key,other in [('candidates','research_actions'),('research_actions','candidates')]:
            # Rev17's exact both-null exception has its own strict tests.
            for active in ({},[],[{}],[None],True,False,0,1,'action',[[{'tool':'inspect_data'}]],[{'x':1},{}],[{'x':1},{'y':2}],[{'x':1},'bad']):
                raw={key:None,other:active}
                with self.subTest(raw=raw),self.assertRaises(ValueError):llm.validate_planner_envelope(raw)
                self.assertFalse(llm._response_schema('planner',raw))
            with self.assertRaises(ValueError):llm.validate_planner_envelope({key:None})
            with self.assertRaises(ValueError):llm.validate_planner_envelope({key:None,other:{'x':1},'extra':None})
    def test_mixed_active_roots_still_rejected(self):
        for first in ({'x':1},[{'x':1}]):
            for second in ({'y':2},[{'y':2}]):
                with self.assertRaises(ValueError):llm.validate_planner_envelope({'candidates':first,'research_actions':second})
    def test_v2_receipt_binds_raw_null_and_canonical_empty_slot(self):
        _,raw,_,_=captured();before=copy.deepcopy(raw);canonical={'candidates':[],'research_actions':[raw['research_actions']]}
        receipt=llm.planner_envelope_receipt(raw)
        self.assertEqual(receipt,{'schema_version':2,'rule':'inactive_null_single_decision_v1',
            'raw_envelope_sha256':digest(raw),'canonical_envelope_sha256':digest(canonical),
            'operations':[{'path':'candidates','rule':'inactive_null_to_empty_array_v1','source_value_sha256':digest(None),'target_value_sha256':digest([])},
                {'path':'research_actions','rule':'object_to_singleton_array','source_value_sha256':digest(raw['research_actions'])}]})
        self.assertEqual(raw,before)
        changed=copy.deepcopy(raw);changed['research_actions']['columns'][0]='different'
        self.assertNotEqual(llm.planner_envelope_receipt(changed)['canonical_envelope_sha256'],receipt['canonical_envelope_sha256'])
    def test_nonnull_receipt_v1_remains_identical(self):
        _,raw,_,_=captured();item=raw['research_actions']
        for value in ({'candidates':[]},{'research_actions':item},{'research_actions':[item]},
            {'candidates':[],'research_actions':item},{'candidates':{'x':None},'research_actions':[]}):
            self.assertEqual(llm.planner_envelope_receipt(value),prior.planner_envelope_receipt(value))
    def production(self,raw,directory):
        _,_,payload,history=captured()
        p=llm.Planner(payload['task'],Path(directory),time.monotonic()+10800,enabled=True,loop='adaptive');p.calls=1
        sdk=AsyncMock(return_value=reply(raw))
        with patch.object(p,'_compact_payload',return_value=copy.deepcopy(payload)),patch.object(p,'_sdk_chat',new=sdk):
            candidates=p.propose({},history,history,120,{'max_new_candidates':1},evidence_key='bounded')
        self.assertEqual(sdk.await_count,1)
        return p,candidates,[json.loads(line) for line in (Path(directory)/'llm_events.jsonl').read_text().splitlines()]
    def test_exact_full_production_tool_admission_and_raw_provenance(self):
        _,raw,_,_=captured()
        with tempfile.TemporaryDirectory() as directory:
            p,candidates,events=self.production(raw,directory)
            self.assertEqual(candidates,[]);self.assertEqual(len(p.pending_research_actions),1)
            action=p.pending_research_actions[0];self.assertEqual(action['tool'],'inspect_data')
            self.assertEqual(action['columns'],raw['research_actions']['columns'])
            self.assertEqual(action['evidence_claims'],raw['research_actions']['evidence_claims'])
            self.assertTrue(action['evidence_audit']['passed']);self.assertIsNone(p._terminal_admission_failure)
            response=next(e for e in events if e['event']=='response')
            self.assertEqual(response['status'],'ok');self.assertEqual(json.loads(response['response']),raw)
            self.assertEqual(response['planner_envelope'],llm.planner_envelope_receipt(raw))
            self.assertFalse(any(e['event']=='proposal_normalized' for e in events))
    def test_invalid_active_tool_or_citations_still_fatal_without_retry(self):
        _,raw,_,_=captured()
        for mutation in ('unknown_tool','invalid_columns','empty_claims','forged_claim'):
            changed=copy.deepcopy(raw);action=changed['research_actions']
            if mutation=='unknown_tool':action['tool']='invented'
            if mutation=='invalid_columns':action['columns']=[{}]
            if mutation=='empty_claims':action['evidence_claims']=[]
            if mutation=='forged_claim':action['evidence_claims'][0]['value']+=1
            with self.subTest(mutation=mutation),tempfile.TemporaryDirectory() as directory:
                p,candidates,events=self.production(changed,directory)
                self.assertEqual(candidates,[]);self.assertEqual(p.pending_research_actions,[])
                self.assertIsNotNone(p._terminal_admission_failure)
                self.assertIn(p._terminal_admission_failure['reason'],('research_action_schema','research_action_evidence'))
                with patch.object(p,'_sdk_chat',new=AsyncMock(side_effect=AssertionError('No retry'))):
                    for role in ('planner','review','feature_coder','feature_code_repair','feature_hypothesis','repair'):
                        self.assertIsNone(p._chat(role,{'task':p.task},remaining_seconds=120))
                self.assertEqual(p.calls,2)
    def test_preexisting_extra_action_key_handling_is_identical(self):
        # Production historically projects recognized action fields. Envelope
        # normalization must neither tighten nor broaden that separate policy.
        _,raw,_,_=captured();raw['research_actions']['unsupported_control']=1
        canonical=copy.deepcopy(raw);canonical['candidates']=[]
        results=[]
        for value in (raw,canonical):
            with tempfile.TemporaryDirectory() as directory:
                p,candidates,events=self.production(value,directory)
                self.assertIsNone(p._terminal_admission_failure)
                self.assertEqual(candidates,[]);self.assertEqual(len(p.pending_research_actions),1)
                action=copy.deepcopy(p.pending_research_actions[0])
                action.pop('proposal_provenance',None)
                results.append(action)
        self.assertEqual(results[0],results[1])
    def test_invalid_active_candidate_still_fails_full_admission(self):
        raw={'candidates':{'parent_id':'not_observed','overrides':{},'hypothesis':'A test.','evidence_claims':[]},'research_actions':None}
        with tempfile.TemporaryDirectory() as directory:
            p,candidates,events=self.production(raw,directory)
            self.assertEqual(candidates,[]);self.assertEqual(p.pending_research_actions,[])
            self.assertIsNotNone(p._terminal_admission_failure)
            self.assertFalse(any(e['event']=='proposal_normalized' for e in events))
    def test_valid_candidate_nullable_and_canonical_full_admission_match(self):
        task={'task_type':'regression','metric':'rmse'}
        item={'family':'lightgbm','params':{'n_estimators':50},'features':{},
            'target_transform':'none','class_weight_power':0.,'parent_id':None,
            'hypothesis':'A fixed, independently testable recipe.'}
        payload={'task':task,'profile':{},'observed_facts':[],'response_constraints':{'max_candidates':1}}
        accepted=[]
        for inactive in (None,[]):
            for active in (item,[item]):
                raw={'candidates':copy.deepcopy(active),'research_actions':inactive}
                with tempfile.TemporaryDirectory() as directory:
                    p=llm.Planner(task,Path(directory),time.monotonic()+10800,enabled=False,loop='adaptive')
                    with patch.object(p,'_compact_payload',return_value=copy.deepcopy(payload)):
                        gen=p._propose_steps({},[],[],120,{'max_new_candidates':1});next(gen)
                        with self.assertRaises(StopIteration) as done:gen.send(raw)
                    self.assertEqual(len(done.exception.value),1);self.assertIsNone(p._terminal_admission_failure)
                    accepted.append(done.exception.value)
        self.assertTrue(all(value==accepted[0] for value in accepted))
    def test_invalid_null_envelopes_cannot_reach_admission_or_followup_api(self):
        _,raw,_,_=captured();active=raw['research_actions']
        cases=[{'candidates':None},
            {'candidates':None,'research_actions':[]},{'candidates':None,'research_actions':{}},
            {'candidates':None,'research_actions':[active,active]},
            {'candidates':None,'research_actions':active,'extra':None}]
        for value in cases:
            with self.subTest(value=value),tempfile.TemporaryDirectory() as directory:
                p,candidates,events=self.production(value,directory)
                self.assertEqual(candidates,[]);self.assertEqual(p.pending_research_actions,[])
                self.assertIsNotNone(p._terminal_request_failure)
                self.assertFalse(any(e['event']=='proposal_normalized' for e in events))
                with patch.object(p,'_sdk_chat',new=AsyncMock(side_effect=AssertionError('No retry'))):
                    self.assertIsNone(p._chat('planner',{'task':p.task},remaining_seconds=120))
                self.assertEqual(p.calls,2)
    def test_stop_and_nonplanner_contracts_unchanged(self):
        self.assertEqual(llm.validate_planner_envelope({'candidates':[]}),( [], [] ))
        _,raw,_,_=captured()
        for role in ('review','feature_coder','feature_code_repair','feature_hypothesis','repair'):
            self.assertEqual(llm._response_schema(role,raw),prior._response_schema(role,raw))

if __name__=='__main__':unittest.main(verbosity=2)
