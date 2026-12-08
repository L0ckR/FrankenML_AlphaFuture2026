"""Request-local citations; exact stopped response stays rejected. No live calls."""
import ast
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
spec=importlib.util.spec_from_file_location('citation_scope_previous',ROOT/'versions/v41_rev17_empty_decision_wire/src/frankenml_llm.py')
prior=importlib.util.module_from_spec(spec);sys.modules[spec.name]=prior;spec.loader.exec_module(prior)
LOG=ROOT/'experiments/v41_rev12_three_hour_20261025/comparison_three_hour/runs/s20261028/v41/original_classification_shift/task/frankenml_runs/20261025T214753_8619f8ea251d4defbbf401452ec618ec/llm_events.jsonl'
LOG_SHA='c58022dda05aaa37085ea389e72f40d5cd66b3bd530665e6ea7edc683015d6b0'
ENV={'OPENAI_API_KEY':'OFFLINE_ONLY','OPENAI_MODEL':'mimo-v2.6-flash',
    'OPENAI_BASE_URL':'https://opencode.ai/inference/go/openai/v1','FRANKEN_LLM_WIRE_POLICY':'fast_json',
    'FRANKEN_LLM_TOOLKIT':'1','FRANKEN_BUDGET_MODE':'time'}

def captured():
    assert hashlib.sha256(LOG.read_bytes()).hexdigest()==LOG_SHA
    events=[json.loads(x) for x in LOG.read_text().splitlines()]
    payload=next(x['payload'] for x in events if x.get('event')=='request_context' and x.get('call')==10)
    response=next(x for x in events if x.get('event')=='response' and x.get('call')==10)
    return events,payload,response,llm._extract_json(response['response'])

def response(raw):
    return {'model':'mimo-v2.6-flash','choices':[{'message':{'content':json.dumps(raw)},'finish_reason':'stop'}],
        'usage':{'prompt_tokens':20,'completion_tokens':20}}

class CitationScopeTests(unittest.TestCase):
    def setUp(self):
        for guard in (patch.dict(os.environ,ENV,clear=True),
            patch.object(socket.socket,'connect',side_effect=AssertionError('No network')),
            patch.object(transforms.FittedTransforms,'fit',side_effect=AssertionError('No fit'))):
            guard.start();self.addCleanup(guard.stop)

    def test_exact_incident_is_missing_current_fact_not_null_measurement(self):
        events,payload,saved,raw=captured();facts=payload['observed_facts']
        self.assertEqual(saved['status'],'ok')
        self.assertEqual(raw['candidates']['evidence_claims'][-1],{'fact_id':'t006_ffa58388:score','value':None})
        self.assertFalse(any(f['fact_id']=='t006_ffa58388:score' for f in facts))
        self.assertFalse(any(f['value'] is None for f in facts))
        self.assertTrue(any(r['trial_id']=='t006_ffa58388' for r in payload['measured_recipe_catalogue']['entries']))
        old_facts=next(e['payload']['observed_facts'] for e in events if e.get('event')=='request_context' and e.get('call')==9)
        self.assertIn({'fact_id':'t006_ffa58388:score','value':0.6178289105714673},old_facts)
        for module in (prior,llm):
            values,_=module.validate_planner_envelope(raw)
            audit=module.validate_evidence_claims(values[0],facts)
            self.assertFalse(audit['passed']);self.assertEqual(audit['errors'],[
                {'claim_index':1,'reason':'unknown_fact','fact_id':'t006_ffa58388:score'}])
        self.assertEqual([e['call'] for e in events if e['event']=='request'],list(range(1,11)))

    def test_final_projection_uses_only_delivered_facts_without_mutation(self):
        _,payload,_,_=captured();before=copy.deepcopy(payload)
        contract=llm._evidence_claims_response_contract(payload)
        self.assertIn('t006_ffa58388',contract['recipe_ids_without_score_fact'])
        self.assertNotIn('t010_16b872fc',contract['recipe_ids_without_score_fact'])
        self.assertNotIn('score_examples',contract)
        self.assertNotIn('0.6178289105714673',json.dumps(contract))
        self.assertEqual(contract['items']['fact_id_source'],'observed_facts[*].fact_id')
        self.assertEqual(contract['catalogue_basis'],'final_packed_observed_facts')
        self.assertFalse(contract['items']['null_allowed']);self.assertTrue(contract['items']['number_finite'])
        self.assertEqual(contract['items']['value_types'],['number','string','boolean'])
        self.assertEqual(payload,before)
        for option in payload['observed_facts']:
            self.assertTrue(llm.validate_evidence_claims({'evidence_claims':[option]},payload['observed_facts'])['passed'])

    def test_unknown_stale_null_and_wrong_typed_values_remain_rejected(self):
        _,payload,_,_=captured();facts=payload['observed_facts'];known='t010_16b872fc:score'
        for fact,value,reason in [('t006_ffa58388:score',None,'unknown_fact'),
            ('t006_ffa58388:score',0.6178289105714673,'unknown_fact'),
            (known,None,'nonfinite_or_nonscalar_claim'),(known,float('inf'),'nonfinite_or_nonscalar_claim'),
            (known,True,'value_or_type_mismatch'),(known,'0.6333203850237983','value_or_type_mismatch'),
            (known,0.5,'numeric_mismatch')]:
            with self.subTest(fact=fact,value=value):
                result=llm.validate_evidence_claims({'evidence_claims':[{'fact_id':fact,'value':value}]},facts)
                self.assertEqual(result['errors'],[{'claim_index':0,'reason':reason,'fact_id':fact}])

    def test_full_fact_catalogue_remains_authoritative_and_does_not_repair_claims(self):
        _,payload,_,raw=captured();contract=llm._evidence_claims_response_contract(payload)
        other=payload['observed_facts'][0]
        self.assertTrue(llm.validate_evidence_claims({'evidence_claims':[other]},payload['observed_facts'])['passed'])
        before=copy.deepcopy(raw)
        self.assertFalse(llm.validate_evidence_claims(raw['candidates'],payload['observed_facts'])['passed'])
        self.assertEqual(raw,before)
        single={'evidence_claims':[raw['candidates']['evidence_claims'][0]]}
        self.assertTrue(llm.validate_evidence_claims(single,payload['observed_facts'])['passed'])

    def test_unavailable_and_available_scores_follow_current_packet_not_old_contract(self):
        _,payload,_,_=captured();old=llm._evidence_claims_response_contract(payload)
        changed=copy.deepcopy(payload)
        changed['response_constraints']['evidence_claims']=old
        changed['observed_facts']=[f for f in changed['observed_facts'] if f['fact_id']!='t010_16b872fc:score']
        new=llm._evidence_claims_response_contract(changed)
        self.assertIn('t010_16b872fc',new['recipe_ids_without_score_fact'])
        self.assertNotIn('score_examples',new)
        changed['observed_facts'].append({'fact_id':'t006_ffa58388:score','value':0.25})
        updated=llm._evidence_claims_response_contract(changed)
        self.assertNotIn('t006_ffa58388',updated['recipe_ids_without_score_fact'])
        self.assertNotIn('score_examples',updated)

    def test_missing_catalogue_and_empty_observations_do_not_create_scores_or_require_claims(self):
        for catalogue in ({},None,{'state':'explicitly_omitted','entries':[]}):
            payload={'task':{'research_contract':'verified_evidence_v1'},'observed_facts':[],
                'parent_ids':['visible'],'measured_recipe_catalogue':catalogue}
            result=llm._evidence_claims_response_contract(payload)
            self.assertEqual(result['minItems'],0);self.assertNotIn('score_examples',result)
            self.assertEqual(result['recipe_ids_without_score_fact'],['visible'])
            self.assertEqual(llm.validate_planner_envelope({'candidates':[]}),([],[]))
        for bad in (None,float('nan'),float('inf'),[],{}):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                llm._evidence_claims_response_contract({'observed_facts':[{'fact_id':'t:score','value':bad}]})

    def test_exact_response_offline_production_still_rejects_and_blocks_next_request(self):
        _,payload,_,raw=captured();history=json.loads((LOG.parent/'trials.json').read_text())
        with tempfile.TemporaryDirectory() as directory:
            planner=llm.Planner(payload['task'],Path(directory),time.monotonic()+10800,enabled=True,loop='adaptive')
            planner.calls=9;transport=AsyncMock(return_value=response(raw))
            with patch.object(planner,'_compact_payload',return_value=payload),patch.object(planner,'_sdk_chat',new=transport):
                self.assertEqual(planner.propose({},history,history,120,{'max_new_candidates':1},evidence_key='current'),[])
            self.assertEqual(transport.await_count,1);self.assertEqual(planner.calls,10)
            self.assertEqual(planner._terminal_admission_failure['reason'],'ungrounded_evidence')
            with patch.object(planner,'_sdk_chat',new=AsyncMock(side_effect=AssertionError('No request11'))) as blocked:
                for role in ('planner','review','feature_hypothesis','feature_coder','feature_code_repair','repair'):
                    self.assertIsNone(planner._chat(role,{'task':payload['task']},remaining_seconds=120))
                with patch.object(planner,'_compact_payload',return_value=payload):
                    self.assertEqual(planner.propose({},history,history,120,{'max_new_candidates':1},evidence_key='new'),[])
                self.assertEqual(blocked.await_count,0)
            logs=[json.loads(x) for x in (Path(directory)/'llm_events.jsonl').read_text().splitlines()]
            saved=next(e for e in logs if e['event']=='response')
            self.assertEqual(saved['status'],'ok');self.assertEqual(json.loads(saved['response']),raw)
            self.assertEqual([e['call'] for e in logs if e['event']=='request'],[10])

    def test_new_packet_bound_accounting_idempotence_and_raw_facts_preserved(self):
        _,payload,_,_=captured()
        with tempfile.TemporaryDirectory() as directory:
            new=llm.Planner(payload['task'],Path(directory)/'new',time.monotonic()+10800,enabled=False,loop='adaptive')
            previous=prior.Planner(payload['task'],Path(directory)/'old',time.monotonic()+10800,enabled=False,loop='adaptive')
            packed=new._bound_context_payload(copy.deepcopy(payload),'planner')
            old=previous._bound_context_payload(copy.deepcopy(payload),'planner')
            self.assertEqual(packed['observed_facts'],old['observed_facts'])
            self.assertEqual(packed['measured_recipe_catalogue'],old['measured_recipe_catalogue'])
            self.assertEqual(packed['response_constraints']['parent_capabilities'],old['response_constraints']['parent_capabilities'])
            self.assertEqual(packed['response_constraints']['evidence_claims'],llm._evidence_claims_response_contract(packed))
            self.assertEqual(new._bound_context_payload(copy.deepcopy(packed),'planner'),packed)
            self.assertLess(len(json.dumps(packed,separators=(',',':')))-len(json.dumps(old,separators=(',',':'))),1600)

    def test_only_prompt_projection_changes_and_all_guards_are_identical(self):
        old_dir=ROOT/'versions/v41_rev17_empty_decision_wire/src';names=sorted(p.name for p in (HERE/'src').glob('*.py'))
        self.assertEqual(len(names),58)
        self.assertEqual([name for name in names if (HERE/'src'/name).read_bytes()!=(old_dir/name).read_bytes()],['frankenml_candidates.py','frankenml_llm.py','frankenml_supervised_features.py'])
        def functions(path):
            return {n.name:ast.dump(n,include_attributes=False) for n in ast.walk(ast.parse(path.read_text())) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
        before,after=functions(old_dir/'frankenml_llm.py'),functions(HERE/'src/frankenml_llm.py')
        self.assertEqual(set(before),set(after))
        self.assertEqual({name for name in before if before[name]!=after[name]},
            {'_evidence_claims_response_contract','_planner_response_constraints','_output_contract','_system','preflight_candidate_columns','_feature_control_contract'})
        examples=llm._render_planner_response_examples('classification')
        self.assertNotIn('"value":null',examples)


if __name__=='__main__':unittest.main(verbosity=2)
