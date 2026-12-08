"""Independent exact singleton-container projection, admission and trace tests."""
from __future__ import annotations
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import unittest
import zipfile
from unittest.mock import AsyncMock, patch

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / 'src'))
import frankenml_llm as llm

base_path = ROOT/'versions/v41_rev11_atomic_planner/tests/test_atomic_planner.py'
spec = importlib.util.spec_from_file_location('_inherited_atomic_tests', base_path)
base = importlib.util.module_from_spec(spec); spec.loader.exec_module(base)
base.llm = llm; base.HERE = HERE
AtomicEnvelopeTests = base.AtomicEnvelopeTests
class TerminalFailureTests(base.TerminalFailureTests):
    def test_only_llm_differs_from_exact_parent_execution_modules_unchanged(self):
        # Keep inherited override name; rev19 deliberately changes three modules.
        parent=ROOT/'submissions/frankenml_solution_v41_rev14_feature_contract_candidate_flat.zip'
        self.assertEqual(hashlib.sha256(parent.read_bytes()).hexdigest(),
            '366cd06d1e763c619bafedd35104608f8a9a9237a620aaf760e218bfd935e150')
        with zipfile.ZipFile(parent) as archive:
            self.assertEqual(set(archive.namelist()),{p.name for p in (HERE/'src').glob('*.py')})
            self.assertEqual([name for name in sorted(archive.namelist())
                if archive.read(name)!=(HERE/'src'/name).read_bytes()],['frankenml_candidates.py', 'frankenml_llm.py', 'frankenml_supervised_features.py'])


def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


class SingletonEnvelopeTests(unittest.TestCase):
    def test_object_and_single_array_same_exact_objects_and_input_unchanged(self):
        for key in ('candidates','research_actions'):
            item={'parent_id':'observed','overrides':{'features':{'pairwise':[['a','b']]}},'value':None}
            direct={key:copy.deepcopy(item)}; legacy={key:[copy.deepcopy(item)]}
            a,b=copy.deepcopy(direct),copy.deepcopy(legacy)
            self.assertEqual(llm.validate_planner_envelope(direct),llm.validate_planner_envelope(legacy))
            self.assertEqual(direct,a);self.assertEqual(legacy,b)
            canonical=llm.validate_planner_envelope(direct)[0 if key=='candidates' else 1]
            self.assertEqual(canonical,[item]);self.assertEqual(len(canonical),1)

    def test_invalid_null_empty_dict_scalars_batches_and_ambiguous_roots_fail(self):
        for value in (None,{},True,1,'candidate',[None],['hypothesis'],[{},{}]):
            for key in ('candidates','research_actions'):
                with self.subTest(key=key,value=value),self.assertRaises(ValueError):
                    llm.validate_planner_envelope({key:value})
        for value in ({'candidate':{'x':1}}, {'candidates':{'x':1},'research_actions':{'tool':'inspect_trial'}},
                {'candidates':[{'x':1},{'x':2}]},{'candidates':[{'x':1},'hypothesis\':']}):
            with self.subTest(value=value),self.assertRaises(ValueError):llm.validate_planner_envelope(value)
        self.assertEqual(llm.validate_planner_envelope({'candidates':[]}),( [], [] ))

    def test_receipt_binds_full_raw_and_exact_canonical_container_only(self):
        item={'parent_id':'p','overrides':{'params':{'n_estimators':100}},'hypothesis':'Measured rationale',
            'evidence_claims':[{'fact_id':'p:score','value':3.0}]}
        raw={'candidates':item};legacy={'candidates':[item]}
        receipt=llm.planner_envelope_receipt(raw)
        self.assertEqual(receipt,{'schema_version':1,'rule':'singleton_decision_container_v1',
            'raw_envelope_sha256':digest(raw),'canonical_envelope_sha256':digest(legacy),
            'operations':[{'path':'candidates','rule':'object_to_singleton_array','source_value_sha256':digest(item)}]})
        unchanged=llm.planner_envelope_receipt(legacy)
        self.assertEqual(unchanged['operations'],[])
        self.assertEqual(unchanged['raw_envelope_sha256'],unchanged['canonical_envelope_sha256'])
        changed=copy.deepcopy(raw);changed['candidates']['overrides']['params']['n_estimators']=101
        self.assertNotEqual(llm.planner_envelope_receipt(changed)['raw_envelope_sha256'],receipt['raw_envelope_sha256'])
        with self.assertRaises(ValueError):llm.planner_envelope_receipt({'candidates':{}})

    def test_examples_prefer_nonempty_objects_legacy_examples_still_valid(self):
        for task in ('regression','classification'):
            text=llm._render_planner_response_examples(task,True)
            examples=re.findall(r'```json\n(.*?)\n```',text,flags=re.S)
            self.assertGreater(len(examples),1)
            for text in examples:
                value=llm._extract_json(text);llm.validate_planner_envelope(value)
                self.assertTrue(all(isinstance(item,dict) or item==[] for item in value.values()))
        contract=llm._output_contract('planner',True,'regression')
        self.assertIn('one complete object under candidates OR research_actions',contract)
        self.assertIn('A one-item array is also accepted',contract)

    def test_unknown_inner_fields_and_missing_claims_not_repaired_by_container(self):
        raw={'candidates':{'parent_id':'unknown','overrides':{'features':{'made_up_control':True}}}}
        payload={'task':base.TASK,'profile':{},'observed_facts':[],'response_constraints':{'max_candidates':1}}
        with tempfile.TemporaryDirectory() as directory,patch.dict(os.environ,{},clear=True):
            p=base.planner(directory,enabled=False)
            with patch.object(p,'_compact_payload',return_value=payload):
                gen=p._propose_steps({},[],[],120,{'max_new_candidates':1});next(gen)
                with self.assertRaises(StopIteration) as done:gen.send(copy.deepcopy(raw))
            self.assertEqual(done.exception.value,[])
            self.assertFalse(any(e['event']=='proposal_normalized' for e in base.event_rows(directory)))
            self.assertEqual(raw['candidates']['parent_id'],'unknown')

    def test_candidate_direct_object_and_legacy_array_full_production_identity(self):
        outputs=[]
        raw=base.candidate(features={'cleaning':{'method':'iqr'}})
        for container in (raw,[raw]):
            with tempfile.TemporaryDirectory() as directory,patch.dict(os.environ,{},clear=True):
                p=base.planner(directory,enabled=False)
                payload={'task':base.TASK,'profile':{},'observed_facts':[],'response_constraints':{'max_candidates':1}}
                with patch.object(p,'_compact_payload',return_value=payload):
                    gen=p._propose_steps({},[],[],120,{'max_new_candidates':1});next(gen)
                    with self.assertRaises(StopIteration) as done:gen.send({'candidates':copy.deepcopy(container)})
                outputs.append(done.exception.value)
        self.assertEqual(len(outputs[0]),1);self.assertEqual(outputs[0],outputs[1])
        self.assertEqual(outputs[0][0]['proposal_provenance']['proposal_index'],0)

    def test_captured_research_action_object_full_strict_admission_equals_array(self):
        live=ROOT/'versions/v41_rev11_atomic_planner/validation/live_atomic_contract_001'
        started=json.loads((live/'started.json').read_text())
        helper_path=Path(started['helper']['path'])
        self.assertEqual(hashlib.sha256(helper_path.read_bytes()).hexdigest(),started['helper']['sha256'])
        spec=importlib.util.spec_from_file_location('_source_bound_atomic_cases',helper_path)
        helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
        case=next(c for c in helper.cases() if c['id']=='classification_first_planner_context')
        cell=live/case['id'];payload=json.loads((cell/'payload.json').read_text())
        events=[json.loads(line) for line in (cell/'planner/llm_events.jsonl').read_text().splitlines()]
        request=next(e for e in events if e['event']=='request')
        response=next(e for e in events if e['event']=='response')
        self.assertEqual(response['status'],'error')
        raw=llm._extract_json(response['response_excerpt'])
        self.assertEqual(raw['research_actions']['tool'],'inspect_ensemble')
        results=[]
        for container in (raw['research_actions'],[raw['research_actions']]):
            with tempfile.TemporaryDirectory() as directory,patch.dict(os.environ,base.ENV,clear=True):
                p=llm.Planner(case['task'],Path(directory),time.monotonic()+10800,enabled=True,loop='adaptive')
                with patch.object(p,'_compact_payload',return_value=copy.deepcopy(payload)):
                    gen=p._propose_steps(case['profile'],case['history'],case['parents'],case['allowance'],case['context']);next(gen)
                    p._last_successful_request={'call':request['call'],'request_sha256':request['request_sha256'],
                        'observed_facts_sha256':request['evidence_summary']['observed_facts_sha256']}
                    with self.assertRaises(StopIteration) as done:gen.send({'research_actions':copy.deepcopy(container)})
                self.assertEqual(done.exception.value,[])
                self.assertEqual(len(p.pending_research_actions),1)
                self.assertTrue(p.pending_research_actions[0]['evidence_audit']['passed'])
                self.assertEqual(p.calls,0)
                results.append(p.pending_research_actions)
        self.assertEqual(results[0],results[1])

    def test_response_trace_keeps_raw_object_and_explicit_canonical_receipt(self):
        raw={'candidates':base.candidate()};wire=json.dumps(raw)
        with tempfile.TemporaryDirectory() as directory,patch.dict(os.environ,base.ENV,clear=True):
            p=base.planner(directory)
            reply={'choices':[{'message':{'content':wire},'finish_reason':'stop'}],
                'usage':{'prompt_tokens':20,'completion_tokens':12}}
            with patch.object(p,'_sdk_chat',new=AsyncMock(return_value=reply)) as call:
                returned=p._chat('planner',{'task':base.TASK},remaining_seconds=120)
            self.assertEqual(call.await_count,1);self.assertEqual(returned,raw)
            response=next(e for e in base.event_rows(directory) if e['event']=='response')
            self.assertEqual(response['response'],wire)
            self.assertEqual(response['planner_envelope'],llm.planner_envelope_receipt(raw))
            self.assertIsNone(p._terminal_request_failure)


if __name__=='__main__':unittest.main(verbosity=2)
