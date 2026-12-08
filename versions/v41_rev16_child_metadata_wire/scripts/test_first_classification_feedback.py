"""Pure supplement admission/bounds tests; no API, model, data or constructors."""
import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

path=Path(__file__).with_name('complete_first_classification_feedback.py')
spec=importlib.util.spec_from_file_location('first_class_supplement',path)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def valid():
    return {'production_request_outcome':'ok','actual_live_calls':1,'sdk_delegate_invocations':1,
        'terminal_admission_failure':None,'raw_rejections':0,'max_batch_obeyed':True,
        'parent_capabilities_source_bound':True,'citations_bound':True,'no_pending_duplicates':True,
        'no_measured_duplicates':True,'passed':True,'production_admission_passed':True,
        'accepted':[{'family':'synthetic'}],'actions':[]}


def measured():
    return valid()|{'case':'regression_measured_feedback','passed':False,'production_admission_passed':False,'no_measured_duplicates':False}


GATE={'status':'PASS','fresh_feedback_checked':True}


class Predicates(unittest.TestCase):
    def test_measured_duplicate_feedback_valid_but_novelty_fail(self):
        r=measured();p=m.validate_original_regression(r,GATE)
        self.assertTrue(p['feedback_chain_confirmed']);self.assertFalse(p['bounded_novelty_passed'])
        self.assertFalse(p['original_recorder_passed']);self.assertFalse(p['full_interpretation_of_delivered_feedback_established'])
    def test_pending_duplicate_not_the_bound_incident(self):
        r=measured();r.update(no_pending_duplicates=False,no_measured_duplicates=True)
        with self.assertRaises(ValueError):m.validate_original_regression(r,GATE)
    def test_semantic_failure_reject(self):
        r=measured();r['terminal_admission_failure']={'reason':'invalid'}
        with self.assertRaises(ValueError):m.validate_original_regression(r,GATE)
    def test_citation_failure_reject(self):
        r=measured();r['citations_bound']=False
        with self.assertRaises(ValueError):m.validate_original_regression(r,GATE)
    def test_transport_failure_reject(self):
        r=measured();r['production_request_outcome']='error'
        with self.assertRaises(ValueError):m.validate_original_regression(r,GATE)
    def test_multiple_requests_reject(self):
        r=measured();r['actual_live_calls']=2
        with self.assertRaises(ValueError):m.validate_original_regression(r,GATE)
    def test_missing_numeric_gate_reject(self):
        with self.assertRaises(ValueError):m.validate_original_regression(measured(),{})
    def test_missing_parent_contract_reject(self):
        r=measured();r.pop('parent_capabilities_source_bound')
        with self.assertRaises(ValueError):m.validate_original_regression(r,GATE)
    def test_valid_class_stop_reply(self):
        r=valid();r.update(valid_stop=True,accepted=[],citations_bound=False)
        self.assertTrue(m.classify(r,GATE)['feedback_chain_confirmed'])
    def test_class_measured_followup_is_not_trained(self):
        p=m.classify(measured(),GATE)
        self.assertTrue(p['feedback_chain_confirmed']);self.assertFalse(p['followup_recipe_trained'])


class Scope(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.proposals=self.root/'proposals';self.feedback=self.root/'feedback';self.training=self.root/'training'
        for d in [self.proposals,self.feedback,self.training]:d.mkdir()
        self.original=self.root/'original.json';self.put(self.original,{})
        self.helperfile=self.root/'helper.py';self.helperfile.write_text('# synthetic')
        self.recorderfile=self.root/'recorder.py';self.recorderfile.write_text('# synthetic')
        self.review=self.root/'review.json';self.output=self.root/'supplement'
        self.put(self.review,{'schema':'v41_rev16_independent_feedback_duplicate_review_v1','status':'PASS_DIAGNOSIS_RAW_FAILURE_PRESERVED','classification_feedback_calls':0,
            'regression_feedback_calls':1,'evidence_files':[m.pin(self.original)],'candidate_sha256':'synthetic',
            'regression_transport_and_semantic_contract_passed':True,'production_semantic_rejections':0,'raw_receipts_modified':False})
        self.plan={'outputs':{'proposals':str(self.proposals),'feedback':str(self.feedback),'training':str(self.training)},
            'resource_limits':{'api_calls_total_max':6},'candidate_archive':{'sha256':'synthetic'}}
        def cell(root,name,row):
            d=root/name;d.mkdir();self.put(d/'receipt.json',row);self.put(d/'case.json',{'id':name})
            (d/'planner').mkdir();(d/'planner/llm_events.jsonl').write_text(json.dumps({'event':'request'})+'\n'+json.dumps({'event':'response'})+'\n')
            return m.pin(d/'receipt.json'),m.pin(d/'case.json')
        p1,c1=cell(self.proposals,'reg',valid());p2,c2=cell(self.proposals,'class',valid())
        rp,rc=cell(self.feedback,'reg',measured());self.put(Path(rp['path']).parent/'pre_http_delivery_gate.json',GATE)
        self.put(self.proposals/'summary.json',{'status':'PASS','both_trainable':True,'actual_live_calls':2,'records':[p1,p2],'selected_case_contexts':[c1,c2]})
        self.put(self.feedback/'summary.json',{'status':'FAIL','actual_live_calls':1,'records':[rp],'selected_case_contexts':[rc]})
        for d in [self.proposals,self.feedback]:self.put(d/'started.json',{'actor':{'pid':123,'start_ticks':'456'}})
        self.put(self.training/'summary.json',{'status':'PASS'})
        self.put(self.training/'process_retired.json',{'status':'PASS','remaining':[],'identities':[]})
        self.put(self.training/'classification_numeric_feedback.json',{})
        self.helper=types.SimpleNamespace(verify_plan=lambda *a:self.plan,same=lambda *a:False,
            feedback_cases=lambda *a:[{'id':'classification_measured_feedback','task':{'task_type':'classification'}}])
        self.patcher=patch.multiple(m,ORIGINAL_PLAN=self.original,HELPER=self.helperfile,RECORDER=self.recorderfile,
            DUPLICATE_REVIEW=self.review,OUTPUT=self.output)
        self.patcher.start()
    def tearDown(self):self.patcher.stop();self.tmp.cleanup()
    def put(self,path,value):path.write_text(json.dumps(value))
    def run_state(self):
        with patch.object(m,'DUPLICATE_REVIEW_SHA',m.sha(self.review)):
            return m.source_state(self.helper,m.pin(self.review))
    def test_exact_first_class_scope(self):
        _,case,state=self.run_state();self.assertEqual(case['id'],'classification_measured_feedback')
        self.assertEqual(state['used_live_calls'],3);self.assertTrue(state['original_feedback_FAIL_preserved'])
    def test_class_already_started_blocks(self):
        d=self.feedback/'decision_01/classification_measured_feedback';d.mkdir(parents=True)
        with self.assertRaises(ValueError):self.run_state()
    def test_supplement_started_blocks_retry(self):
        self.output.mkdir()
        with self.assertRaises(ValueError):self.run_state()
    def test_prior_actor_live_blocks(self):
        self.helper.same=lambda *a:True
        with self.assertRaises(ValueError):self.run_state()
    def test_extra_request_in_old_ledger_blocks(self):
        p=self.feedback/'reg/planner/llm_events.jsonl';p.write_text(p.read_text()+json.dumps({'event':'request'})+'\n')
        with self.assertRaises(ValueError):self.run_state()
    def test_review_says_class_was_called_blocks(self):
        r=m.read(self.review);r['classification_feedback_calls']=1;self.put(self.review,r)
        with self.assertRaises(ValueError):self.run_state()
    def test_review_without_evidence_blocks(self):
        r=m.read(self.review);r['evidence_files']=[];self.put(self.review,r)
        with self.assertRaises(ValueError):self.run_state()
    def test_wrong_case_blocks(self):
        self.helper.feedback_cases=lambda *a:[{'id':'wrong','task':{'task_type':'classification'}}]
        with self.assertRaises(ValueError):self.run_state()


if __name__=='__main__':unittest.main()
