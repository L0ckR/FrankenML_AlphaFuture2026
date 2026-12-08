"""Offline helper tests only; no API, Planner/Engine/model constructors, data or fits."""
import argparse
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import zipfile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'src'))
def load(name):
    spec=importlib.util.spec_from_file_location(name,HERE/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
helper=load('probe_empty_decision'); recorder=load('record_production_decision')

def put(path,value):
    path.write_text(json.dumps(value));return helper.pin(path)

class Delivery(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.result={'trial_id':'bounded_raw_inspection_classification_1','tool':'inspect_data','status':'ok',
            'inspection':{'available':True,'labels_used':False,'quality_estimated':False,'features':[
                {'feature':'synthetic','kind':'numeric','splits':{'train':{'finite':4,'missing_fraction':0.0},
                    'validation':{'finite':2,'missing_fraction':0.0},'test':{'finite':1,'missing_fraction':0.0}}}]},
            'representation':{'representation':'raw TRAIN features; inspection.test = TRAIN-only query fixture, NOT outer test data',
                'model_training_performed':False,'transformer_fitted':False,'fitted_on':None}}
        source=put(self.root/'result.json',self.result)
        self.case={'task':{'task_type':'classification'},'source':{},'bounded_inspection_deliveries':[
            {'trial_id':self.result['trial_id'],'disclaimer':self.result['representation']['representation'],'source_result':source}]}
        from frankenml_context import compact_tool_result
        self.payload={'research_results':[compact_tool_result(self.result)]}
    def tearDown(self): self.tmp.cleanup()
    def test_exact_result_and_disclaimer_pass(self):self.assertEqual(len(recorder.guard_delivered(self.payload,self.case)),1)
    def test_empty_inspection_reject(self):
        self.payload['research_results'][0]['inspection']={}
        with self.assertRaises(AssertionError):recorder.guard_delivered(self.payload,self.case)
    def test_changed_stat_reject(self):
        self.payload['research_results'][0]['inspection']['features'][0]['splits']['train']['finite']=999
        with self.assertRaises(AssertionError):recorder.guard_delivered(self.payload,self.case)
    def test_missing_disclaimer_reject(self):
        self.payload['research_results'][0].pop('representation')
        with self.assertRaises(AssertionError):recorder.guard_delivered(self.payload,self.case)
    def test_missing_result_reject(self):
        self.payload['research_results']=[]
        with self.assertRaises(AssertionError):recorder.guard_delivered(self.payload,self.case)
    def test_changed_source_reject(self):
        (self.root/'result.json').write_text('{}')
        with self.assertRaises(AssertionError):recorder.guard_delivered(self.payload,self.case)
    def fresh(self):
        fresh={'trial_id':'bounded_regression_primary','score':4.1,'utility':-4.1}
        self.case['task']['task_type']='regression';self.case['source']['fresh_numeric_feedback']=put(self.root/'fresh.json',fresh)
        diagnosis={'folds':[{'window':1,'candidate_rmse':2,'historical_anchor_rmse':3},{'window':2,'candidate_rmse':4,'historical_anchor_rmse':3}],'all_window_nonworse':False}
        self.case['history']=[{'diagnostics':{'validation_audit':diagnosis}}]
        self.payload['evidence']=[fresh|{'diagnostics':{'validation_audit':diagnosis}}]
    def test_exact_numeric_both_windows_pass(self):self.fresh();recorder.guard_delivered(self.payload,self.case)
    def test_missing_fresh_numeric_reject(self):
        self.fresh();self.payload['evidence']=[]
        with self.assertRaises(AssertionError):recorder.guard_delivered(self.payload,self.case)
    def test_changed_numeric_reject(self):
        self.fresh();self.payload['evidence'][0]['score']=1
        with self.assertRaises(AssertionError):recorder.guard_delivered(self.payload,self.case)
    def test_missing_window_reject(self):
        self.fresh();self.payload['evidence'][0]=copy.deepcopy(self.payload['evidence'][0]);self.payload['evidence'][0]['diagnostics']['validation_audit']['folds'].pop()
        with self.assertRaises(AssertionError):recorder.guard_delivered(self.payload,self.case)

class BranchBounds(unittest.TestCase):
    def simulate(self, selections):
        # Only helper orchestration is mocked. No production class is constructed.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);archive=root/'fake.zip'
            with zipfile.ZipFile(archive,'w') as z:z.writestr('fixture.txt','offline branch test')
            planpath=root/'plan.json';put(planpath,{'offline_simulation':True})
            replay=root/'replay';replay.mkdir();put(replay/'summary.json',{'status':'PASS','plan':helper.pin(planpath)})
            creds=root/'credentials.json';put(creds,{'OPENAI_MODEL':'mimo-v2.6-flash'})
            plan={'candidate_archive':helper.pin(archive),'outputs':{'offline_replay':str(replay),'proposals':str(root/'proposals')},
                'decision_recorder':helper.pin(HERE/'record_production_decision.py'),'limitations':'OFFLINE MOCK ONLY'}
            cs=[{'id':t,'task':{'task_type':t},'context':{},'source':{}} for t in ('regression','classification')]
            counts={t:0 for t in ('regression','classification')}; inspections=[]
            def one(env,case,out):
                task=case['id'];n=counts[task];counts[task]+=1;kind=selections[task][n]
                cell=out/task;cell.mkdir();context=put(cell/'case_context.json',case)
                row={'case':task,'passed':kind!='error','production_admission_passed':kind!='error',
                     'valid_stop':kind=='stop','accepted':[{'family':'offline_dummy'}] if kind=='candidate' else [],
                     'actions':[{'tool':'inspect_data' if kind=='raw' else 'inspect_trial'}] if kind in ('raw','other') else [],
                     'max_batch_obeyed':True,'no_pending_duplicates':kind!='error','raw_rejections':int(kind=='error'),
                     'actual_live_calls':0,'wall_seconds':0.001,'case_context':context}
                put(cell/'receipt.json',row);return row
            def inspect(plan,case,action,cell,sequence):
                inspections.append((case['id'],sequence));case['context']['inspection_executed']=True
                return put(cell/'inspection.json',{'offline_simulated':True})
            with patch.object(helper,'verify_plan',return_value=plan),patch.object(helper,'cases',return_value=cs), \
                 patch.object(helper,'inventory',return_value={}),patch.object(helper,'local_recorder',return_value=types.SimpleNamespace(one=one)), \
                 patch.object(helper,'inspect_raw',side_effect=inspect),contextlib.redirect_stdout(io.StringIO()):
                result=helper.run(argparse.Namespace(plan=str(planpath),action='proposals',credentials=str(creds)))
            summary=helper.read(root/'proposals/summary.json')
            contexts=[helper.read(r['path']) for r in summary['selected_case_contexts']]
            return result,summary,counts,inspections,contexts
    def test_two_decisions_max_each_and_inspection_context_preserved(self):
        code,s,c,i,contexts=self.simulate({t:['raw','candidate'] for t in ('regression','classification')})
        self.assertEqual(code,0);self.assertTrue(s['both_trainable']);self.assertEqual(c,{'regression':2,'classification':2})
        self.assertEqual(len(i),2);self.assertTrue(all(r['context']['inspection_executed'] for r in contexts))
    def test_second_inspection_runs_then_stops_no_third(self):
        code,s,c,i,_=self.simulate({t:['raw','raw'] for t in ('regression','classification')})
        self.assertEqual(code,2);self.assertEqual(s['status'],'CONTRACT_PASS_NOT_TRAINABLE');self.assertEqual(len(i),4)
        self.assertEqual(c,{'regression':2,'classification':2});self.assertEqual(s['errors'],[])
    def test_valid_stop_not_failure(self):
        code,s,c,i,_=self.simulate({t:['stop'] for t in ('regression','classification')})
        self.assertEqual(code,2);self.assertEqual(s['errors'],[]);self.assertTrue(s['all_production_accepted']);self.assertFalse(i)
    def test_unsupported_tool_not_failure_or_substitution(self):
        code,s,c,i,_=self.simulate({t:['other'] for t in ('regression','classification')})
        self.assertEqual(code,2);self.assertEqual(s['errors'],[]);self.assertFalse(i);self.assertEqual(sum(c.values()),2)
    def test_real_failure_stops_entire_stage(self):
        code,s,c,i,_=self.simulate({'regression':['error'],'classification':['candidate']})
        self.assertEqual(code,1);self.assertEqual(s['status'],'FAIL');self.assertEqual(c['classification'],0)

if __name__=='__main__': unittest.main()
