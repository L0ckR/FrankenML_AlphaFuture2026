"""Measured anomaly behavior and correct failure/evidence transport."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, Mock, patch
from types import SimpleNamespace
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from frankenml_anomaly import anomaly_diagnostics, perturbation_probe, exploratory_anomaly_selection
from frankenml_special_models import fit_predict_special
from frankenml_llm import Planner, compact_experiment
from frankenml_diagnostics import feature_error_slices
from frankenml_engine import Engine


class AnomalyResearchTests(unittest.TestCase):
    def test_real_label_free_fit_noise_probe_and_aggregate_diagnostics(self):
        rng=np.random.default_rng(12)
        train=pd.DataFrame(rng.normal(size=(120,3)),columns=['a','b','c'])
        valid=pd.DataFrame(rng.normal(size=(40,3)),columns=train.columns)
        result=fit_predict_special(train,None,valid,valid.copy(),task_type='anomaly_detection',
            metric='roc_auc',n_classes=0,candidate={'family':'isolation_forest','params':{'n_estimators':32}},
            seed=12,threads=1,max_seconds=20)
        probe=perturbation_probe(result['model'],train,valid,result['valid_pred'],12)
        self.assertTrue(probe['finite']);self.assertGreater(probe['rank_correlation'],.8)
        detail=anomaly_diagnostics(train,valid,result['valid_pred'],probe=probe)
        self.assertTrue(detail['nondegenerate']);self.assertFalse(detail['external_quality_observable'])
        self.assertFalse(detail['labels_used']);self.assertNotIn('roc_auc',detail)
        self.assertIn('not known true anomalies',detail['interpretation'])
        with self.assertRaises(ValueError):
            fit_predict_special(train,np.zeros(len(train)),valid,valid,task_type='anomaly_detection',
                metric='roc_auc',n_classes=0,candidate={'family':'ecod'},seed=1,threads=1,max_seconds=20)

    def record(self, name, pred, *, origin='llm',stable=.99,key=None):
        r={'trial_id':name,'origin':origin,'semantic_fingerprint':key or name,
           'diagnostics':{'anomaly':{'nondegenerate':np.unique(pred).size>=3,
             'perturbation_probe':{'available':True,'finite':True,'rank_correlation':stable,
                                   'perturbed_numeric_columns':1}}}}
        return r,pred,pred.copy()

    def test_selection_is_bounded_without_labels_or_quality_ranking(self):
        base=np.linspace(0,1,80);alt=base.copy();alt[20:40]=alt[20:40][::-1]
        successes=[self.record('base',base,origin='builtin'),self.record('new',alt)]
        s=exploratory_anomaly_selection(successes)
        np.testing.assert_allclose(s['weights'],[.75,.25])
        self.assertIsNone(s['score']);self.assertFalse(s['guard']['quality_selected'])
        np.testing.assert_allclose(s['prediction'],.75*base+.25*alt)
        # A hundred duplicates cannot increase exploratory influence.
        successes += [self.record('copy'+str(i),alt,key='new') for i in range(100)]
        s=exploratory_anomaly_selection(successes)
        self.assertEqual(np.count_nonzero(s['weights']),2)
        self.assertEqual(s['weights'][0],.75)

    def test_degenerate_unstable_or_same_order_proposals_do_not_displace_anchor(self):
        base=np.linspace(0,1,80)
        cases=[self.record('flat',np.ones(80)),self.record('unstable',base[::-1],stable=.2),
               self.record('sameorder',base**2),self.record('duplicate',base,key='base')]
        s=exploratory_anomaly_selection([self.record('base',base,origin='builtin')]+cases)
        np.testing.assert_array_equal(s['weights'],[1,0,0,0,0])
        self.assertEqual(len(s['guard']['rejected']),4)

    def test_no_op_probe_cannot_admit_anomaly_candidate(self):
        frame=pd.DataFrame({'category':['a','b']*20})
        model=SimpleNamespace(predict=Mock(side_effect=AssertionError('No changed inputs')))
        probe=perturbation_probe(model,frame,frame,np.arange(40),seed=9)
        self.assertFalse(probe['available'])
        self.assertEqual(probe['reason'],'no_perturbable_numeric_columns')
        base=np.linspace(0,1,40)
        changed=self.record('candidate',base[::-1])
        changed[0]['diagnostics']['anomaly']['perturbation_probe']['perturbed_numeric_columns']=0
        selected=exploratory_anomaly_selection([self.record('base',base,origin='builtin'),changed])
        np.testing.assert_equal(selected['weights'],[1.,0.])

    def test_failed_baselines_do_not_turn_llm_into_a_fixed_builtin_anchor(self):
        pred=np.linspace(0,1,40)
        selected=exploratory_anomaly_selection([self.record('llm',pred)],baseline_index=None)
        np.testing.assert_equal(selected['weights'],[1.])
        self.assertEqual(selected['guard']['kind'],'emergency_first_successful_model')
        self.assertNotIn('baseline_weight',selected['guard'])


class PlannerResearchTests(unittest.TestCase):
    def test_idle_planning_consumes_one_new_result_once(self):
        engine=Engine.__new__(Engine)
        engine.planner=SimpleNamespace(available=True,max_calls=8,calls=3,propose=Mock(return_value=[]))
        engine.config=SimpleNamespace(llm_features=True,max_trials=24,llm_loop='adaptive',policy='portfolio')
        engine._coding_phase_attempted=True
        engine.records=[{'trial_id':'t'+str(i)} for i in range(5)]
        engine._last_plan_record_count=4
        engine._planning_rounds=engine._proposals_enqueued=engine._planning_skipped_pending=0
        engine.graph=SimpleNamespace(pending_count=0,external_streak=1,has_unseen_drafts=False,
            ranked=lambda:[],remaining_builtin_recipes=lambda:[],enqueue=lambda _:0,last_enqueue_rejections=[])
        engine.task=SimpleNamespace(profile={})
        engine.journal=SimpleNamespace(emit=Mock())
        engine._llm_allowance=lambda:90
        engine.remaining=lambda:400
        engine.reserve=lambda:100
        self.assertFalse(engine._ask())
        engine.planner.propose.assert_not_called()
        # An idle graph can still contain drafts too expensive for this budget;
        # the fairness rule must not suppress feedback for cheaper LLM ideas.
        engine.graph.external_streak=2
        engine.graph.has_unseen_drafts=True
        self.assertFalse(engine._ask(idle=True))  # Empty proposal, but actual new evidence was sent.
        engine.planner.propose.assert_called_once()
        self.assertEqual(engine._last_plan_record_count,5)
        self.assertFalse(engine._ask(idle=True))
        engine.planner.propose.assert_called_once()

    def planner(self,path):
        return Planner(task={'task_type':'classification','metric':'roc_auc',
            'research_contract':'verified_evidence_v1'},work_dir=Path(path),deadline=time.monotonic()+90,
            enabled=True,loop='adaptive',features_enabled=True)

    def test_http_failure_is_not_relabelled_as_ast_validation(self):
        class Unavailable(Exception):status_code=503
        settings={'OPENAI_API_KEY':'unit-placeholder','OPENAI_MODEL':'unit', 'OPENAI_BASE_URL':'https://unit.invalid/v1'}
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,settings,clear=True):
            planner=self.planner(d)
            with patch.object(planner,'_sdk_chat',new=AsyncMock(side_effect=Unavailable('service unavailable'))),patch('frankenml_llm.time.sleep'):
                result=planner.code_features({'family':'linear','params':{},'features':{},'feature_request':'Add a square'}, {},remaining_seconds=10)
            failure=result['generation_failure']
            self.assertEqual(failure['category'],'api_http');self.assertEqual(failure['http_status'],503)
            self.assertFalse(failure['quality_measured']);self.assertEqual(planner.feature_codes_rejected,0)
            self.assertNotIn('feature_code',result)
            compact=compact_experiment({'trial_id':'t0','candidate':result,'failure':failure,'status':'failed'})
            self.assertEqual(compact['failure']['category'],'api_http')

    def test_fabricated_observation_rejected_but_actual_fact_allows_experiment(self):
        parent={'trial_id':'t0','status':'ok','score':.8,'utility':.8,
                'candidate':{'family':'linear','params':{'C':1},'features':{}}}
        candidate={'family':'linear','params':{'C':2},'features':{},'parent_id':'t0',
                   'hypothesis':'Test weaker regularization; reject if validation declines',
                   'evidence_claims':[{'fact_id':'t0:score','value':.9}]}
        settings={'OPENAI_API_KEY':'unit-placeholder','OPENAI_MODEL':'unit','OPENAI_BASE_URL':'https://unit.invalid/v1'}
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,settings,clear=True):
            planner=self.planner(d)
            with patch.object(planner,'_chat',return_value={'candidates':[candidate]}):
                self.assertEqual(planner.propose({},[parent],[parent],20),[])
            candidate['evidence_claims'][0]['value']=.8
            with patch.object(planner,'_chat',return_value={'candidates':[candidate]}):
                accepted=planner.propose({},[parent],[parent],20)
            self.assertEqual(len(accepted),1);self.assertTrue(accepted[0]['evidence_audit']['passed'])
            payload=planner._compact_payload({},[parent],[parent],20,{})
            self.assertEqual(payload['recent_proposal_rejections'][0]['reason'],'ungrounded_evidence')

    def test_residual_sign_is_explicit_in_feedback(self):
        train=pd.DataFrame({'a':np.arange(100)})
        y=np.arange(100,dtype=float);pred=y+np.where(y>50,3.,1.)
        result=feature_error_slices(train,train,y,pred,task_type='regression',metric='rmse')
        self.assertIn('positive means overprediction',result['residual_definition'])
        self.assertTrue(result['slices'])
        self.assertTrue(all(s['bias_direction']=='overprediction' for s in result['slices']))

if __name__=='__main__':unittest.main()
