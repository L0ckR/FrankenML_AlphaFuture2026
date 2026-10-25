"""Reproductions of observed V28 controller failures, no provider or model fits."""
from pathlib import Path
import sys, copy, tempfile, unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tests')]
from frankenml_engine import Engine
from frankenml_config import Config
from frankenml_search import ExperimentGraph
import test_confirmation_engine_v20 as fixtures

class ControllerContracts(unittest.TestCase):
    def engine(self, directory):
        e,folds,metadata,_=fixtures.ConfirmationEngineTests.automatic_engine(directory)
        e.config=Config(seconds=3600,llm=True,refit=False,threads=1,ensemble=False)
        third=copy.deepcopy(e.records[0]);third.update(trial_id='third',score=3.,utility=-3.)
        third['candidate']['params']['num_leaves']=7
        e.records.append(third);e.successes.append((third,e.y_valid+3.,np.ones(2)*3.))
        for record in e.records:
            record.update(training_completed=True, worker_started=True)
        e.graph=ExperimentGraph('regression','rmse','portfolio',2026)
        for r in e.records:e.graph.observe(r)
        e.planner=SimpleNamespace(available=False,_can_call=lambda purpose:False)
        e._secondary_plan=lambda action=None:(folds,metadata)
        e.confirmation_predictions['third']=e.task.y[e.confirmation_idx]+3.
        return e,folds,metadata

    def test_outage_never_disables_ml_admission(self):
        with tempfile.TemporaryDirectory() as d:
            e,folds,meta=self.engine(d)
            def fit(candidate,trial_id,allowance,*,evaluation):
                return {'trial_id':trial_id,'candidate':candidate,'status':'ok',
                        'score':1. if candidate.get('parent_id') else 2.},None,None
            with patch('frankenml_engine.secondary_splits',return_value=(folds,meta)),patch.object(e,'run_trial',side_effect=fit) as worker:
                self.assertTrue(e._automatic_recipe_checks(final=True))
                self.assertEqual(worker.call_count,4)
            self.assertEqual(e.research_results[0]['wall_reservations']['feedback_seconds'],0.)
            _,eligible=e._selection_pools()
            self.assertIn(1,eligible)
            e._refresh_expansion_gate()

    def test_origin_has_no_admission_privilege_and_anchor_is_frozen(self):
        with tempfile.TemporaryDirectory() as d:
            e,_,_=self.engine(d)
            anchor,eligible=e._selection_pools()
            self.assertEqual(anchor,{0});self.assertEqual(eligible,{0})
            e.records[1]['origin']='builtin';e.records[1]['candidate']['origin']='builtin'
            self.assertEqual(e._selection_pools()[1],{0})
            e.records[2]['utility']=1000.
            self.assertEqual(e._admission_context()['anchor_trial_id'],'base')

    def test_old_research_does_not_turn_every_fit_into_tool_feedback(self):
        e=Engine.__new__(Engine)
        e.config=Config(seconds=3600,llm_features=False)
        e.records=[{'status':'ok','elapsed_seconds':2.} for _ in range(12)]
        e.research_results=[{'trial_id':'research_0'}]
        e._last_plan_record_count=12;e._last_plan_primary_count=11;e._last_plan_research_count=1
        e.planner=SimpleNamespace(available=True,calls=10,wall_seconds=900.,planning_attempt_status=lambda:{})
        e.graph=SimpleNamespace(pending_count=0,external_streak=0,has_unseen_drafts=True)
        e._release_unaffordable_coding_phase=lambda:None;e._baseline_ready=lambda:True
        e.remaining=lambda:1000.;e._search_reserve=lambda:100.
        e._llm_allowance=Mock(side_effect=AssertionError('one new fit must not request another 90s call'))
        self.assertFalse(e._ask())
        e._llm_allowance.assert_not_called()

    def test_new_research_gets_feedback_without_waiting_for_model_batch(self):
        e=Engine.__new__(Engine);e.config=Config(seconds=3600,llm_features=False)
        e.records=[{'status':'ok','elapsed_seconds':2.} for _ in range(12)]
        e.research_results=[{'trial_id':'research_0'},{'trial_id':'research_1'}]
        e._last_plan_record_count=13;e._last_plan_primary_count=12;e._last_plan_research_count=1
        e.planner=SimpleNamespace(available=True,calls=10,wall_seconds=900.,planning_attempt_status=lambda:{})
        e.graph=SimpleNamespace(pending_count=0,external_streak=0,has_unseen_drafts=True)
        e._release_unaffordable_coding_phase=lambda:None;e._baseline_ready=lambda:True
        e.remaining=lambda:1000.;e._search_reserve=lambda:100.
        e._llm_allowance=Mock(return_value=0.)
        self.assertFalse(e._ask());e._llm_allowance.assert_called_once()

    def test_builtin_challenger_also_faces_confirmation(self):
        with tempfile.TemporaryDirectory() as d:
            e,folds,meta=self.engine(d)
            child=e.records[1];child['origin']='builtin';child['candidate']['origin']='builtin'
            e._admission_anchor_id='base'
            result=fixtures.paired(child,e.records[0])
            e._secondary_plan=lambda action=None:([{'split_hash':'secondary_0'},{'split_hash':'secondary_1'}],meta)
            e.research_results=[result]
            with patch('frankenml_engine.supervised_confirmation_decision',return_value={'accepted':False,'reason':'test_negative'}) as sealed:
                final=e.select(final=True)
            sealed.assert_called_once()
            self.assertEqual([x['trial_id'] for x in final['members']],['base'])

if __name__=='__main__':unittest.main()
