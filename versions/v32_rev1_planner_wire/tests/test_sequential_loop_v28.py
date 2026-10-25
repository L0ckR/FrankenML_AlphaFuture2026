"""Sequential orchestration invariants with in-memory trials; no estimator/API."""
from __future__ import annotations
import copy
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from frankenml_sequential import SequentialSearch


def recipe():return {'family':'linear','params':{'alpha':1.},'features':{}}


class SequentialLoopTests(unittest.TestCase):
    def engine(self, directory, candidates=None, limit=2):
        events=[]; candidates=list(candidates if candidates is not None else [recipe(),recipe()])
        e=SimpleNamespace(directory=Path(directory),records=[],research_results=[],successes=[],
            deadline=time.monotonic()+500,split_hash='primary',_proposals_enqueued=0,
            config=SimpleNamespace(seconds=500.,trial_seconds=30.,max_trials=limit,
                llm_loop='adaptive',llm_features=False,budget_mode='time',primary_limit_source='explicit'),
            task=SimpleNamespace(profile={}),journal=Mock(),remaining=Mock(return_value=400.),
            _search_reserve=Mock(return_value=25.),_search_storage_available=Mock(return_value=True),
            _llm_allowance=Mock(return_value=60.),_automatic_recipe_checks=Mock(return_value=False),
            screening=SimpleNamespace(enabled=False,record_full_result=Mock()),
            planner=SimpleNamespace(available=True,planning_attempt_status=lambda:{'retry_allowed':False}),
            graph=Mock(),test_events=events)
        e.graph.has_pending_expansion=False;e.graph.pending_count=0
        e.graph.last_enqueue_rejections=[];e.graph.proposal_rejections_by_reason={}
        def next_candidate(*args,**kwargs):
            events.append('next');return copy.deepcopy(candidates.pop(0)) if candidates else None
        e.graph.next.side_effect=next_candidate
        e._coding_candidate=Mock(side_effect=lambda:events.append('code') or None)
        e._ask=Mock(side_effect=lambda **kwargs:events.append('ask') or False)
        def trial(candidate,identifier,allowance):
            events.append('fit')
            return {'trial_id':identifier,'candidate':copy.deepcopy(candidate),'status':'ok',
                'score':1.,'utility':-1.,'training_completed':True},[1.],[2.]
        e.run_trial=Mock(side_effect=trial)
        e.select=Mock(side_effect=lambda:events.append('select'))
        e._llm_failure_fields=lambda exc,stage:{'error':type(exc).__name__,'stage':stage}
        return e

    def test_measured_trial_and_selection_finish_before_next_planning(self):
        with tempfile.TemporaryDirectory() as directory:
            e=self.engine(directory);loop=SequentialSearch(e);loop.run()
            self.assertEqual(e.test_events,['code','ask','next','fit','select','code','ask','next','fit','select'])
            self.assertEqual(len(e.records),2)
            self.assertEqual(loop.stop_reason,'explicit_primary_limit')
            self.assertEqual(loop.summary()['phase_counts']['primary_fit'],2)
            self.assertEqual(loop.summary()['execution'],'sync')
            self.assertFalse(loop.summary()['concurrent_planning'])

    def test_fit_recomputes_allowance_after_prior_operations(self):
        with tempfile.TemporaryDirectory() as directory:
            e=self.engine(directory);loop=SequentialSearch(e)
            e.remaining.return_value=29.
            loop._fit(recipe(),None)
            e.run_trial.assert_not_called();e.graph.discard.assert_called_once()
            self.assertEqual(loop.stop_reason,'finalization_reserve')
            self.assertEqual(e.records,[])

    def test_partial_graph_expansion_resumes_without_declaring_exhaustion(self):
        with tempfile.TemporaryDirectory() as directory:
            e=self.engine(directory,limit=1);steps=[None,recipe()]
            def next_candidate(*a,**k):
                value=steps.pop(0);e.graph.has_pending_expansion=value is None;return value
            e.graph.next.side_effect=next_candidate
            loop=SequentialSearch(e);loop.run()
            self.assertEqual(e.graph.next.call_count,2)
            self.assertEqual(loop.expansion_continuations,1)
            self.assertEqual(len(e.records),1)
            self.assertEqual(loop.stop_reason,'explicit_primary_limit')

    def test_no_storage_headroom_stops_before_api_or_fit(self):
        with tempfile.TemporaryDirectory() as directory:
            e=self.engine(directory);e._search_storage_available.return_value=False
            loop=SequentialSearch(e);loop.run()
            e._ask.assert_not_called();e.run_trial.assert_not_called()
            self.assertEqual(loop.stop_reason,'prediction_storage_budget')

    def test_refit_reserve_stops_before_api_or_fit(self):
        with tempfile.TemporaryDirectory() as directory:
            e=self.engine(directory);e.remaining.return_value=33.
            loop=SequentialSearch(e);loop.run()
            e._ask.assert_not_called();e.run_trial.assert_not_called()
            self.assertEqual(loop.stop_reason,'finalization_reserve')

    def test_retry_requires_exact_evidence_and_admissible_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            e=self.engine(directory);loop=SequentialSearch(e)
            status={'retry_allowed':True,'evidence_key':'0:0'}
            e.planner.planning_attempt_status=lambda:status
            self.assertTrue(loop._can_retry())
            e.research_results.append({'status':'ok'})
            self.assertFalse(loop._can_retry())
            status['evidence_key']='0:1';e._llm_allowance.return_value=19.
            self.assertFalse(loop._can_retry())
            e._llm_allowance.return_value=20.;e.planner.available=False
            self.assertFalse(loop._can_retry())

    def test_graph_metadata_deadline_is_bounded_by_actual_run_reserve(self):
        with tempfile.TemporaryDirectory() as directory:
            e=self.engine(directory);loop=SequentialSearch(e);e.deadline=time.monotonic()+26.
            loop._next();kw=e.graph.next.call_args.kwargs
            self.assertLessEqual(kw['deadline'],e.deadline-25.-3.)
            self.assertEqual(e.graph.next.call_args.args[1],30.)

    def test_atomic_ensemble_never_enters_subset_screening(self):
        with tempfile.TemporaryDirectory() as directory:
            e=self.engine(directory);e.screening=SimpleNamespace(enabled=True,evaluate=Mock())
            loop=SequentialSearch(e)
            self.assertIsNone(loop._screen({'origin':'llm','family':'llm_ensemble'}))
            self.assertIsNone(loop._screen({'origin':'builtin','family':'linear'}))
            e.screening.evaluate.assert_not_called()

    def test_failed_code_repair_receives_exact_failed_record_and_parent(self):
        with tempfile.TemporaryDirectory() as directory:
            e=self.engine(directory);e.config.llm_features=True
            candidate={**recipe(),'feature_code':'def transform(X): return X.copy()'}
            failed={'trial_id':'failure','candidate':candidate,'status':'error','error':'synthetic execution failure'}
            def fail(candidate,identifier,allowance):
                failed['trial_id']=identifier
                return failed,None,None
            e.run_trial.side_effect=fail
            e.planner.repair=Mock(return_value=recipe());e.graph.enqueue.return_value=1
            loop=SequentialSearch(e);loop._fit(candidate,None)
            self.assertEqual(e.records,[failed]);e.select.assert_not_called()
            self.assertIs(e.planner.repair.call_args.kwargs['failure_record'],failed)
            self.assertEqual(e.graph.enqueue.call_args.args[0][0]['parent_id'],failed['trial_id'])
            self.assertEqual(e._proposals_enqueued,1)

    def test_stopped_screening_never_runs_full_fit(self):
        with tempfile.TemporaryDirectory() as directory:
            e=self.engine(directory,candidates=[{**recipe(),'origin':'llm'}])
            loop=SequentialSearch(e)
            # Afterwards expose an exhausted graph, so rejection cannot loop forever.
            loop._screen=Mock(return_value={'trial_id':'screen_0','action':'stop_screening'})
            loop.run()
            e.run_trial.assert_not_called()
            self.assertEqual(e.records,[])
            self.assertEqual(loop.stop_reason,'candidate_space_exhausted')
            self.assertTrue(e.graph.discard.called)


if __name__=='__main__':unittest.main()
