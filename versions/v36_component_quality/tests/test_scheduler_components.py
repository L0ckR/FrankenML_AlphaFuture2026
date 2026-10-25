"""Synthetic scheduler/cache boundaries; no estimators, provider or task data."""
import copy
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from frankenml_candidates import effective_config
from frankenml_evidence_memory import sha256
from frankenml_exploration import inspect_distributions, compact_inspection
from frankenml_search import ExperimentGraph, sanitize
from frankenml_secondary_budget import (
    completed_secondary_fit, plan_secondary_fits, remember_secondary_fit, cached_secondary_fit)
from frankenml_sequential import SequentialSearch


def recipe(alpha=1., **extra):
    return sanitize({'family': 'linear', 'params': {'alpha': alpha}, 'features': {}, **extra})


def measured(identifier, candidate=None, *, purpose='primary_search', split='primary', cap=40.):
    candidate = copy.deepcopy(candidate or recipe())
    return {'trial_id': identifier, 'candidate': candidate, 'status': 'ok', 'score': 1., 'utility': -1.,
        'origin': candidate.get('origin', 'builtin'), 'purpose': purpose, 'split_hash': split,
        'effective_config': effective_config(candidate, task_type='regression', metric='rmse', task_metadata={}),
        'worker_started': True, 'training_started': True, 'training_completed': True,
        'execution': {'status': 'ok', 'returncode': 0, 'elapsed_seconds': 2., 'peak_rss_mb': 50.},
        'execution_settings': {'seed': 7, 'threads': 1, 'memory_mb': 1024, 'time_cap_seconds': cap},
        'elapsed_seconds': 2., 'metadata': {'fit_capacity_complete': True}}


def owner():
    return SimpleNamespace(task=SimpleNamespace(task_type='regression', metric='rmse', task_metadata={}),
        config=SimpleNamespace(trial_seconds=120., seed=7, threads=1, memory_mb=1024),
        records=[measured('base'), measured('candidate', recipe(2.))], research_fit_cache={})


FOLDS = [{'fold_id': 'secondary_00', 'split_hash': 'secondary-split'}]


class CompletionAndCacheTests(unittest.TestCase):
    def test_score_without_physical_completion_is_not_evidence(self):
        self.assertFalse(completed_secondary_fit({'status': 'ok', 'score': 1.}))
        good = measured('good')
        self.assertTrue(completed_secondary_fit(good))
        for field in ('worker_started', 'training_started', 'training_completed', 'execution'):
            for action in ('missing', 'false'):
                with self.subTest(field=field, action=action):
                    row = copy.deepcopy(good)
                    if action == 'missing': row.pop(field)
                    else: row[field] = False
                    self.assertFalse(completed_secondary_fit(row))

    def test_bad_execution_or_capacity_or_nonfinite_score_is_incomplete(self):
        changes = [{'execution': {'status': 'failed', 'returncode': 0}},
            {'execution': {'status': 'ok', 'returncode': True}},
            {'execution': {'status': 'ok', 'returncode': 1}},
            {'score': float('nan')}, {'score': True},
            {'metadata': ['invalid']},
            {'metadata': {'nested': {'stop_reason': 'deadline'}}}]
        for update in changes:
            with self.subTest(update=update):
                self.assertFalse(completed_secondary_fit({**measured('good'), **update}))

    def test_explicit_execution_invalidity_cannot_be_completed_or_cached(self):
        for update in ({'metadata':{'outer_labels_used_for_fit':True}},
                       {'validity':{'valid':False}},
                       {'feature_isolation':{'network_isolated':False}},
                       {'worker_isolation':{'network_isolated':False}},
                       {'metadata':{'primary_validation_labels_used_for_fit':True}}):
            with self.subTest(update=update):
                e=owner();entry=self.plan(e)['entries'][0];row={**self.physical(entry),**update}
                self.assertFalse(completed_secondary_fit(row))
                remember_secondary_fit(e,entry,row)
                self.assertIsNone(cached_secondary_fit(e,entry['execution_identity_sha256']))
                self.assertGreater(self.plan(e)['blocked_terminal_fits'],0)

    def plan(self, engine):
        return plan_secondary_fits(engine, engine.records[1], engine.records[0], FOLDS)

    def physical(self, entry):
        return measured('physical', entry['record']['candidate'], purpose='secondary_validation',
            split=entry['execution_identity']['split_hash'], cap=entry['time_cap_seconds'])

    def test_exact_source_reuses_original_fit_and_cost_reservation(self):
        e = owner(); plan = self.plan(e); entry = plan['entries'][0]
        original = self.physical(entry)
        stored = remember_secondary_fit(e, entry, original)
        self.assertEqual(original['trial_id'], 'physical')
        self.assertNotIn('secondary_execution_identity', original)
        self.assertIs(cached_secondary_fit(e, entry['execution_identity_sha256']), stored)
        again = self.plan(e)
        self.assertEqual(again['required_new_fits'], 1)
        self.assertEqual(again['cached_fits'], 1)

    def test_source_recipe_split_resource_and_purpose_must_match_plan(self):
        for changed in ('recipe', 'effective_config', 'split', 'seed', 'threads', 'memory', 'cap', 'purpose'):
            with self.subTest(changed=changed):
                e = owner(); entry = self.plan(e)['entries'][0]; row = self.physical(entry)
                if changed == 'recipe': row['candidate'] = recipe(99.)
                elif changed == 'effective_config': row['effective_config'] = {'wrong': True}
                elif changed == 'split': row['split_hash'] = 'other-split'
                elif changed == 'purpose': row['purpose'] = 'primary_search'
                else:
                    field = {'seed':'seed', 'threads':'threads', 'memory':'memory_mb', 'cap':'time_cap_seconds'}[changed]
                    row['execution_settings'][field] += 1
                raw = copy.deepcopy(row)
                source = remember_secondary_fit(e, entry, row)
                self.assertEqual(row, raw, 'original physical record must not be rewritten')
                self.assertIsNone(cached_secondary_fit(e, entry['execution_identity_sha256']))
                self.assertFalse(completed_secondary_fit(source))
                self.assertGreater(self.plan(e)['blocked_terminal_fits'], 0)
                self.assertEqual(self.plan(e)['required_new_fits'], 1, 'invalid source is terminal, not retried')

    def test_rehashed_wrong_split_still_cannot_pass_cache_binding(self):
        e = owner(); entry = self.plan(e)['entries'][0]
        source = remember_secondary_fit(e, entry, self.physical(entry))
        source['split_hash'] = 'other-split'
        source['secondary_source_record_sha256'] = sha256({k:v for k,v in source.items()
            if k not in {'secondary_source_record_sha256','secondary_execution_identity','secondary_execution_identity_sha256'}})
        self.assertIsNone(cached_secondary_fit(e, entry['execution_identity_sha256']))
        self.assertGreater(self.plan(e)['blocked_terminal_fits'], 0)

    def test_resource_contract_accepts_equal_numeric_duration_but_not_boolean_integer(self):
        e = owner();entry=self.plan(e)['entries'][0];row=self.physical(entry)
        row['execution_settings']['time_cap_seconds']=int(entry['time_cap_seconds'])
        remember_secondary_fit(e,entry,row)
        self.assertIsNotNone(cached_secondary_fit(e,entry['execution_identity_sha256']))
        for field in ('seed','threads','memory_mb','time_cap_seconds'):
            e=owner();entry=self.plan(e)['entries'][0];row=self.physical(entry)
            row['execution_settings'][field]=True
            remember_secondary_fit(e,entry,row)
            self.assertIsNone(cached_secondary_fit(e,entry['execution_identity_sha256']))

    def test_failed_exact_recipe_is_terminal_even_if_comparator_cost_changes(self):
        e = owner(); entry = self.plan(e)['entries'][0]
        failed = {**self.physical(entry), 'status':'timeout', 'training_completed':False, 'score':None}
        remember_secondary_fit(e, entry, failed)
        e.records[1] = measured('expensive', recipe(3.)); e.records[1]['elapsed_seconds'] = 100.
        new = self.plan(e)
        self.assertGreater(new['blocked_terminal_fits'], 0)
        self.assertEqual(new['entries'][0]['terminal_attempt']['trial_id'], 'physical')


class PhysicalBudgetTests(unittest.TestCase):
    def test_cache_disabled_equivalent_sides_count_each_physical_dispatch(self):
        e = owner(); e.records[1] = measured('alias', recipe())
        with patch.dict(os.environ, {'FRANKEN_LLM_TOOLKIT':'0'}):
            plan = plan_secondary_fits(e, e.records[1], e.records[0], FOLDS)
        self.assertFalse(plan['cache_enabled'])
        self.assertEqual(plan['required_new_fits'], 2)
        self.assertEqual(plan['required_seconds'], 20.)
        self.assertEqual(plan['dispatch_seconds'], 50.)

    def test_cache_enabled_equivalent_sides_share_one_physical_dispatch(self):
        e = owner(); e.records[1] = measured('alias', recipe())
        with patch.dict(os.environ, {'FRANKEN_LLM_TOOLKIT':'1'}):
            plan = plan_secondary_fits(e, e.records[1], e.records[0], FOLDS)
        self.assertEqual(plan['required_new_fits'], 1)
        self.assertEqual(plan['required_seconds'], 10.)
        self.assertEqual(plan['dispatch_seconds'], 40.)

    def test_plan_does_not_use_future_remaining_time_or_mutate_physical_sources(self):
        e = owner(); original = copy.deepcopy(e.records)
        e.remaining = Mock(side_effect=AssertionError('remaining time must not alter fit identity'))
        first = plan_secondary_fits(e, e.records[1], e.records[0], FOLDS)
        e.records[0]['elapsed_seconds'] = 80.
        second = plan_secondary_fits(e, e.records[1], e.records[0], FOLDS)
        self.assertEqual(first['entries'][0]['execution_identity'], second['entries'][0]['execution_identity'])
        self.assertNotIn('secondary_execution_identity', original[0])
        e.remaining.assert_not_called()


class SearchAccountingTests(unittest.TestCase):
    def graph(self):
        g = ExperimentGraph('regression', 'rmse', 'portfolio', 7, llm_loop='adaptive')
        g.drafts = []
        for i in range(3): g.observe(measured('anchor'+str(i), recipe(i+1.)))
        return g

    def test_missing_provenance_never_ranks_as_measured_quality(self):
        g = self.graph()
        g.observe({'trial_id':'unproven','candidate':recipe(8.),'score':.01,'utility':-.01,'status':'ok',
            'elapsed_seconds':.001,'split_hash':'primary'})
        self.assertNotIn('unproven', [r['trial_id'] for r in g.ranked()])
        g.enqueue([recipe(9., parent_id='unproven')]); g.prioritized_pending(100.)
        self.assertEqual(g._last_idea_ranking['ready'][0]['source_state'], 'unknown')

    def test_equivalent_alias_rejected_without_fit_and_fair_probe_survives(self):
        g = self.graph()
        self.assertEqual(g.enqueue([recipe(1., hypothesis='same effective recipe')]), 0)
        self.assertEqual(g.last_enqueue_rejections[0]['reason'], 'seen_duplicate')
        g.enqueue([recipe(10.), recipe(11.), recipe(12.)])
        with patch.object(g, 'expected_cost', side_effect=lambda c:70. if c['params']['alpha']==10 else 10.):
            a = g.next(.2,100.); g.observe(measured('first',a))
            b = g.next(.2,100.); g.observe(measured('second',b))
            c = g.next(.2,100.)
        self.assertEqual([x['params']['alpha'] for x in (a,b,c)],[11.,12.,10.])

    def test_allowance_recomputed_after_prior_work_and_inclusive_timing_is_labelled(self):
        e = SimpleNamespace(config=SimpleNamespace(seconds=100.,trial_seconds=50.),
            graph=SimpleNamespace(next=Mock(return_value=None)), remaining=Mock(return_value=40.),
            _search_reserve=Mock(return_value=20.),deadline=100.)
        s = SequentialSearch(e)
        with patch('frankenml_sequential.time.monotonic',return_value=10.): s._next()
        self.assertEqual(e.graph.next.call_args.args[1],17.)
        summary = s.summary()
        self.assertIn('invocations',summary['phase_count_scope'])
        self.assertIn('inclusive',summary['phase_seconds_scope'])


class FeatureInspectionBoundaryTests(unittest.TestCase):
    def test_shift_report_is_bounded_feature_only_not_quality_evidence(self):
        train = pd.DataFrame({'x':[1.,2.,3.]*20,'cat':['a','b',None]*20})
        valid = pd.DataFrame({'x':[1e300,4.,float('inf')]*20,'cat':['new','b',None]*20})
        report = inspect_distributions(train,valid,valid,['x','cat'],max_rows=32)
        self.assertFalse(report['labels_used']); self.assertFalse(report['quality_estimated'])
        self.assertEqual(report['rows']['train']['sampled'],32)
        self.assertTrue(all(f['shift']['validation']['labels_used'] is False for f in report['features']))
        compact = compact_inspection(report,maximum=1000)
        self.assertFalse(compact['quality_estimated'])
        self.assertTrue(compact['details_truncated'])


class SequentialReserveIntegrationTests(unittest.TestCase):
    def engine(self, *, blend=True, model=True, budget_block=False):
        e = SimpleNamespace(config=SimpleNamespace(seconds=10620.,trial_seconds=720.,max_trials=5,
            llm_loop='adaptive',budget_mode='time',primary_limit_source='explicit'))
        e.records=[measured('anchor'+str(i),recipe(i+1.)) for i in range(3)]
        e.research_results=[];e.journal=Mock();e.directory=Path('/unused-no-write');e.deadline=20000.
        e.wall=1833.853952;e.remaining=lambda:e.wall
        e._automatic_blend_attempted=False;e.blend_attempts=0
        e._search_reserve=lambda:100. if e._automatic_blend_attempted else 1824.300307
        e._search_storage_available=lambda:True;e._automatic_recipe_checks=Mock(return_value=False)
        e._ask=Mock(return_value=False);e.select=Mock();e._llm_allowance=lambda *a,**k:120.
        recovery={'block_reason':'provider_cooldown','next_retry_seconds':3000.,
            'request_policy':{'block_reason':'failed_wall_budget_deferred'}} if budget_block else {}
        e.planner=SimpleNamespace(available=False,recovery_status=lambda:recovery)
        e.graph=SimpleNamespace(has_pending_expansion=False,pending_count=0,
            next=lambda *a,**k:recipe(20.) if model and e._automatic_blend_attempted else None)
        def automatic():
            if e._automatic_blend_attempted or not blend:return False
            e._automatic_blend_attempted=True;e.blend_attempts+=1;e.wall-=121.
            e.records.append({'status':'error'});return True
        e._fit_automatic_blend=automatic
        return e

    def run_search(self,e):
        s=SequentialSearch(e);s._screen=lambda c:None;s._generate_features=lambda c:c;s._check_candidates=lambda:None
        def fit(c,screened):e.records.append(measured('resumed',c));e.wall-=10.
        s._fit=fit
        with patch('frankenml_sequential.atomic_json'),patch('frankenml_sequential.time.monotonic',return_value=1000.),\
                patch('frankenml_sequential.time.sleep',side_effect=AssertionError('unexpected idle')):
            s.run()
        return s

    def test_failed_reserved_blend_runs_once_and_releases_search_without_confirmation(self):
        e=self.engine();s=self.run_search(e)
        self.assertEqual(e.blend_attempts,1);self.assertEqual(len(e.records),5)
        self.assertEqual(s.stop_reason,'explicit_primary_limit')
        self.assertGreater(e.remaining(),1600.)
        self.assertTrue(all(not c.kwargs.get('final',False) for c in e.select.call_args_list))

    def test_no_work_and_masked_budget_deferral_does_not_idle(self):
        e=self.engine(blend=False,model=False,budget_block=True);s=self.run_search(e)
        self.assertEqual(s.stop_reason,'no_ready_action_planner_failure_budget')
        self.assertEqual(len(e.records),3)

    def test_budget_deferral_does_not_block_ready_models(self):
        e=self.engine(budget_block=True);s=self.run_search(e)
        self.assertEqual(len(e.records),5);self.assertEqual(s.stop_reason,'explicit_primary_limit')

    def test_finalization_reserve_is_never_spent_on_ordinary_fit(self):
        e=self.engine(blend=False);e.wall=1825.
        e.graph.next=Mock(side_effect=AssertionError('ordinary fit entered protected reserve'))
        s=self.run_search(e)
        self.assertEqual(s.stop_reason,'finalization_reserve');e.graph.next.assert_not_called()


if __name__ == '__main__':
    unittest.main()
