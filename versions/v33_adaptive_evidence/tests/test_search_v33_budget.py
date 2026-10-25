"""Measured allocation and canonical budget tests; no model/API executions."""
import copy
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from frankenml_search import ExperimentGraph, sanitize
from frankenml_secondary_budget import plan_secondary_fits, remember_secondary_fit
from frankenml_ensemble_tools import _locked_recipe
from frankenml_sequential import SequentialSearch


def recipe(family='lightgbm', **changes):
    return sanitize({'family': family, 'features': {}, 'params': {}, **changes})


def measured(identifier, candidate, utility=-1., seconds=2., **changes):
    return {'trial_id': identifier, 'candidate': candidate, 'status': 'ok',
        'purpose': 'primary_search', 'utility': utility, 'score': -utility if utility is not None else None,
        'elapsed_seconds': seconds, 'best_iteration': 25, 'training_completed': True,
        'metadata': {'cooperative_deadline_reached': False}, **changes}


class AllocationTests(unittest.TestCase):
    def graph(self, weak='extra_trees'):
        g = ExperimentGraph('regression', 'rmse', 'portfolio', 33, llm_loop='adaptive')
        g.set_run_budget(3600.)
        g.drafts = []
        for n in range(3):
            g.observe(measured('anchor'+str(n), recipe(params={'num_leaves': 20+n}), -1.-n*.01))
        for n in range(2):
            params = {'n_neighbors': 5+2*n} if weak=='knn' else {'n_estimators': 100+n}
            g.observe(measured('weak'+str(n), recipe(weak, params=params), -2.-n*.1, 80.))
        return g

    def test_expensive_negative_family_is_not_repeated_by_count_fairness(self):
        for family in ['extra_trees', 'xgboost', 'knn']:
            with self.subTest(family=family):
                g = self.graph(family)
                candidate = recipe(family, params={'n_estimators': 300} if family!='knn' else {'n_neighbors': 11})
                receipt = g.candidate_allocation(candidate, record_deferral=True)
                self.assertFalse(receipt['allowed'])
                self.assertEqual(receipt['measured_family_wall_seconds'], 160.)
                self.assertFalse(g.is_seen(candidate))
                self.assertTrue(g.search_coverage()['allocation_deferrals'])

    def test_explicit_new_parameter_regime_gets_bounded_probe(self):
        g = self.graph()
        candidate = recipe('extra_trees', params={'n_estimators': 300}, origin='llm')
        result = g.candidate_allocation(candidate)
        self.assertTrue(result['allowed'])
        self.assertTrue(result['explicit_new_recipe'])
        self.assertFalse(result['untried_representation'])
        self.assertEqual(result['allocation_budget_seconds'], 432.)
        self.assertEqual(g.enqueue([candidate], allowance=200.), 1)
        self.assertEqual(g.next(.5, 200.)['family'], 'extra_trees')

    def test_explicit_probe_is_bounded_and_does_not_claim_training(self):
        g = self.graph()
        for n in range(6):
            g.observe(measured('later'+str(n), recipe('extra_trees', params={'n_estimators': 500+n}, origin='llm'), -2., 80.))
        candidate = recipe('extra_trees', features={'log_skew': True}, origin='llm')
        self.assertEqual(g.enqueue([candidate], allowance=200.), 1)
        receipt = g.pending_affordability(200.)
        self.assertEqual(receipt['affordable_count'], 0)
        self.assertEqual(receipt['candidates'][0]['reason'], 'measured_cost_and_negative_family_evidence')
        self.assertFalse(g.last_enqueue_deferrals[0]['training_performed'])
        self.assertFalse(g.is_seen(candidate))
        self.assertIn(candidate['family'], [c['family'] for c in g.external])

    def test_builtin_overspend_cannot_exhaust_separate_explicit_probe_allowance(self):
        g=self.graph()
        for n in range(3):
            g.observe(measured('costly-builtin'+str(n), recipe('extra_trees',params={'n_estimators':700+n}),
                seconds=200.,status='timeout',utility=None,score=None,training_completed=False))
        candidate=recipe('extra_trees',features={'log_skew':True},origin='llm')
        with patch.object(g,'expected_cost',return_value=10.):
            receipt=g.candidate_allocation(candidate)
            self.assertTrue(receipt['allowed'])
            self.assertGreater(receipt['measured_family_wall_seconds'],432.)
            self.assertEqual(receipt['measured_allocation_wall_seconds'],0.)
            self.assertEqual(receipt['allocation_account'],'explicit_llm_family')
            # The account does not reset for new parameters or representation.
            # Failed real LLM fits also consume the same bounded opportunity.
            for n in range(3):
                g.observe(measured('explicit-failure'+str(n),recipe('extra_trees',params={'n_estimators':800+n},origin='llm'),
                    seconds=150.,status='timeout',utility=None,score=None,training_completed=False))
            later=g.candidate_allocation(candidate)
            self.assertFalse(later['allowed'])
            self.assertEqual(later['measured_explicit_llm_family_wall_seconds'],450.)

    def test_cheap_or_new_positive_evidence_reopens_family(self):
        g = self.graph()
        for n in range(12):
            g.observe(measured('good'+str(n), recipe(params={'num_leaves': 200+n}), -.95, 200.))
        self.assertTrue(g.candidate_allocation(recipe('extra_trees'))['allowed'])
        g = self.graph()
        g.observe(measured('breakthrough', recipe('extra_trees', features={'log_skew': True}), -.9, 80.))
        self.assertTrue(g.candidate_allocation(recipe('extra_trees'))['allowed'])

    def test_no_premature_rejection_after_one_outcome(self):
        g = self.graph(); g.records.pop(); g._allocation_stats_cache = None
        self.assertTrue(g.candidate_allocation(recipe('extra_trees'))['allowed'])

    def test_bounded_allocation_does_not_stop_useful_family(self):
        g = self.graph(); g._autonomous_mutation_selections = 2
        for n in range(5):
            c = g.next(.5, 200.)
            self.assertIsNotNone(c)
            self.assertNotEqual(c['family'], 'extra_trees')
            g.observe(measured('good-new'+str(n), c, -1., 2.))
        self.assertFalse(g.is_seen(recipe('extra_trees', params={'n_estimators': 1000})))

    def test_nonfinite_failure_does_not_become_positive_quality_evidence(self):
        g = self.graph()
        g.observe(measured('bogus', recipe('extra_trees', features={'log_skew': True}), math.inf, 1.))
        self.assertNotIn('bogus', [r['trial_id'] for r in g.ranked()])
        self.assertFalse(g.candidate_allocation(recipe('extra_trees'))['allowed'])

    def test_capacity_limited_prediction_does_not_erase_negative_evidence(self):
        g = self.graph()
        row = measured('partial', recipe('extra_trees',features={'log_skew':True}), -.1, 70.,
            metadata={'cooperative_deadline_reached':True})
        g.observe(row)
        self.assertNotIn('partial',[r['trial_id'] for r in g.ranked()])
        self.assertFalse(g.candidate_allocation(recipe('extra_trees'))['allowed'])

    def test_whole_blend_is_not_vetoed_by_component_family(self):
        g = self.graph()
        candidate = recipe('llm_ensemble', ensemble={'method': 'blend', 'weights': [.9,.1],
            'members': [{'trial_id': r['trial_id'], 'recipe': _locked_recipe(r)}
                        for r in [g.records[0], g.records[-1]]]})
        self.assertTrue(g.candidate_allocation(candidate)['allowed'])

    def test_automatic_fixed_blend_preserves_owner_origin_without_llm_claims(self):
        g = self.graph()
        spec = {'method':'blend','weights':[.5,.5], 'members':[
            {'trial_id':r['trial_id'],'recipe':_locked_recipe(r)} for r in g.records[:2]]}
        base = {'family':'llm_ensemble','ensemble':spec,'origin':'builtin'}
        self.assertEqual(sanitize(base)['origin'], 'builtin')
        for key in ['evidence_claims','evidence_audit','proposal_provenance']:
            with self.subTest(key=key), self.assertRaises(ValueError):sanitize({**base,key:{'forged':True}})
        learned = {**spec,'weight_mode':'oof','folds':3}
        with self.assertRaises(ValueError):sanitize({**base,'ensemble':learned})


class FrozenSecondaryBudgetTests(unittest.TestCase):
    def engine(self):
        first = measured('a', recipe('linear', params={'alpha': 1.}), seconds=2.)
        second = measured('b', recipe('linear', params={'alpha': 2.}), seconds=3.)
        return SimpleNamespace(records=[first, second],
            config=SimpleNamespace(trial_seconds=720.,seed=33,threads=8,memory_mb=24576),
            task=SimpleNamespace(task_type='regression',metric='rmse',task_metadata={}))

    folds = [{'split_hash': 'fold-one'}, {'split_hash': 'fold-two'}]

    def plan(self, e):return plan_secondary_fits(e, e.records[1], e.records[0], self.folds)

    def test_cheap_complete_fits_do_not_reserve_global_twelve_minutes(self):
        e = self.engine(); p = self.plan(e)
        self.assertEqual(p['required_new_fits'], 4)
        self.assertLess(p['dispatch_seconds'], 100.)
        self.assertEqual(p['required_seconds'], 40.)
        self.assertEqual(set(p['per_fit_caps_seconds']), {40.})
        self.assertTrue(all(x['cap_evidence']['source_kind']=='completed_exact_primary_recipe' for x in p['entries']))

    def test_extreme_finite_cost_saturates_without_overflow(self):
        e=self.engine(); e.records[1]['elapsed_seconds']=sys.float_info.max
        p=self.plan(e)
        self.assertEqual(set(p['per_fit_caps_seconds']),{720.})
        self.assertTrue(math.isfinite(p['dispatch_seconds']))

    def test_cap_and_identity_stay_fixed_after_new_timing(self):
        e = self.engine(); first = self.plan(e)
        e.records[0]['elapsed_seconds'] = 200.
        e.remaining = lambda: 10.
        later = self.plan(e)
        self.assertEqual([x['execution_identity_sha256'] for x in first['entries']],
                         [x['execution_identity_sha256'] for x in later['entries']])
        self.assertEqual(first['per_fit_caps_seconds'], later['per_fit_caps_seconds'])

    def test_paired_caps_match_even_when_measured_component_costs_differ(self):
        e = self.engine(); e.records[1]['elapsed_seconds'] = 40.
        p = self.plan(e)
        self.assertEqual(set(p['per_fit_caps_seconds']),{199.})
        self.assertEqual({x['cap_evidence']['individually_derived_ceiling_seconds'] for x in p['entries']},{40.,199.})
        self.assertTrue(all(x['execution_identity']['time_cap_seconds']==199. for x in p['entries']))

    def test_new_shared_cap_is_a_real_cache_miss_not_relabelled_reuse(self):
        e = self.engine(); first = self.plan(e)
        for entry in first['entries']:
            remember_secondary_fit(e,entry,measured('old_'+str(entry['fold_index'])+entry['side'],entry['record']['candidate']))
        slower=measured('slower',recipe('linear',params={'alpha':3.}),seconds=40.)
        e.records.append(slower)
        later=plan_secondary_fits(e,slower,e.records[0],self.folds)
        self.assertEqual(later['cached_fits'],0)
        self.assertEqual(later['required_new_fits'],4)
        self.assertEqual(set(later['per_fit_caps_seconds']),{199.})
        self.assertEqual(len(e.research_fit_cache),4)

    def test_comparator_cap_change_cannot_silently_retry_failed_recipe(self):
        e = self.engine(); first = self.plan(e)
        failed = first['entries'][0]
        remember_secondary_fit(e,failed,{'trial_id':'original_failure','status':'timeout','score':None})
        slower=measured('slower',recipe('linear',params={'alpha':3.}),seconds=40.)
        e.records.append(slower)
        later=plan_secondary_fits(e,slower,e.records[0],self.folds)
        self.assertEqual(later['blocked_terminal_fits'],1)
        self.assertEqual(later['entries'][0]['terminal_attempt']['trial_id'],'original_failure')
        self.assertNotEqual(later['entries'][0]['execution_identity_sha256'],failed['execution_identity_sha256'])

    def test_cache_uses_actual_cap_and_reuses_only_completed_execution(self):
        e = self.engine(); first = self.plan(e)
        entry = first['entries'][0]
        remember_secondary_fit(e, entry, measured('secondary', e.records[0]['candidate']))
        second = self.plan(e)
        self.assertEqual(second['cached_fits'], 1)
        self.assertEqual(second['required_new_fits'], 3)
        self.assertEqual(second['entries'][0]['execution_identity']['time_cap_seconds'], 40.)
        e.config.trial_seconds = 30.
        changed = self.plan(e)
        self.assertEqual(changed['cached_fits'], 0)
        self.assertEqual(set(changed['per_fit_caps_seconds']), {30.})

    def test_failure_stays_terminal_even_after_other_success_or_remaining_change(self):
        e = self.engine(); p = self.plan(e)
        remember_secondary_fit(e, p['entries'][0], {'trial_id':'failed','status':'timeout','score':None})
        e.records[0]['elapsed_seconds'] = 150.
        p2 = self.plan(e)
        self.assertEqual(p2['blocked_terminal_fits'], 1)
        self.assertEqual(p2['entries'][0]['execution_identity_sha256'], p['entries'][0]['execution_identity_sha256'])
        self.assertFalse(getattr(e, 'research_fit_cache', {}))

    def test_untrained_copied_timing_does_not_shrink_cap(self):
        e = self.engine()
        proposed = measured('not-trained', recipe('linear',params={'alpha':8.}), seconds=.01,
            status='pending', training_completed=False)
        p = plan_secondary_fits(e, proposed, e.records[0], self.folds)
        candidate = next(x for x in p['entries'] if x['side']=='candidate')
        self.assertEqual(candidate['time_cap_seconds'], 720.)
        self.assertEqual(candidate['cap_evidence']['source_kind'], 'unmeasured_configured_ceiling')

    def test_incomplete_primary_is_not_a_completed_cost_source(self):
        for metadata in [{'cooperative_deadline_reached':True}, {'tabm':{'stop_reason':'deadline'}}]:
            with self.subTest(metadata=metadata):
                e = self.engine(); e.records[1]['metadata'] = metadata
                p = self.plan(e)
                self.assertEqual(next(x for x in p['entries'] if x['side']=='candidate')['time_cap_seconds'],720.)

    def test_untrained_blend_uses_verified_locked_components_as_estimate(self):
        e = self.engine()
        spec = {'method':'blend','weights':[.5,.5], 'members':[
            {'trial_id':r['trial_id'],'recipe':_locked_recipe(r)} for r in e.records]}
        candidate = recipe('llm_ensemble', ensemble=spec)
        proposed = {'trial_id':'not-trained-blend','candidate':candidate,'status':'pending'}
        p = plan_secondary_fits(e, proposed, e.records[0], self.folds)
        entry = next(x for x in p['entries'] if x['side']=='candidate')
        self.assertLess(entry['time_cap_seconds'], 720.)
        self.assertEqual(entry['cap_evidence']['source_kind'],'compiled_member_cost_estimate')
        self.assertFalse(entry['cap_evidence']['ensemble_training_claimed'])
        self.assertNotIn(proposed, e.records)

    def test_tampered_or_failed_blend_member_cannot_supply_cheap_estimate(self):
        for tamper in ['recipe','failed']:
            e = self.engine(); spec = {'method':'blend','weights':[.5,.5], 'members':[
                {'trial_id':r['trial_id'],'recipe':_locked_recipe(r)} for r in e.records]}
            if tamper=='recipe':spec['members'][0]['recipe']['params']['alpha']=7.
            else:e.records[0]['status']='timeout'
            p = plan_secondary_fits(e, {'candidate':recipe('llm_ensemble',ensemble=spec)}, e.records[1], self.folds)
            self.assertEqual(next(x for x in p['entries'] if x['side']=='candidate')['time_cap_seconds'],720.)


class ReserveOrderTests(unittest.TestCase):
    def test_reserved_atomic_blend_runs_before_checks_consume_its_budget(self):
        import tempfile
        import pandas as pd
        from unittest.mock import Mock
        events = []
        graph = ExperimentGraph('regression', 'rmse', 'portfolio', 33, llm_loop='adaptive')
        config = SimpleNamespace(seconds=3600., max_trials=10, llm_loop='adaptive',
            primary_limit_source='explicit', budget_mode='time')
        with tempfile.TemporaryDirectory() as folder:
            e = SimpleNamespace(config=config, graph=graph, records=[], research_results=[],
                directory=Path(folder), journal=Mock(), remaining=lambda:100.,
                _search_reserve=lambda:120., task=SimpleNamespace(X=pd.DataFrame({'x':[1.,2.,3.]})),
                train_idx=[0,1,2])
            def blend():
                events.append('whole_blend')
                return len(events)==1
            e._fit_automatic_blend=blend
            e._automatic_recipe_checks=lambda **kwargs:events.append('ordinary_checks') or False
            e.select=lambda:events.append('selection')
            loop=SequentialSearch(e)
            loop.run()
            self.assertEqual(events,['whole_blend','selection','whole_blend','ordinary_checks'])
            self.assertEqual(loop.summary()['architecture'],'sequential_v33')
            self.assertEqual(loop.summary()['stop_reason'],'finalization_reserve')
            self.assertEqual(graph._run_budget_seconds,3600.)


if __name__ == '__main__':unittest.main()
