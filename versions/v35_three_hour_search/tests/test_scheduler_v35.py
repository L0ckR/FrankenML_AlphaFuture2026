"""Synthetic scheduling outcomes and fake time; no API, models or task data."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from frankenml_search import ExperimentGraph, sanitize
from frankenml_sequential import SequentialSearch
from frankenml_ensemble_tools import _locked_recipe


def recipe(alpha, **extra):
    return sanitize({'family': 'linear', 'params': {'alpha': alpha}, 'features': {}, **extra})


def measured(identifier, candidate, utility=-1., **extra):
    return {'trial_id': identifier, 'candidate': candidate, 'origin': candidate.get('origin', 'builtin'),
        'status': 'ok', 'score': -utility, 'utility': utility, 'split_hash': 'primary',
        'elapsed_seconds': 10., 'training_completed': True, 'purpose': 'primary_search', **extra}


class IdeaRankingTests(unittest.TestCase):
    def graph(self):
        g = ExperimentGraph('regression', 'rmse', 'portfolio', 35, llm_loop='adaptive')
        g.drafts = []
        for i in range(3):
            g.observe(measured('anchor'+str(i), recipe(i+1), utility=-1.-i*.01))
        return g

    def test_similarly_supported_cheaper_idea_runs_before_fifo(self):
        g = self.graph()
        expensive, cheap = recipe(10), recipe(11)
        g.enqueue([expensive, cheap])
        with patch.object(g, 'expected_cost', side_effect=lambda c: 70. if c['params']['alpha']==10 else 10.):
            selected = g.next(.2, 100.)
        self.assertEqual(selected['params']['alpha'], 11)
        self.assertFalse(g.is_seen(expensive))
        receipt = g.search_coverage()['idea_scheduling']
        self.assertEqual(receipt['ready'][0]['source_state'], 'unknown')
        self.assertIsNone(receipt['ready'][0]['candidate_expected_gain'])
        self.assertIn('not_complete_cycle', receipt['scope'])

    def test_primary_parent_evidence_prioritizes_but_is_not_child_gain(self):
        g = self.graph()
        g.observe(measured('improved', recipe(4), utility=-.8))
        g.enqueue([recipe(10), recipe(11, parent_id='improved')])
        with patch.object(g, 'expected_cost', side_effect=lambda c: 5. if c['params']['alpha']==10 else 20.):
            selected = g.next(.2, 100.)
        self.assertEqual(selected['parent_id'], 'improved')
        evidence = g.search_coverage()['idea_scheduling']['ready'][0]
        self.assertAlmostEqual(evidence['source_primary_delta'], .2)
        self.assertIsNone(evidence['candidate_expected_gain'])

    def test_unmatched_split_or_incomplete_parent_is_unknown(self):
        for change in ({'split_hash': 'other'}, {'training_completed': False},
                       {'purpose': 'confirmation'}, {'utility': float('nan')}):
            with self.subTest(change=change):
                g = self.graph()
                row = measured('parent', recipe(4), utility=-.1)
                row.update(change); g.observe(row)
                g.enqueue([recipe(10, parent_id='parent')])
                g.prioritized_pending(100.)
                self.assertEqual(g._last_idea_ranking['ready'][0]['source_state'], 'unknown')

    def test_oldest_affordable_unknown_gets_every_third_external_dispatch(self):
        g = self.graph()
        g.enqueue([recipe(10), recipe(11), recipe(12)])
        with patch.object(g, 'expected_cost', side_effect=lambda c: 70. if c['params']['alpha']==10 else 10.):
            first = g.next(.2, 100.); g.observe(measured('first', first))
            second = g.next(.3, 100.); g.observe(measured('second', second))
            g.enqueue([recipe(13)])
            third = g.next(.4, 100.)
        self.assertEqual([r['params']['alpha'] for r in [first,second,third]], [11,12,10])
        self.assertEqual(g._last_idea_ranking['mode'], 'oldest_affordable_probe')

    def test_unaffordable_idea_is_retained_not_marked_seen(self):
        g = self.graph(); expensive, cheap = recipe(10), recipe(11)
        g.enqueue([expensive, cheap]); g._external_rank_dispatches = 2
        with patch.object(g, 'expected_cost', side_effect=lambda c: 200. if c['params']['alpha']==10 else 10.):
            selected = g.next(.2, 100.)
        self.assertEqual(selected['params']['alpha'], 11)
        self.assertFalse(g.is_seen(expensive))
        self.assertEqual(g.pending_count, 1)

    def test_whole_blend_does_not_inherit_negative_component_tier(self):
        g = self.graph(); g.observe(measured('weak', recipe(4), utility=-3.))
        blend = sanitize({'family':'llm_ensemble', 'ensemble':{'method':'blend','weights':[.9,.1],
            'members':[{'trial_id':r['trial_id'],'recipe':_locked_recipe(r)}
                       for r in [g.records[-1],g.records[0]]]}})
        g.enqueue([blend]); g.prioritized_pending(1000.)
        receipt = g._last_idea_ranking['ready'][0]
        self.assertEqual(receipt['source_state'], 'unknown')
        self.assertEqual(receipt['priority_tier'], 1)

    def test_initial_three_anchors_keep_existing_order(self):
        g = ExperimentGraph('regression','rmse','portfolio',35,llm_loop='adaptive')
        expected = copy.deepcopy(g.drafts[0])
        g.enqueue([recipe(99)])
        self.assertEqual(g.semantic_fingerprint(g.next(0.,1000.)), g.semantic_fingerprint(expected))
        self.assertIsNone(g._last_idea_ranking)

    def test_ranking_only_metadata_does_not_consume_dispatch_or_change_recipe(self):
        g = self.graph(); g.enqueue([recipe(10),recipe(11)])
        before = copy.deepcopy(g.external)
        g.prioritized_pending(100.); g.prioritized_pending(100.)
        self.assertEqual(g.external, before)
        self.assertEqual(g._external_rank_dispatches, 0)
        self.assertFalse(any(g.is_seen(c) for c in g.external))

    def test_llm_claimed_gain_and_confidence_do_not_override_measured_cost(self):
        g = self.graph()
        g.enqueue([recipe(10, expected_gain=999., confidence=1.), recipe(11)])
        with patch.object(g, 'expected_cost', side_effect=lambda c: 70. if c['params']['alpha']==10 else 10.):
            self.assertEqual(g.next(.2, 100.)['params']['alpha'], 11)
        self.assertTrue(all(row['candidate_expected_gain'] is None for row in g._last_idea_ranking['ready']))

    def test_external_dispatch_expired_deadline_does_not_consume_probe(self):
        g = self.graph(); g.enqueue([recipe(10)]); g._external_rank_dispatches = 2
        with patch('frankenml_search.time.monotonic',return_value=5.):
            self.assertIsNone(g.next(.2,100.,deadline=4.))
        self.assertEqual(g._external_rank_dispatches,2)
        self.assertEqual(g.pending_count,1)


class ReserveGapTests(unittest.TestCase):
    def engine(self, *, blend_status='error', ordinary_after=True, feasible=True):
        e = SimpleNamespace()
        e.config = SimpleNamespace(seconds=3600., trial_seconds=720., max_trials=39,
            llm_loop='adaptive', budget_mode='time', primary_limit_source='explicit')
        e.records = [{} for _ in range(37)]; e.research_results = []
        e.journal = Mock(); e.directory = Path('/unused-no-write'); e.deadline = 5000.
        e._automatic_blend_attempted = False; e.blend_attempts = 0
        e.wall = 1833.853952; e.remaining = lambda: e.wall
        e._search_reserve = lambda: 100. if e._automatic_blend_attempted else 1824.300307
        e.planner = SimpleNamespace(available=False, recovery_status=lambda: {'next_retry_seconds':110.})
        e._ask = Mock(return_value=False); e.select = Mock()
        e._search_storage_available = lambda: True
        e._automatic_recipe_checks = Mock(return_value=False)
        e._llm_allowance = lambda *a, **k: 0.
        e.graph = SimpleNamespace(has_pending_expansion=False, pending_count=0,
            next=lambda *a, **k: recipe(20) if ordinary_after and e._automatic_blend_attempted else None)
        def blend():
            if e._automatic_blend_attempted or not feasible:
                return False
            e._automatic_blend_attempted = True; e.blend_attempts += 1
            e.records.append({'status':blend_status}); e.wall -= 121.
            return True
        e._fit_automatic_blend = blend
        return e

    def run_search(self, e):
        s = SequentialSearch(e)
        s._generate_features = lambda c:c; s._screen = lambda c:None
        s._check_candidates = lambda:None
        def fit(c, screened):
            self.assertTrue(e._automatic_blend_attempted)
            e.records.append({'status':'ok'}); e.wall -= 10.
        s._fit = fit
        with patch('frankenml_sequential.atomic_json'), patch('frankenml_sequential.time.monotonic',return_value=1000.):
            s.run()
        return s

    def test_failed_blend_releases_gap_reservation_and_resumes_primary(self):
        e = self.engine(blend_status='error')
        self.assertGreater(e.remaining()-e._search_reserve(), 8.)
        self.assertLess(.8*(e.remaining()-e._search_reserve()-3.), 5.25)
        s = self.run_search(e)
        self.assertEqual(e.blend_attempts,1)
        self.assertEqual([r.get('status') for r in e.records[-2:]], ['error','ok'])
        self.assertEqual(s.stop_reason,'explicit_primary_limit')
        self.assertGreater(e.remaining(),1600.)
        self.assertTrue(all(not call.kwargs.get('final', False) for call in e.select.call_args_list))

    def test_successful_blend_resumes_search_without_final_confirmation(self):
        e = self.engine(blend_status='ok'); s = self.run_search(e)
        self.assertEqual(e.blend_attempts,1)
        self.assertEqual(len(e.records),39)
        self.assertGreaterEqual(s.phase_counts['automatic_whole_blend'],1)
        self.assertTrue(all(not call.kwargs for call in e.select.call_args_list))

    def test_terminal_failed_blend_is_not_retried_when_no_ordinary_idea(self):
        e = self.engine(ordinary_after=False)
        # No LLM recovery for this no-ideas case, so the fake clock need not wait.
        e.planner.recovery_status = lambda: {}
        s = self.run_search(e)
        self.assertEqual(e.blend_attempts,1)
        self.assertEqual(len(e.records),38)
        self.assertEqual(s.stop_reason,'candidate_space_exhausted')

    def test_infeasible_blend_does_not_loop_or_consume_a_fit(self):
        e = self.engine(feasible=False); s = self.run_search(e)
        self.assertEqual(e.blend_attempts,0)
        self.assertEqual(len(e.records),37)
        self.assertEqual(s.stop_reason,'candidate_space_exhausted')
        self.assertTrue(any(call.args[0]=='sequential_idle_decision' for call in e.journal.emit.call_args_list))

    def test_empty_queue_does_not_wait_for_deferred_or_exhausted_failure_budget(self):
        for reason in ('failed_wall_budget_deferred', 'failed_wall_budget_exhausted'):
            for masked in (False, True):
                with self.subTest(reason=reason, transport_masked=masked):
                    e = self.engine(feasible=False, ordinary_after=False)
                    e.wall = 9000.
                    e.planner.recovery_status = lambda: {
                        'next_retry_seconds': 3000.,
                        'block_reason': 'provider_cooldown' if masked else reason,
                        'request_policy': {'block_reason': reason}}
                    # Even a stale retry receipt cannot spin past this budget.
                    e.planner.available = True
                    e.planner.planning_attempt_status = lambda: {'retry_allowed': True,
                        'evidence_key': '37:0'}
                    e._llm_allowance = lambda *a, **k: 120.
                    with patch('frankenml_sequential.time.sleep', side_effect=AssertionError('idle wait')):
                        s = self.run_search(e)
                    self.assertEqual(len(e.records), 37)
                    self.assertEqual(s.stop_reason, 'no_ready_action_planner_failure_budget')
                    event = next(c.kwargs for c in e.journal.emit.call_args_list
                        if c.args[0]=='sequential_idle_decision')
                    self.assertEqual(event['planner_failure_budget_reason'], reason)
                    self.assertTrue(event['planner_budget_wait_skipped'])
                    self.assertEqual(event['planner_recovery_seconds'], 3000.)

    def test_failure_budget_deferral_does_not_stop_ready_model_work(self):
        e = self.engine(feasible=False)
        e._automatic_blend_attempted = True
        e.wall = 9000.
        e.planner.recovery_status = lambda: {'next_retry_seconds': 3000.,
            'block_reason': 'failed_wall_budget_deferred',
            'request_policy': {'block_reason': 'failed_wall_budget_deferred'}}
        with patch('frankenml_sequential.time.sleep', side_effect=AssertionError('idle wait')):
            s = self.run_search(e)
        self.assertEqual(len(e.records), 39)
        self.assertEqual(s.stop_reason, 'explicit_primary_limit')
        self.assertFalse(any(c.args[0]=='sequential_idle_decision' for c in e.journal.emit.call_args_list))

    def test_short_transport_or_schema_cooldown_can_recover_without_premature_stop(self):
        for reason in ('provider_cooldown', 'role_cooldown'):
            with self.subTest(reason=reason):
                e = self.engine(feasible=False)
                e._automatic_blend_attempted = True
                recovered = [False]
                e.graph.next = lambda *a, **k: recipe(20) if recovered[0] else None
                e.planner.recovery_status = lambda: {'next_retry_seconds': 60.,
                    'block_reason': reason, 'request_policy': {'block_reason': None}}
                with patch('frankenml_sequential.time.sleep', side_effect=lambda delay: recovered.__setitem__(0, True)) as sleep:
                    s = self.run_search(e)
                sleep.assert_called_once_with(.25)
                self.assertEqual(len(e.records), 39)
                self.assertEqual(s.stop_reason, 'explicit_primary_limit')

    def test_long_transport_cooldown_does_not_keep_empty_search_idle(self):
        e = self.engine(feasible=False, ordinary_after=False)
        e.wall = 9000.
        e.planner.recovery_status = lambda: {'next_retry_seconds': 61.,
            'block_reason': 'provider_cooldown', 'request_policy': {'block_reason': None}}
        with patch('frankenml_sequential.time.sleep', side_effect=AssertionError('idle wait')):
            s = self.run_search(e)
        self.assertEqual(len(e.records), 37)
        self.assertEqual(s.stop_reason, 'candidate_space_exhausted')


if __name__ == '__main__':
    unittest.main()
