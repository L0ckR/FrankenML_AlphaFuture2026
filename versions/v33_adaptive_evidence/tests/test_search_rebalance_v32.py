"""Search scheduling contracts on synthetic metadata; no model or API calls."""
import copy
import math
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from frankenml_search import ExperimentGraph, sanitize
from frankenml_sequential import SequentialSearch


def recipe(family='lightgbm', **changes):
    return sanitize({'family': family, 'params': {}, 'features': {}, **changes})


def measured(identifier, candidate, utility, seconds=2., **fields):
    return {'trial_id': identifier, 'candidate': candidate, 'status': 'ok',
            'purpose': 'primary_search', 'utility': utility, 'score': -utility if utility is not None else None,
            'elapsed_seconds': seconds, 'origin': candidate.get('origin', 'builtin'), **fields}


class BalancedSearchTests(unittest.TestCase):
    def graph(self):
        graph = ExperimentGraph('regression', 'rmse', 'portfolio', 32, llm_loop='adaptive')
        graph.drafts = []
        for index in range(5):
            graph.observe(measured('top'+str(index), recipe(params={'num_leaves': 20+index}), 1.-index*.01))
        graph.observe(measured('other', recipe('extra_trees'), .7))
        return graph

    def test_unsaturated_top_family_cannot_monopolize_autonomous_expansion(self):
        graph = self.graph()
        selected = []
        def mutations(parent, ranked):
            candidate = copy.deepcopy(parent['candidate'])
            candidate.update(parent_id=parent['trial_id'], changed_component='capacity', origin='builtin')
            candidate['params']['n_estimators'] = 500 + len(selected)
            return [candidate]
        with patch.object(graph, '_mutations', side_effect=mutations):
            for index in range(6):
                candidate = graph.next(.2, 100.)
                self.assertIsNotNone(candidate)
                selected.append(candidate)
                graph.observe(measured('new'+str(index), candidate, .1))
        self.assertEqual([c['family'] for c in selected[:3]], ['lightgbm', 'lightgbm', 'extra_trees'])
        self.assertEqual(selected[5]['family'], 'extra_trees')
        self.assertEqual(graph.search_coverage()['autonomous_mutation_selections'], 6)

    def test_diversity_slot_respects_llm_priority_and_execution_gate(self):
        graph = self.graph()
        graph._autonomous_mutation_selections = 2
        pending = recipe('xgboost', params={'max_depth': 3}, origin='llm')
        graph.enqueue([pending])
        self.assertEqual(graph.next(.2, 200.)['origin'], 'llm')
        graph.set_expansion_gate(lambda row: row['trial_id'] != 'other', revision='execution')
        with patch.object(graph, '_mutations', wraps=graph._mutations):
            candidate = graph.next(.2, 200.)
        self.assertNotEqual(candidate['parent_id'], 'other')

    def test_exploration_also_rotates_distinct_representations_within_one_family(self):
        graph = self.graph()
        graph.records = graph.records[:5]
        history = recipe(features={'frequency': True}, params={'num_leaves': 30})
        graph.observe(measured('representation', history, .7))
        first = graph.records[0]['candidate']
        key = graph._branch_key(first)
        graph._mutation_family_selections['lightgbm'] = 2
        graph._mutation_branch_selections[key] = 2
        graph._autonomous_mutation_selections = 2
        self.assertEqual(graph._mutation_parents(graph.ranked(), .2)[0]['trial_id'], 'representation')

    def test_frontier_includes_measured_quality_rejection_without_promotion(self):
        graph = self.graph()
        graph.observe(measured('representation', recipe(features={'frequency': True}), .6))
        graph.observe(measured('failed', recipe('tabm'), 2., status='error'))
        graph.set_expansion_gate(lambda row: False, revision=1)
        frontier = graph.exploration_frontier(limit=4)
        self.assertEqual([r['trial_id'] for r in frontier], ['top0', 'other', 'representation'])
        self.assertIs(frontier[0], graph.records[0])
        self.assertEqual(graph.exploration_frontier(0), [])
        self.assertIsNone(graph.next(.2, 200.))
        self.assertEqual(graph.records[0]['status'], 'ok')

    def test_pending_affordability_is_read_only_and_keeps_deferred_proposals(self):
        graph = self.graph()
        cheap, slow = recipe('linear', params={'alpha': 7.}), recipe('tabm')
        graph.enqueue([cheap, slow])
        before = copy.deepcopy(graph.external)
        state = graph.pending_affordability(100.)
        self.assertEqual((state['pending_count'], state['affordable_count'], state['deferred_count']), (2, 1, 1))
        self.assertEqual(graph.external, before)
        self.assertEqual(graph.pending_affordability(150.)['affordable_count'], 2)
        self.assertFalse(state['queue_mutated'])
        for bad in (True, float('nan'), float('inf'), '100'):
            with self.assertRaises(ValueError): graph.pending_affordability(bad)

    def test_four_expensive_pending_proposals_do_not_block_a_new_affordable_fit(self):
        graph = self.graph()
        expensive = [recipe('tabm', params={'learning_rate': .001*(i+1)}) for i in range(4)]
        self.assertEqual(graph.enqueue(expensive), 4)
        seen_before = copy.deepcopy(graph._semantic_seen)
        cheap = recipe('linear', params={'alpha': 7.})
        self.assertEqual(graph.enqueue([cheap], allowance=50.), 1)
        self.assertEqual(graph.pending_count, 5)
        self.assertEqual(graph._semantic_seen, seen_before)
        selected = graph.next(.4, 50.)
        self.assertEqual(selected['family'], 'linear')
        self.assertEqual(selected['origin'], 'llm')
        self.assertEqual(graph.pending_count, 4)
        self.assertTrue(all(not graph.is_seen(c) for c in expensive))
        self.assertEqual(graph.pending_affordability(50.)['affordable_count'], 0)

    def test_ready_and_deferred_queues_have_separate_finite_capacity(self):
        graph = self.graph()
        expensive = [recipe('tabm', params={'learning_rate': .001+i*.0001}) for i in range(33)]
        self.assertEqual(graph.enqueue(expensive, allowance=30.), 32)
        self.assertEqual(graph.pending_count, 32)
        self.assertEqual(len(graph.last_enqueue_deferrals), 32)
        self.assertTrue(all(row['training_performed'] is False for row in graph.last_enqueue_deferrals))
        self.assertEqual(graph.last_enqueue_rejections[-1]['reason'], 'queue_metadata_capacity')
        self.assertFalse(graph.is_seen(expensive[-1]))
        self.assertEqual(graph.proposal_rejections_by_reason['queue_metadata_capacity'], 1)
        graph = self.graph()
        self.assertEqual(graph.enqueue([recipe('linear', params={'alpha': i+20.}) for i in range(5)],
                                       allowance=100.), 4)
        self.assertEqual(graph.last_enqueue_rejections[-1]['reason'], 'queue_full')
        self.assertEqual(graph.pending_count, 4)
        self.assertEqual(graph.last_enqueue_deferrals, [])

    def test_new_representation_does_not_inherit_cheap_fit_estimate(self):
        graph = self.graph()
        raw = recipe()
        engineered = recipe(features={'frequency': True})
        self.assertEqual(graph.expected_cost(raw), 2.)
        self.assertEqual(graph.expected_cost(engineered), 35.)
        graph.observe(measured('slow', engineered, .8, seconds=100.))
        self.assertEqual(graph.expected_cost(engineered), 100.)
        self.assertEqual(graph.expected_cost(raw), 2.)

    def test_pretraining_error_is_not_evidence_of_fast_training(self):
        graph = self.graph()
        candidate = recipe('tabm')
        for i in range(4):
            graph.observe(measured('bad'+str(i), candidate, None, .01, status='error', training_started=False))
        self.assertEqual(graph.expected_cost(candidate), 120.)
        graph.observe(measured('timed', candidate, None, 180., status='timeout', training_started=True))
        self.assertEqual(graph.expected_cost(candidate), 180.)
        graph.observe(measured('complete', candidate, .8, 60.))
        self.assertEqual(graph.expected_cost(candidate), 180., 'Incomplete fit cost remains a conservative recent bound')

    def test_owner_provenance_survives_sanitize_without_altering_execution_identity(self):
        graph = self.graph()
        plain = recipe(origin='llm')
        trace = {'schema_version': 1, 'normalized_recipe_sha256': 'a'*64, 'call': 7}
        traced = sanitize({**plain, 'proposal_provenance': trace})
        self.assertEqual(traced['proposal_provenance'], trace)
        self.assertEqual(graph.semantic_fingerprint(plain), graph.semantic_fingerprint(traced))
        parent = measured('intent', traced, .9)
        for child in graph._mutations(parent, [parent]):
            self.assertNotIn('proposal_provenance', child)
            reference = child['parent_proposal_provenance_reference']
            wire = json.dumps(trace, sort_keys=True, ensure_ascii=False, separators=(',',':'), allow_nan=False)
            self.assertEqual(reference['receipt_sha256'], hashlib.sha256(wire.encode()).hexdigest())
            self.assertEqual(reference['source_trial_id'], 'intent')
            self.assertEqual(child['origin'], 'builtin')
            self.assertEqual(child['parent_origin'], 'llm')
        self.assertEqual(traced['proposal_provenance'], trace)

    def test_small_timing_values_and_large_finite_costs_remain_valid(self):
        graph = self.graph()
        candidate = recipe('tabm')
        graph.observe(measured('tiny', candidate, .8, 1e-10))
        self.assertEqual(graph.expected_cost(candidate), 1e-10)
        graph.records[-1]['elapsed_seconds'] = sys.float_info.max
        self.assertEqual(graph.expected_cost(candidate), sys.float_info.max)
        self.assertTrue(math.isfinite(graph.expected_cost(candidate)))


class PlannerFirstLoopTests(unittest.TestCase):
    def engine(self, directory, loop='adaptive'):
        candidate = recipe('linear', origin='llm')
        events = []
        e = SimpleNamespace(directory=Path(directory), records=[], research_results=[], successes=[],
            deadline=time.monotonic()+500, split_hash='primary', _proposals_enqueued=0,
            config=SimpleNamespace(seconds=500., trial_seconds=30., max_trials=1, llm_loop=loop,
                llm_features=False, budget_mode='time', primary_limit_source='explicit'),
            task=SimpleNamespace(profile={}), journal=Mock(), remaining=Mock(return_value=400.),
            _search_reserve=Mock(return_value=25.), _search_storage_available=Mock(return_value=True),
            _llm_allowance=Mock(return_value=60.), _automatic_recipe_checks=Mock(return_value=False),
            screening=SimpleNamespace(enabled=False),
            planner=SimpleNamespace(available=True, planning_attempt_status=lambda: {'retry_allowed':False}), graph=Mock())
        e.graph.has_pending_expansion=False; e.graph.pending_count=0
        del e.graph.set_feature_profile
        e.graph.next=Mock(side_effect=lambda *a, **k: events.append('next') or candidate)
        e._ask=Mock(side_effect=lambda **k: events.append('planner') or False)
        e._coding_candidate=Mock(side_effect=lambda: events.append('forced_coder') or None)
        e.run_trial=Mock(side_effect=lambda *a, **k: (measured('trial', candidate, .8), [1.], [2.]))
        e.select=Mock(side_effect=lambda: events.append('select'))
        return e, events

    def test_adaptive_planner_precedes_candidate_and_never_forces_codegen(self):
        with tempfile.TemporaryDirectory() as directory:
            e, events = self.engine(directory)
            loop = SequentialSearch(e)
            loop.run()
            self.assertEqual(events, ['planner', 'next', 'select'])
            e._coding_candidate.assert_not_called()
            self.assertEqual(loop.summary()['architecture'], 'sequential_v32')
            self.assertEqual(e._search_phase_accounting['counts']['planning'], 1)
            self.assertIs(e._search_phase_accounting['seconds'], loop.phase_seconds)

    def test_accounting_records_failed_operations_and_legacy_keeps_coder(self):
        with tempfile.TemporaryDirectory() as directory:
            e, events = self.engine(directory, 'legacy')
            loop = SequentialSearch(e)
            with self.assertRaises(ValueError):
                loop._perform('failure', lambda: (_ for _ in ()).throw(ValueError('synthetic')))
            self.assertEqual(e._search_phase_accounting['counts']['failure'], 1)
            self.assertGreaterEqual(e._search_phase_accounting['seconds']['failure'], 0.)
            loop.run()
            self.assertIn('forced_coder', events)

if __name__ == '__main__': unittest.main()
