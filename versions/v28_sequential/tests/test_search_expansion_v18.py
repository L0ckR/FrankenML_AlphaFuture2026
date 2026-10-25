"""Synthetic search contracts: expand observed branches without fitting data."""
from pathlib import Path
import copy
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from frankenml_journal import fingerprint
from frankenml_search import ExperimentGraph, recipe_lineage, sanitize


def record(identifier, family, utility, *, seconds=2., origin='builtin', params=None):
    return {'trial_id': identifier, 'status': 'ok', 'utility': utility,
            'elapsed_seconds': seconds, 'origin': origin,
            'candidate': sanitize({'family': family, 'params': params or {}, 'features': {},
                                   'origin': origin, 'parent_id': None})}


class SearchExpansionTests(unittest.TestCase):
    def graph(self, *, saturate=True, top_seconds=2., extra_origin='builtin', extra_seconds=2., second=False):
        graph = ExperimentGraph('regression', 'rmse', 'portfolio', 18, llm_loop='adaptive')
        graph.drafts = []
        for index in range(5):
            graph.observe(record('top' + str(index), 'lightgbm', 1. - index * .01,
                                 seconds=top_seconds, params={'n_estimators': 400 + index * 40}))
        graph.observe(record('extra', 'extra_trees', .8, seconds=extra_seconds,
                             origin=extra_origin, params={'n_estimators': 200}))
        if second:
            graph.observe(record('cat', 'catboost', .7, params={'iterations': 200}))
        if saturate:
            self.saturate(graph, graph.ranked()[:5])
        return graph

    def saturate(self, graph, parents, *, semantic_aliases=False):
        for parent in parents:
            for child in graph._mutations(parent, graph.ranked()):
                if semantic_aliases:
                    child = copy.deepcopy(child)
                    child['features']['drop_constant'] = True
                graph.mark_seen(child)

    def test_saturated_top_five_expands_to_observed_family_representative(self):
        graph = self.graph()
        seen = set(graph._semantic_seen)
        child = graph.next(.1, 100.)
        self.assertEqual(child['family'], 'extra_trees')
        self.assertEqual(child['parent_id'], 'extra')
        self.assertNotIn(graph.semantic_fingerprint(child), seen)
        summary = graph.expansion_summary()
        self.assertEqual((summary['scans'], summary['selected']), (1, 1))
        self.assertEqual(summary['family_selections'], {'extra_trees': 1})
        self.assertEqual(summary['last_scan']['status'], 'selected')
        self.assertEqual(summary['last_scan']['parent_trial_id'], 'extra')
        self.assertEqual(summary['last_scan']['parents_considered'], 1)

    def test_unaffordable_top_five_cannot_strand_an_affordable_other_family(self):
        graph = self.graph(saturate=False, top_seconds=200.)
        top_variants = {graph.semantic_fingerprint(c)
                        for p in graph.ranked()[:5] for c in graph._mutations(p, graph.ranked())}
        self.assertTrue(top_variants - graph._semantic_seen)
        child = graph.next(.8, 50.)
        self.assertEqual(child['family'], 'extra_trees')
        self.assertLessEqual(graph.expected_cost(child), 40.)
        self.assertTrue(top_variants - graph._semantic_seen)

    def test_cost_skips_do_not_mark_recipes_seen_and_later_budget_can_use_them(self):
        graph = self.graph(extra_seconds=100.)
        before = set(graph._semantic_seen)
        self.assertIsNone(graph.next(.5, 100.))
        self.assertEqual(graph._semantic_seen, before)
        self.assertEqual(graph.expansion_summary()['last_scan']['parents_skipped_cost'], 1)
        child = graph.next(.6, 125.)  # Exact pre-existing 80% affordability boundary.
        self.assertEqual(child['parent_id'], 'extra')

    def test_family_representatives_precede_deeper_same_family_variants(self):
        graph = self.graph(second=True)
        first = graph.next(.1, 200.)
        graph.observe({**record('expanded1', first['family'], .6), 'candidate': first})
        second = graph.next(.1, 200.)
        self.assertEqual((first['family'], second['family']), ('extra_trees', 'catboost'))
        self.assertEqual(second['parent_id'], 'cat')

    def test_exhausted_family_representative_does_not_hide_another_strong_branch(self):
        graph = self.graph()
        extra = next(row for row in graph.records if row['trial_id'] == 'extra')
        self.saturate(graph, [extra])
        graph.observe(record('other_branch', 'extra_trees', .7, params={'n_estimators': 320}))
        child = graph.next(.1, 200.)
        self.assertEqual(child['parent_id'], 'other_branch')

    def test_semantic_aliases_are_not_refitted_and_exhaustion_is_finite(self):
        graph = self.graph()
        extra = graph.ranked()[5]
        children = graph._mutations(extra, graph.ranked())
        self.saturate(graph, [extra], semantic_aliases=True)
        self.assertTrue(any(fingerprint(c) not in graph.seen and graph.is_seen(c) for c in children))
        before = set(graph._semantic_seen)
        with patch.object(graph, '_mutations', wraps=graph._mutations) as mutations:
            self.assertIsNone(graph.next(.1, 200.))
        self.assertEqual(mutations.call_count, 6)  # Five local parents, one expansion parent.
        self.assertEqual(graph._semantic_seen, before)
        self.assertEqual(graph.expansion_summary()['last_scan']['status'], 'no_affordable_unseen_mutation')
        self.assertIsNone(graph.next(.1, 200.))
        self.assertEqual(graph._semantic_seen, before)

    def test_returned_expansion_candidates_are_marked_seen_before_any_fit(self):
        graph = self.graph()
        selected = []
        for _ in range(30):
            child = graph.next(.1, 200.)
            if child is None:
                break
            key = graph.semantic_fingerprint(child)
            self.assertIn(key, graph._semantic_seen)
            self.assertNotIn(key, selected)
            selected.append(key)
        self.assertGreater(len(selected), 0)
        self.assertLess(len(selected), 30)
        self.assertIsNone(graph.next(.1, 200.))

    def test_same_seed_and_observed_records_give_same_expansion_sequence(self):
        graphs = [self.graph(second=True), self.graph(second=True)]
        sequences = []
        for graph in graphs:
            sequence = []
            for index in range(15):
                child = graph.next(.2, 200.)
                if child is None:
                    break
                sequence.append(graph.semantic_fingerprint(child))
                graph.observe({**record('new' + str(index), child['family'], .5), 'candidate': child})
            sequences.append(sequence)
        self.assertEqual(sequences[0], sequences[1])
        self.assertEqual(graphs[0].expansion_summary(), graphs[1].expansion_summary())

    def test_expansion_preserves_llm_ancestry_in_builtin_child(self):
        graph = self.graph(extra_origin='llm')
        child = graph.next(.1, 200.)
        self.assertEqual(child['origin'], 'builtin')
        self.assertEqual(child['parent_origin'], 'llm')
        expanded = {**record('expanded', child['family'], .7), 'candidate': child}
        lineage = recipe_lineage(expanded, graph.records)
        self.assertTrue(lineage['contains_llm'])
        self.assertFalse(lineage['pure_builtin'])
        self.assertEqual(lineage['unresolved_ancestor_ids'], [])

    def test_improving_expansion_returns_to_normal_top_five_search(self):
        graph = self.graph()
        child = graph.next(.1, 200.)
        graph.observe({**record('new_best', child['family'], 2.), 'candidate': child})
        next_child = graph.next(.1, 200.)
        self.assertEqual(next_child['parent_id'], 'new_best')
        self.assertEqual(graph.expansion_summary()['scans'], 1)

    def test_pending_llm_proposal_and_affordable_draft_keep_priority(self):
        graph = self.graph()
        external = sanitize({'family': 'linear', 'params': {'alpha': 7.}, 'features': {}})
        self.assertEqual(graph.enqueue([external]), 1)
        child = graph.next(.1, 200.)
        self.assertEqual(child['origin'], 'llm')
        self.assertEqual(child['family'], 'linear')
        self.assertEqual(graph.expansion_summary()['scans'], 0)
        graph.drafts = [sanitize({'family': 'histgb', 'params': {}, 'features': {}})]
        child = graph.next(.1, 200.)
        self.assertEqual(child['family'], 'histgb')
        self.assertEqual(graph.expansion_summary()['scans'], 0)

    def test_failed_or_unscored_records_are_not_expansion_parents(self):
        graph = self.graph()
        graph.records[-1]['status'] = 'failed'
        graph.observe({**record('unscored', 'catboost', .5), 'utility': None})
        self.assertIsNone(graph.next(.1, 200.))
        self.assertEqual(graph.expansion_summary()['last_scan']['available_parent_count'], 0)

    def test_scan_is_bounded_and_diagnostics_do_not_claim_global_exhaustion(self):
        graph = self.graph()
        self.saturate(graph, [graph.ranked()[5]])
        graph.observe(record('last_parent', 'extra_trees', .6, params={'n_estimators': 320}))
        with patch.object(graph, 'EXPANSION_PARENT_LIMIT', 1):
            self.assertIsNone(graph.next(.1, 200.))
        summary = graph.expansion_summary()
        self.assertEqual(summary['last_scan']['parents_considered'], 1)
        self.assertEqual(summary['last_scan']['status'], 'tranche_pending')
        self.assertTrue(graph.has_pending_expansion)
        self.assertFalse(summary['last_scan']['scan_complete'])
        # A new call resumes the unfinished pass, without raising the cap.
        self.assertEqual(graph.next(.1, 200.)['parent_id'], 'last_parent')

    def test_summary_is_a_copy_and_nonportfolio_policies_are_unchanged(self):
        graph = self.graph()
        graph.next(.1, 200.)
        summary = graph.expansion_summary()
        summary['last_scan']['status'] = 'forged'
        summary['family_selections'].clear()
        self.assertEqual(graph.expansion_summary()['last_scan']['status'], 'selected')
        self.assertTrue(graph.expansion_summary()['family_selections'])
        greedy = self.graph()
        greedy.policy = 'greedy'
        self.assertIsNone(greedy.next(.1, 200.))
        self.assertEqual(greedy.expansion_summary()['scans'], 0)

    def test_classification_and_ranking_expand_without_changing_task_recipes(self):
        for task, metric, primary, alternative in [
            ('classification', 'macro_f1', 'histgb', 'extra_trees'),
            ('ranking', 'ndcg@10', 'lightgbm_ranker', 'catboost_ranker'),
        ]:
            with self.subTest(task=task):
                graph = ExperimentGraph(task, metric, 'portfolio', 18, llm_loop='adaptive')
                graph.drafts = []
                for index in range(5):
                    count_key = 'max_iter' if primary == 'histgb' else 'n_estimators'
                    graph.observe(record('top' + str(index), primary, 1. - index * .01,
                                         params={count_key: 400 + index * 40}))
                graph.observe(record('alternative', alternative, .8))
                self.saturate(graph, graph.ranked()[:5])
                child = graph.next(.1, 200.)
                self.assertEqual((child['family'], child['parent_id']), (alternative, 'alternative'))
                self.assertEqual(graph.expansion_summary()['selected'], 1)

    def test_unlabeled_anomaly_records_do_not_create_ranked_expansion(self):
        graph = ExperimentGraph('anomaly_detection', 'roc_auc', 'portfolio', 18, llm_loop='adaptive')
        for index, candidate in enumerate(graph.drafts):
            graph.observe({'trial_id': 'anomaly' + str(index), 'candidate': candidate,
                           'status': 'ok', 'utility': None, 'elapsed_seconds': 2.})
        self.assertIsNone(graph.next(.1, 200.))
        self.assertEqual(graph.expansion_summary()['scans'], 0)


if __name__ == '__main__':
    unittest.main()
