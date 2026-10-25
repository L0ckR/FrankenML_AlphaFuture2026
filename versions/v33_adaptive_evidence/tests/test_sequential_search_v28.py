"""Resumable ordinary search, synthetic records only; no model fits."""
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from frankenml_search import ExperimentGraph, recipe_lineage, sanitize


def row(index, *, origin='builtin'):
    return {'trial_id': f'p{index:04d}', 'status': 'ok', 'utility': -index,
        'elapsed_seconds': 1., 'origin': origin,
        'candidate': sanitize({'family': 'linear', 'params': {'alpha': 1.+index},
                              'features': {}, 'origin': origin})}


def child(parent):
    c = copy.deepcopy(parent['candidate'])
    c.update(parent_id=parent['trial_id'], origin='builtin', changed_component='regularization',
             parent_origin=parent['origin'])
    c['params']['alpha'] += 1000.
    return sanitize(c)


class SequentialSearchTests(unittest.TestCase):
    def graph(self, count=220):
        g = ExperimentGraph('regression', 'rmse', 'portfolio', 28, llm_loop='adaptive')
        g.drafts = []
        for i in range(count):
            g.observe(row(i))
        return g

    def test_unseen_parent_after_200_is_found_on_next_tranche(self):
        g = self.graph()
        with patch.object(g, '_mutations', side_effect=lambda p,r: [child(p)] if p['trial_id']=='p0219' else []):
            self.assertIsNone(g.next(.2, 100.))
            self.assertTrue(g.has_pending_expansion)
            first = g.expansion_summary()['last_scan']
            self.assertEqual(first['parents_considered'], 200)
            self.assertEqual(first['status'], 'tranche_pending')
            candidate = g.next(.2, 100.)
        self.assertEqual(candidate['parent_id'], 'p0219')
        self.assertTrue(g.is_seen(candidate))

    def test_new_high_scoring_results_do_not_reset_waiting_parents(self):
        g = self.graph()
        with patch.object(g, '_mutations', side_effect=lambda p,r: [child(p)] if p['trial_id']=='p0219' else []):
            self.assertIsNone(g.next(.2, 100.))
            for i in range(220, 230):
                new = row(i); new['utility'] = 1000+i; g.observe(new)
            self.assertEqual(g.next(.2, 100.)['parent_id'], 'p0219')
        self.assertEqual(g.expansion_summary()['rounds'], 1)

    def test_expensive_parents_do_not_hide_affordable_tail(self):
        g = self.graph()
        with patch.object(g, '_mutations', side_effect=lambda p,r: [child(p)]), patch.object(
                g, 'expected_cost', side_effect=lambda c: 1. if c['params']['alpha'] in (220.,1220.) else 1000.):
            self.assertIsNone(g.next(.2, 50.))
            self.assertTrue(g.has_pending_expansion)
            self.assertEqual(g.next(.2, 50.)['parent_id'], 'p0219')
            self.assertFalse(g.is_seen(child(g.records[5])))

    def test_full_finite_pass_exhausts_and_no_fit_is_repeated(self):
        g = self.graph()
        with patch.object(g, '_mutations', return_value=[]):
            self.assertIsNone(g.next(.2, 100.))
            self.assertIsNone(g.next(.2, 100.))
            self.assertFalse(g.has_pending_expansion)
            rounds = g.expansion_summary()['rounds']
            self.assertIsNone(g.next(.2, 99.))
            self.assertEqual(g.expansion_summary()['rounds'], rounds)
            self.assertEqual(g.expansion_summary()['last_scan']['parents_considered'], 0)

    def test_deadline_keeps_unfinished_parent_without_marking_seen(self):
        g = self.graph(8)
        before = set(g._semantic_seen)
        with patch.object(g, '_mutations', side_effect=lambda p,r: [child(p)]), patch(
                'frankenml_search.time.monotonic', side_effect=[0., 2.]):
            self.assertIsNone(g._expand(g.ranked(), 100., deadline=1.))
        self.assertTrue(g.has_pending_expansion)
        self.assertEqual(g._semantic_seen, before)
        with patch.object(g, '_mutations', side_effect=lambda p,r: [child(p)]):
            result = g._expand(g.ranked(), 100.)
        self.assertEqual(result['parent_id'], 'p0005')

    def test_expired_deadline_never_consumes_pending_llm_candidate(self):
        g = self.graph(6)
        candidate = sanitize({'family':'linear','params':{'alpha':9000},'features':{}})
        g.enqueue([candidate])
        with patch('frankenml_search.time.monotonic', return_value=5.):
            self.assertIsNone(g.next(.2, 100., deadline=4.))
        self.assertEqual(g.pending_count, 1)
        self.assertFalse(g.is_seen(candidate))
        self.assertEqual(g.next(.2,100.)['origin'], 'llm')

    def test_selected_parent_returns_to_tail_and_semantic_duplicates_are_skipped(self):
        g = self.graph(8)
        def mutations(p,r):
            c = child(p); alias = copy.deepcopy(c); alias['features']['drop_constant'] = True
            return [c, alias]
        with patch.object(g, '_mutations', side_effect=mutations):
            results = [g._expand(g.ranked(), 100.) for _ in range(4)]
        self.assertEqual([c['parent_id'] for c in results[:3]], ['p0005','p0006','p0007'])
        self.assertIsNone(results[3])
        self.assertFalse(g.has_pending_expansion)

    def test_larger_allowance_revisits_cost_skips(self):
        g = self.graph(6)
        with patch.object(g, '_mutations', side_effect=lambda p,r:[child(p)]), patch.object(g,'expected_cost',return_value=50.):
            self.assertIsNone(g._expand(g.ranked(), 20.))
            self.assertFalse(g.has_pending_expansion)
            self.assertIsNotNone(g._expand(g.ranked(), 100.))

    def test_release_screened_but_unattempted_recipe_allows_full_second_chance(self):
        g = self.graph(6)
        proposal = child(g.records[5])
        g.mark_seen(proposal)
        self.assertTrue(g.release_unattempted(proposal))
        self.assertFalse(g.is_seen(proposal))
        self.assertFalse(g.release_unattempted(proposal))
        self.assertEqual(g.enqueue([proposal]), 1)
        self.assertEqual(g.next(.2,100.)["params"], proposal["params"])

    def test_release_cannot_unmark_actual_success_failure_or_semantic_alias(self):
        for status in ("ok", "error"):
            with self.subTest(status=status):
                g = self.graph(6)
                attempted = child(g.records[5])
                g.observe({"trial_id":"attempted","status":status,"candidate":attempted,
                           "utility":None,"elapsed_seconds":1.})
                alias = copy.deepcopy(attempted)
                alias["features"]["drop_constant"] = True
                self.assertFalse(g.release_unattempted(alias))
                self.assertTrue(g.is_seen(alias))
                self.assertTrue(g.is_seen(attempted))

    def test_fixed_oof_and_stack_atomic_recipes_do_not_collide(self):
        from frankenml_ensemble_tools import resolve_ensemble_candidate
        from frankenml_journal import fingerprint
        g = self.graph(3)  # Complete the common three-fit warmup before LLM admission.
        for r in g.records:
            r.update(worker_started=True, training_completed=True, purpose="primary_search",
                     split_hash="same_split", score=1.)
        common = {"member_ids": [r["trial_id"] for r in g.records[:2]], "reason": "Synthetic comparison",
                  "evidence_claims": []}
        actions = [
            {**common, "tool": "propose_blend", "weights": [1., 2.]},
            {**common, "tool": "propose_blend", "weights": [1., 2.], "weight_mode": "oof", "folds": 3},
            {**common, "tool": "propose_stack", "folds": 3, "meta": {"kind": "ridge", "alpha": 1.}}]
        recipes = [resolve_ensemble_candidate(a, g.records, "regression") for a in actions]
        self.assertEqual(len({fingerprint(c) for c in recipes}), 3)
        self.assertEqual(len({g.semantic_fingerprint(c) for c in recipes}), 3)
        for c in recipes:
            self.assertEqual(g.enqueue([c]), 1)
            selected = g.next(.1, 1000.)
            self.assertEqual(g.semantic_fingerprint(selected), g.semantic_fingerprint(c))
            self.assertEqual(g.enqueue([c]), 0)
            self.assertEqual(g.last_enqueue_rejections[0]["reason"], "seen_duplicate")
        alias = resolve_ensemble_candidate({**actions[0], "member_ids": common["member_ids"][::-1],
                                           "weights": [4., 2.]}, g.records, "regression")
        self.assertEqual(g.semantic_fingerprint(alias), g.semantic_fingerprint(recipes[0]))
        self.assertEqual(g.enqueue([alias]), 0)

    def test_same_seed_and_changes_have_same_sequence_and_llm_ancestry(self):
        paths=[]
        for _ in range(2):
            g=self.graph(8);g.records[5]['origin']='llm';g.records[5]['candidate']['origin']='llm'
            with patch.object(g,'_mutations',side_effect=lambda p,r:[child(p)]):
                values=[g._expand(g.ranked(),100.) for _ in range(4)]
            self.assertTrue(recipe_lineage({'trial_id':'new','candidate':values[0],'origin':'builtin'},g.records)['contains_llm'])
            paths.append(([g.semantic_fingerprint(c) for c in values if c],g.expansion_summary()))
        self.assertEqual(paths[0],paths[1])


if __name__=='__main__': unittest.main()
