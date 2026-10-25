"""An unaffordable draft must not strand affordable portfolio research."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_journal import fingerprint
from frankenml_search import ExperimentGraph


class PortfolioBudgetTests(unittest.TestCase):
    def graph_with_pending_catboost(self, loop="legacy"):
        graph = ExperimentGraph("classification", "macro_f1", "portfolio", 71,
                                llm_loop=loop)
        pending = [c for c in graph.drafts if c["family"] == "catboost"][-1]
        pending_key = fingerprint(pending)
        costs = {"lightgbm": 10., "catboost": 300., "extra_trees": 25.,
                 "xgboost": 20., "histgb": 20., "linear": 10.,
                 "gaussian_nb": 5., "linear_svm": 15., "knn": 15.}
        for index, candidate in enumerate(graph.drafts):
            if fingerprint(candidate) == pending_key:
                continue
            graph.seen.add(fingerprint(candidate))
            graph.observe({"trial_id": f"trial_{index}", "candidate": candidate,
                           "status": "ok", "utility": .8 - index * .01,
                           "elapsed_seconds": costs[candidate["family"]]})
        return graph, pending

    def test_expensive_draft_stays_pending_while_cheap_mutation_runs(self):
        for loop in ("legacy", "adaptive"):
            with self.subTest(loop=loop):
                graph, pending = self.graph_with_pending_catboost(loop)
                pending_key = fingerprint(pending)
                seen_before = set(graph.seen)
                candidate = graph.next(progress=.5, remaining=100.)
                self.assertIsNotNone(candidate)
                self.assertNotIn(fingerprint(candidate), seen_before)
                self.assertNotIn(fingerprint(candidate), {fingerprint(c) for c in graph.drafts})
                self.assertLessEqual(graph.expected_cost(candidate), 80.)
                self.assertNotIn(pending_key, graph.seen)
                self.assertTrue(graph.has_unseen_drafts)
                # A later larger allowance can still run the original draft.
                next_candidate = graph.next(progress=.6, remaining=1000.)
                self.assertEqual(fingerprint(next_candidate), pending_key)

    def test_affordable_draft_retains_priority_without_generating_mutations(self):
        for loop in ("legacy", "adaptive"):
            with self.subTest(loop=loop):
                graph, pending = self.graph_with_pending_catboost(loop)
                random_before = graph.random.getstate()
                # Exactly the existing 80% cost threshold is affordable.
                candidate = graph.next(progress=.5, remaining=375.)
                self.assertEqual(fingerprint(candidate), fingerprint(pending))
                self.assertEqual(graph.random.getstate(), random_before)

    def test_all_seen_drafts_still_allow_mutations(self):
        graph, pending = self.graph_with_pending_catboost()
        graph.seen.add(fingerprint(pending))
        candidate = graph.next(progress=.5, remaining=100.)
        self.assertIsNotNone(candidate)
        self.assertNotIn(fingerprint(candidate), {fingerprint(c) for c in graph.drafts})

    def test_fallback_does_not_bypass_the_remaining_cost_limit(self):
        graph, pending = self.graph_with_pending_catboost()
        seen_before = set(graph.seen)
        self.assertIsNone(graph.next(progress=.9, remaining=5.))
        self.assertEqual(graph.seen, seen_before)
        self.assertNotIn(fingerprint(pending), graph.seen)


if __name__ == "__main__":
    unittest.main()
