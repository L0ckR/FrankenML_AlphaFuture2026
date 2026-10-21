"""The run loop must deduplicate the actual code returned by the coder."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_engine import Engine
from frankenml_search import ExperimentGraph, sanitize


CODE = "def transform(X):\n    X = X.copy()\n    X['contrast'] = X['a'] - X['b']\n    return X\n"


class SearchFinished(Exception):
    """Stop after the real search loop, before reporting or refitting."""


class FitReached(Exception):
    """Observe an admitted trial without training a model."""


class CoderSemanticTests(unittest.TestCase):
    def fixture(self, *, route="queue", trees=200, code=CODE):
        graph = ExperimentGraph("anomaly_detection", "roc_auc", "portfolio", 17,
                                llm_loop="adaptive")
        # Complete the real fixed portfolio before the LLM phase. No fake graph
        # scheduler or identity checker hides interactions with mark_seen().
        for index, candidate in enumerate(graph.drafts):
            graph.observe({"trial_id": f"control_{index}", "candidate": candidate,
                           "status": "ok", "utility": 0., "origin": "builtin"})
        prior = sanitize({"family": "isolation_forest", "params": {
            "n_estimators": 200, "max_samples": 256}, "features": {},
            "feature_code": CODE, "origin": "llm"})
        graph.observe({"trial_id": "already_trained", "candidate": prior,
                       "status": "ok", "utility": 0., "origin": "llm"})
        pending = sanitize({"family": "isolation_forest", "params": {
            "n_estimators": trees, "max_samples": "auto", "max_features": 1},
            "features": {}, "parent_id": "already_trained", "origin": "llm",
            "feature_request": "A newly worded request whose code is not known until the coder replies"})
        self.assertFalse(graph.is_seen(pending))
        if route == "queue":
            self.assertEqual(graph.enqueue([pending]), 1)
        else:
            # The dedicated hypothesis phase marks the unresolved request seen
            # before returning it directly to Engine.run().
            graph.mark_seen(pending)

        engine = Engine.__new__(Engine)
        engine.graph = graph
        engine.config = SimpleNamespace(max_trials=1, llm_loop="adaptive",
                                        llm_features=True, trial_seconds=100., seconds=1000.)
        engine.task = SimpleNamespace(profile={})
        engine.records = copy.deepcopy(graph.records)
        engine.research_results = []
        engine.research_cache = {}
        engine.successes = []
        engine.journal = SimpleNamespace(emit=Mock())
        engine.remaining = Mock(return_value=900.)
        engine.reserve = Mock(return_value=100.)
        engine._llm_allowance = Mock(return_value=60.)
        engine._ask = Mock(return_value=False)
        engine._coding_candidate = Mock(return_value=pending if route == "hypothesis" else None)
        engine.planner = SimpleNamespace(available=True, code_features=Mock(
            side_effect=lambda candidate, *_args, **_kwargs: {
                **copy.deepcopy(candidate), "feature_code": code}))
        engine.run_trial = Mock(side_effect=FitReached)
        engine.finalize = Mock(side_effect=SearchFinished)
        return engine, prior, pending

    def test_repeated_generated_code_is_rejected_before_training_on_both_routes(self):
        for route in ("queue", "hypothesis"):
            with self.subTest(route=route):
                engine, prior, pending = self.fixture(route=route)
                records_before = copy.deepcopy(engine.records)
                with self.assertRaises(SearchFinished):
                    engine.run()
                engine.planner.code_features.assert_called_once()
                engine.run_trial.assert_not_called()
                self.assertEqual(engine.records, records_before)
                self.assertTrue(engine.graph.is_seen(pending))
                rejection = engine.graph.last_enqueue_rejections[-1]
                self.assertEqual(rejection["reason"], "generated_semantic_duplicate")
                self.assertEqual(rejection["semantic_fingerprint"],
                                 engine.graph.semantic_fingerprint(prior))
                self.assertEqual(engine.graph.proposal_rejections_by_reason,
                                 {"generated_semantic_duplicate": 1})
                engine.journal.emit.assert_any_call("llm_proposals_rejected", reasons=[rejection])

    def test_same_code_with_a_real_model_change_is_still_admitted(self):
        engine, prior, _ = self.fixture(trees=257)
        with self.assertRaises(FitReached):
            engine.run()
        engine.run_trial.assert_called_once()
        admitted = engine.run_trial.call_args.args[0]
        self.assertEqual(admitted["params"]["n_estimators"], 257)
        self.assertEqual(admitted["feature_code"], prior["feature_code"])
        self.assertNotEqual(engine.graph.semantic_fingerprint(admitted),
                            engine.graph.semantic_fingerprint(prior))
        self.assertTrue(engine.graph.is_seen(admitted))
        self.assertEqual(engine.graph.proposal_rejections_by_reason, {})

    def test_new_code_is_not_confused_with_its_own_seen_pending_request(self):
        different_code = CODE.replace("X['a'] - X['b']", "X['a'] + X['b']")
        for route in ("queue", "hypothesis"):
            with self.subTest(route=route):
                engine, prior, pending = self.fixture(route=route, code=different_code)
                with self.assertRaises(FitReached):
                    engine.run()
                engine.run_trial.assert_called_once()
                admitted = engine.run_trial.call_args.args[0]
                self.assertTrue(engine.graph.is_seen(pending))
                self.assertTrue(engine.graph.is_seen(admitted))
                self.assertNotEqual(engine.graph.semantic_fingerprint(admitted),
                                    engine.graph.semantic_fingerprint(prior))
                self.assertEqual(engine.graph.proposal_rejections_by_reason, {})


if __name__ == "__main__":
    unittest.main()
