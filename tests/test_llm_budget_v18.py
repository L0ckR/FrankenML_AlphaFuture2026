"""Budget/context contracts with synthetic records and mocked provider calls only."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_candidates import effective_config
from frankenml_context import resolve_recipe_override
from frankenml_engine import Engine
from frankenml_llm import Planner, compact_experiment, sanitize_candidate
from frankenml_search import sanitize


def response(value, tokens=100):
    return {"id": "mock-response", "model": "mock-model", "choices": [
        {"message": {"role": "assistant", "content": value if isinstance(value, str) else json.dumps(value)},
         "finish_reason": "stop"}], "usage": {"prompt_tokens": 20, "completion_tokens": tokens, "total_tokens": 20 + tokens}}


def record(name, score=1., origin="builtin"):
    return {"trial_id": name, "status": "ok", "origin": origin, "score": score, "utility": -score,
            "elapsed_seconds": 2., "candidate": {"family": "lightgbm", "params": {"num_leaves": 31},
                "features": {}, "target_transform": "none", "class_weight_power": 0., "origin": origin},
            "diagnostics": {"metric": "rmse", "rmse": score}}


def research():
    return {"trial_id": "research_latest", "tool": "validate_recipe_pair", "status": "ok",
            "action": {"tool": "validate_recipe_pair", "trial_id": "t1", "baseline_trial_id": "t0"},
            "diagnostics": {"validation_audit": {"available": True, "paired_folds": 2,
                "mean_utility_gain": -.5, "min_utility_gain": -1., "stability": "mixed"}}}


class LLMBudgetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.env = patch.dict(os.environ, {"OPENAI_API_KEY": "mock-key", "OPENAI_MODEL": "mock-model",
            "OPENAI_BASE_URL": "https://invalid.example/v1", "FRANKEN_LLM_MAX_CALLS": "12",
            "FRANKEN_LLM_MAX_TOKENS": "64000", "FRANKEN_LLM_CONTEXT_CHARS": "18000"})
        self.env.start()
        self.transport = patch.object(Planner, "_sdk_chat", new_callable=AsyncMock)
        self.sdk = self.transport.start()
        self.sdk.return_value = response({"candidates": []})
        self.sleep = patch("frankenml_llm.time.sleep")
        self.sleep.start()

    def tearDown(self):
        self.sleep.stop()
        self.transport.stop()
        self.env.stop()
        self.tmp.cleanup()

    def planner(self, *, calls=12, tokens=64000, loop="adaptive", task_type="regression"):
        planner = Planner({"task_type": task_type, "metric": "macro_f1" if task_type == "classification" else "rmse",
                           "research_contract": "verified_evidence_v1"}, self.root, time.monotonic() + 600,
                          enabled=True, loop=loop)
        planner.max_calls, planner.max_tokens = calls, tokens
        return planner

    def test_normal_retries_cannot_consume_review_or_extra_held_call(self):
        planner = self.planner(calls=4)
        engine = object.__new__(Engine)
        engine.planner = planner
        self.sdk.return_value = response("not JSON")
        with engine._preserve_llm_calls(1):
            self.assertIsNone(planner._chat("planner", {}, remaining_seconds=10))
            self.assertEqual(planner.calls, 2)
            self.assertFalse(planner.available)
            self.assertTrue(planner._can_call("review"))
        self.assertEqual(planner.max_calls, 4)
        self.assertEqual(planner._extra_reserved_calls, 0)
        self.assertTrue(planner.available)

    def test_legacy_and_one_call_adaptive_keep_unreserved_behavior(self):
        for loop, maximum in [("legacy", 3), ("adaptive", 1)]:
            with self.subTest(loop=loop):
                planner = self.planner(calls=maximum, loop=loop)
                self.sdk.return_value = response("not JSON")
                planner._chat("planner", {}, remaining_seconds=10)
                self.assertEqual(planner.calls, maximum)
                self.assertEqual(planner.budget_status()["calls_reserved_for_review"], 0 if maximum == 1 or loop == "legacy" else 1)

    def test_normal_token_admission_holds_twice_largest_charge(self):
        planner = self.planner(tokens=30000)
        planner._largest_output_charge = 8000
        planner.budget_tokens = 14001
        self.assertFalse(planner.available)
        self.assertTrue(planner._can_call("review"))
        planner.budget_tokens = 14000
        self.assertTrue(planner.available)

    def test_small_budget_does_not_shrink_observed_output_estimate(self):
        planner = self.planner(tokens=5000)
        self.assertEqual(planner._largest_output_charge, 3200)
        self.assertFalse(planner.available, "5000 tokens cannot reserve two estimated 3200-token calls")
        self.assertTrue(planner._can_call("review"))

    def test_provider_output_limit_unchanged_and_overrun_reported_as_soft(self):
        planner = self.planner(tokens=10000)
        self.sdk.return_value = response({"candidates": []}, tokens=12000)
        self.assertEqual(planner._chat("planner", {}, remaining_seconds=10), {"candidates": []})
        body = self.sdk.await_args.args[0]
        for key in ["max_tokens", "max_output_tokens", "max_completion_tokens"]:
            self.assertNotIn(key, body)
        self.assertEqual(planner.budget_tokens, 12000)
        self.assertEqual(planner._largest_output_charge, 12000)
        self.assertFalse(planner._can_call("review"))
        self.assertTrue(planner.budget_status()["soft_token_reserve"])

    def action(self):
        return {"research_actions": [{"tool": "validate_recipe_pair", "trial_id": "t1", "baseline_trial_id": "t0",
            "reason": "Check whether the measured primary gain is stable", "evidence_claims": [{"fact_id": "t1:score", "value": .8}]}]}

    def test_research_request_rejected_without_normal_feedback_call(self):
        planner = self.planner(calls=3)
        planner.calls = 1
        self.sdk.return_value = response(self.action())
        history = [record("t0"), record("t1", .8)]
        self.assertEqual(planner.propose({}, history, history, 20), [])
        self.assertEqual(planner.pending_research_actions, [])
        self.assertEqual(planner.candidate_rejections_by_reason.get("research_followup_budget"), 1)
        self.assertEqual(planner.calls, 2)
        self.assertTrue(planner._can_call("review"))

    def test_accepted_research_has_feedback_call_and_preserves_final_call(self):
        planner = self.planner(calls=4)
        planner.calls = 1
        self.sdk.return_value = response(self.action())
        history = [record("t0"), record("t1", .8)]
        planner.propose({}, history, history, 20)
        self.assertEqual(len(planner.pending_research_actions), 1)
        self.assertTrue(planner.available)
        self.sdk.return_value = response({"candidates": []})
        planner.propose({}, history, history, 20, {"research_results": [research()]})
        payload = json.loads(self.sdk.await_args.args[0]["messages"][-1]["content"])
        self.assertEqual(payload["research_results"][-1]["trial_id"], "research_latest")
        self.assertFalse(planner.available)
        self.assertTrue(planner._can_call("review"))

    def test_research_rejected_after_response_consumes_token_followup_reserve(self):
        planner = self.planner(tokens=10000)
        self.sdk.return_value = response(self.action(), tokens=4000)
        history = [record("t0"), record("t1", .8)]
        planner.propose({}, history, history, 20)
        self.assertEqual(planner.pending_research_actions, [])
        self.assertEqual(planner.candidate_rejections_by_reason.get("research_followup_budget"), 1)

    def test_new_feature_override_cannot_bypass_coder_budget_with_old_parent_code(self):
        planner = self.planner(calls=3)
        planner.calls = 1
        parent = record("t0")
        parent["candidate"]["feature_code"] = "def transform(X):\n    return X.copy()\n"
        self.sdk.return_value = response({"candidates": [{"parent_id": "t0",
            "overrides": {"feature_request": "Add a row-wise square of numeric x while preserving all columns."},
            "hypothesis": "Try nonlinear numeric representation", "evidence_claims": [{"fact_id": "t0:score", "value": 1.}]}]})
        proposed = planner.propose({}, [parent], [parent], 20)
        self.assertEqual(proposed, [])
        self.assertEqual(planner.candidate_rejections_by_reason.get("codegen_followup_budget"), 1)
        self.assertTrue(planner._can_call("review"))

    def test_final_review_rejects_empty_coverage_even_with_true_old_fact(self):
        planner = self.planner()
        self.sdk.return_value = response({"summary": "An earlier baseline was measured.", "reviewed_trial_ids": [],
            "reviewed_research_ids": [], "evidence_claims": [{"fact_id": "t0:score", "value": 1.}]})
        history = [record("t0"), record("t1", .8, "llm"), record("t2", .7)]
        outcome = planner.review({}, history, history[:2], 20, [research()])
        self.assertNotEqual(outcome["status"], "accepted")

    def test_final_review_uses_latest_evidence_and_is_read_only_once(self):
        planner = self.planner(calls=2)
        planner.calls = 1
        history = [record("t0"), record("t1", .8, "llm"), record("t2", .7)]
        before = copy.deepcopy(history)

        async def answer(body, timeout):
            payload = json.loads(body["messages"][-1]["content"])
            self.assertEqual(payload["research_results"][-1]["trial_id"], "research_latest")
            facts = payload["observed_facts"]
            claims = [{"fact_id": f["fact_id"], "value": f["value"]} for f in facts
                      if f["fact_id"] in {"t1:score", "research_latest:validation_audit.min_utility_gain"}]
            self.assertEqual(len(claims), 2)
            return response({"summary": "The primary gain is not stable; one secondary fold worsened.",
                "reviewed_trial_ids": ["t1"], "reviewed_research_ids": ["research_latest"], "evidence_claims": claims})

        self.sdk.side_effect = answer
        outcome = planner.review({}, history, history[:2], 20, [research()])
        self.assertEqual(outcome["status"], "accepted")
        self.assertFalse(outcome["selection_changed"])
        self.assertEqual(history, before)
        self.assertEqual(planner.review({}, history, history[:2], 20, [research()]), outcome)
        self.assertEqual(self.sdk.await_count, 1)

    def test_override_sanitize_effective_and_context_keep_long_column_recipe(self):
        planner = self.planner(task_type="classification")
        columns = [f"column_{i:03d}_" + "x" * 170 for i in range(45)]
        parent = record("parent")
        parent["candidate"].update(features={"selected_columns": columns, "missing_count": True},
                                   class_weight_power=.5, max_class_weight=7.5)
        parent["effective_config"] = effective_config(sanitize(parent["candidate"]), task_type="classification", metric="macro_f1")
        proposal = {"parent_id": "parent", "overrides": {"params": {"num_leaves": 63}}, "hypothesis": "Change only capacity"}
        original = copy.deepcopy(parent)
        candidate = sanitize(sanitize_candidate(resolve_recipe_override(proposal, [parent])))
        actual = effective_config(candidate, task_type="classification", metric="macro_f1")
        self.assertEqual(actual["features"]["selected_columns"], sorted(columns))
        self.assertEqual(actual["max_class_weight"], 7.5)
        self.assertEqual(parent, original)
        compact = compact_experiment(parent)
        self.assertEqual(compact["candidate"]["features"]["selected_columns"], sorted(columns))
        self.assertEqual(compact["candidate"]["max_class_weight"], 7.5)
        payload = planner._compact_payload({}, [parent], [parent], 30, {})
        evidence = next(r for r in payload["evidence"] if r["trial_id"] == "parent")
        if evidence.get("recipe_complete"):
            self.assertEqual(evidence["candidate"]["features"]["selected_columns"], sorted(columns))
            self.assertEqual(evidence["candidate"]["max_class_weight"], 7.5)
        else:
            self.assertIsNone(evidence["candidate"])
            self.assertEqual(evidence["recipe_missing"]["use_exact_parent_override"], {"parent_id": "parent", "overrides": {}})

    def engine(self):
        engine = object.__new__(Engine)
        engine.planner = self.planner()
        engine.config = SimpleNamespace(llm=True, llm_loop="adaptive", seconds=3000, max_trials=72,
                                        trial_seconds=120., seed=3)
        engine.remaining = lambda: 250.
        engine.reserve = lambda: 80.
        engine.directory = self.root
        engine.journal = SimpleNamespace(emit=Mock())
        engine.records = [record("t0"), record("t1", .8, "llm"), record("late_builtin", .7)]
        engine.research_results = [research()]
        engine.graph = SimpleNamespace(ranked=lambda: [engine.records[-1]], expected_cost=lambda c: 10., has_unseen_drafts=True)
        engine.task = SimpleNamespace(profile={})
        return engine

    def test_final_review_allowance_preserves_refit_and_contains_late_builtin(self):
        engine = self.engine()
        engine.planner.review = Mock(return_value={"status": "accepted"})
        engine._final_review()
        args, kwargs = engine.planner.review.call_args
        self.assertEqual(args[3], 162.)
        self.assertEqual(args[2][0]["trial_id"], "late_builtin")
        self.assertEqual(args[2][1]["trial_id"], "t1")
        self.assertEqual(kwargs["research_results"], engine.research_results)
        engine.remaining = lambda: 100.
        engine.planner.review.reset_mock()
        engine._final_review()
        engine.planner.review.assert_not_called()

    def coding_engine(self):
        engine = self.engine()
        engine.config.llm_features = True
        engine._coding_phase_attempted = False
        engine._coding_phase_outcome = None
        engine.successes = [(engine.records[-1], None, None)]
        engine.remaining = lambda: 1000.
        engine._baseline_ready = Mock(return_value=True)
        engine.graph.mark_seen = Mock()
        engine.planner.features_enabled = True
        return engine

    def test_coding_phase_requires_hypothesis_coder_and_review_token_estimates(self):
        engine = self.coding_engine()
        engine.planner.max_tokens = 8000
        engine.planner.propose_code = Mock()
        self.assertTrue(engine.planner.available)
        self.assertFalse(engine.planner.budget_status()["can_start_codegen"])
        self.assertIsNone(engine._coding_candidate())
        engine.planner.propose_code.assert_not_called()
        self.assertFalse(engine._coding_phase_attempted)

    def test_coding_phase_rechecks_budget_after_large_hypothesis_response(self):
        engine = self.coding_engine()
        engine.planner.max_tokens = 10000
        self.sdk.return_value = response({"feature_request": "Add square of numeric x", "hypothesis": "Test nonlinear input",
            "evidence_claims": [{"fact_id": "late_builtin:score", "value": .7}]}, tokens=5000)
        self.assertIsNone(engine._coding_candidate())
        self.assertEqual(self.sdk.await_count, 1)
        self.assertEqual(engine._coding_phase_outcome, "coder_budget_unavailable_after_hypothesis")
        self.assertEqual(engine.planner._extra_reserved_calls, 0)
        self.assertTrue(engine.planner._can_call("review"))
        engine.graph.mark_seen.assert_not_called()

    def test_baseline_gate_waits_for_coverage_with_short_wall_exception(self):
        engine = self.engine()
        engine.initial_recipe_keys = set(range(8))
        engine.remaining = lambda: 1200.
        self.assertFalse(engine._baseline_ready())
        engine.records += [record(f"t{i}") for i in range(3, 8)]
        self.assertTrue(engine._baseline_ready())
        engine.records = engine.records[:3]
        engine.remaining = lambda: 300.
        self.assertTrue(engine._baseline_ready())

    def test_research_fits_cannot_consume_final_review_wall_reserve(self):
        engine = self.engine()
        engine.research_results, engine.research_cache = [], {}
        engine._review_wall_reserve = lambda: 80.
        engine.remaining = lambda: 200.
        engine.task = SimpleNamespace(task_type="regression", metric="rmse", X=pd.DataFrame({"x": np.arange(20)}),
                                     y=np.arange(20), groups=None)
        engine.train_idx, engine.valid_idx, engine.split_info = np.arange(16), np.arange(16, 20), {}
        engine.run_trial = Mock(return_value=({"status": "ok", "score": .8}, None, None))
        fold = {"fold_id": "secondary_01", "split_hash": "mock-split", "train_idx": np.arange(8), "valid_idx": np.arange(8, 16)}
        with patch("frankenml_engine.secondary_splits", return_value=([fold], {"available": True})):
            engine._research_action(self.action()["research_actions"][0])
        # The apparent 30 seconds cannot fund the paired fits AND an ordinary
        # feedback call with a subsequent trial. Keep all reserves intact.
        engine.run_trial.assert_not_called()
        self.assertEqual(engine.research_results[-1]["status"], "unavailable")
        self.assertIn("feedback", engine.research_results[-1]["reason"])


if __name__ == "__main__":
    unittest.main()
