"""Real planner/coordinator contracts with fake HTTP and synthetic model fits."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
import test_async_engine_v23 as fixture
import frankenml_llm as llm
from frankenml_async import AsyncSearch
from frankenml_engine import Engine
from frankenml_ensemble_tools import resolve_ensemble_candidate
from frankenml_harness import freeze_observation, revalidate_action, revalidate_reply
from frankenml_research import make_observed_facts


class EnsembleEngine(fixture.TinyEngine):
    _compile_ensemble_action = Engine._compile_ensemble_action
    _validate_ensemble_candidate = Engine._validate_ensemble_candidate
    _ensemble_members_eligible = Engine._ensemble_members_eligible
    _ensemble_refit_reserve = Engine._ensemble_refit_reserve
    _cached_decision_state = Engine._cached_decision_state
    _decision_state = Engine._decision_state
    _cycle_timing = Engine._cycle_timing

    def __init__(self, directory, planner):
        super().__init__(directory, planner, trials=3, drafts=[])
        self.config.refit = True
        self.config.budget_mode = "time"
        self.config.seconds = 3600.
        self.config.trial_seconds = 300.
        self.remaining_seconds = 2000.
        self.task.X = pd.DataFrame({"x": np.arange(20)})
        self.train_idx = np.arange(12)
        self.y_valid = np.array([1., 2.])
        self.research_cache = {}
        row = self.record(fixture.recipe(15), "other", "builtin", 9.)
        self.records.append(row)
        self.successes.append((row, np.ones(2), np.ones(2)))
        for row in self.records:
            row.update(worker_started=True, purpose="primary_search", best_iteration=12)
        self.graph.expected_cost = lambda candidate: 10. if candidate.get("family") == "llm_ensemble" else 1.
        self.graph._semantic_seen = {self.graph.semantic_fingerprint(r["candidate"]) for r in self.records}
        self.max_secondary_fits = 4

    def _llm_allowance(self):
        return 120.

    def _research_action(self, action, automatic=False):
        if action["tool"] == "inspect_ensemble":
            return Engine._research_action(self, action, automatic=automatic)
        return super()._research_action(action, automatic=automatic)


def action(tool="propose_blend"):
    value = {"tool": tool, "member_ids": ["base", "other"],
             "reason": "Measure complementary models", "evidence_claims": []}
    if tool == "propose_stack":
        value.update(folds=3, meta={"kind": "ridge", "alpha": 1.})
    elif tool == "propose_blend":
        value["weights"] = [1., 2.]
    return value


class EnsembleAsyncTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.env = patch.dict(os.environ, {"OPENAI_API_KEY": "synthetic-private-key",
            "OPENAI_MODEL": "synthetic-model", "OPENAI_BASE_URL": "https://invalid.example/v1",
            "FRANKEN_LLM_MAX_CALLS": "12", "FRANKEN_LLM_MAX_TOKENS": "64000",
            "FRANKEN_LLM_PROVIDER_HEADERS": "none", "FRANKEN_LLM_TOOLKIT": "1"})
        self.env.start()
        self.addCleanup(self.env.stop)
        root = Path(self.directory.name)
        self.planner = llm.Planner(fixture.CONTEXT, root / "planner", time.monotonic()+3600, loop="adaptive")
        self.addCleanup(self.planner.close_async)
        self.engine = EnsembleEngine(root / "engine", self.planner)
        self.engine.async_search = AsyncSearch(self.engine)

    def transport(self, responses, calls):
        async def invoke(request):
            calls.append(json.loads(request.body_json))
            result = fixture.response([])
            body = responses.pop(0) if responses else {"candidates": []}
            result["choices"][0]["message"]["content"] = json.dumps(body)
            return result
        return invoke

    def test_inspection_then_proposal_gets_measured_feedback_and_whole_recipe_check(self):
        e, calls = self.engine, []
        responses = [{"research_actions": [action("inspect_ensemble")]},
                     {"research_actions": [action()]}, {"candidates": []}]
        with patch.object(llm, "_http_request", side_effect=self.transport(responses, calls)):
            e.async_search.run()
        measured = [r for r in e.records if r["candidate"]["family"] == "llm_ensemble"]
        self.assertEqual(len(measured), 1, e.async_search.rejections)
        self.assertEqual(len(e.tool_calls), 1)
        self.assertEqual(e.tool_calls[0]["action"]["trial_id"], measured[0]["trial_id"])
        self.assertTrue(any(r.get("ensemble_inspection") for r in e.research_results))
        self.assertTrue(any(r.get("status") == "compiled" for r in e.research_results))
        self.assertGreaterEqual(e.async_search.completed_feedback, 2)
        self.assertIn(measured[0]["trial_id"], json.dumps(calls[-1]))
        self.assertTrue(any(r.get("ensemble_resize") for r in e.async_search.receipts))
        self.assertTrue(all(member["trial_id"] != measured[0]["trial_id"]
            for publication in e.publications for member in publication["members"]))

    def test_unaffordable_resize_preserves_feedback_without_training(self):
        e, calls = self.engine, []
        responses = [{"research_actions": [action("propose_stack")]}, {"candidates": []}]
        with patch.object(e.async_search, "_resize_ensemble_cycle", return_value=False), \
             patch.object(llm, "_http_request", side_effect=self.transport(responses, calls)):
            e.async_search.run()
        self.assertEqual(len(e.records), 2)
        self.assertEqual(len(calls), 2)
        self.assertEqual(e.async_search.completed_feedback, 1)
        self.assertIn("ensemble_complete_cycle_unaffordable", e.async_search.rejections)

    def test_direct_candidate_cannot_bypass_trusted_tool_resolution(self):
        e, calls = self.engine, []
        forged = resolve_ensemble_candidate(action(), e.records, "regression")
        with patch.object(llm, "_http_request", side_effect=self.transport([{"candidates": [forged]}], calls)):
            e.async_search.run()
        self.assertEqual(len(e.records), 2)
        self.assertFalse(e.research_results)

    def test_frozen_history_binds_all_members_not_only_top_parent(self):
        e = self.engine
        snap = freeze_observation(e.task.profile, e.records, e.records[1:], [],
            split_hash=e.split_hash, **fixture.CONTEXT)
        candidate = resolve_ensemble_candidate(action(), e.records, "regression")
        arguments = dict(profile=e.task.profile, split_hash=e.split_hash, **fixture.CONTEXT)
        self.assertTrue(revalidate_action(snap, action(), e.records, **arguments)["accepted"])
        self.assertTrue(revalidate_reply(snap, candidate, e.records, [], **arguments)["accepted"])
        changed = copy.deepcopy(e.records)
        changed[0]["candidate"]["params"]["num_leaves"] = 7
        self.assertFalse(revalidate_action(snap, action(), changed, **arguments)["accepted"])
        self.assertFalse(revalidate_reply(snap, candidate, changed, [], **arguments)["accepted"])

    def test_inspection_facts_are_citable_but_compilation_is_not_a_score(self):
        from frankenml_context import compact_tool_result
        result = {"trial_id": "inspect", "tool": "inspect_ensemble", "status": "ok",
                  "ensemble_inspection": {"blend_score": 1.2, "best_member_score": 1.5,
                    "utility_delta_vs_best": .3, "validation_rows": 20,
                    "scope": "primary_validation", "independent_confirmation": False}}
        facts = make_observed_facts({"research_results": [compact_tool_result(result)]})
        self.assertEqual(next(f["value"] for f in facts if f["fact_id"] == "inspect:ensemble_inspection.blend_score"), 1.2)
        self.assertNotIn("inspect:score", {f["fact_id"] for f in facts})


if __name__ == "__main__":
    unittest.main()
