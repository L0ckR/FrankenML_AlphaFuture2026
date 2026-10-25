"""Coordinator contracts with fake HTTP and tiny processes; no ML fits/API/data.

Secondary evaluations are explicit synthetic metadata fixtures. The subprocess
only sleeps. Selection uses Engine.select on invented arrays, not held-out data.
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import frankenml_llm as llm
import frankenml_engine as engine_module
from frankenml_async import AsyncSearch
from frankenml_candidates import effective_config, semantic_fingerprint
from frankenml_engine import Engine
from frankenml_sandbox import _run_process
from frankenml_search import sanitize

CONTEXT = {"task_type": "regression", "metric": "rmse", "task_metadata": {}}
PROFILE = {"task_type": "regression", "feature_names": ["x"],
           "numeric_columns": ["x"], "n_rows": 20, "n_features": 1}


def recipe(leaves, *, parent=None):
    value = {"family": "lightgbm", "params": {"num_leaves": leaves}, "features": {},
             "target_transform": "none", "class_weight_power": 0.}
    if parent:
        value.update(parent_id=parent, hypothesis="Test an alternative leaf count")
    return sanitize(value)


def response(candidates):
    return {"id": "synthetic", "model": "synthetic-model", "choices": [{"message": {
        "role": "assistant", "content": json.dumps({"candidates": candidates})},
        "finish_reason": "stop"}], "usage": {"prompt_tokens": 20, "completion_tokens": 100}}


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class Journal:
    def __init__(self):
        self.rows = []

    def emit(self, event, **fields):
        self.rows.append({"event": event, **copy.deepcopy(fields)})


class Graph:
    def __init__(self, records, drafts):
        self.records = records
        self.drafts = copy.deepcopy(drafts)
        self.queue = copy.deepcopy(drafts)
        self._semantic_seen = {self.semantic_fingerprint(r["candidate"]) for r in records}

    def semantic_fingerprint(self, candidate):
        return semantic_fingerprint(candidate, **CONTEXT)

    def ranked(self):
        return sorted((r for r in self.records if r["status"] == "ok"), key=lambda r: -r["utility"])

    def remaining_builtin_recipes(self):
        return copy.deepcopy(self.queue)

    def mark_seen(self, candidate):
        self._semantic_seen.add(self.semantic_fingerprint(candidate))

    def next(self, progress, allowance):
        if not self.queue:
            return None
        value = self.queue.pop(0)
        self.mark_seen(value)
        return value

    def observe(self, record):
        pass  # Engine's records list is the shared authoritative history.


class TinyEngine:
    """Only the scheduling/selection seam, with real process supervision."""
    select = Engine.select

    def __init__(self, directory, planner, *, trials=3, process=False, drafts=None):
        self.directory = directory
        self.directory.mkdir(parents=True)
        self.planner = planner
        self.config = SimpleNamespace(seconds=1000., trial_seconds=30., max_trials=trials,
            llm_features=False, ensemble=False, llm_execution="async")
        self.task = SimpleNamespace(**CONTEXT, profile=copy.deepcopy(PROFILE))
        base = self.record(recipe(31), "base", "builtin", 10.)
        self.records = [base]
        self.successes = [(base, np.zeros(2), np.zeros(2))]
        self.graph = Graph(self.records, [recipe(15), recipe(7)] if drafts is None else drafts)
        self.research_results = []
        self.max_secondary_fits = 8
        self.secondary_fits_attempted = 0
        self.split_hash = "primary"
        self.journal = Journal()
        self._planning_rounds = self._proposals_enqueued = 0
        self._coding_phase_attempted = False
        self._coding_phase_outcome = "not_attempted"
        self._supervised_guard_enabled = True
        self._supervised_confirmation_consumed = False
        self._supervised_selection_lock = None
        self.valid_idx = np.arange(2)
        self.process = process
        self.model_started = threading.Event()
        self.timeline = []
        self.publications = []
        self.guard_calls = 0
        self.tool_calls = []
        self.on_model = None
        self.remaining_seconds = 1000.

    def record(self, candidate, identifier, origin, score):
        return {"trial_id": identifier, "status": "ok", "origin": origin,
            "candidate": copy.deepcopy(candidate), "score": score, "utility": -score,
            "split_hash": "primary", "diagnostics": {"rmse": score},
            "elapsed_seconds": .01, "training_completed": True,
            "semantic_fingerprint": semantic_fingerprint(candidate, **CONTEXT)}

    def remaining(self):
        return self.remaining_seconds

    def reserve(self):
        return 5.

    def _review_wall_reserve(self):
        return 5.

    def _followup_fit_reserve(self):
        return 5.

    def _search_reserve(self):
        return 10.

    def _baseline_ready(self):
        return bool(self.successes)

    def _builtin_finalists(self):
        return [i for i, (r, _, _) in enumerate(self.successes)
                if r["origin"] == "builtin" and not r["candidate"].get("parent_id")]

    def _write(self, prediction, stage, score, **details):
        self.publications.append({"stage": stage, "members": copy.deepcopy(details["members"])})

    def _supervised_final_selection(self):
        self.guard_calls += 1
        self._supervised_confirmation_consumed = True
        weights = np.zeros(len(self.successes)); weights[0] = 1.
        return {"weights": weights, "prediction": self.successes[0][1], "score": 10.,
                "single_best_index": 0, "single_best_score": 10.}, {
            "kind": "synthetic_locked_guard", "decision": {"accepted": False}}

    def run_trial(self, candidate, identifier, allowance):
        self.timeline.append(("model_start", time.monotonic(), identifier))
        if self.process:
            def tick(status):
                if status.get("pid") and not status.get("done"):
                    self.model_started.set()
                self.async_search.worker_tick(status)
            result = _run_process([sys.executable, "-B", "-c", "import time; time.sleep(.25)"],
                self.directory, ROOT / "src", timeout_seconds=2., threads=1, memory_mb=256,
                on_poll=tick)
            if result["status"] != "ok":
                raise AssertionError(result)
        else:
            self.model_started.set()
            self.async_search.worker_tick({"pid": 123, "status": "running",
                "elapsed_seconds": .01, "peak_rss_mb": 1., "stdout_tail": "NEVER EXPOSE"})
        if self.on_model:
            self.on_model(candidate)
        self.timeline.append(("model_end", time.monotonic(), identifier))
        origin = candidate.get("origin", "builtin")
        record = self.record(candidate, identifier, origin, 1. if origin == "llm" else 9.)
        return record, np.ones(2), np.ones(2)

    def _research_action(self, action, automatic=False):
        """Four mock paired records, no estimator execution, with adverse evidence."""
        self.tool_calls.append({"action": copy.deepcopy(action), "automatic": automatic,
            "reservation": copy.deepcopy(self._async_tool_budget)})
        self.secondary_fits_attempted += 4
        candidate = next(r for r in self.records if r["trial_id"] == action["trial_id"])
        baseline = self.records[0]
        result = {"trial_id": f"synthetic_negative_{len(self.research_results)}", "tool": action["tool"], "status": "ok",
            "action": copy.deepcopy(action), "validation_plan": {"available": True, "folds_created": 2},
            "evaluations": {"candidate": [], "baseline": []}}
        folds = []
        for i in range(2):
            fold, split = f"f{i}", f"secondary{i}"
            for side, row in (("candidate", candidate), ("baseline", baseline)):
                identity = {"recipe": effective_config(row["candidate"], **CONTEXT),
                    "split_hash": split, "seed": 2, "threads": 1, "memory_mb": 256,
                    "time_cap_seconds": 15.}
                result["evaluations"][side].append({"fold_id": fold, "split_hash": split,
                    "fit_trial_id": f"mock_{fold}_{side}", "status": "ok", "metric": "rmse",
                    "score": 11. if side == "candidate" else 10., "execution_identity": identity,
                    "execution_identity_sha256": canonical_sha(identity)})
            folds.append({"fold_id": fold, "split_hash": split, "utility_gain": -1.})
        result["diagnostics"] = {"validation_audit": {"available": True, "paired_folds": 2,
            "missing_or_failed_folds": 0, "folds": folds}}
        self.research_results.append(result)
        return True


class AsyncCoordinatorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.directory = Path(self.tmp.name)
        self.env = patch.dict(os.environ, {"OPENAI_API_KEY": "synthetic-private-key",
            "OPENAI_MODEL": "synthetic-model", "OPENAI_BASE_URL": "https://invalid.example/v1",
            "FRANKEN_LLM_MAX_CALLS": "12", "FRANKEN_LLM_MAX_TOKENS": "64000",
            "FRANKEN_LLM_PROVIDER_HEADERS": "none", "FRANKEN_LLM_TOOLKIT": "1"})
        self.env.start()
        self.planners = []

    def tearDown(self):
        for planner in self.planners:
            planner.close_async()
            state = planner._async_state
            if state and state.get("flight"):
                state["flight"].thread.join(2)
                planner.poll_async()
        self.env.stop()
        self.tmp.cleanup()

    def make(self, **kwargs):
        planner = llm.Planner(CONTEXT, self.directory / f"planner{len(self.planners)}",
            time.monotonic()+1000, loop="adaptive")
        self.planners.append(planner)
        e = TinyEngine(self.directory / f"engine{len(self.planners)}", planner, **kwargs)
        e.async_search = AsyncSearch(e)
        return e

    def test_real_transport_overlaps_process_and_keeps_last_slot_and_feedback(self):
        e = self.make(process=True)
        e.max_secondary_fits = 4  # This test intentionally covers one cycle plus overlap.
        calls, threads = [], []
        owner = threading.get_ident()
        async def transport(request):
            threads.append(threading.get_ident())
            calls.append(json.loads(request.body_json))
            if len(calls) == 1:
                until = time.monotonic()+2
                while not e.model_started.is_set() and time.monotonic() < until:
                    await asyncio.sleep(.005)
                self.assertTrue(e.model_started.is_set())
                await asyncio.sleep(.06)
                return response([recipe(23, parent="base")])
            return response([])
        with patch.object(llm, "_http_request", side_effect=transport):
            e.async_search.run()
        self.assertEqual([r["origin"] for r in e.records], ["builtin", "builtin", "llm"])
        self.assertEqual(len(e.graph.queue), 1, "Builtins may not consume the reserved final primary slot")
        self.assertEqual(len(calls), 2, "The paired result must receive an ordinary feedback call")
        self.assertTrue(all(t != owner for t in threads))
        self.assertIn("synthetic_negative", json.dumps(calls[1]))
        summary = e.async_search.summary()
        self.assertGreater(summary["concurrency"]["overlap_seconds"], .03)
        self.assertEqual(summary["feedback_completed"], 1)
        self.assertEqual(summary["feedback_failed"], 0)
        self.assertTrue(summary["transport_drained"])
        self.assertEqual(e.secondary_fits_attempted, 4)
        self.assertTrue(e.tool_calls[0]["automatic"])
        self.assertGreater(e.tool_calls[0]["reservation"]["feedback_seconds"], 0)
        self.assertEqual(e.planner._extra_reserved_calls, 0)
        self.assertEqual(e.planner._extra_reserved_tokens, 0)
        self.assertTrue(e.planner._can_call("review"))
        self.assertFalse(summary["selection_policy_changed"])
        self.assertFalse(summary["quality_improvement_established"])
        # Real Engine.select cannot publish the impressive LLM primary score.
        self.assertTrue(all(m["candidate"].get("origin") != "llm"
            for p in e.publications for m in p["members"]))
        final = e.select(final=True)
        self.assertEqual(e.guard_calls, 1)
        self.assertEqual(final["members"][0]["trial_id"], "base")
        self.assertFalse(final["selection_guard"]["decision"]["accepted"])
        self.assertEqual(e.select(final=True)["members"], final["members"])
        self.assertEqual(e.guard_calls, 1)
        with self.assertRaisesRegex(RuntimeError, "further adaptive selection"):
            e.select()

    def test_continuation_reserves_two_llm_slots_against_fast_builtins(self):
        e = self.make(trials=8, drafts=[recipe(n) for n in (5, 7, 9, 11, 13, 15, 17, 21)])
        c, calls = e.async_search, []
        async def transport(request):
            calls.append(json.loads(request.body_json))
            if len(calls) == 1:
                # Saturate the spare slots before replying: five new builtins
                # plus the initial anchor leave exactly two primary slots.
                deadline = time.monotonic()+2
                while len(e.records) < 6 and time.monotonic() < deadline:
                    await asyncio.sleep(.005)
                self.assertEqual(len(e.records), 6)
                return response([recipe(23, parent="base")])
            if len(calls) == 2:
                parent = next(r["trial_id"] for r in e.records if r["origin"] == "llm")
                return response([recipe(19, parent=parent)])
            return response([])
        with patch.object(llm, "_http_request", side_effect=transport):
            c.run()
        self.assertEqual(len(e.records), 8)
        self.assertEqual([r["origin"] for r in e.records], ["builtin"]*6+["llm"]*2,
            json.dumps({"rejections": c.rejections, "events": [r for r in e.journal.rows if "continuation" in r["event"]]}))
        self.assertEqual(len(e.graph.queue), 3)
        self.assertEqual(c.completed_feedback, 2)
        self.assertEqual(c.failed_feedback, 0)
        self.assertEqual(len(calls), 3)
        self.assertEqual(e.secondary_fits_attempted, 8)
        self.assertIn("synthetic_negative_0", json.dumps(calls[1]))
        self.assertIn("synthetic_negative_1", json.dumps(calls[2]))
        self.assertGreater(e.tool_calls[0]["reservation"]["continuation_seconds"], 0)
        self.assertEqual(e.tool_calls[1]["reservation"]["continuation_seconds"], 0)
        self.assertEqual(sum(r["event"] == "harness_continuation_promoted" for r in e.journal.rows), 1)
        self.assertTrue(e.planner._can_call("review"))
        self.assertTrue(all(value == 0 for value in c._held().values()))
        self.assertIsNone(c.continuation)
        self.assertIsNone(c.lease)
        intervals = [r for r in e.journal.rows if r["event"] == "harness_execution_started"]
        ids = [r.get("identifier") for r in intervals]
        self.assertEqual(len(ids), 10)  # Seven new models plus three HTTP calls.
        self.assertEqual(len(ids), len(set(ids)))

    def test_feedback_can_use_future_coder_after_current_coder_was_skipped(self):
        e = self.make(trials=3, drafts=[])
        e.config.llm_features = True
        e._coding_phase_attempted = True  # Start this fixture with normal planning.
        e.planner.max_calls = 6  # Request + two coders + two feedback + final review.
        e.planner.max_tokens = 19200
        c, calls = e.async_search, []
        code = "def transform(X):\n    out = X.copy()\n    out['x_squared'] = X['x'] * X['x']\n    return out\n"
        async def transport(request):
            calls.append(json.loads(request.body_json))
            if len(calls) == 1:
                return response([recipe(23, parent="base")])
            if len(calls) == 2:
                parent = next(r["trial_id"] for r in e.records if r["origin"] == "llm")
                value = recipe(19, parent=parent)
                value["feature_request"] = "Add the square of numeric x"
                return response([value])
            if len(calls) == 3:
                value = response([])
                value["choices"][0]["message"]["content"] = json.dumps({"feature_code": code})
                return value
            return response([])
        with patch.object(llm, "_http_request", side_effect=transport):
            c.run()
        self.assertEqual(len(e.records), 3)
        self.assertEqual([r["origin"] for r in e.records], ["builtin", "llm", "llm"])
        self.assertEqual(e.records[-1]["candidate"]["feature_code"], code)
        self.assertEqual(e.planner.feature_codes_accepted, 1)
        self.assertEqual(len(calls), 4)
        self.assertEqual(c.completed_feedback, 2)
        self.assertEqual(e.secondary_fits_attempted, 8)
        self.assertEqual([r["action"]["tool"] for r in e.tool_calls],
                         ["validate_recipe_pair", "ablate_feature_code"])
        self.assertTrue(e.planner._can_call("review"))
        self.assertEqual(e.planner._extra_reserved_calls, 0)
        self.assertEqual(e.planner._extra_reserved_tokens, 0)
        self.assertFalse(c.rejections)

    def test_feedback_can_request_tool_using_future_feedback_reservation(self):
        e = self.make(trials=3, drafts=[])
        e.planner.max_calls = 4  # Initial request + two feedback + final review.
        e.planner.max_tokens = 12800
        c, calls = e.async_search, []
        async def transport(request):
            calls.append(json.loads(request.body_json))
            if len(calls) == 1:
                return response([recipe(23, parent="base")])
            if len(calls) == 2:
                parent = next(r["trial_id"] for r in e.records if r["origin"] == "llm")
                value = response([])
                value["choices"][0]["message"]["content"] = json.dumps({"candidates": [],
                    "research_actions": [{"tool": "validate_recipe_pair", "trial_id": parent,
                        "baseline_trial_id": "base", "reason": "Reinspect paired instability"}]})
                return value
            return response([])
        with patch.object(llm, "_http_request", side_effect=transport):
            c.run()
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(e.records), 2, "Tool-only continuation must not invent a primary fit")
        self.assertEqual(c.completed_feedback, 2)
        self.assertEqual([r["automatic"] for r in e.tool_calls], [True, False])
        self.assertEqual(e.secondary_fits_attempted, 8)  # Explicit mocked evaluations, not real models.
        self.assertTrue(e.planner._can_call("review"))
        self.assertFalse(c.rejections)
        self.assertTrue(all(value == 0 for value in c._held().values()))

    def test_continuation_promotion_rechecks_changed_live_budget(self):
        e = self.make(trials=8)
        c = e.async_search
        self.assertTrue(c._reserve())
        self.assertIsNotNone(c.continuation)
        c._release("fixture_completed_feedback", preserve_continuation=True)
        e.max_secondary_fits = 3
        with patch.object(llm, "_http_request") as transport:
            self.assertFalse(c._reserve(request_done=True))
        transport.assert_not_called()
        self.assertIsNone(c.lease)
        self.assertIsNone(c.continuation)
        self.assertTrue(all(value == 0 for value in c._held().values()))
        releases = [r for r in e.journal.rows if r["event"] == "harness_continuation_released"]
        self.assertEqual(releases[-1]["reason"], "live_budget_changed_before_promotion")

    def test_continuation_is_optional_when_one_complete_cycle_is_affordable(self):
        for resource in ("secondary", "api", "tokens", "wall", "primary"):
            with self.subTest(resource=resource):
                e = self.make(trials=8)
                if resource == "secondary": e.max_secondary_fits = 4
                elif resource == "api": e.planner.max_calls = 3
                elif resource == "tokens": e.planner.max_tokens = 9600
                elif resource == "wall": e.remaining_seconds = 300.
                else: e.config.max_trials = 2
                c = e.async_search
                self.assertTrue(c._reserve())
                self.assertIsNotNone(c.lease)
                self.assertIsNone(c.continuation)
                self.assertEqual(c._held()["primary_fits"], 1)
                self.assertEqual(c._held()["secondary_fits"], 4)
                receipts = [r for r in c.receipts if r.get("continuation")]
                self.assertEqual(len(receipts), 1)
                self.assertFalse(receipts[0]["accepted"])
                c._release("test_cleanup")
                self.assertTrue(all(value == 0 for value in c._held().values()))

    def test_empty_or_failed_feedback_releases_unexecuted_continuation(self):
        class RejectedProvider(Exception):
            status_code = 401
        for outcome in ("empty", "failure"):
            with self.subTest(outcome=outcome):
                e = self.make(trials=8, drafts=[])
                c, calls = e.async_search, []
                async def transport(request):
                    calls.append(request)
                    if len(calls) == 1:
                        return response([recipe(23, parent="base")])
                    if outcome == "failure":
                        raise RejectedProvider("synthetic denied feedback")
                    return response([])
                with patch.object(llm, "_http_request", side_effect=transport):
                    c.run()
                self.assertEqual(len(e.records), 2)
                self.assertEqual(e.secondary_fits_attempted, 4)
                self.assertEqual(c.completed_feedback, int(outcome == "empty"))
                self.assertEqual(c.failed_feedback, int(outcome == "failure"))
                self.assertIsNone(c.continuation)
                self.assertIsNone(c.lease)
                self.assertTrue(all(value == 0 for value in c._held().values()))
                releases = [r for r in e.journal.rows if r["event"] == "harness_continuation_released"]
                self.assertEqual(len(releases), 1)
                self.assertEqual(releases[0]["reason"], "feedback_completed" if outcome == "empty" else "request_failed")
                self.assertFalse(e.planner.async_pending)
                self.assertEqual(e.planner._extra_reserved_calls, 0)
                self.assertEqual(e.planner._extra_reserved_tokens, 0)

    def test_stop_releases_both_whole_cycle_holds_without_attempting_work(self):
        e = self.make(trials=8, drafts=[])
        c = e.async_search
        self.assertTrue(c._reserve())
        self.assertEqual(c._held()["primary_fits"], 2)
        self.assertEqual(c._held()["secondary_fits"], 8)
        c.closed = True
        with patch.object(llm, "_http_request") as transport, patch.object(e, "run_trial") as fit:
            c.run()
        transport.assert_not_called()
        fit.assert_not_called()
        self.assertIsNone(c.lease)
        self.assertIsNone(c.continuation)
        self.assertTrue(all(value == 0 for value in c._held().values()))
        self.assertEqual(e.planner.calls, 0)
        self.assertEqual(e.secondary_fits_attempted, 0)

    def test_stale_parent_changed_during_http_is_rejected_before_fit(self):
        e = self.make(trials=2)
        coordinator = e.async_search
        self.assertTrue(coordinator._reserve())
        async def transport(request):
            return response([recipe(23, parent="base")])
        with patch.object(llm, "_http_request", side_effect=transport):
            self.assertTrue(coordinator._dispatch("propose", "request"))
            e.records[0]["candidate"]["params"]["num_leaves"] = 29
            e.planner._async_state["flight"].thread.join(2)
            coordinator._poll()
            coordinator._consume_reply()
        self.assertIsNone(coordinator.ready)
        self.assertEqual(len(e.records), 1)
        self.assertIn("parent_or_ancestor_identity_changed", coordinator.rejections)
        self.assertEqual(e._proposals_enqueued, 0)

    def test_new_adverse_parent_evidence_rejects_inflight_descendant(self):
        e = self.make(trials=3)
        child = e.record(recipe(23, parent="base"), "child", "llm", 9.)
        e.records.append(child)
        e.successes.append((child, np.ones(2), np.ones(2)))
        c = e.async_search
        self.assertTrue(c._reserve())
        snapshot = c._snapshot(recipe(19, parent="child"))
        e._async_tool_budget = {"feedback_seconds": 60., "tool_seconds": 60., "per_fit_seconds": 15.}
        e._research_action({"tool": "validate_recipe_pair", "trial_id": "child", "baseline_trial_id": "base"})
        del e._async_tool_budget
        self.assertFalse(c._admit(recipe(19, parent="child"), snapshot))
        self.assertIn("relevant_adverse_evidence_changed", c.rejections)
        self.assertIsNone(c.ready)
        c._release("test_cleanup")

    def test_complete_cycle_not_dispatched_without_secondary_or_feedback_budget(self):
        for resource in ("secondary", "api", "tokens", "wall", "primary"):
            with self.subTest(resource=resource):
                e = self.make()
                if resource == "secondary": e.max_secondary_fits = 3
                elif resource == "api": e.planner.max_calls = 2
                elif resource == "tokens": e.planner.max_tokens = 6400
                elif resource == "wall": e.remaining_seconds = 100.
                else: e.config.max_trials = 1
                with patch.object(llm, "_http_request") as transport:
                    self.assertFalse(e.async_search._reserve())
                transport.assert_not_called()
                self.assertEqual(e.planner.calls, 0)
                self.assertFalse(e.async_search.receipts[-1]["accepted"])

    def test_pending_and_builtin_duplicate_recipes_are_not_executed(self):
        e = self.make()
        c = e.async_search
        self.assertTrue(c._reserve())
        snapshot = c._snapshot()
        self.assertFalse(c._admit(recipe(15, parent="base"), snapshot))
        self.assertIn("builtin_duplicate", c.rejections)
        self.assertTrue(c._admit(recipe(23, parent="base"), snapshot))
        self.assertFalse(c._admit(recipe(23, parent="base"), snapshot))
        self.assertEqual(e._proposals_enqueued, 1)
        self.assertEqual(len(e.records), 1)
        c._release("test_cleanup")

    def test_stale_research_action_is_not_executed_and_gets_fresh_feedback(self):
        e = self.make(trials=2, drafts=[])
        c = e.async_search
        self.assertTrue(c._reserve())
        calls = []
        async def transport(request):
            calls.append(json.loads(request.body_json))
            value = response([])
            if len(calls) == 1:
                value["choices"][0]["message"]["content"] = json.dumps({"candidates": [],
                    "research_actions": [{"tool": "inspect_trial", "trial_id": "base",
                                          "reason": "Inspect observed parent diagnostics"}]})
            return value
        with patch.object(llm, "_http_request", side_effect=transport), patch.object(e, "_research_action") as action:
            self.assertTrue(c._dispatch("propose", "request"))
            e.records[0]["candidate"]["params"]["num_leaves"] = 29
            e.planner._async_state["flight"].thread.join(2)
            c._poll()
            c._consume_reply()
            c.run()
        action.assert_not_called()
        self.assertEqual(e.secondary_fits_attempted, 0)
        self.assertEqual(c.completed_feedback, 1)
        self.assertEqual(len(calls), 2)
        self.assertIn("tool_target_or_ancestor_identity_changed", c.rejections)
        self.assertIn("tool_target_or_ancestor_identity_changed", json.dumps(calls[1]))
        receipts = [r for r in e.journal.rows if r["event"] == "harness_action_revalidated"]
        self.assertFalse(receipts[0]["accepted"])
        self.assertFalse(receipts[0]["publication_authorized"])
        self.assertFalse(receipts[0]["model_candidate_admitted"])

    def test_ready_candidate_is_revalidated_immediately_before_model_start(self):
        e = self.make(trials=2, drafts=[])
        c = e.async_search
        self.assertTrue(c._reserve())
        self.assertTrue(c._admit(recipe(23, parent="base"), c._snapshot()))
        e.task.profile["feature_names"].append("changed_schema")
        e._baseline_ready = lambda: False
        with patch.object(e, "run_trial") as trial, patch.object(llm, "_http_request") as transport:
            c.run()
        trial.assert_not_called()
        transport.assert_not_called()
        self.assertEqual(len(e.records), 1)
        rejected = [r for r in e.journal.rows if r["event"] == "harness_proposal_rejected"]
        self.assertEqual(rejected[-1]["stage"], "before_fit")
        self.assertEqual(rejected[-1]["reason"], "profile_changed")

    def test_generated_code_uses_reserved_ablation_and_feedback_not_baseline_pair(self):
        e = self.make(trials=2, drafts=[])
        e.config.llm_features = True
        c = e.async_search
        self.assertTrue(c._reserve())
        candidate = recipe(23, parent="base")
        candidate["feature_code"] = "def transform(X):\n    return X.copy()\n"
        self.assertTrue(c._admit(candidate, c._snapshot()))
        self.assertIsNone(c._phase("coder"), "Existing code must not spend a coder call")
        async def transport(request):
            return response([])
        with patch.object(llm, "_http_request", side_effect=transport):
            c.run()
        self.assertEqual(e.tool_calls[0]["action"]["tool"], "ablate_feature_code")
        self.assertEqual(e.secondary_fits_attempted, 4)
        self.assertEqual(c.completed_feedback, 1)
        self.assertTrue(all(m["trial_id"] == "base" for p in e.publications for m in p["members"]))

    def test_failed_primary_still_gets_feedback_without_fake_secondary_fits(self):
        e = self.make(trials=2, drafts=[])
        c = e.async_search
        self.assertTrue(c._reserve())
        self.assertTrue(c._admit(recipe(23, parent="base"), c._snapshot()))
        def failed(candidate, identifier, allowance):
            return {"trial_id": identifier, "status": "error", "origin": "llm",
                "candidate": candidate, "error": "synthetic failure", "split_hash": "primary"}, None, None
        calls = []
        async def transport(request):
            calls.append(json.loads(request.body_json))
            return response([])
        with patch.object(e, "run_trial", side_effect=failed), patch.object(llm, "_http_request", side_effect=transport):
            c.run()
        self.assertEqual(c.completed_feedback, 1)
        self.assertEqual(e.secondary_fits_attempted, 0)
        self.assertFalse(e.tool_calls)
        self.assertIn("synthetic failure", json.dumps(calls[0]))
        self.assertEqual(len(e.successes), 1)

    def test_failed_http_or_invalid_schema_does_not_count_as_completed_feedback(self):
        class RejectedProvider(Exception):
            status_code = 401
        for mode in ("schema", "provider"):
            with self.subTest(mode=mode):
                e = self.make(trials=2, drafts=[])
                c = e.async_search
                self.assertTrue(c._reserve())
                c._skip("request", "fixture_candidate_already_available")
                self.assertTrue(c._admit(recipe(23, parent="base"), c._snapshot()))
                # One feedback dispatch and one protected review slot; no retry.
                e.planner.max_calls = 2
                async def transport(request):
                    if mode == "provider":
                        raise RejectedProvider("synthetic rejected configuration")
                    value = response([])
                    value["choices"][0]["message"]["content"] = '{"bogus": 1}'
                    return value
                with patch.object(llm, "_http_request", side_effect=transport):
                    c.run()
                self.assertEqual(c.completed_feedback, 0)
                self.assertEqual(c.failed_feedback, 1)
                self.assertEqual(e.planner.successful_calls, 0)
                self.assertEqual(e.planner.calls, 1)
                self.assertFalse(e.planner.async_pending)
                closed = [r for r in e.journal.rows if r["event"] == "harness_cycle_closed"]
                self.assertEqual(closed[0]["reason"], "request_failed")

    def test_search_shutdown_cancels_transport_and_admits_no_late_candidate(self):
        e = self.make(trials=2)
        entered, cancelled = threading.Event(), threading.Event()
        async def transport(request):
            entered.set()
            try:
                await asyncio.sleep(60)
                return response([recipe(23, parent="base")])
            finally:
                cancelled.set()
        def end_budget(candidate):
            self.assertTrue(entered.wait(2))
            e.remaining_seconds = 0.
        e.on_model = end_budget
        # One spare slot is needed to drive the fake model while HTTP waits.
        e.config.max_trials = 3
        e.max_secondary_fits = 4
        with patch.object(llm, "_http_request", side_effect=transport):
            e.async_search.run()
        self.assertTrue(cancelled.wait(2))
        state = e.planner._async_state
        if state and state.get("flight"):
            state["flight"].thread.join(2)
            e.planner.poll_async()
        self.assertFalse(e.planner.async_pending)
        self.assertFalse(any(r["origin"] == "llm" for r in e.records))
        self.assertEqual(e._proposals_enqueued, 0)
        self.assertEqual(e.async_search.completed_feedback, 0)

    def test_requested_extra_folds_cannot_spend_unreserved_secondary_fits(self):
        e = self.make()
        c = e.async_search
        self.assertTrue(c._reserve())
        c._run_tool({"tool": "validate_recipe_pair", "trial_id": "base",
                     "baseline_trial_id": "base", "folds": 3})
        self.assertEqual(e.secondary_fits_attempted, 0)
        self.assertFalse(e.tool_calls)
        self.assertIn("requested_folds_exceed_cycle_reservation", c.rejections)
        self.assertIsNotNone(c._phase("feedback"))
        c._release("test_cleanup")

    def test_callback_exposes_only_bounded_process_metadata(self):
        e = self.make()
        e.async_search.worker_tick({"pid": 10, "status": "running", "elapsed_seconds": .01,
            "peak_rss_mb": 2., "stdout_tail": "PRIVATE", "targets": [1, 2], "score": 99.})
        self.assertEqual(set(e.async_search.worker), {"pid", "status", "elapsed_seconds", "peak_rss_mb"})
        self.assertNotIn("PRIVATE", json.dumps(e.journal.rows))
        self.assertNotIn("targets", e.async_search._planning_context()["process_observation"])
        observed = [row for row in e.journal.rows if row["event"] == "harness_worker_observed"][-1]
        self.assertEqual(observed["process_elapsed_seconds"], .01)
        self.assertNotIn("elapsed_seconds", observed, "Worker duration must not override the run journal clock")

    def test_engine_run_uses_async_search_then_existing_finalization_order(self):
        class StopBeforeReport(Exception):
            pass
        e = self.make(trials=1, drafts=[])
        order = []
        e._run_sync_search = lambda: self.fail("Async route used the synchronous search")
        e._automatic_recipe_checks = lambda: order.append("automatic_checks")
        e._final_review = lambda: order.append("final_review")
        def finalize():
            order.append("finalize")
            e.select(final=True)
            raise StopBeforeReport
        e.finalize = finalize
        with patch.object(llm, "_http_request") as transport:
            with self.assertRaises(StopBeforeReport):
                Engine.run(e)
        transport.assert_not_called()
        self.assertEqual(order, ["automatic_checks", "final_review", "finalize"])
        self.assertEqual(e.guard_calls, 1)
        self.assertTrue((e.directory / "harness.json").is_file())


if __name__ == "__main__":
    unittest.main()
