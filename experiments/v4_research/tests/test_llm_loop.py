"""LLM transport, scheduling and evidence tests: mocked HTTP, no model fitting.

Every Planner is constructed in a completely replaced fake environment. Tests
never read real credentials, contact a provider, or invoke an ML worker.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
import urllib.error
import urllib.request
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from frankenml.engine import Engine
from frankenml.journal import atomic_json, fingerprint
from frankenml.llm import Planner, _extract_json, compact_experiment, compact_profile, sanitize_candidate, validate_feature_code
from frankenml.providers import RejectAuthenticatedRedirects, request_parts, response_parts
from frankenml.search import ExperimentGraph, initial_portfolio, sanitize


FAKE_KEY = "unit-only-not-a-real-credential"
FAKE_ENV = {"OPENAI_API_KEY": FAKE_KEY, "OPENAI_MODEL": "unit-organizer-alias",
            "OPENAI_BASE_URL": "https://unit.invalid/v1",
            "FRANKEN_LLM_MAX_CALLS": "4", "FRANKEN_LLM_MAX_TOKENS": "18000"}
FEATURE_CODE = "def transform(X):\n    Y = X.copy()\n    Y['square'] = Y['x'] ** 2\n    return Y\n"


class WireResponse:
    def __init__(self, payload):
        self.body = io.BytesIO(json.dumps(payload).encode())

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.body.close()

    def read1(self, size):
        return self.body.read(min(37, size))


def message_payload(text=None, *, thinking=None, stop="end_turn", output=41):
    content = []
    if thinking is not None:
        content.append({"type": "thinking", "thinking": thinking})
    if text is not None:
        content.append({"type": "text", "text": text if isinstance(text, str) else json.dumps(text)})
    return {"id": "unit-message", "model": "unit-returned-model", "content": content,
            "stop_reason": stop,
            "usage": {"input_tokens": 20, "output_tokens": output,
                      "cache_read_input_tokens": 7, "cache_creation_input_tokens": 3}}


def changed_candidate():
    candidate = copy.deepcopy(initial_portfolio("regression", "rmse")[0])
    candidate["params"]["reg_lambda"] = 3.21
    return candidate


def observe_next(graph, index):
    candidate = graph.next(.1, 1000)
    record = {"trial_id": f"t{index}", "candidate": candidate,
              "origin": candidate.get("origin", "builtin"), "status": "ok",
              "utility": -float(index + 1), "score": float(index + 1), "elapsed_seconds": 2.}
    graph.observe(record)
    return candidate


class ProviderAndPlannerLoopTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="franken-llm-loop-unit-")
        self.directory = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_documented_thinking_override_does_not_change_chat_format(self):
        args = ("unit-model", FAKE_KEY, "unit-session", "system", "input", 3200)
        body, headers = request_parts("anthropic_messages", *args, thinking_mode="disabled")
        self.assertEqual(body["thinking"], {"type": "disabled"})
        self.assertEqual(body["system"], "system")
        self.assertEqual(body["messages"], [{"role": "user", "content": "input"}])
        self.assertEqual(headers["User-Agent"], "FrankenML/0.2")
        self.assertEqual(headers["x-opencode-session"], "unit-session")
        self.assertEqual(headers["anthropic-version"], "2023-06-01")
        self.assertEqual(headers["Authorization"], "Bearer " + FAKE_KEY)
        default, _ = request_parts("anthropic_messages", *args)
        chat, _ = request_parts("chat_completions", *args, thinking_mode="disabled")
        self.assertNotIn("thinking", default)
        self.assertNotIn("thinking", chat)
        self.assertNotIn("system", chat)
        self.assertEqual(chat["messages"][0], {"role": "system", "content": "system"})

    def test_anthropic_cache_accounting_headers_and_request_audit(self):
        opener = Mock()
        opener.open.return_value = WireResponse(message_payload({"candidates": [changed_candidate()]}))
        env = {**FAKE_ENV, "FRANKEN_LLM_API_FORMAT": "anthropic_messages",
               "FRANKEN_LLM_THINKING": "disabled", "FRANKEN_LLM_USE_ENV_PROXY": "1",
               "HTTPS_PROXY": "http://unit-proxy.invalid:8889"}
        with patch.dict(os.environ, env, clear=True), patch(
                "frankenml.llm.urllib.request.build_opener", return_value=opener) as build:
            planner = Planner({}, self.directory, time.monotonic() + 100)
            proposed = planner.propose({}, [], [], 20)
            report = planner.summary()
            same_run = Planner({}, self.directory, time.monotonic() + 100)
        self.assertEqual(proposed[0]["origin"], "llm")
        self.assertEqual(report["session_id"], same_run.session_id)
        self.assertEqual(report["prompt_tokens_observed"], 30)
        self.assertEqual(report["input_category_tokens_observed"], 20)
        self.assertEqual(report["cache_read_input_tokens_observed"], 7)
        self.assertEqual(report["cache_creation_input_tokens_observed"], 3)
        self.assertEqual(report["completion_tokens_observed"], 41)
        self.assertEqual(report["response_models_observed"], ["unit-returned-model"])
        self.assertEqual(report["model_requested"], env["OPENAI_MODEL"])
        self.assertTrue(report["thinking_override_applied"])
        self.assertEqual(build.call_args.args[0].proxies["https"], env["HTTPS_PROXY"])
        self.assertIsInstance(build.call_args.args[1], RejectAuthenticatedRedirects)
        request = opener.open.call_args.args[0]
        self.assertEqual(request.full_url, "https://unit.invalid/v1/messages")
        self.assertEqual(json.loads(request.data)["thinking"], {"type": "disabled"})
        events = [json.loads(line) for line in (self.directory / "llm_events.jsonl").read_text().splitlines()]
        requests = [row for row in events if row["event"] == "request"]
        self.assertEqual(len(requests), report["calls_attempted"])
        self.assertEqual(requests[0]["request_sha256"], hashlib.sha256(request.data).hexdigest())
        self.assertNotIn(FAKE_KEY, json.dumps(events))
        self.assertFalse(any(key in requests[0] for key in ("headers", "body", "content", "authorization")))

    def test_chat_prompt_count_already_contains_cache_and_reasoning_is_omitted(self):
        response = response_parts({"model": "unit", "choices": [{"finish_reason": "stop", "message": {
            "content": [{"type": "reasoning", "text": "PRIVATE_REASONING"},
                        {"type": "text", "text": '<think>PRIVATE_INLINE</think>{"candidates":[]}'}],
            "reasoning_content": "PRIVATE_SEPARATE"}}],
            "usage": {"prompt_tokens": 30, "completion_tokens": 9,
                      "prompt_tokens_details": {"cached_tokens": 7}}}, "chat_completions")
        self.assertEqual(response["total_input_tokens"], 30)
        self.assertEqual(response["cache_read_tokens"], 7)
        self.assertEqual(response["text"], '{"candidates":[]}')
        self.assertEqual(response["nontext_blocks_omitted"], 1)

    def test_truncated_thinking_uses_retry_budget_without_logging_private_blocks(self):
        private = "DO_NOT_LOG_PROVIDER_PRIVATE_REASONING"
        opener = Mock()
        opener.open.side_effect = [
            WireResponse(message_payload(thinking=private, stop="max_tokens", output=3200)),
            WireResponse(message_payload({"candidates": [changed_candidate()]})),
        ]
        env = {**FAKE_ENV, "FRANKEN_LLM_API_FORMAT": "anthropic_messages"}
        with patch.dict(os.environ, env, clear=True), patch(
                "frankenml.llm.urllib.request.build_opener", return_value=opener), patch("frankenml.llm.time.sleep"):
            planner = Planner({}, self.directory, time.monotonic() + 100)
            self.assertEqual(len(planner.propose({}, [], [], 20)), 1)
            report = planner.summary()
        requests = [json.loads(call.args[0].data) for call in opener.open.call_args_list]
        self.assertEqual([request["max_tokens"] for request in requests], [3200, 6000])
        self.assertIn("previous response was rejected", requests[1]["messages"][0]["content"])
        self.assertEqual(report["truncated_responses"], 1)
        self.assertEqual(report["http_successful_calls"], 2)
        self.assertEqual(report["json_parsed_calls"], 1)
        self.assertEqual(report["successful_calls"], 1)
        self.assertEqual(report["output_budget_charged"], 3241)
        log = (self.directory / "llm_events.jsonl").read_text()
        self.assertNotIn(private, log)
        response = next(row for row in map(json.loads, log.splitlines())
                        if row["event"] == "response" and row["status"] == "error")
        self.assertEqual(response["response_excerpt"], "")
        self.assertEqual(response["nontext_blocks_omitted"], 1)
        self.assertEqual(response["usage"]["output_tokens"], 3200)

    def test_incomplete_outer_json_cannot_be_replaced_by_inner_params(self):
        with self.assertRaises(ValueError):
            _extract_json('{"candidates":[{"family":"lightgbm","params":{"num_leaves":31}')
        self.assertEqual(_extract_json('Answer: {"candidates":[]}'), {"candidates": []})
        opener = Mock()
        opener.open.return_value = WireResponse(message_payload({"params": {"num_leaves": 31}}))
        env = {**FAKE_ENV, "FRANKEN_LLM_API_FORMAT": "anthropic_messages", "FRANKEN_LLM_MAX_CALLS": "1"}
        with patch.dict(os.environ, env, clear=True), patch(
                "frankenml.llm.urllib.request.build_opener", return_value=opener):
            planner = Planner({}, self.directory, time.monotonic() + 100)
            self.assertEqual(planner.propose({}, [], [], 20), [])
            report = planner.summary()
        self.assertEqual(report["json_parsed_calls"], 1)
        self.assertEqual(report["schema_errors"], 1)
        self.assertEqual(report["successful_calls"], 0)

    def test_generated_features_ablation_rejects_requests_without_coder_call(self):
        with patch.dict(os.environ, {**FAKE_ENV, "FRANKEN_LLM_FEATURES": "0"}, clear=True):
            planner = Planner({}, self.directory, time.monotonic() + 100)
            requested = {**changed_candidate(), "feature_request": "Square x"}
            with patch.object(planner, "_chat", return_value={"candidates": [requested]}) as chat:
                self.assertEqual(planner.propose({}, [], [], 20), [])
                coded = planner.code_features(requested, {}, remaining_seconds=20)
                self.assertIn("feature_code_rejected", coded)
                self.assertIsNone(planner.repair(requested, "fixture", {}))
                self.assertEqual(chat.call_count, 1)

    def test_coder_repair_shares_phase_allowance_and_code_size_limit(self):
        with patch.dict(os.environ, FAKE_ENV, clear=True):
            planner = Planner({}, self.directory, time.monotonic() + 100)
            clock = [10.]
            allowances = []

            def response(purpose, payload, **kwargs):
                allowances.append((purpose, kwargs["remaining_seconds"]))
                clock[0] += 7
                return {"feature_code": "def transform(X):\n    return open('file')" if len(allowances) == 1 else FEATURE_CODE}

            with patch("frankenml.llm.time.monotonic", side_effect=lambda: clock[0]), patch.object(
                    planner, "_chat", side_effect=response):
                candidate = planner.code_features({**changed_candidate(), "feature_request": "Square x"}, {}, remaining_seconds=20)
            self.assertEqual(candidate["feature_code"], FEATURE_CODE)
            self.assertEqual(allowances, [("feature_coder", 20.), ("feature_code_repair", 13.)])
            self.assertEqual(planner.feature_codes_rejected, 1)
            self.assertEqual(planner.feature_codes_accepted, 1)
        self.assertFalse(validate_feature_code(FEATURE_CODE + "#" * 16000)[0])

    def test_compact_evidence_is_bounded_deduplicated_and_one_candidate_only(self):
        columns = [f"feature_{index}" for index in range(120)]
        profile = {"columns": columns, "dtypes": dict.fromkeys(columns, "float64"),
                   "dictionary": [{"column": name, "description": "fixture description " * 30} for name in columns],
                   "feature_sample_records": [dict.fromkeys(columns, 1.)] * 5,
                   "missing": {name: {"train": 0.01, "test": 0.02} for name in columns}}
        history = [{"trial_id": f"t{i}", "status": "ok", "score": 10. - i, "utility": i - 10.,
                    "candidate": changed_candidate(), "execution": {"stdout_tail": "UNSAFE_RAW_LOG" * 10000},
                    "diagnostics": {"confusion_matrix": [[1] * 50] * 50, "rmse": 10. - i}}
                   for i in range(10)]
        with patch.dict(os.environ, FAKE_ENV, clear=True):
            planner = Planner({"description": "Instructions " * 500}, self.directory, time.monotonic() + 100)
            payload = planner._compact_payload(profile, history, history[-3:], 30, {"trial_slots_remaining": 5})
            serialized = json.dumps(payload, ensure_ascii=False, default=str)
            self.assertLessEqual(len(serialized), 12000)
            self.assertNotIn("UNSAFE_RAW_LOG", serialized)
            self.assertNotIn("confusion_matrix", serialized)
            ids = [row["trial_id"] for row in payload["evidence"]]
            self.assertEqual(len(ids), len(set(ids)))
            self.assertIn("ONE", payload["request"])
            with patch.object(planner, "_chat", return_value={"candidates": [changed_candidate()] * 3}):
                self.assertEqual(len(planner.propose(profile, history, history[-3:], 30)), 1)
        self.assertNotIn("execution", compact_experiment(history[0]))

    def test_authenticated_redirect_is_rejected_before_a_second_request(self):
        handler = RejectAuthenticatedRedirects()
        request = urllib.request.Request("https://unit.invalid/v1/messages", headers={"Authorization": "Bearer " + FAKE_KEY})
        with self.assertRaises(urllib.error.HTTPError):
            handler.redirect_request(request, None, 302, "Found", {}, "https://different-unit.invalid/")

    def test_actual_wire_system_has_one_purpose_specific_output_contract(self):
        for loop in ("legacy", "adaptive"):
            with self.subTest(loop=loop):
                opener = Mock()
                opener.open.side_effect = [
                    WireResponse(message_payload({"candidates": [changed_candidate()]})),
                    WireResponse(message_payload({"feature_code": "def transform(X):\n    return open('file')"})),
                    WireResponse(message_payload({"feature_code": FEATURE_CODE})),
                    WireResponse(message_payload(changed_candidate())),
                ]
                env = {**FAKE_ENV, "FRANKEN_LLM_API_FORMAT": "anthropic_messages"}
                with patch.dict(os.environ, env, clear=True), patch(
                        "frankenml.llm.urllib.request.build_opener", return_value=opener):
                    planner = Planner({}, self.directory / loop, time.monotonic() + 100, loop=loop)
                    self.assertEqual(len(planner.propose({}, [], [], 20)), 1)
                    coded = planner.code_features({**changed_candidate(), "feature_request": "Square x"}, {}, 20)
                    self.assertEqual(coded["feature_code"], FEATURE_CODE)
                    self.assertIsNotNone(planner.repair(coded, "fixture model failure", {}, 20))
                requests = [json.loads(call.args[0].data) for call in opener.open.call_args_list]
                self.assertEqual(len(requests), 4)
                systems = [request["system"] for request in requests]
                self.assertIn('"candidates":', systems[0])
                self.assertIn("planner", systems[0])
                for system, purpose in zip(systems[1:3], ("feature_coder", "feature_code_repair")):
                    self.assertIn("Role: " + purpose, system)
                    self.assertIn('"feature_code":', system)
                    self.assertIn("transform(X)", system)
                    self.assertNotIn('"candidates":', system)
                    self.assertNotIn('"candidate_contract"', system)
                    self.assertNotIn("Candidate schema", system)
                    self.assertNotIn('"family":', system)
                self.assertIn("Role: repair", systems[3])
                self.assertIn('"family":', systems[3])
                self.assertNotIn('"candidates":', systems[3])

    def test_coder_candidate_json_rejection_retries_with_code_contract(self):
        opener = Mock()
        opener.open.side_effect = [WireResponse(message_payload(changed_candidate())),
                                  WireResponse(message_payload({"feature_code": FEATURE_CODE}))]
        env = {**FAKE_ENV, "FRANKEN_LLM_API_FORMAT": "anthropic_messages"}
        with patch.dict(os.environ, env, clear=True), patch(
                "frankenml.llm.urllib.request.build_opener", return_value=opener), patch("frankenml.llm.time.sleep"):
            planner = Planner({}, self.directory, time.monotonic() + 100, loop="legacy")
            coded = planner.code_features({**changed_candidate(), "feature_request": "Square x"}, {}, 20)
        self.assertEqual(coded["feature_code"], FEATURE_CODE)
        self.assertEqual(planner.schema_errors, 1)
        self.assertEqual(planner.calls_by_purpose["feature_coder"]["attempted"], 2)
        requests = [json.loads(call.args[0].data) for call in opener.open.call_args_list]
        self.assertEqual(requests[0]["system"], requests[1]["system"])
        retry_message = requests[1]["messages"][0]["content"].split("The previous response was rejected:", 1)[1]
        self.assertIn('"feature_code":', retry_message)
        self.assertNotIn('"candidates":', retry_message)

    def test_nested_feature_request_promoted_without_mutating_input(self):
        raw = {**changed_candidate(), "features": {"row_aggregates": True, "feature_request": "Square x"}}
        before = copy.deepcopy(raw)
        clean = sanitize_candidate(raw)
        self.assertEqual(clean["feature_request"], "Square x")
        self.assertEqual(clean["features"], {"row_aggregates": True})
        self.assertEqual(raw, before)
        self.assertEqual(sanitize_candidate({**raw, "feature_request": "Square x"}), clean)
        self.assertIsNone(sanitize_candidate({**raw, "feature_request": "Cube x"}))
        self.assertIsNone(sanitize_candidate({**raw, "features": {"feature_request": {"formula": "x*x"}}}))
        with patch.dict(os.environ, FAKE_ENV, clear=True):
            planner = Planner({}, self.directory, time.monotonic() + 100, loop="legacy")
            with patch.object(planner, "_chat", return_value={"candidates": [raw]}):
                proposed = planner.propose({}, [], [], 20)
            self.assertEqual(proposed[0]["feature_request"], "Square x")
            with patch.object(planner, "_chat", return_value={"candidates": [{**raw, "feature_request": "Cube x"}]}):
                self.assertEqual(planner.propose({}, [], [], 20), [])
        events = [json.loads(line) for line in (self.directory / "llm_events.jsonl").read_text().splitlines()]
        self.assertTrue(any(row["event"] == "proposal_rejected" and "conflict" in row["error"].lower() for row in events))

    def test_feature_ablation_rejects_nested_request_and_code_hash(self):
        code_hash = hashlib.sha256(FEATURE_CODE.encode()).hexdigest()
        parent = {"trial_id": "coded-parent", "candidate": {**changed_candidate(), "feature_code": FEATURE_CODE}}
        requests = [
            {**changed_candidate(), "features": {"feature_request": "Square x"}},
            {**changed_candidate(), "parent_id": "coded-parent", "feature_code_sha256": code_hash},
        ]
        with patch.dict(os.environ, FAKE_ENV, clear=True):
            planner = Planner({}, self.directory, time.monotonic() + 100, loop="legacy", features_enabled=False)
            with patch.object(planner, "_chat", return_value={"candidates": requests}):
                self.assertEqual(planner.propose({}, [parent], [parent], 20), [])
            self.assertEqual(planner.features_disabled_rejections, 2)

    def test_exact_parameter_allowlist_preserves_path_smooth_and_drops_resources(self):
        raw = {**changed_candidate(), "params": {"path_smooth": 3.5, "n_estimators": 700,
                                                "n_jobs": 999, "model_path": "/tmp/unit-model",
                                                "callbacks": [], "device": "gpu", "thread_count": 100}}
        clean = sanitize_candidate(raw)
        self.assertEqual(clean["params"], {"path_smooth": 3.5, "n_estimators": 700})
        self.assertEqual(sanitize(clean)["params"], clean["params"])
        self.assertNotIn("path_smooth", sanitize_candidate({**raw, "family": "catboost"})["params"])

    def test_coded_parent_requires_exact_observed_hash_and_new_request_recodes(self):
        code_hash = hashlib.sha256(FEATURE_CODE.encode()).hexdigest()
        parent = {"trial_id": "coded-parent", "status": "ok", "candidate": {
            **changed_candidate(), "feature_code": FEATURE_CODE, "feature_request": "Square x"}}
        raw = {**changed_candidate(), "parent_id": "coded-parent", "feature_code_sha256": code_hash}
        raw["params"] = {"path_smooth": 3.5}
        with patch.dict(os.environ, FAKE_ENV, clear=True):
            planner = Planner({}, self.directory, time.monotonic() + 100)
            with patch.object(planner, "_chat", return_value={"candidates": [raw]}):
                candidate = planner.propose({}, [parent], [parent], 20)[0]
            self.assertEqual(candidate["feature_code"], FEATURE_CODE)
            self.assertEqual(candidate["params"], {"path_smooth": 3.5})
            self.assertEqual(hashlib.sha256(candidate["feature_code"].encode()).hexdigest(), code_hash)
            for invalid in ({**raw, "feature_code_sha256": "0" * 64}, {**raw, "parent_id": "unobserved"}):
                with patch.object(planner, "_chat", return_value={"candidates": [invalid]}):
                    self.assertEqual(planner.propose({}, [parent], [parent], 20), [])
            new_request = {**raw, "feature_code": FEATURE_CODE, "feature_request": "Cube x"}
            with patch.object(planner, "_chat", return_value={"candidates": [new_request]}):
                recoded = planner.propose({}, [parent], [parent], 20)[0]
            self.assertEqual(recoded["feature_request"], "Cube x")
            self.assertNotIn("feature_code", recoded)
            self.assertNotIn("feature_code_sha256", recoded)

    def test_compact_preserves_feature_application_and_declared_column_semantics(self):
        record = {"trial_id": "coded-parent", "feature_applied": True, "feature_cached": True,
                  "feature_executed": False, "training_completed": True,
                  "candidate": {**changed_candidate(), "feature_code": FEATURE_CODE, "feature_request": "long request " * 100}}
        compact = compact_experiment(record)
        self.assertTrue(compact["feature_applied"])
        self.assertTrue(compact["feature_cached"])
        self.assertTrue(compact["training_completed"])
        self.assertFalse(compact["feature_executed"])
        self.assertNotIn("feature_request", compact["candidate"])
        self.assertEqual(compact["candidate"]["feature_code_sha256"], hashlib.sha256(FEATURE_CODE.encode()).hexdigest())
        profile = compact_profile({"columns": ["code"], "dtypes": {"code": "int64"},
                                   "dictionary": [{"column": "code", "dtype": "categorical", "role": "feature", "unit": "category"}]})
        schema = profile["schema"][0]
        self.assertEqual(schema["dtype"], "int64")
        self.assertEqual(schema["declared_dtype"], "categorical")
        self.assertEqual(schema["role"], "feature")
        self.assertEqual(schema["unit"], "category")


class SchedulerAndExecutionEvidenceTests(unittest.TestCase):
    def test_first_three_controls_identical_then_adaptive_runs_pending_llm(self):
        trajectories = {}
        for loop in ("legacy", "adaptive"):
            graph = ExperimentGraph("regression", "rmse", "portfolio", 2026, llm_loop=loop)
            self.assertEqual(graph.enqueue([changed_candidate()]), 1)
            trajectories[loop] = [observe_next(graph, index) for index in range(4)]
        self.assertEqual([fingerprint(row) for row in trajectories["legacy"][:3]],
                         [fingerprint(row) for row in trajectories["adaptive"][:3]])
        self.assertEqual(trajectories["adaptive"][3]["origin"], "llm")
        self.assertEqual(fingerprint(trajectories["adaptive"][3]), fingerprint(changed_candidate()))
        self.assertEqual(fingerprint(trajectories["legacy"][3]),
                         fingerprint(initial_portfolio("regression", "rmse")[3]))

    def test_common_dedup_rejects_all_builtins_including_later_added_drafts(self):
        for loop in ("legacy", "adaptive"):
            with self.subTest(loop=loop):
                graph = ExperimentGraph("regression", "rmse", "portfolio", 2026, llm_loop=loop)
                later = copy.deepcopy(graph.drafts[0])
                later["features"] = {"temporal_history": {"group_cols": ["station"], "time_col": "time"}}
                graph.drafts.append(later)
                self.assertEqual(graph.enqueue([{**row, "origin": "llm", "hypothesis": "LLM claim"} for row in graph.drafts]), 0)
                self.assertEqual(graph.proposal_rejections_by_reason["builtin_duplicate"], len(graph.drafts))
                self.assertEqual(graph.pending_count, 0)
                self.assertEqual(graph.enqueue([changed_candidate(), {**changed_candidate(), "hypothesis": "renamed"}]), 1)
                self.assertEqual(graph.proposal_rejections_by_reason["queued_duplicate"], 1)
                self.assertEqual(graph.pending_count, 1)

    def test_origin_and_request_wording_do_not_change_executable_fingerprint(self):
        base = changed_candidate()
        llm = {**base, "origin": "llm", "hypothesis": "Different explanation", "parent_id": "parent"}
        self.assertEqual(fingerprint(base), fingerprint(llm))
        coded = {**llm, "feature_code": FEATURE_CODE, "feature_request": "Square x"}
        self.assertEqual(fingerprint(coded), fingerprint({**coded, "feature_request": "x times x"}))
        self.assertNotEqual(fingerprint(base), fingerprint({**base, "feature_request": "Square x"}))

    def test_adaptive_plans_only_after_anchors_with_free_slots_and_queue(self):
        engine = Engine.__new__(Engine)
        engine.graph = ExperimentGraph("regression", "rmse", "portfolio", 2026, llm_loop="adaptive")
        engine.records = engine.graph.records
        engine.config = SimpleNamespace(max_trials=10, llm_loop="adaptive", policy="portfolio")
        engine.task = SimpleNamespace(profile={})
        engine.planner = SimpleNamespace(available=True, propose=Mock(return_value=[changed_candidate()]))
        engine.journal = Mock()
        engine.remaining, engine.reserve = lambda: 300., lambda: 60.
        engine._last_plan_record_count = -10
        engine._planning_rounds = engine._proposals_enqueued = engine._planning_skipped_pending = 0
        self.assertFalse(engine._ask())
        engine.planner.propose.assert_not_called()
        for index in range(3):
            observe_next(engine.graph, index)
        self.assertTrue(engine._ask())
        context = engine.planner.propose.call_args.kwargs["context"]
        self.assertEqual(context["max_new_candidates"], 1)
        self.assertEqual(len(context["remaining_builtin_recipes"]), len(engine.graph.drafts) - 3)
        self.assertFalse(engine._ask())
        self.assertEqual(engine._planning_skipped_pending, 1)
        self.assertEqual(engine.planner.propose.call_count, 1)
        observe_next(engine.graph, 3)
        self.assertFalse(engine._ask())  # one new result; wait for another observation
        engine.config.max_trials = len(engine.records)
        self.assertFalse(engine._ask())
        engine.remaining = lambda: 65.
        self.assertEqual(engine._llm_allowance(changed_candidate(), maximum=75), 0.)

    @staticmethod
    def minimal_engine(directory):
        engine = Engine.__new__(Engine)
        engine.directory = Path(directory)
        engine.package_root = Path(__file__).resolve().parents[1]
        engine.split_hash = "unit-fixed-split"
        engine.config = SimpleNamespace(llm_features=True, seed=2026, threads=1, memory_mb=2048)
        engine.feature_cache = {}
        engine.peak_worker_mb = 0
        engine.journal = Mock()
        engine.remaining = lambda: 100.
        engine.task = SimpleNamespace(y=np.array([1., 2., 3., 4.]), X_test=pd.DataFrame({"x": [5.]}),
                                      task_type="regression", metric="rmse", classes=[])
        engine.train_idx, engine.valid_idx = np.array([0, 1]), np.array([2, 3])
        engine.y_valid = np.array([3., 4.])
        engine._frames = Mock(return_value=[pd.DataFrame({"x": [1., 2.]}),
                                           pd.DataFrame({"x": [3., 4.]}), engine.task.X_test])
        return engine

    def test_unimplemented_feature_request_or_rejected_code_never_starts_training(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.minimal_engine(directory)
            for index, extra in enumerate(({"feature_request": "Square x"},
                                            {"feature_code_rejected": "Forbidden import"})):
                candidate = {**changed_candidate(), "origin": "llm", **extra}
                with patch("frankenml.engine.run_worker") as worker:
                    record, valid, test = engine.run_trial(candidate, f"rejected_{index}", 20)
                    worker.assert_not_called()
                engine._frames.assert_not_called()
                self.assertEqual(record["status"], "failed")
                self.assertTrue(record["feature_requested"])
                self.assertFalse(record["feature_executed"])
                self.assertFalse(record["training_started"])
                self.assertFalse(record["training_completed"])
                self.assertFalse(record["worker_started"])
                self.assertIsNone(valid)
                self.assertIsNone(test)

    def test_feature_cache_and_training_flags_describe_confirmed_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.minimal_engine(directory)
            candidate = {**changed_candidate(), "origin": "llm", "feature_code": FEATURE_CODE,
                         "feature_request": "Square x"}

            def completed_worker(request_path, work_dir, package_root, **kwargs):
                np.savez(work_dir / "predictions.npz", valid_pred=np.array([3., 4.]), test_pred=np.array([5.]))
                atomic_json(work_dir / "result.json", {"best_iteration": 20})
                return {"status": "ok", "returncode": 0, "peak_rss_mb": 1.}

            # Feature frames and the trained worker output are fixtures. This
            # test checks evidence transitions; no code or model is executed.
            with patch("frankenml.engine.run_worker", side_effect=completed_worker):
                fresh, _, _ = engine.run_trial(candidate, "fresh", 20)
                digest = hashlib.sha256(FEATURE_CODE.encode()).hexdigest()
                engine.feature_cache[digest + engine.split_hash] = engine._frames.return_value
                cached, _, _ = engine.run_trial(candidate, "cached", 20)
            self.assertTrue(fresh["feature_executed"])
            self.assertTrue(fresh["feature_applied"])
            self.assertFalse(cached["feature_executed"])
            self.assertTrue(cached["feature_applied"])
            self.assertTrue(cached["feature_cached"])
            self.assertTrue(cached["training_started"])
            self.assertTrue(cached["training_completed"])
            self.assertFalse((Path(cached["path"]) / "input.pkl").exists())
            with patch("frankenml.engine.run_worker", return_value={"status": "error", "returncode": 1,
                       "stderr_tail": "fixture worker failed before training"}):
                failed, _, _ = engine.run_trial(changed_candidate(), "worker_failed", 20)
            self.assertTrue(failed["worker_started"])
            self.assertFalse(failed["training_started"])
            self.assertFalse(failed["training_completed"])


if __name__ == "__main__":
    unittest.main()
