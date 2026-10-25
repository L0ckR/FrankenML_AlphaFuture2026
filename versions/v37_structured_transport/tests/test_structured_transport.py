"""Real incident replay and actual SDK wire checks, with no API calls or fits."""
import asyncio
import copy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
SOURCE = Path(os.environ.get("FRANKEN_TEST_TRANSPORT_SRC", Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(SOURCE))
import frankenml_llm as llm
import frankenml_providers as providers
from frankenml_research import validate_evidence_claims

BASE = "https://opencode.ai/inference/go/openai/v1"
MODEL = "mimo-v2.6-flash"
CASES = ROOT / "experiments/v37_transport_research_20261024/cases"


def native_body(policy="auto", base=BASE, model=MODEL):
    return providers.request_parts("chat_completions", model, "synthetic-key", "synthetic-session",
        "Return one complete JSON object.", '{"fact":"value"}', 8192,
        output_limit_parameter="max_completion_tokens", base_url=base, wire_policy=policy)[0]


def response(text, reason="stop"):
    return {"id": "synthetic-response", "object": "chat.completion", "created": 0,
        "model": MODEL, "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
        "finish_reason": reason}], "usage": {"prompt_tokens": 100, "completion_tokens": 20,
        "total_tokens": 120}}


class StructuredTransportTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"OPENAI_API_KEY": "synthetic-key", "OPENAI_MODEL": MODEL,
            "OPENAI_BASE_URL": BASE}, clear=True)
        env.start(); self.addCleanup(env.stop)
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)

    def planner(self, name="run", task="regression"):
        return llm.Planner({"task_type": task, "metric": "rmse" if task == "regression" else "macro_f1",
            "research_contract": "verified_evidence_v1"}, self.work / name,
            time.monotonic() + 10800, loop="adaptive")

    def events(self, planner):
        return [json.loads(line) for line in (planner.work_dir / "llm_events.jsonl").read_text().splitlines()]

    def test_auto_json_known_exact_routes_only(self):
        for base in [BASE, BASE + "/", "https://opencode.ai:443/inference/go/openai/v1",
                     "https://opencode.ai/zen/go/v1", "https://api.xiaomimimo.com/v1"]:
            with self.subTest(base=base):
                self.assertTrue(providers.mimo_flash_wire_capability(base, MODEL))
                body = native_body(base=base)
                self.assertEqual(body["response_format"], {"type": "json_object"})
                self.assertNotIn("thinking", body)
                self.assertNotIn("reasoning_effort", body)

    def test_auto_unknown_routes_models_and_url_injection_keep_baseline(self):
        for base, model in [("https://proxy.invalid/v1", MODEL), (BASE, "mimo-v2.6-pro"),
                (BASE, MODEL + "-free"), (BASE, MODEL.upper()),
                ("http://opencode.ai/inference/go/openai/v1", MODEL),
                (BASE + "?override=true", MODEL), (BASE + "#fragment", MODEL),
                ("https://u:p@opencode.ai/inference/go/openai/v1", MODEL),
                ("https://opencode.ai:8443/inference/go/openai/v1", MODEL),
                ("https://opencode.ai/inference/go/openai/v1evil", MODEL),
                ("https://opencode.ai/inference/go", MODEL)]:
            with self.subTest(base=base, model=model):
                self.assertFalse(providers.mimo_flash_wire_capability(base, model))
                self.assertEqual(native_body(base=base, model=model), native_body("baseline", base, model))

    def test_explicit_unsupported_policy_fails_before_network(self):
        for policy in ["low", "json_schema", "enabled", ""]:
            with self.subTest(policy=policy), patch.dict(os.environ, {"FRANKEN_LLM_WIRE_POLICY": policy}):
                with self.assertRaisesRegex(ValueError, "WIRE_POLICY"):
                    self.planner()
        with patch.dict(os.environ, {"FRANKEN_LLM_WIRE_POLICY": "fast_json",
                "OPENAI_BASE_URL": "https://proxy.invalid/v1"}):
            with self.assertRaisesRegex(ValueError, "documented MiMo"):
                self.planner()

    def test_fast_json_is_explicit_toggle_and_default_preserves_reasoning(self):
        body = native_body("fast_json")
        self.assertEqual(body["thinking"], {"type": "disabled"})
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertNotIn("thinking", native_body())
        self.assertNotIn("response_format", native_body("baseline"))
        self.assertEqual(providers.resolve_wire_policy(BASE, MODEL, "auto"), "json_mode")
        self.assertEqual(providers.resolve_wire_policy(BASE, MODEL, "fast_json"), "fast_json")

    def test_summary_flags_match_actual_request_for_each_policy_and_unknown_provider(self):
        for index, (policy, base) in enumerate([(p, BASE) for p in ["auto", "baseline", "json_mode", "fast_json"]]
                                              + [("auto", "https://unknown.invalid/v1")]):
            with self.subTest(policy=policy, base=base), patch.dict(os.environ, {
                    "FRANKEN_LLM_WIRE_POLICY": policy, "OPENAI_BASE_URL": base}):
                planner = self.planner(str(index))
                bodies = []
                async def exchange(body, timeout):
                    bodies.append(body)
                    return response('{"candidates": []}')
                with patch.object(planner, "_sdk_chat", side_effect=exchange):
                    self.assertEqual(planner._chat("planner", {}), {"candidates": []})
                self.assertEqual(len(bodies), 1)
                summary = planner.summary()
                self.assertEqual(summary["thinking_override_applied"], "thinking" in bodies[0])
                self.assertEqual(summary["response_format"], bodies[0].get("response_format"))
                self.assertEqual(summary["wire_policy_requested"], policy)
                self.assertEqual(summary["wire_policy_effective"], providers.resolve_wire_policy(base, MODEL, policy))
                self.assertEqual(summary["server_output_token_limit_overridden"],
                    summary["completion_limit_parameter"] in bodies[0])
                configuration = next(row for row in self.events(planner) if row["event"] == "configuration")
                self.assertEqual(configuration["thinking_override_applied"], summary["thinking_override_applied"])
                self.assertEqual(configuration["wire_policy_default"], summary["wire_policy_effective"])
                request = next(row for row in self.events(planner) if row["event"] == "request")
                for key in ["thinking_override_applied", "response_format", "wire_policy_effective"]:
                    self.assertEqual(summary[key], request[key])

    def test_sdk_boundary_rejects_nested_or_invalid_thinking_without_mutation(self):
        for body in [{"extra_body": {"model": "other"}}, {"thinking": "disabled"},
                     {"thinking": {"type": "low"}}, {"thinking": {"type": "disabled", "model": "other"}}]:
            before = copy.deepcopy(body)
            with self.assertRaises(ValueError): providers.sdk_request_arguments(body)
            self.assertEqual(body, before)
        body = native_body("fast_json"); before = copy.deepcopy(body)
        kwargs = providers.sdk_request_arguments(body)
        self.assertEqual(kwargs.pop("extra_body"), {"thinking": {"type": "disabled"}})
        self.assertNotIn("thinking", kwargs)
        self.assertEqual(body, before)

    def test_actual_sdk_http_body_matches_hashed_native_body_for_all_policies(self):
        import httpx
        import openai
        original = openai.AsyncOpenAI
        for policy in ["baseline", "json_mode", "fast_json"]:
            with self.subTest(policy=policy):
                planner = self.planner(policy)
                body = native_body(policy)
                snapshot = planner._http_snapshot(body, 10)
                seen = []
                async def handle(request):
                    # Do not retain or print any headers, including synthetic ones.
                    seen.append((str(request.url), json.loads(request.content)))
                    return httpx.Response(200, json=response('{"candidates": []}'))
                def factory(**kwargs):
                    self.assertEqual(kwargs["max_retries"], 0)
                    return original(**kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)))
                with patch.object(openai, "AsyncOpenAI", side_effect=factory):
                    result = asyncio.run(llm._http_request(snapshot))
                self.assertEqual(len(seen), 1)
                self.assertEqual(seen[0][0], BASE + "/chat/completions")
                self.assertEqual(seen[0][1], body)
                self.assertNotIn("extra_body", seen[0][1])
                self.assertEqual(snapshot.request_sha256, hashlib.sha256(snapshot.body_json.encode()).hexdigest())
                self.assertEqual(snapshot.wire_body_sha256, providers.canonical_wire_sha256(seen[0][1]))
                self.assertEqual(result["choices"][0]["finish_reason"], "stop")

    def test_actual_sdk_total_deadline_remains_bounded_without_retries(self):
        import httpx
        import openai
        original = openai.AsyncOpenAI
        hits = []
        async def handle(request):
            hits.append(True)
            await asyncio.sleep(1)
            return httpx.Response(200, json=response('{"candidates": []}'))
        def factory(**kwargs):
            self.assertEqual(kwargs["max_retries"], 0)
            return original(**kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)))
        snapshot = self.planner()._http_snapshot(native_body("fast_json"), .05)
        started = time.monotonic()
        with patch.object(openai, "AsyncOpenAI", side_effect=factory):
            with self.assertRaises(TimeoutError): asyncio.run(llm._http_request(snapshot))
        self.assertLess(time.monotonic() - started, .8)
        self.assertEqual(len(hits), 1)

    def test_native_digest_mismatch_is_rejected_before_sdk_construction(self):
        import openai
        snapshot = self.planner()._http_snapshot(native_body("fast_json"), 10)
        corrupted = replace(snapshot, wire_body_sha256="0" * 64)
        with patch.object(openai, "AsyncOpenAI", side_effect=AssertionError("unexpected SDK client")) as client:
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                asyncio.run(llm._http_request(corrupted))
        client.assert_not_called()

    def test_recorded_invalid_json_and_duplicate_key_remain_rejected(self):
        for name in ["original_regression_call11.json", "original_classification_shift_call5.json"]:
            case = json.loads((CASES / name).read_text())
            with self.subTest(case=name):
                with self.assertRaises(ValueError) as caught:
                    llm._extract_json(case["response_metadata"]["response_excerpt"])
                self.assertEqual(str(caught.exception), case["response_metadata"]["error"])

    def test_recorded_invalid_json_keeps_reasoning_and_same_evidence_during_correction(self):
        case = json.loads((CASES / "original_regression_call11.json").read_text())
        planner = self.planner()
        bodies = []
        async def exchange(body, timeout):
            bodies.append(copy.deepcopy(body))
            return response(case["response_metadata"]["response_excerpt"] if len(bodies) == 1
                            else '{"candidates": []}')
        payload = case["request_context"]["payload"]
        with patch.object(planner, "_sdk_chat", side_effect=exchange):
            self.assertEqual(planner._chat("planner", payload), {"candidates": []})
        self.assertEqual(len(bodies), 2)
        self.assertNotIn("thinking", bodies[0])
        self.assertNotIn("thinking", bodies[1])
        initial_payload = json.loads(bodies[0]["messages"][1]["content"])
        corrected_payload, end = json.JSONDecoder().raw_decode(bodies[1]["messages"][1]["content"])
        # The inherited dynamic budget changes after a call. Measured evidence
        # and every other semantic input must remain exact through correction.
        initial_payload.pop("llm_budget", None); corrected_payload.pop("llm_budget", None)
        self.assertEqual(initial_payload, corrected_payload)
        self.assertIn("previous response was rejected", bodies[1]["messages"][1]["content"][end:])
        events = self.events(planner)
        requests = [v for v in events if v["event"] == "request"]
        self.assertEqual(requests[0]["evidence_summary"], requests[1]["evidence_summary"])
        self.assertEqual(requests[0]["role_deadline_monotonic"], requests[1]["role_deadline_monotonic"])
        self.assertEqual(requests[1]["wire_policy_reason"], "configured_policy")
        self.assertEqual(requests[1]["wire_policy_effective"], "json_mode")
        for metadata, body in zip(requests, bodies):
            self.assertEqual(metadata["request_sha256"], hashlib.sha256(
                json.dumps(body, ensure_ascii=False).encode()).hexdigest())
            self.assertEqual(metadata["wire_body_sha256"], providers.canonical_wire_sha256(body))
        self.assertEqual(planner.json_decode_errors, 1)

    def test_schema_error_is_not_mistaken_for_syntax_toggle(self):
        planner = self.planner()
        bodies = []
        async def exchange(body, timeout):
            bodies.append(copy.deepcopy(body))
            return response('{"child": {"parent_id": "t0"}}' if len(bodies) == 1 else '{"candidates": []}')
        with patch.object(planner, "_sdk_chat", side_effect=exchange):
            self.assertEqual(planner._chat("planner", {}), {"candidates": []})
        self.assertEqual(len(bodies), 2)
        self.assertTrue(all("thinking" not in body for body in bodies))
        self.assertEqual(planner.schema_errors, 1)

    def test_baseline_policy_remains_baseline_after_invalid_json(self):
        with patch.dict(os.environ, {"FRANKEN_LLM_WIRE_POLICY": "baseline"}):
            planner = self.planner()
        bodies = []
        async def exchange(body, timeout):
            bodies.append(body)
            return response('{"candidates":' if len(bodies) == 1 else '{"candidates": []}')
        with patch.object(planner, "_sdk_chat", side_effect=exchange):
            self.assertEqual(planner._chat("planner", {}), {"candidates": []})
        self.assertEqual(len(bodies), 2)
        self.assertTrue(all("thinking" not in body and "response_format" not in body for body in bodies))

    def test_recorded_timeouts_do_not_trigger_inline_retry_or_weaken_accounting(self):
        for number in [2, 8, 10]:
            case = json.loads((CASES / f"original_regression_call{number}.json").read_text())
            with self.subTest(call=number):
                planner = self.planner(str(number))
                async def exchange(body, timeout):
                    raise llm._TransportError(llm._TransportOutcome(error_type="TimeoutError",
                        elapsed_seconds=case["response_metadata"]["elapsed_seconds"]))
                with patch.object(planner, "_sdk_chat", side_effect=exchange) as wire:
                    self.assertIsNone(planner._chat("planner", {}))
                self.assertEqual(wire.call_count, 1)
                self.assertEqual(planner._last_call_failures[0]["category"], "api_timeout")
                self.assertEqual(planner.successful_calls, 0)
                self.assertEqual(planner.unknown_usage_calls, 1)
                self.assertEqual(planner.budget_tokens, 8192)

    def test_truncated_json_stays_failure_even_if_parseable(self):
        planner = self.planner()
        async def exchange(body, timeout): return response('{"candidates": []}', "length")
        with patch.object(planner, "_sdk_chat", side_effect=exchange):
            self.assertIsNone(planner._chat("planner", {}))
        self.assertEqual(planner.successful_calls, 0)
        self.assertEqual(planner.truncated_responses, 3)
        self.assertTrue(all(not row["thinking_override_applied"] for row in self.events(planner)
                            if row["event"] == "request"))

    def test_complete_json_does_not_make_bad_citations_valid(self):
        facts = [{"fact_id": "t0:score", "value": .61}]
        for value in [True, "0.61", .99]:
            parsed = llm._extract_json(json.dumps({"evidence_claims": [{"fact_id": "t0:score", "value": value}]}))
            self.assertFalse(validate_evidence_claims(parsed, facts)["passed"])
        parsed = llm._extract_json('{"evidence_claims":[{"fact_id":"t0:score","value":0.61}]}')
        self.assertTrue(validate_evidence_claims(parsed, facts)["passed"])

    def test_complete_fences_remain_supported_but_prose_nonfinite_and_duplicate_fail(self):
        self.assertEqual(llm._extract_json('```json\n{"candidates": []}\n```'), {"candidates": []})
        for text in ['{"a":1,"a":2}', '{"a":NaN}', '{"a":1e309}', '{} {}', 'answer: {}']:
            with self.subTest(text=text), self.assertRaises(ValueError): llm._extract_json(text)

    def test_saved_live_outputs_replay_full_production_guards_without_promoting_basic_pass(self):
        # These are root's completed live calls, replayed without further API.
        # The original probe's basic-contract PASS is deliberately not enough:
        # fast_json regression is an illegal ensemble child and remains rejected.
        expected = {
            "original_classification_shift_call5__baseline": (2, []),
            "original_classification_shift_call5__json_mode": (2, []),
            "original_classification_shift_call5__fast_json": (2, []),
            "original_regression_call11__baseline": (2, []),
            "original_regression_call11__json_mode": (2, []),
            "original_regression_call11__fast_json": (0, ["ensemble_requires_tool"]),
            "original_regression_call2__fast_json": (0, ["feature_request_schema"]),
            "original_regression_call8__fast_json": (2, []),
            "original_regression_call10__fast_json": (1, ["feature_request_schema"])}
        for stem, (count, reasons) in expected.items():
            with self.subTest(case=stem):
                receipt = json.loads((CASES.parent / "real_cases_001" / (stem + ".json")).read_text())
                case = json.loads((CASES / (stem.split("__")[0] + ".json")).read_text())
                self.assertEqual(receipt["case_sha256"], hashlib.sha256(
                    (CASES / (stem.split("__")[0] + ".json")).read_bytes()).hexdigest())
                payload = copy.deepcopy(case["request_context"]["payload"])
                rows = payload["evidence"]
                self.assertTrue(all(row.get("recipe_complete") for row in rows))
                parents = [row for row in rows if row.get("trial_id") in payload["parent_ids"]]
                with patch.dict(os.environ, {"FRANKEN_LLM_WIRE_POLICY": receipt["profile"]}):
                    planner = llm.Planner(payload["task"], self.work / stem,
                        time.monotonic() + 10800, loop="adaptive")
                sent_facts = []
                async def exchange(body, timeout):
                    sent_facts.append(json.loads(body["messages"][-1]["content"])["observed_facts"])
                    return response(receipt["visible_response"], receipt["stop_reason"])
                # Patch only reconstruction of the already-captured exact
                # context and the network. All production proposal guards run.
                with patch.object(planner, "_compact_payload", return_value=copy.deepcopy(payload)), \
                        patch.object(planner, "_sdk_chat", side_effect=exchange) as network:
                    accepted = planner.propose(payload["profile"], rows, parents, 600,
                        context={"max_new_candidates": payload["budget"]["max_new_candidates"]})
                self.assertEqual(network.call_count, 1)
                self.assertEqual(sent_facts, [payload["observed_facts"]])
                self.assertEqual(len(accepted), count)
                self.assertEqual([row["reason"] for row in planner._recent_proposal_rejections], reasons)
                self.assertTrue(all(row["evidence_audit"]["passed"] for row in accepted))
                self.assertTrue(all(row["proposal_provenance"] for row in accepted))
                self.assertEqual(planner.pending_research_actions, [])


if __name__ == "__main__":
    unittest.main()
