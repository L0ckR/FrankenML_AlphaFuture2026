"""Offline tests: real saved contexts and exact production admission; no API/fit."""
import argparse
import asyncio
import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import zipfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
spec = importlib.util.spec_from_file_location("qwen_comparison", HERE / "compare_reasoning.py")
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)

class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.bundle = Path(cls.temp.name)
        (cls.bundle / "production_source").mkdir()
        with zipfile.ZipFile(REPO / "submissions/frankenml_solution_v41_rev8_temporal_admission_candidate_flat.zip") as z:
            z.extractall(cls.bundle / "production_source")
        helper.load_source(cls.bundle)
        cls.cases = [helper.capture_case(REPO, c) for c in helper.CASES]
        cls.messages = []
        for case in cls.cases:
            planner, gen, messages = helper.planner_generator(case)
            gen.close()
            cls.messages.append(messages)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def response_for(self, i):
        source = self.cases[i]["source"]
        rows = helper.complete_jsonl(source["files"][0]["path"])
        return next(r["response"] for r in rows if r.get("event") == "response" and r.get("call") == source["call"] and r.get("status") == "ok")

    def test_six_actual_cases_have_strictly_past_history_and_fixed_messages(self):
        self.assertEqual(len(self.cases), 6)
        self.assertGreater(len(self.cases[3]["history"]), 30)
        for case, frozen in zip(self.cases, self.messages):
            self.assertTrue(case["source"]["all_history_completed_before_request"])
            planner, gen, messages = helper.planner_generator(case)
            gen.close()
            self.assertEqual(messages, frozen)
            self.assertGreater(len(messages["payload"]["observed_facts"]), 0)

    def test_alternating_twelve_call_plan(self):
        plan = helper.schedule([x["id"] for x in self.cases])
        self.assertEqual(len(plan), 12)
        self.assertEqual([x["effort"] for x in plan[:4]], ["low", "medium", "medium", "low"])
        self.assertEqual(len({(x["case"], x["effort"]) for x in plan}), 12)

    def test_only_effort_diff_between_pair_bodies(self):
        a = helper.request_body(self.messages[0], "low", "provider/endpoint")
        b = helper.request_body(self.messages[0], "medium", "provider/endpoint")
        self.assertEqual(a["reasoning"], {"enabled": True, "effort": "low", "exclude": True})
        a["reasoning"]["effort"] = "medium"
        self.assertEqual(a, b)
        self.assertEqual(a["max_tokens"], 8192)
        self.assertFalse(a["provider"]["allow_fallbacks"])
        self.assertTrue(a["provider"]["require_parameters"])
        self.assertNotIn("thinking", a)

    def test_unknown_effort_or_injected_endpoint_rejected(self):
        for effort, provider in [("high", "p"), ("low", "bad\nAuthorization: secret"), ("none", "p"), ("low", "")]:
            with self.assertRaises(ValueError):
                helper.request_body(self.messages[0], effort, provider)

    def test_new_production_qwen_wire_matches_except_fixed_provider_selection(self):
        path = REPO / "versions/v41_rev9_openrouter_reasoning/src/frankenml_providers.py"
        spec = importlib.util.spec_from_file_location("rev9_provider_crosscheck", path)
        provider = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(provider)
        for effort in ("low", "medium"):
            body, _ = provider.request_parts("chat_completions", helper.MODEL, "", "test-session",
                self.messages[0]["system"], helper.message_content(self.messages[0]["payload"]), 8192,
                output_limit_parameter=provider.completion_limit_parameter(helper.BASE_URL, helper.MODEL),
                base_url=helper.BASE_URL, wire_policy="qwen_" + effort)
            body["provider"].update(order=["provider/endpoint"], only=["provider/endpoint"], allow_fallbacks=False)
            self.assertEqual(body, helper.request_body(self.messages[0], effort, "provider/endpoint"))

    def test_secret_echo_in_any_retained_field_is_redacted(self):
        value = {"response_id": "generation-SECRET_VALUE", "response_provider": "SECRET_VALUE",
                 "response_model": "model-SECRET_VALUE", "nested": [{"hypothesis": "SECRET_VALUE"}]}
        self.assertNotIn("SECRET_VALUE", json.dumps(helper.redact_secret(value, "SECRET_VALUE")))

    def test_hidden_reasoning_headers_and_unknown_usage_not_exported(self):
        raw = {"model": helper.MODEL, "provider": "TestProvider", "id": "generation-1",
            "headers": {"Authorization": "SECRET_HEADER_SENTINEL"},
            "choices": [{"finish_reason": "stop", "message": {
                "reasoning": "HIDDEN_REASONING_SENTINEL", "reasoning_details": [{"text": "HIDDEN_DETAIL_SENTINEL"}],
                "content": '<think>INLINE_THINK_SENTINEL</think>{"candidates":[]}'}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 30,
                "completion_tokens_details": {"reasoning_tokens": 12, "text": "USAGE_SENTINEL"},
                "prompt_tokens_details": {"cached_tokens": 90}, "cost": 0.001}}
        safe = helper.safe_response(raw)
        wire = json.dumps(safe)
        self.assertNotIn("SENTINEL", wire)
        self.assertEqual(safe["visible_response"], '{"candidates":[]}')
        self.assertEqual(safe["reasoning_tokens"], 12)
        self.assertEqual(safe["visible_tokens_derived"], 18)
        self.assertEqual(safe["cached_prompt_tokens"], 90)
        self.assertIsNone(safe["first_token_seconds"])

    def test_partial_jsonl_tail_ignored_but_malformed_complete_line_fails(self):
        p = self.bundle / "jsonl_test.txt"
        p.write_bytes(b'{"ok":1}\n{"unfinished"')
        self.assertEqual(helper.complete_jsonl(p), [{"ok": 1}])
        p.write_bytes(b'{"broken"\n')
        with self.assertRaises(json.JSONDecodeError):
            helper.complete_jsonl(p)

    def test_real_saved_positive_response_exact_production_acceptance(self):
        with patch("subprocess.Popen", side_effect=AssertionError("No worker allowed")), patch("socket.create_connection", side_effect=AssertionError("No API allowed")):
            result = helper.validate_visible(self.cases[0], self.messages[0], self.response_for(0), "test-request-sha")
        self.assertTrue(result["production_contract_passed"])
        self.assertTrue(result["citations_bound"])
        self.assertTrue(result["production_provenance_bound"])
        self.assertEqual(result["fits"], 0)

    def test_fabricated_citation_remains_rejected(self):
        from frankenml_llm import _extract_json
        obj = _extract_json(self.response_for(0))
        obj["candidates"][0]["evidence_claims"][0]["value"] = 123456789
        r = helper.validate_visible(self.cases[0], self.messages[0], json.dumps(obj), "test-request-sha")
        self.assertFalse(r["production_contract_passed"])
        self.assertTrue(any(x["reason"] == "ungrounded_evidence" for x in r["rejections"]))

    def test_actual_t008_lag_failure_rejected_before_worker(self):
        with patch("subprocess.Popen", side_effect=AssertionError("No worker allowed")):
            r = helper.validate_visible(self.cases[2], self.messages[2], self.response_for(2), "test-request-sha")
        self.assertFalse(r["production_contract_passed"])
        self.assertTrue(any(x["reason"] == "incompatible_recipe_semantics" for x in r["rejections"]))

    def test_bad_envelope_unchanged_guard(self):
        with self.assertRaises(ValueError):
            helper.validate_visible(self.cases[0], self.messages[0], '{"child":{}}', "test-request-sha")

    def test_frozen_message_mutation_rejected(self):
        altered = copy.deepcopy(self.messages[0])
        altered["payload"]["task"]["metric"] = "invented_metric"
        with self.assertRaises(ValueError):
            helper.validate_visible(self.cases[0], altered, self.response_for(0), "test-request-sha")

    def test_no_fast_failure_winner_and_no_missing_telemetry_winner(self):
        rows = [{"effort": e, "wall_seconds": 0.01, "comparison_eligible": False,
                 "production_contract_passed": False} for e in ("low", "medium") for _ in range(6)]
        self.assertIsNone(helper.summarize(rows)["fastest_all_case_eligible_arm"])
        for r in rows:
            r["production_contract_passed"] = True
        self.assertIsNone(helper.summarize(rows)["fastest_all_case_eligible_arm"])

    def test_routing_and_exact_model_required_and_total_wall_decides(self):
        rows = [{"effort": e, "wall_seconds": 10 if e == "low" else 5,
                 "transport_wall_seconds": 1 if e == "low" else 4,
                 "comparison_eligible": True, "production_contract_passed": True,
                 "response_provider": "fixed_provider", "model_route_verified": True}
                for e in ("low", "medium") for _ in range(6)]
        self.assertEqual(helper.summarize(rows)["fastest_all_case_eligible_arm"], "medium")
        rows[0]["response_provider"] = "different_provider"
        self.assertIsNone(helper.summarize(rows)["fastest_all_case_eligible_arm"])
        rows[0]["response_provider"] = "fixed_provider"
        rows[0]["model_route_verified"] = False
        self.assertIsNone(helper.summarize(rows)["fastest_all_case_eligible_arm"])

    def test_invalid_visible_token_math_is_unavailable(self):
        safe = helper.safe_response({"model": "unexpected-model", "usage": {"completion_tokens": 3,
            "completion_tokens_details": {"reasoning_tokens": 9}}})
        self.assertIsNone(safe["visible_tokens_derived"])
        self.assertFalse(safe["visible_token_derivation_valid"])
        self.assertFalse(safe["model_route_verified"])

    def test_transport_errors_are_twelve_single_attempts_no_retry_no_secrets(self):
        fake = self.bundle / "transport_fixture"
        fake.mkdir()
        entries = []
        for i in range(6):
            c, m = fake / f"case{i}.json", fake / f"messages{i}.json"
            case = {**self.cases[0], "id": f"case{i}"}
            c.write_text(json.dumps(case)); m.write_text(json.dumps(self.messages[0]))
            entries.append({"id": f"case{i}", "case": {"path": c.name}, "messages": {"path": m.name}})
        manifest = {"cases": entries, "schedule": helper.schedule([x["id"] for x in entries])}
        mf = fake / "manifest.json"; mf.write_text("{}")
        calls = []
        class FakeClient:
            def __init__(self, **kw):
                self.kw = kw
            async def __aenter__(self): return self
            async def __aexit__(self, *exc): return False
            async def post(self, *a, **kw):
                calls.append(1)
                raise TimeoutError("SECRET_API_KEY_SENTINEL")
        args = argparse.Namespace(manifest=str(mf), provider="provider/endpoint", api_key_env="TEST_KEY", output=str(fake / "out"), execute_paid_calls=True)
        with patch.object(helper, "verify_bundle", return_value=(fake, manifest)), patch.object(helper, "load_source"), patch.dict(os.environ, {"TEST_KEY": "SECRET_API_KEY_SENTINEL"}), patch("httpx.AsyncClient", FakeClient), contextlib.redirect_stdout(io.StringIO()):
            asyncio.run(helper.run(args))
            with self.assertRaises(FileExistsError):
                args.output = str(fake / "other-output")
                asyncio.run(helper.run(args))
        self.assertEqual(len(calls), 12)
        files = list((fake / "out").glob("*.receipt.json"))
        self.assertEqual(len(files), 12)
        for p in files:
            self.assertNotIn("SECRET_API_KEY_SENTINEL", p.read_text())
            self.assertEqual(json.loads(p.read_text())["request_attempts"], 1)

    def test_fatal_authentication_stops_after_one_call_and_preserves_partial(self):
        fake = self.bundle / "fatal_fixture"
        fake.mkdir()
        entries = []
        for i in range(6):
            c, m = fake / f"case{i}.json", fake / f"messages{i}.json"
            c.write_text(json.dumps({**self.cases[0], "id": f"case{i}"})); m.write_text(json.dumps(self.messages[0]))
            entries.append({"id": f"case{i}", "case": {"path": c.name}, "messages": {"path": m.name}})
        manifest = {"cases": entries, "schedule": helper.schedule([x["id"] for x in entries])}
        mf = fake / "manifest.json"; mf.write_text("{}")
        calls = []
        class Response:
            status_code = 401
            def raise_for_status(self): raise RuntimeError("SECRET_API_KEY_SENTINEL")
        class FakeClient:
            def __init__(self, **kw): pass
            async def __aenter__(self): return self
            async def __aexit__(self, *exc): return False
            async def post(self, *a, **kw):
                calls.append(1)
                return Response()
        args = argparse.Namespace(manifest=str(mf), provider="provider/endpoint", api_key_env="TEST_KEY", output=str(fake / "out"), execute_paid_calls=True)
        with patch.object(helper, "verify_bundle", return_value=(fake, manifest)), patch.object(helper, "load_source"), patch.dict(os.environ, {"TEST_KEY": "SECRET_API_KEY_SENTINEL"}), patch("httpx.AsyncClient", FakeClient), contextlib.redirect_stdout(io.StringIO()):
            asyncio.run(helper.run(args))
        self.assertEqual(len(calls), 1)
        summary = json.loads((fake / "out/summary.json").read_text())
        self.assertEqual(summary["status"], "STOPPED_FATAL_NO_RESUME")
        self.assertIsNone(summary["fastest_all_case_eligible_arm"])

if __name__ == "__main__":
    unittest.main(verbosity=2)
