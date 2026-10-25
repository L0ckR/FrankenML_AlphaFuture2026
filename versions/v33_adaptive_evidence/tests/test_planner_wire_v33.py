"""Production transport contract, not an independently stricter replay parser."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
import frankenml_llm as llm
from test_planner_contract_v32 import records
from test_request_policy_v30 import response


class ProductionWireTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        env = patch.dict(os.environ, {"OPENAI_API_KEY": "synthetic-only",
            "OPENAI_MODEL": "synthetic", "OPENAI_BASE_URL": "https://example.invalid/v1",
            "FRANKEN_LLM_TOOLKIT": "1"}, clear=True)
        env.start(); self.addCleanup(env.stop)
        self.planner = llm.Planner({"task_type": "regression", "metric": "rmse",
            "research_contract": "verified_evidence_v1"}, self.directory,
            time.monotonic() + 600, loop="adaptive")

    def test_valid_whole_documents_preserve_values(self):
        data = {"candidates": [], "research_actions": []}
        bare = json.dumps(data)
        for raw in (bare, "  " + bare + "\n", "```json\n"+bare+"\n```",
                    "```\r\n"+bare+"\r\n```"):
            self.assertEqual(llm._extract_json(raw), data)

    def test_production_rejects_partial_documents_and_ambiguous_values(self):
        body = '{"candidates":[]}'
        bad = (body + "}", body + body, "Here is JSON: " + body, body + " done",
               "<think>reason</think>" + body, "```json\n" + body,
               "```json\n" + body + "\n```\nDone", '{"candidates":[],"candidates":[]}',
               '{"candidates":[{"params":{"alpha":1,"alpha":2}}]}',
               '{"candidates":[{"params":{"alpha":NaN}}]}',
               '{"candidates":[{"params":{"alpha":Infinity}}]}',
               '{"candidates":[{"params":{"alpha":1e999}}]}')
        for raw in bad:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                llm._extract_json(raw)

    def test_actual_chat_repairs_whole_response_and_keeps_both_receipts(self):
        bodies = []
        async def sdk(body, timeout):
            bodies.append(copy.deepcopy(body))
            return response('{"candidates":[]}}' if len(bodies) == 1 else '{"candidates":[]}')
        with patch.object(self.planner, "_sdk_chat", AsyncMock(side_effect=sdk)):
            parsed = self.planner._chat("planner", {"observed_facts": []}, remaining_seconds=60)
        self.assertEqual(parsed, {"candidates": []})
        self.assertEqual(len(bodies), 2)
        self.assertIn("Invalid complete JSON at line", bodies[1]["messages"][-1]["content"])
        self.assertEqual(self.planner.json_decode_errors, 1)
        self.assertEqual(self.planner.successful_calls, 1)
        self.assertEqual(self.planner.schema_errors, 0)
        events = [json.loads(x) for x in (self.directory/"llm_events.jsonl").read_text().splitlines()]
        errors = [x for x in events if x.get("event") == "response" and x.get("status") == "error"]
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["response_excerpt"], '{"candidates":[]}}')
        self.assertEqual(self.planner.summary()["json_decode_errors"], 1)

    def test_batch_overflow_is_explicit_untrained_feedback_with_fresh_identity(self):
        sent = []
        async def sdk(body, timeout):
            payload = json.loads(body["messages"][-1]["content"])
            sent.append(payload)
            claim = next(f for f in payload["observed_facts"] if f["fact_id"] == "observed_trial:score")
            children = [{"parent_id": "observed_trial", "overrides": {"params": {"num_leaves": n}},
                "hypothesis": "Test a changed capacity using measured feedback.",
                "evidence_claims": [{"fact_id": claim["fact_id"], "value": claim["value"]}]}
                for n in (17, 19, 23)]
            return response(json.dumps({"candidates": children}))
        with patch.object(self.planner, "_sdk_chat", AsyncMock(side_effect=sdk)):
            accepted = self.planner.propose({}, records(), records()[:1], 60,
                                           context={"max_new_candidates": 1})
        self.assertEqual(len(accepted), 1)
        rejected = self.planner._recent_proposal_rejections
        self.assertEqual(len(rejected), 2)
        self.assertEqual({x["reason"] for x in rejected}, {"planner_batch_budget"})
        self.assertEqual(self.planner.candidate_rejections_by_reason["planner_batch_budget"], 2)
        self.assertTrue(all(x.get("proposal_call") == 1 for x in rejected))
        self.assertTrue(all(x.get("request_sha256") for x in rejected))
        self.assertTrue(all("not queued or trained" in x.get("error", "") for x in rejected))
        next_payload = self.planner._compact_payload({}, records(), records()[:1], 60, {})
        self.assertEqual(len(next_payload["recent_proposal_rejections"]), 2)

    def test_packing_restores_every_column_within_actual_wire_cap(self):
        from test_context_v18 import trial, inspected
        columns = [f"measurement_{i}" for i in range(120)]
        profile = {"columns": columns, "dtypes": dict.fromkeys(columns, "float64"),
            "dictionary": [{"column": c, "description": "Description " * 40} for c in columns]}
        history = [trial(i) for i in range(8)]
        before = copy.deepcopy((profile, history))
        with patch.dict(os.environ, {"FRANKEN_LLM_CONTEXT_CHARS": "18000"}):
            packed = self.planner._compact_payload(profile, history, history[-2:], 60,
                {"research_results": [inspected(history[2])]})
            self.assertLessEqual(len(json.dumps(packed, ensure_ascii=False, separators=(",", ":"))), 18000)
            self.assertEqual([r["name"] for r in packed["profile"]["schema"]], columns)
        self.assertEqual((profile, history), before)

    def test_impossible_mandatory_context_fails_locally_without_provider_attempt(self):
        schema = [{"name": f"column_{i}_" + "x" * 100, "dtype": "float64"} for i in range(120)]
        with patch.dict(os.environ, {"FRANKEN_LLM_CONTEXT_CHARS": "8000"}), \
                patch.object(self.planner, "_sdk_chat", AsyncMock()) as sdk:
            with self.assertRaisesRegex(ValueError, "Exact mandatory context"):
                self.planner._bound_context_payload({"profile": {"schema": schema}}, "planner")
        sdk.assert_not_called()
        self.assertEqual(self.planner.calls, 0)
        self.assertEqual(self.planner._last_call_failures[-1]["category"], "context_budget")
        events = [json.loads(x) for x in (self.directory / "llm_events.jsonl").read_text().splitlines()]
        self.assertIs(events[-1]["api_called"], False)

    def test_soft_working_set_does_not_disable_wide_schema_with_available_context(self):
        schema = [{"name": f"column_{i}_" + "x" * 45, "dtype": "float64"} for i in range(800)]
        payload = {"profile": {"schema": schema}, "evidence": records()}
        packed = self.planner._bound_context_payload(payload, "planner")
        content = json.dumps(packed, ensure_ascii=False, separators=(",", ":"))
        self.assertGreater(len(content), llm.PAYLOAD_CHARACTERS["planner"])
        self.assertEqual(packed["profile"]["schema"], schema)
        self.assertTrue(packed["observed_facts"])
        self.assertTrue(llm.ContextBudget.from_env().assess(self.planner._system("planner"), content)["fits"])

    def test_delivered_request_summary_retains_complete_secondary_fact_binding(self):
        from test_secondary_v33_provenance import fixture
        from frankenml_context import compact_tool_result
        from frankenml_evidence_memory import verify_secondary_history_fact
        raw, physical = fixture()
        view = compact_tool_result(raw, maximum=12000)
        payload = {"research_results": [view]}
        payload["observed_facts"] = llm.make_observed_facts(payload)
        bodies = []
        async def sdk(body, timeout):
            bodies.append(copy.deepcopy(body))
            return response('{"candidates":[]}')
        with patch.object(self.planner, "_sdk_chat", AsyncMock(side_effect=sdk)):
            self.assertEqual(self.planner._chat("planner", payload, remaining_seconds=60), {"candidates": []})
        delivered = json.loads(bodies[0]["messages"][-1]["content"])
        events = [json.loads(x) for x in (self.directory / "llm_events.jsonl").read_text().splitlines()]
        logged = next(x["evidence_summary"] for x in events if x["event"] == "request")
        result = logged["research_result_evidence"][0]
        for key in ("source_result_sha256", "temporal_history_folds"):
            self.assertEqual(result[key], delivered["research_results"][0][key])
        facts = [f for f in logged["observed_facts"] if ":secondary." in f["fact_id"]]
        self.assertTrue(facts)
        for fact in facts:
            self.assertTrue(verify_secondary_history_fact(fact, result, raw, physical,
                {raw["trial_id"]})["passed"])


if __name__ == "__main__":
    unittest.main()
