"""Final-review receipts survive malformed provider JSON; no real API or fits."""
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_engine import Engine
from frankenml_llm import Planner, _response_schema


def review_reply():
    return {"summary": "The measured inner RMSE was 0.8; external quality remains unknown.",
            "reviewed_trial_ids": ["t1"], "reviewed_research_ids": [],
            "evidence_claims": [{"fact_id": "t1:score", "value": .8}]}


def provider_response(reply):
    return {"model": "mock-model", "choices": [{"message": {
                "role": "assistant", "content": json.dumps(reply)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 100, "total_tokens": 120}}


class FinalReviewSchemaTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.directory = Path(self.tmp.name)
        self.env = patch.dict(os.environ, {"OPENAI_API_KEY": "mock-key", "OPENAI_MODEL": "mock-model",
            "OPENAI_BASE_URL": "https://invalid.example/v1", "FRANKEN_LLM_MAX_CALLS": "2",
            "FRANKEN_LLM_MAX_TOKENS": "64000"}, clear=True)
        self.env.start()
        self.transport = patch.object(Planner, "_sdk_chat", new_callable=AsyncMock)
        self.sdk = self.transport.start()
        self.sleep = patch("frankenml_llm.time.sleep")
        self.sleep.start()
        self.record = {"trial_id": "t1", "status": "ok", "origin": "llm", "score": .8,
            "utility": -.8, "candidate": {"family": "lightgbm", "params": {}, "features": {}}}

    def tearDown(self):
        self.sleep.stop()
        self.transport.stop()
        self.env.stop()
        self.tmp.cleanup()

    def planner(self):
        planner = Planner({"task_type": "regression", "metric": "rmse"}, self.directory,
                          time.monotonic() + 300, enabled=True, loop="adaptive")
        # Exactly the held final call remains. Schema retries cannot exceed it.
        planner.calls = 1
        return planner

    def malformed_replies(self):
        for field in ("reviewed_trial_ids", "reviewed_research_ids"):
            for bad in ([{"trial_id": "t1"}], [["t1"]], [None], [1], [""]):
                value = review_reply()
                value[field] = bad
                yield f"{field}={bad!r}", value
        for bad in ({"trial_id": "t1", "field": "score"}, ["t1:score"], None, 1, ""):
            value = review_reply()
            value["evidence_claims"][0]["fact_id"] = bad
            yield f"fact_id={bad!r}", value
        for bad in ([None], [{"fact_id": "t1:score"}]):
            value = review_reply()
            value["evidence_claims"] = bad
            yield f"claims={bad!r}", value

    def test_malformed_ids_leave_a_final_receipt_instead_of_raising(self):
        for name, reply in self.malformed_replies():
            with self.subTest(name=name):
                planner = self.planner()
                self.sdk.return_value = provider_response(reply)
                before = self.sdk.await_count
                outcome = planner.review({}, [self.record], [self.record], 20.)
                self.assertEqual(outcome["status"], "unavailable_or_invalid")
                self.assertEqual(planner.final_review, outcome)
                self.assertTrue(planner.final_review_attempted)
                self.assertEqual(planner.schema_errors, 1)
                self.assertEqual(planner.calls, 2)
                self.assertEqual(self.sdk.await_count - before, 1)
                self.assertEqual(planner.review({}, [], [], 20.), outcome)
                events = [json.loads(line) for line in (self.directory / "llm_events.jsonl").read_text().splitlines()]
                self.assertEqual(events[-1]["event"], "final_review")
                self.assertEqual(events[-1]["status"], "unavailable_or_invalid")

    def test_malformed_semantics_reject_without_being_mistaken_for_schema_errors(self):
        for field in ("unknown_fact", "wrong_value", "unknown_trial"):
            with self.subTest(field=field):
                reply = review_reply()
                if field == "unknown_fact":
                    reply["evidence_claims"][0]["fact_id"] = "t1:unobserved"
                elif field == "wrong_value":
                    reply["evidence_claims"][0]["value"] = {"value": .8}
                else:
                    reply["reviewed_trial_ids"] = ["not_visible"]
                self.assertTrue(_response_schema("review", reply))
                planner = self.planner()
                self.sdk.return_value = provider_response(reply)
                outcome = planner.review({}, [self.record], [self.record], 20.)
                self.assertEqual(outcome["status"], "rejected_evidence")
                self.assertEqual(planner.schema_errors, 0)
                self.assertEqual(planner.final_review, outcome)

    def test_engine_persists_failure_receipt_and_can_continue_to_refit(self):
        reply = review_reply()
        reply["evidence_claims"][0]["fact_id"] = {"id": "t1:score"}
        self.sdk.return_value = provider_response(reply)
        engine = object.__new__(Engine)
        engine.config = SimpleNamespace(llm=True, llm_loop="adaptive")
        engine.planner = self.planner()
        engine.remaining, engine.reserve = lambda: 250., lambda: 80.
        engine.records, engine.research_results = [copy.deepcopy(self.record)], []
        engine.graph = SimpleNamespace(ranked=lambda: engine.records)
        engine.task = SimpleNamespace(profile={})
        engine.directory = self.directory
        engine.journal = SimpleNamespace(emit=Mock())
        engine._final_review()
        receipt = json.loads((self.directory / "llm_final_review.json").read_text())
        self.assertEqual(receipt["status"], "unavailable_or_invalid")
        self.assertEqual(engine.journal.emit.call_args.args[0], "llm_final_review")
        self.assertFalse(any(call.args[0] == "llm_review_failed" for call in engine.journal.emit.call_args_list))

    def test_valid_review_and_empty_fact_catalog_keep_supported_behavior(self):
        for rows, reply in (([self.record], review_reply()),
                            ([], {"summary": "No measured facts were supplied.", "evidence_claims": []})):
            with self.subTest(rows=len(rows)):
                planner = self.planner()
                self.sdk.return_value = provider_response(reply)
                outcome = planner.review({}, rows, rows, 20.)
                self.assertEqual(outcome["status"], "accepted")
                self.assertFalse(outcome["selection_changed"])
                wire = self.sdk.await_args.args[0]
                for key in ("max_tokens", "max_output_tokens", "max_completion_tokens"):
                    self.assertNotIn(key, wire)


if __name__ == "__main__":
    unittest.main()
