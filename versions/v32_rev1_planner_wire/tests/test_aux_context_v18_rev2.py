"""Actual auxiliary request bodies obey the context cap without recipe truncation."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_llm import Planner, compact_experiment
from frankenml_research import make_observed_facts


def response(value):
    return {"model": "mock-model", "choices": [{"message": {
        "role": "assistant", "content": json.dumps(value)}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 50, "completion_tokens": 100, "total_tokens": 150}}


class AuxiliaryContextTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {"OPENAI_API_KEY": "mock-key", "OPENAI_MODEL": "mock-model",
            "OPENAI_BASE_URL": "https://invalid.example/v1", "FRANKEN_LLM_MAX_CALLS": "12",
            "FRANKEN_LLM_MAX_TOKENS": "64000", "FRANKEN_LLM_CONTEXT_CHARS": "8000"}, clear=True)
        self.env.start()
        self.transport = patch.object(Planner, "_sdk_chat", new_callable=AsyncMock)
        self.sdk = self.transport.start()
        self.planner = Planner({"task_type": "regression", "metric": "rmse", "research_contract": "verified_evidence_v1"},
            Path(self.tmp.name), time.monotonic() + 300, enabled=True, loop="adaptive")

    def tearDown(self):
        self.transport.stop()
        self.env.stop()
        self.tmp.cleanup()

    def parent(self, columns):
        return {"trial_id": "parent", "status": "ok", "origin": "builtin", "score": .8, "utility": -.8,
            "candidate": {"family": "lightgbm", "params": {"num_leaves": 31},
                "features": {"selected_columns": [f"field_{i:04d}" for i in range(columns)]},
                "max_class_weight": 17., "target_transform": "none"}}

    def assert_wire(self, call):
        wire = call.args[0]
        content = wire["messages"][-1]["content"]
        self.assertLessEqual(len(content), 8000)
        for key in ("max_tokens", "max_output_tokens", "max_completion_tokens"):
            self.assertNotIn(key, wire)
        payload = json.loads(content)
        facts = make_observed_facts(payload)
        self.assertEqual(payload["observed_facts"], facts[:len(payload["observed_facts"])])
        return payload

    def test_hypothesis_wire_retains_exact_parent_or_explicit_whole_recipe_omission(self):
        for columns in (45, 1000):
            with self.subTest(columns=columns):
                parent = self.parent(columns)
                self.sdk.return_value = response({"feature_request": "Square field_0000", "hypothesis": "Check curvature",
                    "evidence_claims": [{"fact_id": "parent:score", "value": .8}]})
                proposal = self.planner.propose_code({"columns": ["field_0000"]}, parent, 30.)
                payload = self.assert_wire(self.sdk.await_args)
                visible = payload["measured_parent"]
                expected = compact_experiment(parent)["candidate"]
                if columns == 45:
                    self.assertTrue(visible["recipe_complete"])
                    self.assertEqual(visible["candidate"], expected)
                else:
                    self.assertFalse(visible["recipe_complete"])
                    self.assertIsNone(visible["candidate"])
                    expected_hash = hashlib.sha256(json.dumps(expected, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()
                    self.assertEqual(visible["recipe_missing"]["sha256"], expected_hash)
                self.assertEqual(proposal["features"], parent["candidate"]["features"])
                self.assertEqual(proposal["max_class_weight"], 17.)
                self.assertTrue(proposal["evidence_audit"]["passed"])

    def test_coder_keeps_exact_request_and_local_recipe_when_context_omits_settings(self):
        candidate = self.parent(1000)["candidate"]
        candidate["feature_request"] = "Square field_0000. " + "Keep the original columns. " * 35
        original = copy.deepcopy(candidate)
        self.sdk.return_value = response({"feature_code": "def transform(X):\n    X = X.copy()\n    X['square'] = X['field_0000'] ** 2\n    return X\n"})
        result = self.planner.code_features(candidate, {"columns": ["field_0000"]}, 30.)
        payload = self.assert_wire(self.sdk.await_args)
        self.assertEqual(payload["feature_request"], original["feature_request"])
        self.assertIsNone(payload["candidate"])
        self.assertIn("recipe_missing", payload)
        self.assertEqual(result["features"], original["features"])
        self.assertEqual(candidate, original)
        self.assertIn("feature_code", result)

    def test_rejected_code_is_exact_in_repair_request_or_declines_before_http(self):
        for length in (4500, 9000):
            with self.subTest(length=length):
                candidate = self.parent(2)["candidate"]
                candidate["feature_request"] = "Return unchanged rows"
                invalid = "import os\n#" + "x" * length + "\ndef transform(X):\n    return X\n"
                self.sdk.reset_mock()
                self.sdk.side_effect = [response({"feature_code": invalid}),
                                        response({"feature_code": "def transform(X):\n    return X.copy()\n"})]
                result = self.planner.code_features(candidate, {"columns": ["field_0000"]}, 30.)
                for call in self.sdk.await_args_list:
                    self.assert_wire(call)
                if length == 4500:
                    self.assertEqual(self.sdk.await_count, 2)
                    payload = self.assert_wire(self.sdk.await_args_list[1])
                    self.assertEqual(payload["rejected_code"], invalid)
                    self.assertIn("feature_code", result)
                else:
                    self.assertEqual(self.sdk.await_count, 1)
                    self.assertEqual(result["generation_failure"]["category"], "context_budget")
                    self.assertNotIn("feature_code", result)

    def test_complete_candidate_repair_never_sends_a_truncated_recipe(self):
        for columns in (2, 1000):
            with self.subTest(columns=columns):
                candidate = self.parent(columns)["candidate"]
                candidate["feature_code"] = "def transform(X):\n    return X.copy()\n"
                self.sdk.reset_mock()
                failed = {"trial_id": f"failed_{columns}", "status": "error", "candidate": candidate,
                          "error": "Synthetic error", "failure": {"category": "execution"}}
                claims = [{"fact_id": f"failed_{columns}:status", "value": "error"}]
                self.sdk.return_value = response({**candidate, "evidence_claims": claims})
                result = self.planner.repair(candidate, "Synthetic error", {}, 30., failure_record=failed)
                if columns == 2:
                    payload = self.assert_wire(self.sdk.await_args)
                    self.assertEqual(payload["candidate"], candidate)
                    self.assertEqual(payload["latest_execution_failure"]["trial_id"], failed["trial_id"])
                    self.assertIn(claims[0], [{"fact_id": r["fact_id"], "value": r["value"]}
                                             for r in payload["observed_facts"]])
                    self.assertIsNotNone(result)
                    self.assertTrue(result["evidence_audit"]["passed"])
                else:
                    self.assertEqual(self.sdk.await_count, 0)
                    self.assertIsNone(result)
                    self.assertEqual(self.planner._last_call_failures[0]["category"], "context_budget")


if __name__ == "__main__":
    unittest.main()
