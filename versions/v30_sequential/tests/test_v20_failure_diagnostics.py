"""Operational diagnostics must locate failures without revealing credentials."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_engine import Engine
from frankenml_llm import Planner


class FailureDiagnosticsTests(unittest.TestCase):
    def engine(self, planner):
        engine = Engine.__new__(Engine)
        engine.planner = planner
        return engine

    def test_redacts_before_size_bound_and_records_origin(self):
        planner = Planner.__new__(Planner)
        planner._key = "oc_sk_" + "private_example_credential" * 3
        engine = self.engine(planner)
        try:
            raise ValueError("x" * 1980 + planner._key + " Bearer secret-example")
        except ValueError as exc:
            result = engine._llm_failure_fields(exc, "planning")
        wire = json.dumps(result)
        self.assertEqual(result["error"], "ValueError")
        self.assertEqual(result["stage"], "planning")
        self.assertLessEqual(len(result["message"]), 2000)
        self.assertIn("[REDACTED]", result["message"])
        self.assertNotIn("oc_sk_", wire)
        self.assertNotIn("secret-example", wire)
        self.assertEqual(result["frames"][-1]["function"],
                         "test_redacts_before_size_bound_and_records_origin")
        self.assertEqual(set(result["frames"][-1]), {"file", "function", "line"})
        self.assertEqual(result["frames"][-1]["file"], Path(__file__).name)

    def test_without_redactor_message_is_omitted(self):
        result = self.engine(SimpleNamespace())._llm_failure_fields(
            RuntimeError("unknown credential"), "final_review")
        self.assertNotIn("message", result)
        self.assertNotIn("unknown credential", json.dumps(result))

    def test_redactor_failure_cannot_mask_original_failure(self):
        def broken(value):
            raise RuntimeError("redactor unavailable")
        result = self.engine(SimpleNamespace(_redact=broken))._llm_failure_fields(
            ValueError("original"), "code_hypothesis")
        self.assertEqual(result["error"], "ValueError")
        self.assertNotIn("message", result)

    def test_deep_trace_has_no_locals_or_source_and_is_bounded(self):
        def recurse(depth):
            sensitive_local = "must not appear in diagnostics"
            if depth:
                return recurse(depth - 1)
            raise RuntimeError("capacity exceeded")
        try:
            recurse(20)
        except RuntimeError as exc:
            result = self.engine(SimpleNamespace())._llm_failure_fields(exc, "planning")
        self.assertEqual(len(result["frames"]), 8)
        self.assertNotIn("sensitive_local", json.dumps(result))
        self.assertNotIn("must not appear", json.dumps(result))


if __name__ == "__main__":
    unittest.main()
