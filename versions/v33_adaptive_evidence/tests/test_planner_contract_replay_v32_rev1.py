"""Independent narrow presentation replay tests; no provider calls or fits."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import frankenml_llm as llm

spec = importlib.util.spec_from_file_location("_independent_planner_contract_rev2", ROOT / "scripts/verify_live_planner_contract_rev2.py")
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


class StrictPresentationReplayTests(unittest.TestCase):
    def test_bare_and_complete_json_fences_match_the_production_contract(self):
        value = {"candidates": []}
        bare = json.dumps(value)
        for text, presentation in ((bare, "bare_json"), (" \n"+bare+"\n ", "bare_json"),
                ("```json\n"+bare+"\n```", "single_json_fence"),
                ("```\n"+bare+"\n```", "single_json_fence"),
                (" \n```json\r\n"+bare+"\r\n```\n ", "single_json_fence")):
            with self.subTest(text=text):
                self.assertEqual(helper.parse_strict_response(text, llm), (value, presentation))
                self.assertEqual(llm._extract_json(text), value)

    def test_prose_prefix_suffix_think_tags_and_multiple_documents_are_not_rescued(self):
        body = '{"candidates":[]}'
        bad = ["Here is the answer: "+body, body+" done", body+body,
            "<think>reason</think>"+body, "```json\n"+body+"\n```\nDone",
            "Preface\n```json\n"+body+"\n```", "```json\n"+body+"\n```\n```json\n"+body+"\n```"]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(ValueError):
                helper.parse_strict_response(text, llm)

    def test_incomplete_or_other_language_fences_and_malformed_json_fail(self):
        body = '{"candidates":[]}'
        for text in ("```json\n"+body, body+"\n```", "```JSON\n"+body+"\n```",
                "```python\n"+body+"\n```", "```json "+body+"```", '{"candidates":[...]}',
                '{"candidates":[{"parent_id":"x"}', '```json\n{"candidates":[]} trailing\n```', None):
            with self.subTest(text=text), self.assertRaises(ValueError):
                helper.parse_strict_response(text, llm)

    def test_duplicate_keys_and_nonfinite_constants_fail_in_any_object(self):
        for text in ('{"candidates":[],"candidates":[]}',
                '{"candidates":[{"params":{"alpha":1,"alpha":2}}]}',
                '{"candidates":[{"params":{"alpha":NaN}}]}',
                '{"candidates":[{"params":{"alpha":Infinity}}]}',
                '{"candidates":[{"params":{"alpha":-Infinity}}]}',
                '{"candidates":[{"params":{"alpha":1e999}}]}',
                '{"candidates":[{"params":{"alpha":-1e999}}]}'):
            for wrapped in (text, "```json\n"+text+"\n```"):
                with self.subTest(text=wrapped), self.assertRaises(ValueError):
                    helper.parse_strict_response(wrapped, llm)

    def test_arrays_nested_label_wrappers_and_extra_root_keys_stay_rejected(self):
        for value in ([{"candidates": []}], {"child": {"candidates": []}},
                {"propose_blend": {"research_actions": []}},
                {"candidates": [], "child": {"candidates": []}}, {"analysis": "done"}):
            for text in (json.dumps(value), "```json\n"+json.dumps(value)+"\n```"):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    helper.parse_strict_response(text, llm)

    def test_production_parser_disagreement_is_not_authorized_by_strict_shape(self):
        differing = SimpleNamespace(_extract_json=lambda text: {"research_actions": []},
            validate_planner_envelope=llm.validate_planner_envelope)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            helper.parse_strict_response('{"candidates":[]}', differing)

    def test_failed_dry_run_is_failure_and_prepared_output_is_not_live_success(self):
        prepared = [{"case": case, "status": "prepared_only", "passed": None} for case in helper.CASES]
        self.assertTrue(helper.overall_status(prepared, False))
        self.assertFalse(helper.overall_status(prepared, True))
        failed = prepared[:2]+[{"case": "inspect_ensemble", "status": "error", "passed": False}]
        self.assertFalse(helper.overall_status(failed, False))
        self.assertFalse(helper.overall_status(prepared[:2], False))
        self.assertFalse(helper.overall_status([], False))
        complete = [{"case": case, "status": "completed", "passed": True} for case in helper.CASES]
        self.assertTrue(helper.overall_status(complete, True))
        complete[-1]["passed"] = False
        self.assertFalse(helper.overall_status(complete, True))


if __name__ == "__main__": unittest.main()
