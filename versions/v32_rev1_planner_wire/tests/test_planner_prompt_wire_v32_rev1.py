"""Adversarial tests for the rendered planner wire, not catalogue values alone.

No network/model calls: a synthetic transport captures the actual SDK request.
The vocabulary object is explicitly input reference data, never a response
example. Every JSON example outside that reference must itself be executable.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
import frankenml_llm as llm
from frankenml_context import resolve_recipe_override
from frankenml_llm_vocabulary import planner_response_examples
from frankenml_skills import validate_research_action
from test_planner_contract_v32 import records
from test_llm_recovery_and_recipes import response


def response_examples(text):
    """Read whole rendered JSON examples; never rescue inner objects."""
    decoder = json.JSONDecoder()
    # The parameter vocabulary is a single reference object, not an example of
    # planner output. Exclude exactly that object, not arbitrary failed shapes.
    marker = "Exact executor vocabulary"
    if marker in text:
        start = text.index("\n", text.index(marker)) + 1
        while start < len(text) and text[start].isspace():
            start += 1
        value, length = decoder.raw_decode(text[start:])
        if not isinstance(value, dict) or "schema_version" not in value:
            raise AssertionError("Executor vocabulary must remain explicit input reference")
        text = text[:start] + "[executor reference omitted]".replace("[", "(").replace("]", ")") + text[start+length:]
    found, position = [], 0
    while True:
        match = re.search(r"[\[{]", text[position:])
        if not match:
            break
        start = position + match.start()
        try:
            value, length = decoder.raw_decode(text[start:])
        except json.JSONDecodeError as exc:
            raise AssertionError("Malformed JSON example in rendered instruction: " + text[start:start+180]) from exc
        found.append(value)
        position = start + length
    return found


class PlannerPromptWireTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(); self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        env = patch.dict(os.environ, {"OPENAI_API_KEY": "synthetic-key", "OPENAI_MODEL": "synthetic",
            "OPENAI_BASE_URL": "https://example.invalid/v1", "FRANKEN_LLM_TOOLKIT": "1"}, clear=True)
        env.start(); self.addCleanup(env.stop)
        self.now = 100.
        clock = patch.object(llm.time, "monotonic", side_effect=lambda: self.now)
        clock.start(); self.addCleanup(clock.stop)

    def planner(self, task_type="regression", *, toolkit=True, contract=True, loop="adaptive"):
        task = {"task_type": task_type, "metric": "macro_f1" if task_type == "classification" else "rmse"}
        if contract:
            task["research_contract"] = "verified_evidence_v1"
        instance = llm.Planner(task, self.path/task_type, 3000., loop=loop)
        instance.toolkit_enabled = toolkit
        return instance

    def assert_response(self, value, task_type=None):
        self.assertTrue(llm._response_schema("planner", value), value)
        candidates, actions = llm.validate_planner_envelope(value)
        if task_type in {"classification", "regression"}:
            for candidate in candidates:
                self.assertIsNotNone(llm.sanitize_candidate(resolve_recipe_override(candidate, records())))
            for action in actions:
                self.assertEqual(validate_research_action(action, records(), task_type=task_type)["tool"], action["tool"])

    def test_every_rendered_system_json_example_is_a_complete_executable_response(self):
        for task_type in ("classification", "regression", "ranking", "clustering", "anomaly_detection"):
            for toolkit in (False, True):
                with self.subTest(task_type=task_type, toolkit=toolkit):
                    planner = self.planner(task_type, toolkit=toolkit)
                    system = planner._system("planner")
                    examples = response_examples(system)
                    expected = planner_response_examples(task_type, toolkit_enabled=toolkit)
                    self.assertGreaterEqual(len(examples), len(expected))
                    for example in examples:
                        self.assert_response(example, task_type)
                    for example in expected.values():
                        self.assertIn(example, examples)
                    self.assertNotIn(expected, examples, "A labelled catalogue is not a response envelope")

    def test_payload_request_instructions_contain_no_invalid_shortcut_schema(self):
        for loop in ("adaptive", "legacy"):
            with self.subTest(loop=loop):
                planner = self.planner(loop=loop)
                steps = planner._propose_steps({}, records(), records()[:1], 300.)
                chat = next(steps)
                payload = json.loads(chat.payload_json)
                for key in ("request", "role_request"):
                    text = payload.get(key, "")
                    if isinstance(text, str):
                        for example in response_examples(text):
                            self.assert_response(example, "regression")
                steps.close()

    def test_rendered_example_scanner_would_reject_the_original_labelled_catalogue(self):
        old = json.dumps(planner_response_examples("regression"))
        examples = response_examples("Response examples: " + old)
        self.assertEqual(len(examples), 1)
        self.assertFalse(llm._response_schema("planner", examples[0]))
        with self.assertRaises(ValueError):
            llm.validate_planner_envelope(examples[0])
        with self.assertRaisesRegex(AssertionError, "Malformed JSON"):
            response_examples('Return {"candidates":[...]}')

    def test_no_labelled_wrapper_array_or_extra_key_is_silently_accepted(self):
        catalogue = planner_response_examples("regression")
        cases = [catalogue, [catalogue["child"]], {"candidates": [], "child": catalogue["child"]},
                 {"research_actions": [], "propose_blend": catalogue["propose_blend"]}]
        cases += [{label: example} for label, example in catalogue.items()]
        for value in cases:
            with self.subTest(value=value):
                self.assertFalse(llm._response_schema("planner", value))
                with self.assertRaises(ValueError):
                    llm.validate_planner_envelope(value)

    def test_actual_schema_retry_has_one_minimal_relevant_envelope(self):
        planner = self.planner()
        child = planner_response_examples("regression")["child"]
        bodies = []
        async def capture(body, timeout):
            bodies.append(copy.deepcopy(body)); self.now += 1.
            return response(json.dumps({"child": child} if len(bodies) == 1 else child))
        with patch.object(planner, "_sdk_chat", AsyncMock(side_effect=capture)) as transport:
            actual = planner._chat("planner", {"synthetic_evidence": True}, remaining_seconds=100.)
        self.assertEqual(actual, child)
        self.assertEqual(transport.await_count, 2)
        user = lambda body: next(row["content"] for row in body["messages"] if row["role"] == "user")
        first, second = user(bodies[0]), user(bodies[1])
        self.assertTrue(second.startswith(first))
        hint = second[len(first):]
        self.assertLess(len(hint), 1600, "Retry must not append the full catalogue")
        examples = response_examples(hint)
        self.assertEqual(len(examples), 1, hint)
        self.assert_response(examples[0], "regression")
        self.assertIn("candidates", examples[0])
        self.assertNotIn("propose_stack", hint)
        self.assertNotIn("propose_family_transfer", hint)
        self.assertNotIn("Response examples:", hint)
        self.assertEqual(planner.schema_errors, 1)

    def test_tool_retry_preserves_requested_tool_shape_without_other_examples(self):
        planner = self.planner()
        tool = planner_response_examples("regression")["inspect_ensemble"]
        bodies = []
        async def capture(body, timeout):
            bodies.append(copy.deepcopy(body)); self.now += 1.
            return response(json.dumps({"inspect_ensemble": tool} if len(bodies) == 1 else tool))
        with patch.object(planner, "_sdk_chat", AsyncMock(side_effect=capture)):
            actual = planner._chat("planner", {"synthetic_evidence": True}, remaining_seconds=100.)
        self.assertEqual(actual, tool)
        self.assertEqual(len(bodies), 2)
        first = next(row["content"] for row in bodies[0]["messages"] if row["role"] == "user")
        second = next(row["content"] for row in bodies[1]["messages"] if row["role"] == "user")
        self.assertTrue(second.startswith(first))
        hint = second[len(first):]
        examples = response_examples(hint)
        self.assertEqual(len(examples), 1)
        self.assertEqual(examples[0], tool)
        self.assertLess(len(hint), 1600)
        self.assertNotIn("propose_stack", hint)
        self.assertNotIn("propose_family_transfer", hint)
        self.assertNotIn("standalone", hint)

    def test_repeated_wrappers_fail_closed_without_candidate_or_tool_execution(self):
        planner = self.planner()
        wrapper = {"child": planner_response_examples("regression")["child"]}
        with patch.object(planner, "_sdk_chat", AsyncMock(return_value=response(json.dumps(wrapper)))) as transport:
            accepted = planner.propose({}, records(), records()[:1], 180.)
        self.assertEqual(accepted, [])
        self.assertEqual(planner.pending_research_actions, [])
        self.assertEqual(planner.successful_calls, 0)
        self.assertEqual(planner.schema_errors, 3)
        self.assertEqual(transport.await_count, 3)


if __name__ == "__main__": unittest.main()
