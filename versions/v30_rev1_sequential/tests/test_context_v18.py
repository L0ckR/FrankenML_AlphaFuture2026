"""Fresh synthetic pressure/recipe tests; no benchmark data or provider access."""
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
from frankenml_candidates import effective_config, effective_diff
from frankenml_context import measured_recipe, resolve_recipe_override
from frankenml_llm import Planner, compact_experiment, compact_research_result, measured_parent_comparisons
from frankenml_research import make_observed_facts


def trial(number=0, columns=12):
    candidate = {"family": "lightgbm", "params": {"num_leaves": 31, "n_estimators": 800},
                 "features": {"selected_columns": [f"field_{i:03d}" for i in range(columns)]},
                 "target_transform": "none", "class_weight_power": .3, "max_class_weight": 12.}
    if number:
        candidate["parent_id"] = f"t{number-1}"
    record = {"trial_id": f"t{number}", "status": "ok", "origin": "llm", "score": .6 + number * .001,
              "utility": .6 + number * .001, "candidate": candidate,
              "effective_config": effective_config(candidate, task_type="classification", metric="macro_f1"),
              "diagnostics": {"metric": "macro_f1", "scope": "inner_validation_only", "score": .6,
                  "per_class": [{"class_index": i, "support": 15 + i * 10, "precision": .1 + i * .1,
                                 "recall": .3, "f1": .15 + i * .1} for i in range(9)],
                  "largest_confusions": [{"true_class_index": 0, "predicted_class_index": 1, "count": 11}],
                  "feature_error_slices": {"available": True, "baseline_loss": .5,
                      "slices": [{"feature": "field_003", "kind": "numeric", "slice": "[2, +inf)",
                                  "count": 52, "mean_loss": 1.7, "loss_ratio": 3.4}]}}}
    return record


def inspected(record, number=0):
    return {"trial_id": f"research_{number:03d}", "tool": "inspect_trial", "status": "ok",
            "action": {"tool": "inspect_trial", "trial_id": record["trial_id"]},
            "retrieved_trial_id": record["trial_id"], "score": record["score"],
            "experiment": compact_experiment(record)}


class ContextV18Tests(unittest.TestCase):
    def test_inspection_keeps_exact_normalized_recipe_and_rare_class_diagnosis(self):
        for index in range(3):
            row = trial(index)
            original = copy.deepcopy(row)
            result = compact_research_result(inspected(row, index))
            self.assertLessEqual(len(json.dumps(result, ensure_ascii=False, default=str)), 3200)
            got = result["experiment"]
            self.assertTrue(got["recipe_complete"])
            self.assertEqual(got["candidate"], measured_recipe(row))
            self.assertEqual(got["diagnostics"]["weakest_classes"][0]["support"], 15)
            self.assertEqual(got["diagnostics"]["weakest_classes"][0]["precision"], .1)
            self.assertEqual(got["diagnostics"]["largest_confusions"][0]["count"], 11)
            self.assertEqual(row, original)

    def test_large_recipe_is_explicitly_missing_and_can_be_recovered_exactly(self):
        row = trial(columns=1000)
        result = compact_research_result(inspected(row))
        experiment = result["experiment"]
        self.assertLessEqual(len(json.dumps(result)), 3200)
        self.assertFalse(experiment["recipe_complete"])
        self.assertIsNone(experiment["candidate"])
        override = experiment["recipe_missing"]["use_exact_parent_override"]
        recovered = resolve_recipe_override(override, [row])
        self.assertEqual(recovered["features"], row["candidate"]["features"])
        self.assertEqual(recovered["params"], row["candidate"]["params"])
        self.assertEqual(experiment["diagnostics"]["weakest_classes"][0]["f1"], .15)

    def test_override_preserves_parent_and_distinguishes_null_from_delete(self):
        row = trial(columns=70)
        row["candidate"]["features"]["temporal_history"] = {"time_column": "time", "keys": [["entity", "group"]], "smoothing": 5}
        row["candidate"]["feature_code"] = "def transform(X):\n    return X.copy()\n"
        proposal = {"parent_id": "t0", "overrides": {"params": {"max_depth": None},
            "features": {"temporal_history": {"smoothing": 10}}, "feature_code": {"$delete": True}},
            "hypothesis": "Check a longer history", "evidence_claims": [{"fact_id": "t0:score", "value": .6}]}
        before = copy.deepcopy((row, proposal))
        result = resolve_recipe_override(proposal, [row])
        self.assertEqual((row, proposal), before)
        self.assertIsNone(result["params"]["max_depth"])
        self.assertEqual(result["params"]["num_leaves"], 31)
        self.assertEqual(result["features"]["temporal_history"], {"time_column": "time", "keys": [["entity", "group"]], "smoothing": 10})
        self.assertEqual(result["features"]["selected_columns"], row["candidate"]["features"]["selected_columns"])
        self.assertNotIn("feature_code", result)
        self.assertEqual(result["evidence_claims"], proposal["evidence_claims"])
        result["features"]["selected_columns"].append("new")
        self.assertEqual((row, proposal), before)

    def test_actual_planner_override_preserves_full_columns_weights_and_generated_code(self):
        row = trial(columns=1000)
        row["candidate"]["feature_code"] = "def transform(X):\n    return X.copy()\n"
        proposal = {"parent_id": "t0", "overrides": {"params": {"num_leaves": 63}},
                    "hypothesis": "Change only tree capacity", "evidence_claims": [{"fact_id": "t0:score", "value": .6}]}
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            planner = Planner({"task_type": "classification", "metric": "macro_f1", "research_contract": "verified_evidence_v1"},
                              Path(directory), time.monotonic() + 60, enabled=False, loop="adaptive")
            with patch.object(planner, "_chat", return_value={"candidates": [proposal]}):
                result = planner.propose({}, [row], [row], 30.)
        self.assertEqual(len(result), 1)
        got = result[0]
        self.assertEqual(got["features"], row["candidate"]["features"])
        self.assertEqual(len(got["features"]["selected_columns"]), 1000)
        self.assertEqual(got["max_class_weight"], 12.)
        self.assertEqual(got["feature_code"], row["candidate"]["feature_code"])
        self.assertEqual(got["params"]["num_leaves"], 63)
        self.assertTrue(got["evidence_audit"]["passed"])

    def test_override_rejects_unknown_failed_family_mixed_and_new_code(self):
        row = trial()
        cases = [None, "invalid", {"parent_id": "missing", "overrides": {}},
                 {"parent_id": "t0", "overrides": {"family": "linear"}},
                 {"parent_id": "t0", "family": "linear", "overrides": {}},
                 {"parent_id": "t0", "overrides": {"unsupported": 1}},
                 {"parent_id": "t0", "features": {}, "overrides": {}},
                 {"parent_id": "t0", "overrides": {"feature_code": "arbitrary code"}},
                 {"parent_id": "t0", "overrides": {"features": {"selected_columns": {"$delete": False}}}}]
        for proposal in cases:
            with self.subTest(proposal=proposal), self.assertRaises(ValueError):
                resolve_recipe_override(proposal, [row])
        row["status"] = "error"
        with self.assertRaises(ValueError):
            resolve_recipe_override({"parent_id": "t0", "overrides": {}}, [row])

    def test_effective_diff_ignores_explicit_defaults_in_raw_candidate(self):
        parent, child = trial(), trial(1)
        # This is an explicit spelling of executor defaults, not a model change.
        child["candidate"]["params"].update({"learning_rate": .04, "max_depth": -1, "subsample_freq": 1})
        child["candidate"]["features"]["category_interactions"] = [["category_a", "category_b"]]
        child["effective_parent_diff"] = effective_diff(child["candidate"], parent["candidate"],
            task_type="classification", metric="macro_f1")
        result = measured_parent_comparisons([parent, child])[0]
        self.assertEqual(result["changed_components"], ["structured_features"])
        child.pop("effective_parent_diff")
        result = measured_parent_comparisons([parent, child])[0]
        self.assertEqual(result["changed_components"], ["structured_features"])
        child["candidate"]["params"]["num_leaves"] = 63
        self.assertEqual(measured_parent_comparisons([parent, child])[0]["changed_components"],
                         ["model_parameters", "structured_features"])

    def test_final_payload_pressure_keeps_inspected_recipe_diagnoses_and_budget(self):
        columns = [f"measurement_{i}" for i in range(120)]
        profile = {"columns": columns, "dtypes": dict.fromkeys(columns, "float64"),
                   "dictionary": [{"column": c, "description": "Description " * 40} for c in columns]}
        records = [trial(i) for i in range(8)]
        for cap in (8000, 18000):
            for index in (2, 4, 7):
                with self.subTest(cap=cap, inspect=index), tempfile.TemporaryDirectory() as directory:
                    with patch.dict(os.environ, {"FRANKEN_LLM_CONTEXT_CHARS": str(cap)}, clear=True):
                        planner = Planner({"task_type": "classification", "metric": "macro_f1"}, Path(directory),
                                          time.monotonic() + 60, enabled=False, loop="adaptive")
                        context = {"research_results": [inspected(records[index])],
                                   "llm_budget": {"calls_remaining": 3, "review_due": True}}
                        before = copy.deepcopy((profile, records, context))
                        payload = planner._compact_payload(profile, records, records[-2:], 30., context)
                        self.assertEqual((profile, records, context), before)
                    self.assertLessEqual(len(json.dumps(payload, ensure_ascii=False, default=str)), cap)
                    self.assertEqual(payload["llm_budget"]["calls_remaining"], 3)
                    self.assertIs(payload["llm_budget"]["review_due"], True)
                    got = payload["research_results"][-1]["experiment"]
                    self.assertTrue(got["recipe_complete"])
                    self.assertEqual(got["candidate"], measured_recipe(records[index]))
                    self.assertEqual(got["diagnostics"]["weakest_classes"][0]["support"], 15)
                    self.assertTrue(payload["observed_facts"])
                    facts = make_observed_facts(payload)
                    self.assertEqual(payload["observed_facts"], facts[:len(payload["observed_facts"])])

    def test_fold_evidence_keeps_signed_deltas_and_uncertainty(self):
        result = compact_research_result({"trial_id": "research_01", "tool": "validate_recipe_pair",
            "status": "ok", "diagnostics": {"validation_audit": {"available": True,
                "paired_folds": 2, "mean_utility_gain": -.005, "min_utility_gain": -.02,
                "statistical_significance_established": False, "stability": "mixed",
                "folds": [{"fold_id": "a", "utility_gain": -.02}, {"fold_id": "b", "utility_gain": .01}],
                "limitations": ["Repeated prose " * 1000] * 100}}})
        audit = result["diagnostics"]["validation_audit"]
        self.assertEqual([f["utility_gain"] for f in audit["folds"]], [-.02, .01])
        self.assertIs(audit["statistical_significance_established"], False)
        self.assertLessEqual(len(json.dumps(result)), 3200)

    def test_final_review_preserves_best_and_last_llm_parent_under_pressure(self):
        records = [trial(i, columns=1000) for i in range(9)]
        # The last LLM parent is old enough to be outside the recent window.
        parents = [records[0], records[3]]
        context = {"research_results": [inspected(records[2], 0), inspected(records[3], 1)]}
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"FRANKEN_LLM_CONTEXT_CHARS": "8000"}, clear=True):
            planner = Planner({"task_type": "classification", "metric": "macro_f1"}, Path(directory),
                              time.monotonic() + 60, enabled=False, loop="adaptive")
            payload = planner._compact_payload({"columns": [f"column_{i}" for i in range(150)]},
                                               records, parents, 30., context)
        self.assertLessEqual(len(json.dumps(payload)), 8000)
        self.assertEqual(payload["parent_ids"], ["t0", "t3"])
        self.assertEqual({r["trial_id"] for r in payload["evidence"]}, {"t0", "t3"})
        self.assertEqual(payload["research_results"][-1]["retrieved_trial_id"], "t3")
        for row in payload["evidence"]:
            self.assertFalse(row["recipe_complete"])
            self.assertTrue(row["diagnostics"]["weakest_classes"])
        visible_tools = {r["trial_id"] for r in payload["research_results"]}
        omitted_tools = {r["trial_id"] for r in payload.get("research_results_omitted", [])}
        self.assertEqual(visible_tools | omitted_tools, {"research_000", "research_001"})

    def test_long_non_recipe_diagnostics_cannot_escape_tool_or_payload_cap(self):
        row = trial(columns=1000)
        for c in row["diagnostics"]["per_class"]:
            c["class_label"] = "long label " * 1000
        for key in ("largest_confusions",):
            row["diagnostics"][key] = [{str(i): "prose " * 1000 for i in range(40)}] * 10
        row["diagnostics"]["feature_error_slices"]["slices"] = [
            {str(i): "prose " * 1000 for i in range(40)}] * 10
        compact = compact_research_result(inspected(row))
        self.assertLessEqual(len(json.dumps(compact)), 3200)
        self.assertEqual(compact["experiment"]["diagnostics"]["weakest_classes"][0]["support"], 15)
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"FRANKEN_LLM_CONTEXT_CHARS": "8000"}, clear=True):
            planner = Planner({"task_type": "classification", "metric": "macro_f1"}, Path(directory),
                              time.monotonic() + 60, enabled=False, loop="adaptive")
            payload = planner._compact_payload({"columns": [f"column_{i}_" + "x" * 300 for i in range(200)]},
                [row], [row], 30., {"research_results": [inspected(row)]})
        self.assertLessEqual(len(json.dumps(payload)), 8000)
        self.assertFalse(payload["research_results"][0]["experiment"]["recipe_complete"])

    def test_retry_transmits_current_budget_and_logs_exact_visible_context(self):
        settings = {"OPENAI_API_KEY": "unit-test-placeholder", "OPENAI_MODEL": "unit-model",
                    "OPENAI_BASE_URL": "https://unit.invalid/v1", "FRANKEN_LLM_MAX_CALLS": "3"}
        def response(content):
            return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10}}
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, settings, clear=True):
            planner = Planner({"task_type": "classification", "metric": "macro_f1"}, Path(directory),
                              time.monotonic() + 60, enabled=True, loop="adaptive")
            row = trial()
            payload = planner._compact_payload({}, [row], [row], 30., {})
            with patch.object(planner, "_sdk_chat", new=AsyncMock(side_effect=[
                    response("invalid"), response('{"candidates":[]}')])) as sdk, patch("frankenml_llm.time.sleep"):
                self.assertEqual(planner._chat("planner", payload, remaining_seconds=30.), {"candidates": []})
            contexts = [json.JSONDecoder().raw_decode(call.args[0]["messages"][-1]["content"])[0]
                        for call in sdk.call_args_list]
            events = [json.loads(line) for line in (Path(directory) / "llm_events.jsonl").read_text().splitlines()]
        self.assertEqual([c["llm_budget"]["calls_remaining"] for c in contexts], [3, 2])
        self.assertEqual([c["llm_budget"]["can_start_research"] for c in contexts], [True, False])
        logged = [r for r in events if r["event"] == "request_context"]
        self.assertEqual([r["payload"] for r in logged], contexts)
        for event, context in zip(logged, contexts):
            expected = hashlib.sha256(json.dumps(context, ensure_ascii=False, default=str).encode()).hexdigest()
            self.assertEqual(event["payload_sha256"], expected)
            self.assertEqual(context["observed_facts"], make_observed_facts(context))

    def test_final_review_payload_stays_bounded_after_role_and_requirement_fields(self):
        # Check the actual review() payload, after it changes the request and
        # appends coverage requirements, at both supported pressure levels.
        for cap in (8000, 18000):
            for columns in (10, 100, 1000):
                for label_length in (0, 120, 240):
                    with self.subTest(cap=cap, columns=columns, label_length=label_length), tempfile.TemporaryDirectory() as directory:
                        rows = [trial(i, columns) for i in range(6)]
                        rows[-1].update(score=.4, utility=.4)
                        for row in rows:
                            for c in row["diagnostics"]["per_class"]:
                                c["class_label"] = "L" * label_length
                        captured = []
                        def reply(purpose, payload, **kwargs):
                            captured.append(copy.deepcopy(payload))
                            required = payload["review_requirements"]
                            ids = required["reviewed_trial_ids"] + required["reviewed_research_ids"]
                            facts = {f["fact_id"]: f for f in payload["observed_facts"]}
                            claims = [facts[i + ":score"] for i in ids]
                            return {"summary": "The latest model scored lower; the inspected result remains development evidence.",
                                    "reviewed_trial_ids": required["reviewed_trial_ids"],
                                    "reviewed_research_ids": required["reviewed_research_ids"], "evidence_claims": claims}
                        with patch.dict(os.environ, {"FRANKEN_LLM_CONTEXT_CHARS": str(cap)}, clear=True):
                            planner = Planner({"task_type": "classification", "metric": "macro_f1"}, Path(directory),
                                time.monotonic() + 60, enabled=False, loop="adaptive")
                            with patch.object(planner, "_chat", side_effect=reply):
                                outcome = planner.review({"columns": [f"wide_{i}" for i in range(150)]}, rows,
                                    [rows[0], rows[-1]], 30., [inspected(rows[2], 0), inspected(rows[-1], 1)])
                        payload = captured[0]
                        self.assertLessEqual(len(json.dumps(payload, ensure_ascii=False, default=str)), cap)
                        self.assertIn("No new experiments", payload["request"])
                        self.assertEqual(payload["review_requirements"]["reviewed_trial_ids"], ["t5"])
                        self.assertEqual(payload["review_requirements"]["reviewed_research_ids"], ["research_001"])
                        self.assertEqual(outcome["status"], "accepted")
                        self.assertFalse(outcome["selection_changed"])


if __name__ == "__main__":
    unittest.main()
