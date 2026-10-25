"""Context pressure must preserve useful diagnoses and exact visible citations."""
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
from frankenml_llm import Planner, request_evidence_summary
from frankenml_research import make_observed_facts
from frankenml_search import ExperimentGraph


class ContextEvidenceTests(unittest.TestCase):
    def planner(self, directory, task_type, loop="adaptive", enabled=False):
        return Planner(task={"task_type": task_type, "metric": "ndcg@10" if task_type == "ranking" else "roc_auc",
                             "research_contract": "verified_evidence_v1", "description": "Observed task " * 90},
                       work_dir=Path(directory), deadline=time.monotonic() + 60,
                       enabled=enabled, loop=loop)

    def fixture(self, task_type):
        columns = [f"measurement_{i}" for i in range(100)]
        profile = {"columns": columns, "dtypes": dict.fromkeys(columns, "float64"),
                   "missing": {name: {"train_fraction": .1, "test_fraction": .12} for name in columns},
                   "dictionary": [{"column": name, "description": "Observed quantity " * 15} for name in columns],
                   "feature_sample_records": [{"measurement_0": "PRIVATE_FEATURE_ROW"}]}
        graph = ExperimentGraph(task_type, "ndcg@10" if task_type == "ranking" else "roc_auc", "portfolio", 12)
        family = "lightgbm_ranker" if task_type == "ranking" else "isolation_forest"
        records = []
        for index in range(4):
            record = {"trial_id": f"t{index}", "status": "ok", "score": .7 + .01 * index,
                      "utility": .7 + .01 * index, "origin": "builtin",
                      "candidate": {"family": family, "params": {}, "features": {},
                                    "parent_id": f"t{index-1}" if index else None},
                      "effective_parent_diff": {"semantic_change": bool(index)}}
            if task_type == "ranking":
                record["diagnostics"] = {
                    "query_error_summary": {"available": True, "scope": "inner_validation_only",
                        "metric": "ndcg@10", "queries": 60, "mean_ndcg": .73,
                        "zero_relevance_queries": 1, "worst_quartile_ndcg": .3,
                        "by_query_size": [{"size": 10, "queries": 15, "mean_ndcg": .73}] * 8},
                    "paired_queries": {"available": True, "scope": "inner_validation_only", "unit": "query",
                        "queries": 60, "candidate_score": .73, "baseline_score": .72,
                        "mean_delta": .01, "standard_error": .025, "confidence_level": .9,
                        "descriptive_interval": [-.031, .051], "improved_queries": 25,
                        "worsened_queries": 31, "unchanged_queries": 4, "informative_queries": 59,
                        "median_delta": -.002, "worst_decile_delta": -.15, "zero_gain_queries": 1,
                        "interpretation": "Adaptive comparison on reused validation queries; not independent evidence."}}
            else:
                record["diagnostics"] = {"anomaly": {
                    "labels_used": False, "external_quality_observable": False,
                    "score_direction": "higher_is_more_anomalous", "scores_are_probabilities": False,
                    "rows": 200, "unique_scores": 200, "nondegenerate": True,
                    "score_quantiles": {"0.1": .2, "0.5": .5, "0.9": .8},
                    "baseline_rank_correlation": .91,
                    "perturbation_probe": {"available": True, "finite": True,
                        "rank_correlation": .97, "rows": 200, "perturbed_numeric_columns": 3, "labels_used": False},
                    "top_score_feature_contrasts": [{"feature": name, "median_shift": 1.1} for name in columns[:8]],
                    "interpretation": "Behavioral diagnostics only; true anomaly quality is unobserved."}}
            records.append(record)
        context = {"remaining_builtin_recipes": graph.remaining_builtin_recipes(), "trials_remaining": 12}
        return profile, records, context

    def test_diagnoses_and_only_visible_facts_survive_realistic_schema_pressure(self):
        for task_type in ("ranking", "anomaly_detection"):
            for cap in (8000, 18000):
                with self.subTest(task_type=task_type, cap=cap), tempfile.TemporaryDirectory() as directory:
                    with patch.dict(os.environ, {"FRANKEN_LLM_CONTEXT_CHARS": str(cap)}, clear=True):
                        planner = self.planner(directory, task_type)
                        profile, records, context = self.fixture(task_type)
                        before = copy.deepcopy((profile, records, context))
                        payload = planner._compact_payload(profile, records, records[-2:], 90., context)
                    self.assertEqual((profile, records, context), before)
                    self.assertLessEqual(len(json.dumps(payload, ensure_ascii=False, default=str)), cap)
                    self.assertNotIn("dictionary", payload["profile"])
                    self.assertTrue(payload["observed_facts"])
                    generated = make_observed_facts(payload)
                    self.assertEqual(payload["observed_facts"], generated[:len(payload["observed_facts"])])
                    first = payload["evidence"][0]
                    facts = {row["fact_id"]: row["value"] for row in payload["observed_facts"]}
                    if task_type == "ranking":
                        paired = first["diagnostics"]["paired_queries"]
                        self.assertEqual(paired["mean_delta"], .01)
                        self.assertEqual(paired["standard_error"], .025)
                        self.assertEqual(paired["descriptive_interval"], [-.031, .051])
                        self.assertEqual(first["diagnostics"]["query_error_summary"]["queries"], 60)
                        self.assertEqual(facts[first["trial_id"] + ":paired_queries.mean_delta"], .01)
                    else:
                        anomaly = first["diagnostics"]["anomaly"]
                        self.assertIs(anomaly["labels_used"], False)
                        self.assertIs(anomaly["external_quality_observable"], False)
                        self.assertEqual(anomaly["perturbation_probe"]["rank_correlation"], .97)
                        self.assertTrue(anomaly["top_score_feature_contrasts"])
                        self.assertEqual(facts[first["trial_id"] + ":anomaly.perturbation_probe.rank_correlation"], .97)

    def test_legacy_planner_can_copy_fact_visible_in_its_actual_request(self):
        parent = {"trial_id": "t0", "status": "ok", "score": .73, "utility": .73,
                  "candidate": {"family": "linear", "params": {"C": 1.}, "features": {}}}
        captured = []

        def respond(purpose, payload, **kwargs):
            captured.append(copy.deepcopy(payload))
            self.assertEqual(purpose, "planner")
            self.assertIn("evidence_claims", kwargs["system"])
            fact = next(row for row in payload["observed_facts"] if row["fact_id"] == "t0:score")
            return {"candidates": [{"family": "linear", "params": {"C": 2.}, "features": {},
                "parent_id": "t0", "hypothesis": "Test weaker regularization; reject if validation declines.",
                "evidence_claims": [copy.deepcopy(fact)]}]}

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            planner = self.planner(directory, "classification", loop="legacy")
            with patch.object(planner, "_chat", side_effect=respond):
                candidates = planner.propose({}, [parent], [parent], 30.)
        self.assertEqual(len(candidates), 1)
        self.assertTrue(candidates[0]["evidence_audit"]["passed"])
        self.assertEqual(candidates[0]["evidence_claims"], [{"fact_id": "t0:score", "value": .73}])
        self.assertEqual(captured[0]["observed_facts"], make_observed_facts(captured[0]))

    def test_request_summary_records_posttrim_catalogue_and_hash_without_reconstruction(self):
        payload = {"evidence": [{"trial_id": "t0", "status": "ok", "score": .73,
                                  "diagnostics": {"anomaly": {"labels_used": False}}}],
                   "profile": {"feature_sample_records": [{"text": "PRIVATE_FEATURE_ROW"}]},
                   "validation_error": "PRIVATE_ERROR", "candidate": {"hypothesis": "PRIVATE_HYPOTHESIS"}}
        # A catalogue can have been shortened independently of its evidence.
        payload["observed_facts"] = [make_observed_facts(payload)[0]]
        summary = request_evidence_summary(payload)
        self.assertEqual(summary["observed_facts"], payload["observed_facts"])
        self.assertLess(len(summary["observed_facts"]), len(make_observed_facts(payload)))
        encoded = json.dumps(payload["observed_facts"], ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode("utf-8")
        self.assertEqual(summary["observed_facts_sha256"], hashlib.sha256(encoded).hexdigest())
        self.assertNotIn("PRIVATE_", json.dumps(summary))
        self.assertIs(summary["observed_facts"][0]["value"], False)
        payload["observed_facts"][0]["value"] = True
        self.assertIs(summary["observed_facts"][0]["value"], False)

    def test_logged_catalogue_is_exactly_the_catalogue_sent_to_mocked_provider(self):
        settings = {"OPENAI_API_KEY": "unit-test-placeholder", "OPENAI_MODEL": "unit-model",
                    "OPENAI_BASE_URL": "https://unit.invalid/v1", "FRANKEN_LLM_CONTEXT_CHARS": "8000"}
        response = {"model": "unit-model", "choices": [{"message": {"content": '{"candidates":[]}'},
                    "finish_reason": "stop"}], "usage": {"prompt_tokens": 100, "completion_tokens": 8}}
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, settings, clear=True):
            planner = self.planner(directory, "ranking", enabled=True)
            profile, records, context = self.fixture("ranking")
            with patch.object(planner, "_sdk_chat", new=AsyncMock(return_value=response)) as sdk:
                self.assertEqual(planner.propose(profile, records, records[-2:], 30., context), [])
            transmitted = json.loads(sdk.call_args.args[0]["messages"][-1]["content"])
            events = [json.loads(line) for line in (Path(directory) / "llm_events.jsonl").read_text().splitlines()]
            request = next(row for row in events if row["event"] == "request")
        self.assertEqual(request["evidence_summary"]["observed_facts"], transmitted["observed_facts"])
        self.assertEqual(request["evidence_summary"], request_evidence_summary(transmitted))
        self.assertNotIn("PRIVATE_FEATURE_ROW", json.dumps(events))
        self.assertTrue(request["evidence_summary"]["observed_facts"])

    def test_evidence_audit_binds_to_successful_retry_for_planner_and_feature_hypothesis(self):
        settings = {"OPENAI_API_KEY": "unit-test-placeholder", "OPENAI_MODEL": "unit-model",
                    "OPENAI_BASE_URL": "https://unit.invalid/v1"}
        parent = {"trial_id": "t0", "status": "ok", "score": .73, "utility": .73,
                  "candidate": {"family": "linear", "params": {"C": 1.}, "features": {}}}
        claims = [{"fact_id": "t0:score", "value": .73}]

        def response(content):
            return {"model": "unit-model", "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20}}

        for purpose in ("planner", "feature_hypothesis"):
            with self.subTest(purpose=purpose), tempfile.TemporaryDirectory() as directory:
                with patch.dict(os.environ, settings, clear=True):
                    planner = self.planner(directory, "classification", enabled=True)
                    if purpose == "planner":
                        reply = {"candidates": [{"family": "linear", "params": {"C": 2.}, "features": {},
                            "parent_id": "t0", "hypothesis": "Test less regularization", "evidence_claims": claims}]}
                    else:
                        reply = {"feature_request": "Add a squared measurement", "hypothesis": "Test curvature",
                                 "evidence_claims": claims}
                    with patch.object(planner, "_sdk_chat", new=AsyncMock(side_effect=[
                            response("invalid first response"), response(json.dumps(reply))])), patch("frankenml_llm.time.sleep"):
                        if purpose == "planner":
                            candidate = planner.propose({}, [parent], [parent], 30.)[0]
                        else:
                            candidate = planner.propose_code({}, parent, 30.)
                    events = [json.loads(line) for line in (Path(directory) / "llm_events.jsonl").read_text().splitlines()]
                    requests = [row for row in events if row["event"] == "request"]
                    self.assertEqual(len(requests), 2)
                    audit = candidate["evidence_audit"]
                    self.assertTrue(audit["passed"])
                    self.assertEqual(audit["call"], requests[1]["call"])
                    self.assertNotEqual(audit["request_sha256"], requests[0]["request_sha256"])
                    self.assertEqual(audit["request_sha256"], requests[1]["request_sha256"])
                    self.assertEqual(audit["observed_facts_sha256"], requests[1]["evidence_summary"]["observed_facts_sha256"])
                    planner.enabled = False
                    self.assertIsNone(planner._chat("planner", {}))
                    self.assertIsNone(planner._last_successful_request)


if __name__ == "__main__":
    unittest.main()
