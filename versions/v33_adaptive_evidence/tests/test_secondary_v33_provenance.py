"""Exact source/result/split binding; no training or provider calls."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_context import compact_tool_result, bound_payload, size
from frankenml_evidence_memory import (
    sha256, research_memory, secondary_history_binding, verify_secondary_history_fact)
from frankenml_research import make_observed_facts, validate_evidence_claims


def fixture():
    sources, evaluations = [], {"candidate": [], "baseline": []}
    for side in evaluations:
        for index in range(2):
            history = {"status": "ok", "rows": 10, "strictly_earlier_periods_only": True,
                "keys": [{"key_index": 0, "cold_rows": 4, "warm_rows": 6,
                    "period_depth_rows": {"0": 4, "1": 6, "2": 0, "3_plus": 0},
                    "errors": {"cold": {"rows": 4, "rmse": 3.0 + index,
                        "mae": 2.0, "bias": -1.0, "squared_error_fraction": .8},
                        "warm": {"rows": 6, "rmse": 1.0, "mae": .8,
                                 "bias": .2, "squared_error_fraction": .2}}}]}
            fit_id, split = f"research_000_f{index}_{side}", sha256(["split", index])
            settings = {"seed": 123, "threads": 2, "memory_mb": 1024, "time_cap_seconds": 30.0}
            recipe = {"family": "lightgbm", "params": {"num_leaves": 15}, "features": {}}
            source = {"trial_id": fit_id, "status": "ok", "score": 2.0,
                "training_started": True, "training_completed": True, "split_hash": split,
                "effective_config": recipe, "execution_settings": settings,
                "metadata": {"temporal_history": {"validation_diagnostics": history}}}
            identity = {"recipe": recipe, "split_hash": split, **settings}
            sources.append(copy.deepcopy(source))
            evaluations[side].append({"fold_id": f"secondary_{index:02d}", "fit_trial_id": fit_id,
                "split_hash": split, "status": "ok", "score": 2.0, "metric": "rmse",
                "temporal_history_diagnostics": history, "time_cap_seconds": 30.0,
                "source_record_sha256": sha256(source), "completion_evidence": {"complete": True},
                "execution_identity": identity, "execution_identity_sha256": sha256(identity),
                "cached_fit": False})
    result = {"trial_id": "research_000", "tool": "validate_recipe_pair", "status": "ok",
        "action": {"trial_id": "candidate", "baseline_trial_id": "baseline"},
        "evaluations": evaluations, "diagnostics": {"validation_audit": {
            "available": True, "stability": "mixed", "mean_utility_gain": -.1,
            "min_utility_gain": -.3, "paired_folds": 2,
            "folds": [{"fold_id": "secondary_00", "utility_gain": -.3},
                      {"fold_id": "secondary_01", "utility_gain": .1}]}}}
    return result, sources


def secondary_facts(view):
    return [f for f in make_observed_facts({"research_results": [view]}) if ":secondary." in f["fact_id"]]


class SecondaryProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.raw, self.sources = fixture()

    def verify(self, fact, view, raw=None, sources=None, verified=None):
        return verify_secondary_history_fact(fact, view, self.raw if raw is None else raw,
            self.sources if sources is None else sources,
            {"research_000"} if verified is None else verified)

    def test_full_projection_and_exact_delivered_json_replay(self):
        before = copy.deepcopy((self.raw, self.sources))
        view = compact_tool_result(self.raw, maximum=12000)
        payload = bound_payload({"research_results": [view]}, 24000, make_observed_facts)
        payload = json.loads(json.dumps(payload, allow_nan=False))
        actual = [f for f in payload["observed_facts"] if ":secondary." in f["fact_id"]]
        self.assertEqual(len(actual), 4 * 12)
        for fact in actual:
            self.assertTrue(self.verify(fact, payload["research_results"][0])["passed"], fact)
            self.assertTrue(fact["fact_id"].startswith("research_000:secondary."))
            self.assertFalse(fact["fact_id"].startswith("research_000_f"))
        self.assertEqual((self.raw, self.sources), before)

    def test_primary_facts_keep_primary_identity_and_old_secondary_alias_is_rejected(self):
        view = compact_tool_result(self.raw, maximum=12000)
        fact = next(f for f in secondary_facts(view) if ":secondary.candidate.secondary_00." in f["fact_id"])
        old = {**fact, "fact_id": "research_000_f0_candidate:temporal_history.key.0.cold.rmse"}
        self.assertFalse(self.verify(old, view)["passed"])
        self.assertFalse(validate_evidence_claims({"evidence_claims": [old]}, make_observed_facts(
            {"research_results": [view]}))["passed"])

    def test_missing_binding_fields_and_incomplete_fit_never_become_citable(self):
        for field in ("source_record_sha256", "split_hash", "execution_identity_sha256", "completion_evidence"):
            with self.subTest(field=field):
                raw = copy.deepcopy(self.raw)
                del raw["evaluations"]["candidate"][0][field]
                view = compact_tool_result(raw, maximum=12000)
                self.assertFalse(any("candidate.secondary_00." in f["fact_id"] for f in secondary_facts(view)))
                self.assertIn("temporal_history_unverified", view)
        view = compact_tool_result(self.raw, maximum=12000)
        for field in ("provenance", "fit_trial_id", "fold_id"):
            bad = copy.deepcopy(view); del bad["temporal_history_folds"][0][field]
            self.assertFalse(any("candidate.secondary_00." in f["fact_id"] for f in secondary_facts(bad)))

    def test_mutated_diagnostics_fail_even_if_projection_hash_is_refreshed(self):
        view = compact_tool_result(self.raw, maximum=12000)
        fold = view["temporal_history_folds"][0]
        fold["history"]["keys"][0]["errors"]["cold"]["rmse"] = .01
        self.assertFalse(any("candidate.secondary_00." in f["fact_id"] for f in secondary_facts(view)))
        fold["provenance"]["projection_sha256"] = sha256(fold["history"])
        fact = next(f for f in secondary_facts(view) if f["fact_id"].endswith("cold.rmse") and ":secondary.candidate.secondary_00." in f["fact_id"])
        self.assertEqual(self.verify(fact, view)["reason"], "delivered_diagnostic_projection_mismatch")

    def test_boolean_numeric_alias_does_not_bypass_exact_projection(self):
        view = compact_tool_result(self.raw, maximum=12000)
        fold = view["temporal_history_folds"][0]
        fold["history"]["keys"][0]["errors"]["warm"]["rmse"] = True  # True == 1.0 in Python
        fold["provenance"]["projection_sha256"] = sha256(fold["history"])
        fact = next(f for f in secondary_facts(view) if ":secondary.candidate.secondary_00." in f["fact_id"])
        self.assertEqual(self.verify(fact, view)["reason"], "delivered_diagnostic_projection_mismatch")
        fold["provenance"]["schema_version"] = True
        self.assertFalse(any(":secondary.candidate.secondary_00." in f["fact_id"] for f in secondary_facts(view)))

    def test_source_split_recipe_resource_and_training_tampering_is_rejected(self):
        for field in ("split_hash", "effective_config", "execution_settings", "training_started", "training_completed", "metadata"):
            with self.subTest(field=field):
                raw, sources = copy.deepcopy((self.raw, self.sources)); source = sources[0]
                if field == "split_hash": source[field] = "f" * 64
                elif field == "effective_config": source[field]["params"]["num_leaves"] = 999
                elif field == "execution_settings": source[field]["threads"] = 999
                elif field == "metadata": source[field]["temporal_history"]["validation_diagnostics"]["keys"][0]["cold_rows"] = 999
                else: source[field] = False
                # Refresh every downstream producer hash: the *independent*
                # physical check must still reject inconsistent relationships.
                raw["evaluations"]["candidate"][0]["source_record_sha256"] = sha256(source)
                view = compact_tool_result(raw, maximum=12000)
                fact = next(f for f in secondary_facts(view) if ":secondary.candidate.secondary_00." in f["fact_id"])
                self.assertFalse(self.verify(fact, view, raw, sources)["passed"])

    def test_source_hash_fact_value_result_identity_and_verified_gate(self):
        view = compact_tool_result(self.raw, maximum=12000); fact = next(f for f in secondary_facts(view) if ":secondary.candidate.secondary_00." in f["fact_id"])
        for action in ("source", "fact", "result", "verified"):
            with self.subTest(action=action):
                sources, raw, changed = copy.deepcopy((self.sources, self.raw, fact))
                if action == "source": sources[0]["unexpected"] = "changed physical bytes"
                elif action == "fact": changed["value"] = 999
                elif action == "result": raw["action"]["trial_id"] = "different"
                self.assertFalse(self.verify(changed, view, raw, sources,
                    verified=set() if action == "verified" else None)["passed"])

    def test_exact_cached_source_uses_original_worker_identity(self):
        raw = copy.deepcopy(self.raw); raw["trial_id"] = "research_007"
        for rows in raw["evaluations"].values():
            for row in rows: row["cached_fit"] = True
        view = compact_tool_result(raw, maximum=12000)
        fact = next(f for f in secondary_facts(view) if ":secondary.candidate.secondary_00." in f["fact_id"])
        verdict = verify_secondary_history_fact(fact, view, raw, self.sources, {"research_007"})
        self.assertTrue(verdict["passed"])
        self.assertEqual(verdict["fit_trial_id"], "research_000_f0_candidate")
        self.assertTrue(fact["fact_id"].startswith("research_007:secondary."))

    def test_duplicate_source_and_conflicting_owner_fail_closed(self):
        view = compact_tool_result(self.raw, maximum=12000); fact = next(f for f in secondary_facts(view) if ":secondary.candidate.secondary_00." in f["fact_id"])
        self.assertFalse(self.verify(fact, view, sources=self.sources + [self.sources[0]])["passed"])
        other = copy.deepcopy(view); other["source_result_sha256"] = "a" * 64
        facts = make_observed_facts({"research_results": [view, other]})
        self.assertFalse(any(":secondary." in f["fact_id"] for f in facts))

    def test_recompaction_retains_original_receipts_and_explicit_omission(self):
        full = compact_tool_result(self.raw, maximum=12000)
        first = compact_tool_result(full, maximum=3200)
        self.assertLessEqual(size(first), 3200)
        self.assertGreater(len(first.get("temporal_history_folds", [])), 0)
        self.assertEqual(first["source_result_sha256"], sha256(self.raw))
        for fact in secondary_facts(first): self.assertTrue(self.verify(fact, first)["passed"])
        small = compact_tool_result(first, maximum=1200)
        self.assertLessEqual(size(small), 1200)
        self.assertFalse(secondary_facts(small))
        self.assertEqual(small["temporal_history_folds_omitted"]["count"], 4)
        self.assertEqual(len(small["temporal_history_folds_omitted"]["fit_trial_ids"]), 4)

    def test_stability_visible_in_results_and_memory_is_exactly_citable(self):
        view = compact_tool_result(self.raw, maximum=3200)
        memory = research_memory([], [self.raw], limit=4000)
        for payload in ({"research_results": [view]}, {"research_memory": memory}):
            facts = make_observed_facts(payload)
            claim = {"fact_id": "research_000:validation_audit.stability", "value": "mixed"}
            self.assertIn(claim, facts)
            self.assertTrue(validate_evidence_claims({"evidence_claims": [claim]}, facts)["passed"])
            claim["value"] = "consistently_improved"
            self.assertFalse(validate_evidence_claims({"evidence_claims": [claim]}, facts)["passed"])
        del view["diagnostics"]["validation_audit"]["stability"]
        self.assertFalse(any(f["fact_id"].endswith(".stability") for f in make_observed_facts({"research_results": [view]})))


if __name__ == "__main__":
    unittest.main()
