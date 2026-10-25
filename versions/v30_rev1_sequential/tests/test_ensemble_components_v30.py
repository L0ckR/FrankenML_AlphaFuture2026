"""Component safety versus whole-recipe quality; metadata only, no fits/API."""
import copy
import hashlib
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]
import test_decisions_v29 as fixtures
from frankenml_decisions import candidate_decision
from frankenml_ensemble_tools import ensemble_component_admission, resolve_ensemble_candidate


def example(*, code=False):
    rows = fixtures.history(code=code)
    for row in rows:
        row.update(best_iteration=3, purpose="primary_search")
    if code:
        row = rows[1]
        digest = hashlib.sha256(row["candidate"]["feature_code"].encode()).hexdigest()
        row["candidate"]["feature_code_sha256"] = digest
        row.update(feature_applied=True, feature_code_sha256=digest,
            feature_isolation={"filesystem_denied": True, "network_denied": True,
                               "input_contains_labels": False})
    action = {"tool": "propose_blend", "member_ids": ["anchor", "candidate"],
              "weights": [2., 1.], "reason": "Test complementarity"}
    candidate = resolve_ensemble_candidate(action, rows, "regression")
    return rows, candidate


def check(rows, candidate, results=(), **kwargs):
    state, _ = fixtures.receipt(rows, list(results))
    return ensemble_component_admission(candidate, rows, "regression", state, **kwargs)


class ComponentSafetyTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"FRANKEN_LLM_TOOLKIT": "1"})
        self.env.start(); self.addCleanup(self.env.stop)

    def test_negative_standalone_quality_does_not_mutate_or_promote_component(self):
        rows, candidate = example()
        negative = fixtures.comparison(rows, gains=(-1., -2.))
        state, receipt = fixtures.receipt(rows, [negative])
        before = copy.deepcopy((rows, state, candidate))
        result = ensemble_component_admission(candidate, rows, "regression", state)
        self.assertTrue(result["eligible"], result)
        self.assertFalse(receipt["eligible_for_final_comparison"])
        self.assertFalse(candidate_decision(rows[1]["candidate"], state)["eligible_for_final_comparison"])
        self.assertEqual((rows, state, candidate), before)
        self.assertFalse(result["publication_authorized"])
        self.assertTrue(result["whole_recipe_validation_required"])

    def test_code_efficacy_negative_is_usable_only_with_execution_safety(self):
        rows, candidate = example(code=True)
        ablation = fixtures.comparison(rows, gains=(-1., -2.), ablate=True)
        state, receipt = fixtures.receipt(rows, [ablation])
        self.assertEqual(receipt["code_ablation_state"], "rejected")
        self.assertTrue(ensemble_component_admission(candidate, rows, "regression", state)["eligible"])
        self.assertFalse(receipt["eligible_for_final_comparison"])
        for key in ("filesystem_denied", "network_denied", "input_contains_labels"):
            for mutation in ("missing", "wrong", "integer"):
                with self.subTest(key=key, mutation=mutation):
                    changed = copy.deepcopy(rows)
                    if mutation == "missing":
                        changed[1]["feature_isolation"].pop(key)
                    else:
                        changed[1]["feature_isolation"][key] = (
                            int(key != "input_contains_labels") if mutation == "integer" else key == "input_contains_labels")
                    self.assertFalse(check(changed, candidate, [ablation])["eligible"])

    def test_explicit_invalidity_in_failed_secondary_fit_cannot_be_rescued(self):
        rows, candidate = example()
        positive = fixtures.comparison(rows)
        poisoned = fixtures.comparison(rows, name="poisoned")
        poisoned["status"] = "error"
        poisoned["evaluations"]["candidate"][0].update(status="error", validity={"valid": False})
        result = check(rows, candidate, [positive, poisoned])
        self.assertFalse(result["eligible"], result)

    def test_all_explicit_label_leakage_flags_block_component(self):
        for field in ("data_leakage_detected", "target_leakage_detected", "confirmation_labels_used_for_fit",
                      "primary_validation_labels_used_for_fit", "outer_labels_used_for_fit"):
            for location in ("record", "metadata"):
                with self.subTest(field=field, location=location):
                    rows, candidate = example()
                    target = rows[1] if location == "record" else rows[1].setdefault("metadata", {})
                    target[field] = True
                    self.assertFalse(check(rows, candidate)["eligible"])

    def test_reference_ancestry_must_be_resolved_noncyclic_and_valid(self):
        for mutation in ("missing", "cycle", "invalid", "bad_refs", "bad_parent", "unknown_origin"):
            with self.subTest(mutation=mutation):
                rows, candidate = example()
                rows[1]["candidate"]["reference_ids"] = ["stronger"]
                if mutation == "missing":
                    rows.pop()
                elif mutation == "cycle":
                    rows[2]["candidate"]["reference_ids"] = ["candidate"]
                elif mutation == "invalid":
                    rows[2]["metadata"] = {"validity": {"valid": False}}
                elif mutation == "bad_refs":
                    rows[2]["candidate"]["reference_ids"] = "anchor"
                elif mutation == "bad_parent":
                    rows[2]["candidate"]["parent_id"] = 2
                else:
                    rows[2]["origin"] = "unknown"
                self.assertFalse(check(rows, candidate)["eligible"])

    def test_split_identity_and_expected_atomic_split_are_required(self):
        rows, candidate = example()
        self.assertTrue(check(rows, candidate, primary_split_hash="primary")["eligible"])
        self.assertFalse(check(rows, candidate, primary_split_hash="other")["eligible"])
        for value in (None, "", "other"):
            changed = copy.deepcopy(rows); changed[1]["split_hash"] = value
            self.assertFalse(check(changed, candidate)["eligible"])

    def test_incomplete_decision_history_cannot_hide_prior_fatal_evidence(self):
        for missing in ("trials", "recipes", "candidate"):
            rows, candidate = example()
            state, _ = fixtures.receipt(rows, [])
            if missing == "candidate":
                state["trials"].pop("candidate")
            else:
                state[missing] = {}
            self.assertFalse(ensemble_component_admission(candidate, rows, "regression", state)["eligible"])

    def test_frozen_recipes_and_successful_execution_cannot_be_forged(self):
        for mutation in ("recipe", "iteration", "failed", "worker", "screened", "duplicate"):
            with self.subTest(mutation=mutation):
                rows, candidate = example()
                if mutation == "recipe":
                    candidate["ensemble"]["members"][0]["recipe"]["params"]["num_leaves"] = 99
                elif mutation == "iteration":
                    rows[0]["best_iteration"] += 1
                elif mutation == "failed":
                    rows[1]["status"] = "error"
                elif mutation == "worker":
                    rows[1]["worker_started"] = False
                elif mutation == "screened":
                    rows[1]["purpose"] = "hypothesis_screening"
                else:
                    state, _ = fixtures.receipt(rows, [])
                    rows.append(copy.deepcopy(rows[1]))
                    self.assertFalse(ensemble_component_admission(candidate, rows, "regression", state)["eligible"])
                    continue
                self.assertFalse(check(rows, candidate)["eligible"])


if __name__ == "__main__":
    unittest.main()
