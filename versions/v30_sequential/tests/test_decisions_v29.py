"""Comparator-scoped admission contracts; synthetic receipts, no model/API fits."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_candidates import effective_config
from frankenml_confirmation import supervised_confirmation_decision
from frankenml_decisions import build_decision_state, candidate_decision, decision_options
from frankenml_sequential_validation import adaptive_selection_guard

CONTEXT = {"task_type": "regression", "metric": "rmse", "task_metadata": {}}
HASHES = ["secondary0", "secondary1"]


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def history(*, code=False, origin="llm"):
    rows = []
    for name, leaves, source in (("anchor", 31, "builtin"), ("candidate", 15, origin), ("stronger", 7, "llm")):
        recipe = {"family": "lightgbm", "params": {"num_leaves": leaves}, "features": {}, "origin": source}
        if name != "anchor":
            recipe["parent_id"] = "anchor"
        if code and name == "candidate":
            recipe["feature_code"] = "def transform(X):\n    return X.assign(z=X['x'] ** 2)\n"
        rows.append({"trial_id": name, "candidate": recipe, "origin": source, "status": "ok",
            "score": 10., "split_hash": "primary", "worker_started": True, "training_completed": True})
    return rows


def comparison(rows, gains=(0., .7075731972999151), *, baseline="anchor", name="research_0",
               hashes=None, context=None, baseline_score=10., ablate=False):
    context = context or CONTEXT
    hashes = list(hashes or HASHES)
    recipes = {r["trial_id"]: r["candidate"] for r in rows}
    tool = "ablate_feature_code" if ablate else "validate_recipe_pair"
    parent = copy.deepcopy(recipes["candidate"] if ablate else recipes[baseline])
    if ablate:
        parent.pop("feature_code")
    action = {"tool": tool, "trial_id": "candidate"}
    if not ablate:
        action["baseline_trial_id"] = baseline
    result = {"trial_id": name, "tool": tool, "action": action, "status": "ok",
        "validation_plan": {"available": True, "folds_created": len(gains)},
        "evaluations": {"candidate": [], "baseline": []}}
    if ablate:
        result.update(baseline_recipe=parent, baseline_record_id="without_code")
    summaries = []
    for i, gain in enumerate(gains):
        fold = "fold" + str(i)
        for side, recipe in (("candidate", recipes["candidate"]), ("baseline", parent)):
            identity = {"recipe": effective_config(recipe, **context), "split_hash": hashes[i],
                "seed": 2026, "threads": 1, "memory_mb": 1024, "time_cap_seconds": 150.}
            sign = -1 if context["metric"] in {"rmse", "mae", "rmsle", "log_loss"} else 1
            score = baseline_score if side == "baseline" else baseline_score + sign * gain
            result["evaluations"][side].append({"fold_id": fold, "split_hash": hashes[i],
                "fit_trial_id": name + fold + side, "status": "ok", "metric": context["metric"],
                "score": score, "execution_identity": identity, "execution_identity_sha256": sha(identity)})
        summaries.append({"fold_id": fold, "split_hash": hashes[i], "utility_gain": gain,
                          "candidate_status": "ok", "parent_status": "ok"})
    result["diagnostics"] = {"validation_audit": {"available": True, "paired_folds": len(gains),
        "missing_or_failed_folds": 0, "folds": summaries}}
    return result


def receipt(rows, results, **kwargs):
    options = {**CONTEXT, "anchor_trial_id": "anchor", "admission_split_hashes": HASHES, **kwargs}
    state = build_decision_state(rows, results, **options)
    return state, candidate_decision(rows[1]["candidate"], state)


class ComparatorScopedDecisionTests(unittest.TestCase):
    def test_t022_tie_and_positive_fold_pass_without_claiming_publication(self):
        rows = history()
        state, item = receipt(rows, [comparison(rows)])
        self.assertTrue(item["eligible_for_final_comparison"])
        self.assertFalse(item["publication_authorized"])
        self.assertAlmostEqual(item["comparisons"][0]["mean_utility_gain"], .35378659864995754)
        self.assertFalse(item["comparisons"][0]["statistical_significance_established"])
        self.assertFalse(candidate_decision(rows[0]["candidate"], state)["requires_revalidation"])

    def test_t014_failure_against_stronger_does_not_poison_anchor_pass_in_either_order(self):
        rows = history()
        stronger = comparison(rows, (.04628459066637092, -.15773122348713997), baseline="stronger")
        anchor = comparison(rows, (2.154881549144978, 2.417626752102638), name="research_1")
        for results in ([stronger, anchor], [anchor, stronger]):
            with self.subTest(order=[r["trial_id"] for r in results]):
                _, item = receipt(rows, results)
                self.assertTrue(item["eligible_for_final_comparison"])
                self.assertEqual(item["state"], "secondary_confirmed")
                self.assertEqual({g["state"] for g in item["comparison_groups"]}, {"rejected", "secondary_confirmed"})

    def test_easier_or_different_comparator_is_not_an_admission_anchor(self):
        rows = history()
        _, item = receipt(rows, [comparison(rows, baseline="stronger")])
        self.assertFalse(item["eligible_for_final_comparison"])
        self.assertIn("anchor_pair", item["missing_evidence"])

    def test_no_implicit_anchor_or_implicit_plan(self):
        rows = history()
        for opts in ({"anchor_trial_id": None}, {"admission_split_hashes": None}, {"admission_split_hashes": []}):
            with self.subTest(opts=opts):
                _, item = receipt(rows, [comparison(rows)], **opts)
                self.assertFalse(item["eligible_for_final_comparison"])

    def test_new_seed_or_plan_cannot_replace_canonical_negative_result(self):
        rows = history()
        bad = comparison(rows, (-.2, -.1))
        other = comparison(rows, (.5, .2), hashes=["other0", "other1"], name="other")
        _, item = receipt(rows, [bad, other])
        self.assertFalse(item["eligible_for_final_comparison"])
        self.assertEqual(item["anchor_comparison_state"], "rejected")

    def test_conflicting_same_anchor_plan_results_are_inconclusive(self):
        rows = history()
        _, item = receipt(rows, [comparison(rows, (-.2, -.1)), comparison(rows, (.2, .1), name="later")])
        self.assertEqual(item["anchor_comparison_state"], "inconclusive")
        self.assertFalse(item["eligible_for_final_comparison"])

    def test_all_ties_cannot_pass_and_material_negative_cannot_hide_in_mean(self):
        rows = history()
        for gains in ((0., 0.), (1., -.1), (-.2, -.1)):
            with self.subTest(gains=gains):
                _, item = receipt(rows, [comparison(rows, gains)])
                self.assertFalse(item["eligible_for_final_comparison"])

    def test_only_predeclared_trusted_margin_can_allow_small_deterioration(self):
        rows = history()
        result = comparison(rows, (.5, -.01))
        result["acceptance_criterion"] = {"minimum_utility_gain": -100., "require_all_folds": False}
        self.assertFalse(receipt(rows, [result])[1]["eligible_for_final_comparison"])
        _, item = receipt(rows, [result], validation_policy={"max_fold_deterioration": .02})
        self.assertTrue(item["eligible_for_final_comparison"])
        self.assertEqual(item["comparisons"][0]["validation_policy"]["max_fold_deterioration"], .02)

    def test_relative_loss_margin_is_scale_equivariant(self):
        rows = history()
        for scale in (1., 1000.):
            _, item = receipt(rows, [comparison(rows, (.5 * scale, -.01 * scale), baseline_score=10. * scale)],
                validation_policy={"max_fold_deterioration_relative": .002})
            self.assertTrue(item["eligible_for_final_comparison"])

    def test_ambitious_hypothesis_criterion_cannot_replace_predeclared_admission_policy(self):
        rows = history(); result = comparison(rows)
        result["action"]["acceptance_criterion"] = {"minimum_utility_gain": 1., "require_all_folds": True}
        _, item = receipt(rows, [result])
        self.assertTrue(item["eligible_for_final_comparison"])
        self.assertFalse(item["comparisons"][0]["declared_criterion_met"])

    def test_maximize_metric_has_correct_direction_and_unit_margin(self):
        rows = history()
        ctx = {"task_type": "classification", "metric": "macro_f1", "task_metadata": {}}
        _, item = receipt(rows, [comparison(rows, (.02, -.001), baseline_score=.7, context=ctx)],
                          **ctx, validation_policy={"max_fold_deterioration_relative": .002})
        self.assertTrue(item["eligible_for_final_comparison"])
        self.assertEqual(item["comparisons"][0]["folds"][0]["metric_scale"], 1.)

    def test_explicit_incomplete_cv_is_unavailable_even_when_completed_folds_win(self):
        rows = history()
        result = comparison(rows)
        result["action"]["folds"] = 3
        result["validation_plan"].update(requested_folds=3, requested_folds_complete=False)
        _, item = receipt(rows, [result])
        self.assertFalse(item["eligible_for_final_comparison"])
        self.assertEqual(item["comparisons"][0]["reason"], "requested_cross_validation_incomplete")

    def test_invalid_receipt_or_missing_fold_cannot_be_rescued_by_summary(self):
        changes = [lambda r: r["evaluations"]["candidate"][0].update(execution_identity_sha256="wrong"),
                   lambda r: r["evaluations"]["candidate"].pop(),
                   lambda r: r["evaluations"]["candidate"][0].update(status="timeout"),
                   lambda r: r["diagnostics"]["validation_audit"]["folds"][0].update(utility_gain=99.)]
        for change in changes:
            rows = history(); result = comparison(rows); change(result)
            self.assertFalse(receipt(rows, [result])[1]["eligible_for_final_comparison"])

    def test_explicit_isolation_and_leakage_failures_are_fatal_despite_positive_metrics(self):
        for invalid in ({"isolation": {"network_isolated": False}},
                        {"feature_isolation": {"filesystem_denied": False}},
                        {"validity": {"valid": False}}, {"target_leakage_detected": True}):
            rows = history(); rows[1].update(invalid)
            _, item = receipt(rows, [comparison(rows)])
            self.assertEqual(item["state"], "invalid")
            self.assertTrue(item["fatal_validity_failure"])
            self.assertFalse(item["eligible_for_final_comparison"])

    def test_secondary_candidate_isolation_failure_is_also_fatal(self):
        rows = history(); result = comparison(rows)
        result["evaluations"]["candidate"][0]["isolation"] = {"sandboxed": False}
        _, item = receipt(rows, [result, comparison(rows, name="later")])
        self.assertEqual(item["state"], "invalid")

    def test_failed_or_incomplete_comparison_cannot_hide_explicit_invalid_execution(self):
        for incomplete in (False, True):
            rows = history(); result = comparison(rows)
            result["evaluations"]["candidate"][0].update(status="error",
                feature_isolation={"filesystem_denied": False})
            if incomplete:
                result.update(status="unavailable", budget_stopped_before_fold=1)
                result["evaluations"]["candidate"].pop()
            _, item = receipt(rows, [result, comparison(rows, name="later")])
            self.assertEqual(item["state"], "invalid")
            self.assertFalse(item["eligible_for_final_comparison"])

    def test_optional_trusted_worker_isolation_is_informational(self):
        rows = history(); result = comparison(rows)
        for row in rows + result["evaluations"]["candidate"] + result["evaluations"]["baseline"]:
            row["worker_isolation"] = {"sandboxed": False, "network_isolated": False}
        state, item = receipt(rows, [result])
        self.assertTrue(item["eligible_for_final_comparison"])
        self.assertTrue(candidate_decision(rows[0]["candidate"], state)["eligible_for_final_comparison"])
        self.assertFalse(item["fatal_validity_failure"])

    def test_code_requires_both_anchor_pair_and_exact_ablation(self):
        rows = history(code=True)
        pair = comparison(rows)
        ablation = comparison(rows, ablate=True, name="ablation")
        for results, missing in (([pair], "code_ablation"), ([ablation], "anchor_pair")):
            _, item = receipt(rows, results)
            self.assertFalse(item["eligible_for_final_comparison"])
            self.assertIn(missing, item["missing_evidence"])
        self.assertTrue(receipt(rows, [pair, ablation])[1]["eligible_for_final_comparison"])
        ablation["baseline_recipe"]["params"]["num_leaves"] = 55
        self.assertFalse(receipt(rows, [pair, ablation])[1]["eligible_for_final_comparison"])

    def test_inputs_are_immutable_and_options_handle_invalid_state(self):
        rows = history(); rows[1]["isolation"] = {"sandboxed": False}
        results = [comparison(rows)]; original = copy.deepcopy((rows, results))
        state, _ = receipt(rows, results)
        options = decision_options(state, [{"fact_id": "candidate:score"}])
        self.assertTrue(any(item["state"] == "invalid" for item in options["items"]))
        self.assertEqual((rows, results), original)

    def test_policy_validation_rejects_unsafe_or_unknown_settings(self):
        for policy in ({"max_fold_deterioration": -1.}, {"minimum_mean_gain": float("nan")},
                       {"max_fold_deterioration_relative": True}, {"confidence": .5}):
            with self.assertRaises(ValueError):
                receipt(history(), [], validation_policy=policy)

    def test_positive_development_cannot_override_unfavorable_confirmation(self):
        rows = history()
        _, item = receipt(rows, [comparison(rows)])
        truth = np.arange(100., dtype=float)
        result = supervised_confirmation_decision(truth, truth + 2., truth + 1., "rmse",
            task_type="regression", units=np.arange(100), unit_kind="iid_rows", n_bootstrap=20)
        self.assertTrue(item["eligible_for_final_comparison"])
        self.assertFalse(item["publication_authorized"])
        self.assertFalse(result["accepted"])


class AdaptiveGuardTests(unittest.TestCase):
    def guard(self, rows, results, **kwargs):
        return adaptive_selection_guard(rows, results, ["candidate"], 10., 9.,
            baseline_trial_ids=["anchor"], **CONTEXT, anchor_trial_id="anchor",
            admission_split_hashes=kwargs.pop("admission_split_hashes", HASHES), **kwargs)

    def test_builtin_and_llm_need_the_same_anchor_evidence(self):
        for origin in ("builtin", "llm"):
            rows = history(origin=origin)
            self.assertFalse(self.guard(rows, [])["accepted"])
            self.assertTrue(self.guard(rows, [comparison(rows)])["accepted"])

    def test_invalid_anchor_or_candidate_cannot_be_approved(self):
        for index in (0, 1):
            rows = history(); rows[index]["isolation"] = {"network_isolated": False}
            self.assertFalse(self.guard(rows, [comparison(rows)])["accepted"])

    def test_temporal_requires_reconstructed_windows_for_anchor_pair_and_code(self):
        rows = history(code=True); signature = "a" * 64; folds = []
        for i in range(2):
            train = np.arange(2 + 2 * i, dtype=np.int64)
            valid = np.arange(2 + 2 * i, 4 + 2 * i, dtype=np.int64)
            digest = hashlib.sha256(signature.encode() + train.tobytes() + valid.tobytes()).hexdigest()
            folds.append({"fold_id": "fold" + str(i), "split_hash": digest, "kind": "temporal_expanding",
                "group_overlap": 0, "train_idx": train, "valid_idx": valid,
                "n_train": len(train), "n_valid": len(valid),
                "details": {"train_time_max": i, "valid_time_min": i + 1,
                            "valid_time_max": i + 1, "time_column": "year"}})
        hashes = [f["split_hash"] for f in folds]
        metadata = {"available": True, "kind": "temporal_expanding", "scope": "primary_training_only",
            "primary_validation_labels_used": False, "folds_created": 2, "source_signature": signature,
            "time_column": "year"}
        pair = comparison(rows, hashes=hashes)
        ablation = comparison(rows, hashes=hashes, ablate=True, name="ablation")
        plans = {"research_0": (folds, metadata), "ablation": (folds, metadata)}
        opts = {"split_info": {"kind": "temporal", "details": {"column": "year"}},
                "admission_split_hashes": hashes}
        self.assertFalse(self.guard(rows, [pair, ablation], **opts)["accepted"])
        self.assertTrue(self.guard(rows, [pair, ablation], trusted_secondary_plans=plans, **opts)["accepted"])
        plans.pop("research_0")
        self.assertFalse(self.guard(rows, [pair, ablation], trusted_secondary_plans=plans, **opts)["accepted"])


if __name__ == "__main__":
    unittest.main()
