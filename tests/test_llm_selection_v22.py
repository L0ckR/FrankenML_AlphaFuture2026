"""Generated-code eligibility from synthetic execution receipts; no fits/API."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from frankenml_candidates import effective_config
from frankenml_decisions import build_decision_state, candidate_decision, decision_options


CODE = "def transform(X):\n    return X.assign(squared=X['value'] ** 2)\n"


def digest(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def history():
    rows = []
    for trial_id, origin, leaves in (("base", "builtin", 31), ("coded", "llm", 15)):
        candidate = {"family": "lightgbm", "params": {"num_leaves": leaves}, "features": {}}
        if origin == "llm":
            candidate.update(parent_id="base", feature_code=CODE)
        rows.append({"trial_id": trial_id, "candidate": candidate, "origin": origin,
                     "status": "ok", "score": .7, "split_hash": "primary"})
    return rows


def comparison(rows, *, trial="coded", ablate=False, gains=(.02, .01),
               metric="macro_f1", research_id="research_0"):
    task_type = "regression" if metric == "rmse" else "classification"
    context = {"task_type": task_type, "metric": metric, "task_metadata": {}}
    by_id = {row["trial_id"]: row for row in rows}
    current = by_id[trial]["candidate"]
    baseline = copy.deepcopy(current if ablate else by_id["base"]["candidate"])
    if ablate:
        baseline.pop("feature_code")
    tool = "ablate_feature_code" if ablate else "validate_recipe_pair"
    action = {"tool": tool, "trial_id": trial}
    result = {"trial_id": research_id, "tool": tool, "status": "ok", "action": action,
              "validation_plan": {"available": True, "folds_created": len(gains)},
              "evaluations": {"candidate": [], "baseline": []}}
    if ablate:
        result.update(baseline_recipe=baseline, baseline_record_id="locked_without_code")
    else:
        action["baseline_trial_id"] = "base"
    summary = []
    for index, gain in enumerate(gains):
        fold, split = f"fold_{index}", f"secondary_{index}"
        for side, recipe in (("candidate", current), ("baseline", baseline)):
            score = .5 if side == "baseline" else .5 + (-gain if metric == "rmse" else gain)
            identity = {"recipe": effective_config(recipe, **context), "split_hash": split,
                        "seed": 17, "threads": 1, "memory_mb": 1024, "time_cap_seconds": 20.}
            result["evaluations"][side].append({"fold_id": fold, "split_hash": split,
                "fit_trial_id": f"{research_id}_{fold}_{side}", "status": "ok", "metric": metric,
                "score": score, "execution_identity": identity,
                "execution_identity_sha256": digest(identity)})
        summary.append({"fold_id": fold, "split_hash": split, "utility_gain": gain,
                        "candidate_status": "ok", "parent_status": "ok"})
    result["diagnostics"] = {"validation_audit": {"available": True,
        "paired_folds": len(gains), "missing_or_failed_folds": 0, "folds": summary}}
    return result


def decision(rows, results, *, trial="coded", metric="macro_f1"):
    state = build_decision_state(rows, results, task_type=(
        "regression" if metric == "rmse" else "classification"), metric=metric)
    candidate = next(row["candidate"] for row in rows if row["trial_id"] == trial)
    return state, candidate_decision(candidate, state)


def descendant(rows, *, remove_code=False):
    row = copy.deepcopy(rows[1])
    row.update(trial_id="descendant", origin="builtin")
    row["candidate"]["parent_id"] = "coded"
    row["candidate"]["params"]["num_leaves"] = 16
    if remove_code:
        row["candidate"].pop("feature_code")
    rows.append(row)


class GeneratedCodeSelectionTests(unittest.TestCase):
    def test_positive_other_recipe_comparison_does_not_establish_code_benefit(self):
        for metric in ("macro_f1", "rmse"):
            with self.subTest(metric=metric):
                rows = history()
                _, receipt = decision(rows, [comparison(rows, metric=metric)], metric=metric)
                self.assertEqual(receipt["state"], "inconclusive")
                self.assertFalse(receipt["eligible_for_final_comparison"])
                self.assertEqual(receipt["code_ablation_state"], "untested")
                self.assertEqual(receipt["missing_evidence"], ["positive_exact_recipe_code_ablation"])

    def test_positive_matched_ablation_is_sufficient_for_sealed_comparison_not_publication(self):
        for metric in ("macro_f1", "rmse"):
            with self.subTest(metric=metric):
                rows = history()
                _, receipt = decision(rows, [comparison(rows, ablate=True, metric=metric)], metric=metric)
                self.assertEqual(receipt["state"], "secondary_confirmed")
                self.assertEqual(receipt["code_ablation_state"], "secondary_confirmed")
                self.assertEqual(receipt["missing_evidence"], [])
                self.assertTrue(receipt["eligible_for_final_comparison"])
                self.assertFalse(receipt["publication_authorized"])

    def test_negative_ablation_is_sticky_despite_later_positive_comparisons(self):
        rows = history()
        results = [comparison(rows, ablate=True, gains=(-.01, -.02)),
                   comparison(rows, research_id="research_1"),
                   comparison(rows, ablate=True, research_id="research_2")]
        _, receipt = decision(rows, results)
        self.assertEqual(receipt["state"], "rejected")
        self.assertEqual(receipt["code_ablation_state"], "rejected")
        self.assertFalse(receipt["eligible_for_final_comparison"])

    def test_any_negative_exact_comparison_blocks_even_positive_ablation(self):
        rows = history()
        results = [comparison(rows, gains=(-.01, .02)),
                   comparison(rows, ablate=True, research_id="research_1")]
        _, receipt = decision(rows, results)
        self.assertEqual(receipt["code_ablation_state"], "secondary_confirmed")
        self.assertEqual(receipt["state"], "rejected")
        self.assertFalse(receipt["eligible_for_final_comparison"])

    def test_builtin_descendant_retaining_rejected_code_needs_own_ablation(self):
        rows = history()
        negative = comparison(rows, ablate=True, gains=(-.01, -.02))
        descendant(rows)
        results = [negative, comparison(rows, trial="descendant", research_id="research_1")]
        _, receipt = decision(rows, results, trial="descendant")
        self.assertFalse(receipt["eligible_for_final_comparison"])
        self.assertEqual(receipt["negative_ancestor_refs"][0]["trial_id"], "coded")
        results.append(comparison(rows, trial="descendant", ablate=True, research_id="research_2"))
        _, receipt = decision(rows, results, trial="descendant")
        self.assertTrue(receipt["eligible_for_final_comparison"])
        self.assertEqual(receipt["negative_ancestor_refs"][0]["trial_id"], "coded")

    def test_positive_ancestor_does_not_pass_its_code_to_a_changed_recipe(self):
        rows = history()
        positive = comparison(rows, ablate=True)
        descendant(rows)
        _, receipt = decision(rows, [positive, comparison(rows, trial="descendant",
                             research_id="research_1")], trial="descendant")
        self.assertFalse(receipt["eligible_for_final_comparison"])
        self.assertEqual(receipt["code_ablation_state"], "untested")

    def test_removing_code_clears_component_requirement_but_not_primary_only_guard(self):
        rows = history()
        negative = comparison(rows, ablate=True, gains=(-.01, -.02))
        descendant(rows, remove_code=True)
        _, receipt = decision(rows, [negative], trial="descendant")
        self.assertFalse(receipt["eligible_for_final_comparison"])
        self.assertFalse(receipt["requires_code_ablation"])
        self.assertEqual(receipt["code_ablation_state"], "not_required")
        _, receipt = decision(rows, [negative, comparison(rows, trial="descendant",
                             research_id="research_1")], trial="descendant")
        self.assertTrue(receipt["eligible_for_final_comparison"])

    def test_failed_partial_or_nonmatching_ablation_cannot_promote(self):
        changes = [lambda result: result.update(budget_stopped_before_fold="fold_1"),
            lambda result: result["evaluations"]["candidate"][0].update(status="timeout"),
            lambda result: result["baseline_recipe"]["params"].update(num_leaves=99),
            lambda result: result["evaluations"]["candidate"][0].update(execution_identity_sha256="bad")]
        for change in changes:
            with self.subTest(change=change):
                rows = history()
                ablation = comparison(rows, ablate=True)
                change(ablation)
                _, receipt = decision(rows, [ablation, comparison(rows, research_id="research_1")])
                self.assertFalse(receipt["eligible_for_final_comparison"])
                self.assertEqual(receipt["code_ablation_state"], "inconclusive")

    def test_unseen_code_recipe_has_explicit_requirement(self):
        rows = history()
        state, _ = decision(rows, [])
        candidate = copy.deepcopy(rows[1]["candidate"])
        candidate["feature_code"] += "\n# another program\n"
        receipt = candidate_decision(candidate, state)
        self.assertEqual(receipt["state"], "untested")
        self.assertEqual(receipt["generated_code_sha256"], hashlib.sha256(candidate["feature_code"].encode()).hexdigest())
        self.assertTrue(receipt["requires_code_ablation"])
        self.assertFalse(receipt["eligible_for_final_comparison"])

    def test_plain_parameter_candidate_preserves_existing_positive_pair_rule(self):
        rows = history()
        rows[1]["candidate"].pop("feature_code")
        _, receipt = decision(rows, [comparison(rows)])
        self.assertTrue(receipt["eligible_for_final_comparison"])
        self.assertEqual(receipt["code_ablation_state"], "not_required")

    def test_special_tasks_do_not_require_or_suggest_unsupported_code_ablation(self):
        for task_type, metric, family in (("ranking", "ndcg@10", "lightgbm_ranker"),
                ("clustering", "silhouette", "kmeans"), ("anomaly_detection", "roc_auc", "ecod")):
            with self.subTest(task_type=task_type):
                candidate = {"family": family, "params": {}, "features": {}, "feature_code": CODE}
                rows = [{"trial_id": "special", "candidate": candidate, "origin": "llm",
                         "status": "ok", "score": .7, "split_hash": "primary"}]
                state = build_decision_state(rows, [], task_type=task_type, metric=metric)
                receipt = candidate_decision(candidate, state)
                self.assertFalse(receipt["requires_code_ablation"])
                self.assertEqual(receipt["missing_evidence"], [])
                item = decision_options(state, [{"fact_id": "special:score", "value": .7}])["items"][0]
                self.assertNotIn("ablate_feature_code", item["options"])

    def test_options_explain_missing_ablation_without_inventing_visible_evidence(self):
        rows = history()
        state, receipt = decision(rows, [comparison(rows)])
        for facts in ([], [{"fact_id": "coded:score", "value": .7}]):
            options = decision_options(state, facts)
            item = next(item for item in options["items"]
                        if item["recipe_fingerprint"] == receipt["recipe_fingerprint"])
            self.assertTrue(item["requires_code_ablation"])
            self.assertEqual(item["missing_evidence"], ["positive_exact_recipe_code_ablation"])
            self.assertEqual("ablate_feature_code" in item["options"], bool(facts))

    def test_inputs_remain_unchanged_and_receipts_are_strict_json(self):
        rows = history()
        results = [comparison(rows, ablate=True)]
        before = copy.deepcopy((rows, results))
        state, receipt = decision(rows, results)
        self.assertEqual((rows, results), before)
        json.dumps({"state": state, "receipt": receipt}, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
