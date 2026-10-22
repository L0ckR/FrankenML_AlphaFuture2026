"""Standalone synthetic tests: no production imports, model fits or network."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "staged_source"))
from frankenml_evidence_memory import (inspect_generated_code, research_memory,
                                      research_memory_archive, sha256)


def history():
    return [
        {"trial_id": "parent", "origin": "builtin", "status": "ok", "score": .7, "utility": .7,
         "split_hash": "same", "candidate": {"family": "any", "params": {"setting": .2}}},
        {"trial_id": "child", "origin": "llm", "status": "ok", "score": .6, "utility": .6,
         "split_hash": "same", "candidate": {"family": "any", "parent_id": "parent",
            "params": {"setting": .3}, "feature_code": "def transform(X):\n    return X.copy()\n"}},
        {"trial_id": "later", "origin": "builtin", "status": "ok", "score": .8, "utility": .8,
         "split_hash": "same", "candidate": {"family": "any", "parent_id": "child"}}]


def result(index=0, gains=(-.1, .2), baseline="parent", criterion=None):
    row = {"trial_id": f"research_{index}", "tool": "validate_recipe_pair", "status": "ok",
           "action": {"trial_id": "child", "baseline_trial_id": baseline,
                      "reason": "Reject the idea if any fold has a negative gain."},
           "diagnostics": {"validation_audit": {"scope": "primary_training_only",
               "paired_folds": len(gains), "missing_or_failed_folds": 0,
               "mean_utility_gain": sum(gains)/len(gains), "min_utility_gain": min(gains),
               "folds": [{"fold_id": f"fold_{i}", "split_hash": f"split_{i}",
                          "utility_gain": gain, "candidate_status": "ok", "parent_status": "ok"}
                         for i, gain in enumerate(gains)]}}}
    if criterion is not None:
        row["action"]["acceptance_criterion"] = criterion
    return row


class EvidenceMemoryTests(unittest.TestCase):
    def test_full_archive_never_replaces_negative_with_another_baseline(self):
        results = [result(), result(1, gains=(.2, .3), baseline="different")]
        archive = research_memory_archive(history(), results)
        rows = archive["secondary_comparisons"]
        self.assertEqual(len(rows), 2)
        self.assertTrue(rows[0]["contains_negative_gain"])
        self.assertFalse(rows[1]["contains_negative_gain"])
        self.assertEqual([r["baseline_trial_id"] for r in rows], ["parent", "different"])
        self.assertEqual([f["utility_gain"] for f in rows[0]["folds"]], [-.1, .2])
        self.assertFalse(archive["causal_contribution_established"])

    def test_freeform_criterion_is_preserved_without_machine_interpretation(self):
        r = result()
        acceptance = research_memory_archive(history(), [r])["secondary_comparisons"][0]["acceptance"]
        self.assertEqual(acceptance["freeform_reason"], r["action"]["reason"])
        self.assertEqual(acceptance["evaluation"], "not_structured")
        self.assertFalse(acceptance["machine_evaluated"])
        self.assertFalse(acceptance["freeform_machine_interpreted"])
        r["action"].pop("reason")
        self.assertIsNone(research_memory_archive(history(), [r])["secondary_comparisons"][0]["acceptance"]["freeform_reason"])

    def test_explicit_criterion_has_strict_threshold_and_requires_complete_folds(self):
        criterion = {"minimum_utility_gain": 0., "require_all_folds": True}
        for gains, expected in [((.1, .2), "passed"), ((0., .2), "failed"), ((-.1, .2), "failed")]:
            row = result(gains=gains, criterion=criterion)
            got = research_memory_archive(history(), [row])["secondary_comparisons"][0]["acceptance"]
            self.assertEqual(got["evaluation"], expected)
            self.assertTrue(got["machine_evaluated"])
            self.assertEqual(got["comparison"], ">")
        row = result(criterion=criterion)
        row["diagnostics"]["validation_audit"]["missing_or_failed_folds"] = 1
        got = research_memory_archive(history(), [row])["secondary_comparisons"][0]["acceptance"]
        self.assertEqual(got["evaluation"], "insufficient_evidence")
        self.assertFalse(got["machine_evaluated"])
        row = result(criterion={**criterion, "require_all_folds": False})
        self.assertEqual(research_memory_archive(history(), [row])["secondary_comparisons"][0]["acceptance"]["evaluation"], "passed")

    def test_duplicate_fold_or_invalid_criterion_never_passes(self):
        row = result(criterion={"minimum_utility_gain": 0., "require_all_folds": "yes"})
        self.assertEqual(research_memory_archive(history(), [row])["secondary_comparisons"][0]["acceptance"]["evaluation"], "invalid_structured_criterion")
        row = result(gains=(.1, .2), criterion={"minimum_utility_gain": 0., "require_all_folds": True})
        row["diagnostics"]["validation_audit"]["folds"][1]["fold_id"] = "fold_0"
        self.assertEqual(research_memory_archive(history(), [row])["secondary_comparisons"][0]["acceptance"]["evaluation"], "insufficient_evidence")
        row["diagnostics"]["validation_audit"]["folds"][1].pop("fold_id")
        self.assertEqual(research_memory_archive(history(), [row])["secondary_comparisons"][0]["acceptance"]["evaluation"], "insufficient_evidence")

    def test_bounded_views_protect_latest_llm_delta_and_explicitly_count_omissions(self):
        records = history()
        results = [result(i) for i in range(80)]
        original = copy.deepcopy((records, results))
        archive = research_memory_archive(records, results)
        for limit in (1600, 4000, 8000, 18000):
            with self.subTest(limit=limit):
                view = research_memory(records, results, ["unrelated"], limit)
                self.assertLessEqual(len(json.dumps(view, ensure_ascii=False)), limit)
                latest = view["latest_llm_parent_comparison"]
                self.assertEqual((latest["trial_id"], latest["parent_id"]), ("child", "parent"))
                self.assertAlmostEqual(latest["utility_delta"], -.1)
                self.assertEqual(latest["parent_score"], .7)
                self.assertEqual(view["archive_sha256"], sha256(archive))
                self.assertEqual(view["adverse_comparisons_visible"] + view["omitted_adverse"]["count"], 80)
                self.assertFalse(view["all_adverse_comparisons_visible"])
                selected = {r["source_index"] for r in view["negative_secondary_comparisons"]}
                omitted = [{"source_index": r["source_index"], "trial_id": r["trial_id"], "result_sha256": r["result_sha256"]}
                           for r in archive["secondary_comparisons"] if r["source_index"] not in selected]
                self.assertEqual(view["omitted_adverse"]["identity_sha256"], sha256(omitted))
        self.assertEqual((records, results), original)

    def test_no_comparison_is_invented_across_different_splits(self):
        records = history()
        records[1]["split_hash"] = "different"
        value = research_memory(records, [], limit=1600)["latest_llm_parent_comparison"]
        self.assertFalse(value["comparison_available"])
        self.assertIsNone(value["utility_delta"])
        records[1]["status"] = "error"
        self.assertFalse(research_memory(records, [], limit=1600)["latest_llm_parent_comparison"]["comparison_available"])

    def test_canonical_archive_links_every_input_and_preserves_repeated_ids(self):
        records, results = history(), [result(), result()]
        archive = research_memory_archive(records, results)
        self.assertEqual([r["source_index"] for r in archive["secondary_comparisons"]], [0, 1])
        reordered_keys = json.loads(json.dumps(records, sort_keys=True))
        self.assertEqual(sha256(archive), sha256(research_memory_archive(reordered_keys, results)))
        records[-1]["extra_note"] = "not selected but part of the source history"
        changed = research_memory_archive(records, results)
        self.assertNotEqual(archive["history_sha256"], changed["history_sha256"])
        self.assertNotEqual(sha256(archive), sha256(changed))
        self.assertEqual(changed["code_ancestry_nodes"][-1]["parent_id"], "child")
        self.assertEqual(len(changed["code_ancestry_nodes"]), len(records))

    def test_relevant_negative_is_prioritized_without_erasing_unrelated_ones(self):
        results = [result(0, baseline="important")] + [result(i) for i in range(1, 20)]
        view = research_memory(history(), results, ["important"], 4000)
        self.assertEqual(view["negative_secondary_comparisons"][0]["baseline_trial_id"], "important")
        self.assertEqual(view["adverse_comparisons_total"], 20)
        self.assertGreater(view["omitted_adverse"]["count"], 0)

    def test_exact_unicode_crlf_pages_reconstruct_source_including_long_line(self):
        source = "# α\r\n" + "x = '" + "я" * 100 + "'\n" + "return x"
        record = {"trial_id": "code", "candidate": {"feature_code": source}, "feature_applied": True,
                  "metadata": {"features": {"n_input_features": 42, "n_output_features": 43},
                               "feature_delta": {"added": 1}}}
        position, pieces = {"start_line": 1, "start_column": 0}, []
        for _ in range(30):
            page = inspect_generated_code(record, max_lines=2, chars=13, **position)
            self.assertLessEqual(len(page["code"]), 13)
            self.assertEqual(page["code"], source[page["start_offset"]:page["end_offset"]])
            self.assertEqual(page["page_sha256"], hashlib.sha256(page["code"].encode()).hexdigest())
            pieces.append(page["code"])
            if page["continuation"] is None:
                break
            position = page["continuation"]
        self.assertEqual("".join(pieces), source)
        self.assertEqual(page["source_sha256"], hashlib.sha256(source.encode()).hexdigest())
        self.assertEqual(page["total_lines"], 3)
        self.assertEqual(page["feature_delta"]["recorded_delta"], {"added": 1})
        self.assertFalse(page["source_reconstructed"])

    def test_missing_source_is_not_synthesized_from_hash_and_mismatch_is_explicit(self):
        reference = "0" * 64
        record = {"trial_id": "only-hash", "candidate": {"feature_code_sha256": reference}}
        self.assertFalse(inspect_generated_code(record)["available"])
        self.assertIsNone(inspect_generated_code(record)["code"])
        record["candidate"]["feature_code"] = "pass\n"
        page = inspect_generated_code(record)
        self.assertFalse(page["reference_matches_source"])
        self.assertEqual(page["recorded_reference_sha256"], reference)

    def test_code_inspection_bounds_and_empty_source(self):
        record = {"candidate": {"feature_code": "a\nb\n"}}
        page = inspect_generated_code(record, start_line=2, max_lines=1)
        self.assertEqual(page["code"], "b\n")
        self.assertFalse(page["truncated"])
        for kwargs in ({"start_line": 0}, {"max_lines": 0}, {"chars": 0},
                       {"start_column": -1}, {"start_line": 5}, {"start_column": 20}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                inspect_generated_code(record, **kwargs)
        self.assertEqual(inspect_generated_code({"candidate": {"feature_code": ""}})["code"], "")


if __name__ == "__main__":
    unittest.main()
