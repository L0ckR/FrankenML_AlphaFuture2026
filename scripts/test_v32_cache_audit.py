"""Independent synthetic cache-evidence review: JSON only; no model/API fits."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import audit_v32_tools as audit
from test_v30_tools import fixture, write

ARCHIVE = "a" * 64


def cache_fixture(path):
    """An admitted pair reuses prior exact fits with benign recipe metadata.

    The physical baseline belongs to an earlier identically configured primary
    alias. Both original candidate metadata and the first uncached use remain
    persisted. The later anchor is semantically identical, not text-identical.
    """
    trials, state, pair = fixture(path)
    alias = copy.deepcopy(trials[0]); alias["trial_id"] = "a_earlier"
    alias["candidate"].update(name="earlier measured anchor", reason="earlier proposal metadata")
    trials.append(alias)
    state["trials"][alias["trial_id"]] = "k_a_earlier"
    state["recipes"]["k_a_earlier"] = {**copy.deepcopy(state["recipes"]["k_a"]),
        "recipe_fingerprint": "k_a_earlier", "eligible_for_final_comparison": False,
        "admission_state": "untested"}
    first = copy.deepcopy(pair); first["trial_id"] = "pair_original"
    first["action"]["baseline_trial_id"] = "a_earlier"
    first.update(new_training_performed=True, actual_model_fits=4, reused_model_fits=0)
    pair.update(new_training_performed=False, actual_model_fits=0, reused_model_fits=4)
    for side in ("baseline", "candidate"):
        for index, row in enumerate(pair["evaluations"][side]):
            physical = path / "research_fits" / row["fit_trial_id"] / "evidence.json"
            fit = json.loads(physical.read_text())
            if side == "baseline":
                fit["candidate"] = copy.deepcopy(alias["candidate"])
            fit["training_started"] = True
            fit["execution"] = {"status": "ok", "returncode": 0}
            fit["metadata"] = {**fit.get("metadata", {}), "cooperative_deadline_reached": False}
            write(physical, fit)
            for current, cached in ((row, True), (first["evaluations"][side][index], False)):
                current.update(cached_fit=cached, source_record_sha256=audit.canonical_sha(fit),
                    time_cap_seconds=current["execution_identity"]["time_cap_seconds"],
                    completion_evidence={"complete": True, "cooperative_deadline_reached": False})
    write(path / "trials.json", trials); write(path / "decision_state.json", state)
    results = json.loads((path / "research_results.json").read_text())
    write(path / "research_results.json", [results[0], first, pair])
    return trials, pair, first


def mutate_source(path, pair, first, side="baseline", index=0, mutate=None, refresh=False):
    row = pair["evaluations"][side][index]
    source = path / "research_fits" / row["fit_trial_id"] / "evidence.json"
    value = json.loads(source.read_text()); mutate(value); write(source, value)
    if refresh:
        for item in (row, first["evaluations"][side][index]):
            item["source_record_sha256"] = audit.canonical_sha(value)
    results = json.loads((path / "research_results.json").read_text())
    write(path / "research_results.json", [results[0], first, pair])


class SecondaryCacheAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        binding = patch.object(audit, "V32_ARCHIVE_SHA256", ARCHIVE)
        binding.start(); self.addCleanup(binding.stop)

    def check(self, expected):
        result = audit.audit_run(self.path, archive_sha256=ARCHIVE)
        self.assertIs(result["integrity"]["passed"], expected, result["integrity"])
        # Ensemble admission uses the same private whole-recipe adapter.
        ensemble = audit.audit_ensembles(self.path, archive_sha256=ARCHIVE)
        self.assertIs(ensemble["integrity"]["passed"], expected, ensemble["integrity"])
        return result

    def test_cached_exact_execution_allows_benign_candidate_metadata(self):
        cache_fixture(self.path)
        result = self.check(True)
        raw = result["raw_before_v32_normalization_extension"]
        self.assertFalse(raw["integrity"]["passed"])
        self.assertTrue(any(error.get("detail") == "physical_paired_fit_unverified"
            for error in raw["integrity"]["errors"]))

    def test_source_hash_is_required_not_invented_from_current_recipe(self):
        for change in ("missing", "wrong"):
            with self.subTest(change=change):
                _, pair, first = cache_fixture(self.path)
                row = pair["evaluations"]["baseline"][0]
                if change == "missing": row.pop("source_record_sha256")
                else: row["source_record_sha256"] = "0" * 64
                results = json.loads((self.path / "research_results.json").read_text())
                write(self.path / "research_results.json", [results[0], first, pair])
                self.check(False)

    def test_physical_source_changes_require_matching_original_hash(self):
        _, pair, first = cache_fixture(self.path)
        mutate_source(self.path, pair, first,
            mutate=lambda value: value["candidate"].update(reason="tampered after recording"))
        self.check(False)

    def test_semantic_recipe_change_is_not_metadata_even_with_refreshed_hash(self):
        for key, value in (("params", {"alpha": 999.}), ("features", {"missing_count": True}),
                           ("target_transform", "log1p"), ("feature_code", "def transform(X): return X * 2")):
            with self.subTest(key=key):
                _, pair, first = cache_fixture(self.path)
                mutate_source(self.path, pair, first,
                    mutate=lambda source: source["candidate"].update({key: value}), refresh=True)
                self.check(False)

    def test_split_resource_or_execution_identity_cannot_be_changed(self):
        for key, value in (("split_hash", "other"), ("threads", 2), ("memory_mb", 2048),
                           ("seed", 2), ("time_cap_seconds", 15.)):
            with self.subTest(key=key):
                _, pair, first = cache_fixture(self.path)
                def change(source):
                    if key == "split_hash": source[key] = value
                    else: source["execution_settings"][key] = value
                mutate_source(self.path, pair, first, mutate=change, refresh=True)
                self.check(False)

    def test_failed_or_capacity_limited_source_cannot_be_admitted_from_cache(self):
        for field in ("failed", "training", "deadline", "tabm_deadline", "capacity"):
            with self.subTest(field=field):
                _, pair, first = cache_fixture(self.path)
                def change(source):
                    if field == "failed": source["status"] = "timeout"
                    elif field == "training": source["training_completed"] = False
                    elif field == "deadline": source["metadata"]["cooperative_deadline_reached"] = True
                    elif field == "tabm_deadline": source["metadata"]["tabm"] = {"stop_reason": "deadline"}
                    else: source["metadata"]["fit_capacity_complete"] = False
                mutate_source(self.path, pair, first, mutate=change, refresh=True)
                self.check(False)

    def test_cache_hit_without_original_uncached_use_fails(self):
        _, pair, _ = cache_fixture(self.path)
        results = json.loads((self.path / "research_results.json").read_text())
        write(self.path / "research_results.json", [results[0], pair])
        self.check(False)

    def test_original_cache_source_ancestry_cannot_disappear(self):
        trials, pair, first = cache_fixture(self.path)
        trials[-1]["candidate"]["parent_id"] = "missing_original_source_ancestor"
        write(self.path / "trials.json", trials)
        for index in range(2):
            mutate_source(self.path, pair, first, index=index,
                mutate=lambda source: source["candidate"].update(parent_id="missing_original_source_ancestor"),
                refresh=True)
        self.check(False)

    def test_missing_primary_ancestry_stays_failure(self):
        trials, _, _ = cache_fixture(self.path)
        trials[0]["candidate"]["parent_id"] = "missing_ancestor"
        write(self.path / "trials.json", trials)
        self.check(False)


if __name__ == "__main__": unittest.main()
