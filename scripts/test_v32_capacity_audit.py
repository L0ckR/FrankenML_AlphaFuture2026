"""Derived capacity status audit: preserve raw fits; never admit truncated pairs."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import audit_v32_tools as audit
import run_v32_comparison as runner
from test_v30_tools import fixture, write, old
from test_v32_tools import compact_wire

ARCHIVE = "a" * 64


def capacity_fixture(path, *, marker="deadline"):
    trials, state, pair = fixture(path, selected=False)
    state["recipes"]["k_c"].update(eligible_for_final_comparison=False,
        admission_state="inconclusive", admission_research_ids=[])
    write(path / "decision_state.json", state)
    write(path / "selection.json", {"selection_guard": {"eligible_trial_ids": ["a"]}})
    pair.update(status="unavailable", new_training_performed=True, actual_model_fits=4, reused_model_fits=0)
    for side in ("candidate", "baseline"):
        for row in pair["evaluations"][side]:
            physical = path / "research_fits" / row["fit_trial_id"] / "evidence.json"
            fit = json.loads(physical.read_text())
            fit["training_started"] = True
            fit["execution"] = {"status": "ok", "returncode": 0}
            row.update(time_cap_seconds=row["execution_identity"]["time_cap_seconds"],
                cached_fit=False, completion_evidence={"complete": side == "candidate"})
            if side == "baseline":
                metadata = fit.setdefault("metadata", {})
                if marker == "deadline": metadata["cooperative_deadline_reached"] = True
                elif marker == "tabm_deadline": metadata["tabm"] = {"stop_reason": "deadline"}
                else: metadata["fit_capacity_complete"] = False
                row["status"] = "capacity_limited"
            row["source_record_sha256"] = audit.canonical_sha(fit)
            write(physical, fit)
    pair["diagnostics"] = {"validation_audit": {"available": False, "paired_folds": 0,
        "mean_utility_gain": None, "min_utility_gain": None, "std_utility_gain": None, "std_ddof": 0,
        "folds": [{"fold_id": "f" + str(i), "split_hash": "secondary" + str(i),
            "candidate_status": "ok", "parent_status": "capacity_limited", "utility_gain": None}
            for i in range(2)]}}
    results = json.loads((path / "research_results.json").read_text())
    write(path / "research_results.json", [results[0], pair])
    return trials, state, pair


def legacy_pipeline(path):
    old = runner.legacy(); _, base = old.helpers()
    base.evidence = audit.compact_payload_module(base.evidence, archive_sha256=ARCHIVE)
    rows = lambda name: json.loads((path / name).read_text())
    lines = lambda name: [json.loads(line) for line in (path / name).read_text().splitlines()] if (path / name).exists() else []
    raw = base.audit_research(rows("trials.json"), lines("llm_events.jsonl"), rows("research_results.json"),
        [json.loads(file.read_text()) for file in path.glob("research_fits/*/evidence.json")], lines("events.jsonl"), "adaptive")
    initial = {"research_audit": raw, "checks": {"research_evidence_integrity": raw["passed"]}, "llm_audit": {}}
    ensemble = audit.audit_ensembles(path, archive_sha256=ARCHIVE)
    initial = runner.modern().audit_module().supplement_frozen_audit(initial, ensemble)
    return initial


class CapacityStatusAuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup); self.path = Path(temp.name)
        binding = patch.object(audit, "V32_ARCHIVE_SHA256", ARCHIVE)
        binding.start(); self.addCleanup(binding.stop)

    def check(self, expected):
        original = legacy_pipeline(self.path)
        before = copy.deepcopy(original)
        value = audit.supplement_research_audit(original, self.path, archive_sha256=ARCHIVE)
        self.assertEqual(original, before)
        self.assertIs(value["research_audit"]["passed"], expected, value["research_audit"])
        return value, before

    def test_truthful_deadline_is_ineligible_evidence_not_corrupt_provenance(self):
        for marker in ("deadline", "tabm_deadline", "capacity"):
            with self.subTest(marker=marker):
                capacity_fixture(self.path, marker=marker)
                value, before = self.check(True)
                self.assertTrue(any(row["reason"] == "secondary_fit_provenance_mismatch"
                    for row in before["research_audit"]["errors"]))
                proof = audit.audit_run(self.path, archive_sha256=ARCHIVE)
                self.assertTrue(proof["integrity"]["passed"], proof["integrity"])
                self.assertFalse(proof["whole_recipe_admission"]["verified_own_admission"])

    def test_missing_physical_deadline_marker_does_not_authorize_projection(self):
        _, _, pair = capacity_fixture(self.path)
        row = pair["evaluations"]["baseline"][0]
        source = self.path / "research_fits" / row["fit_trial_id"] / "evidence.json"
        fit = json.loads(source.read_text()); fit["metadata"].pop("cooperative_deadline_reached")
        write(source, fit); row["source_record_sha256"] = audit.canonical_sha(fit)
        results = json.loads((self.path / "research_results.json").read_text())
        write(self.path / "research_results.json", [results[0], pair])
        self.check(False)

    def test_hash_score_identity_and_completion_tampering_stays_failure(self):
        for change in ("hash", "score", "identity", "completion", "cached", "recipe", "split", "resources"):
            with self.subTest(change=change):
                _, _, pair = capacity_fixture(self.path)
                row = pair["evaluations"]["baseline"][0]
                if change == "hash": row["source_record_sha256"] = "0" * 64
                elif change == "score": row["score"] += .1
                elif change == "identity": row["execution_identity"]["threads"] = 2
                elif change == "completion": row["completion_evidence"]["complete"] = True
                elif change == "cached": row["cached_fit"] = True
                else:
                    physical = self.path / "research_fits" / row["fit_trial_id"] / "evidence.json"
                    fit = json.loads(physical.read_text())
                    if change == "recipe": fit["candidate"]["features"] = {"mode": "unapproved"}
                    elif change == "split": fit["split_hash"] = "different_fold"
                    else: fit["execution_settings"]["memory_mb"] += 1
                    write(physical, fit)
                    row["source_record_sha256"] = audit.canonical_sha(fit)
                results = json.loads((self.path / "research_results.json").read_text())
                write(self.path / "research_results.json", [results[0], pair])
                self.check(False)

    def test_truthful_incomplete_feedback_is_verified_but_changed_value_stays_failure(self):
        _, _, pair = capacity_fixture(self.path)
        pair["trial_id"] = "research_capacity"
        results = json.loads((self.path / "research_results.json").read_text())
        write(self.path / "research_results.json", [results[0], pair])
        visible = {key: copy.deepcopy(pair[key]) for key in ("trial_id", "tool", "status", "action", "diagnostics")}
        facts = [{"fact_id": "research_capacity:status", "value": "unavailable"}]
        later = old.wire(2, {"observed_facts": facts, "research_results": [visible]})
        compact_wire(later)
        events = [json.loads(line) for line in (self.path / "llm_events.jsonl").read_text().splitlines()]
        events.extend(later); write(self.path / "llm_events.jsonl", events)
        self.check(True)
        request = next(row for row in events if row.get("event") == "request" and row.get("call") == 2)
        request["evidence_summary"]["observed_facts"][0]["value"] = "ok"
        write(self.path / "llm_events.jsonl", events)
        changed, _ = self.check(False)
        self.assertTrue(any(row["reason"] == "research_fact_source_mismatch"
            for row in changed["research_audit"]["errors"]))

    def test_truncated_pair_cannot_publish_even_if_decision_receipt_claims_pass(self):
        _, state, _ = capacity_fixture(self.path)
        state["recipes"]["k_c"].update(eligible_for_final_comparison=True,
            admission_state="secondary_confirmed", admission_research_ids=["pair_c"])
        write(self.path / "decision_state.json", state)
        write(self.path / "selection.json", {"selection_guard": {"eligible_trial_ids": ["a", "c"],
            "confirmation_used_for_search": False, "proposal_members": [{"trial_id": "c", "weight": 1.}],
            "decision": {"accepted": True}}})
        write(self.path / "submission_state.json", {"members": [{"trial_id": "c", "weight": 1.}]})
        self.assertFalse(audit.audit_run(self.path, archive_sha256=ARCHIVE)["integrity"]["passed"])


if __name__ == "__main__": unittest.main()
