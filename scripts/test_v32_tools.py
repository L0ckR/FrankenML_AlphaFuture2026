"""Synthetic JSON-only V32 audit tests: no production imports/API/model fits."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import audit_v32_tools as audit
import audit_v30_tools as frozen
import v19_benchmark_adapter as research_legacy
from test_v29_tools import neural_fixture, old, write, complete
from test_v30_tools import fixture as ensemble_fixture

ARCHIVE = "a" * 64


def compact_wire(events):
    for context in [row for row in events if row.get("event") == "request_context"]:
        digest = hashlib.sha256(json.dumps(context["payload"], ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
        context["payload_sha256"] = digest
        for row in events:
            if row.get("event") == "request" and row.get("call") == context.get("call"):
                row["payload_sha256"] = digest


def anchor_only(path, trials):
    for row in trials:
        row.setdefault("semantic_fingerprint", "k_" + row["trial_id"])
        row.setdefault("effective_config", {k: v for k, v in row["candidate"].items() if k in audit._RECIPE_KEYS})
    state = {"task_context": {"task_type": "regression", "metric": "rmse"},
        "admission_context": {"anchor_trial_id": "a", "split_hashes": ["secondary0", "secondary1"],
            "validation_policy": {"minimum_mean_gain": 0.}},
        "trials": {row["trial_id"]: row["semantic_fingerprint"] for row in trials},
        "recipes": {row["semantic_fingerprint"]: {"fatal_validity_failure": False, "validity_state": "valid",
            "eligible_for_final_comparison": row["trial_id"] == "a", "admission_state": "anchor" if row["trial_id"] == "a" else "untested"}
            for row in trials}}
    write(path / "decision_state.json", state)
    write(path / "selection.json", {"selection_guard": {"eligible_trial_ids": ["a"]}})
    write(path / "submission_state.json", {"members": [{"trial_id": "a", "weight": 1.}]})
    write(path / "trials.json", trials)


def normalization_fixture(path, cleaning=None):
    trials, events = neural_fixture(path)
    compact_wire(events)
    response = next(row for row in events if row.get("event") == "response")
    raw = json.loads(response["response"])["candidates"][0]
    raw["cleaning"] = copy.deepcopy(cleaning)
    response["response"] = json.dumps({"candidates": [raw]})
    candidate = next(row for row in events if row.get("event") == "proposals")["accepted"][0]
    resolved = {key: value for key, value in raw.items() if key in audit._RECIPE_KEYS}
    normalized = {key: value for key, value in candidate.items() if key in audit._RECIPE_KEYS}
    receipt = {"schema_version": 1, "stage": "planner_acceptance_before_queue",
        "raw_proposal_sha256": audit.canonical_sha(raw), "resolved_recipe_sha256": audit.canonical_sha(resolved),
        "normalized_recipe_sha256": audit.canonical_sha(normalized), "raw_parent_id": None,
        "proposal_index": 0, "call": 1, "request_sha256": "1" * 64,
        "documented_normalizations": [{"path": "cleaning", "rule": "cleaning_disabled_omitted",
            "source_value": copy.deepcopy(cleaning), "destination": "absent"}]}
    candidate["proposal_provenance"] = copy.deepcopy(receipt)
    trials[1]["candidate"]["proposal_provenance"] = copy.deepcopy(receipt)
    events.append({"event": "proposal_normalized", "provenance": copy.deepcopy(receipt)})
    write(path / "llm_events.jsonl", events); anchor_only(path, trials)
    return trials, events, raw


def transfer_fixture(path):
    parent = {"trial_id": "a", "candidate": old.recipe(1.), "status": "ok", "origin": "builtin",
        "purpose": "primary_search", "worker_started": True, "training_started": True, "training_completed": True,
        "score": .6, "utility": -.6, "split_hash": "primary", "semantic_fingerprint": "a" * 16,
        "execution": {"status": "ok", "returncode": 0}}
    action = {"tool": "propose_family_transfer", "source_trial_id": "a", "family": "xgboost",
        "params": {"max_depth": 4}, "reason": "A different learner with the same measured representation",
        "evidence_claims": [{"fact_id": "a:score", "value": .6}]}
    facts = copy.deepcopy(action["evidence_claims"])
    events = old.wire(1, {"observed_facts": facts}, raw_action=copy.deepcopy(action)); compact_wire(events)
    proof = {"call": 1, "request_sha256": "1" * 64, "observed_facts_sha256": old.audit.sha(facts), "passed": True}
    events.append({"event": "research_action_proposed", "action": {**copy.deepcopy(action), "evidence_audit": proof}})
    representation = {key: value for key, value in parent["candidate"].items() if key in audit._REPRESENTATION_KEYS}
    source_recipe = {"family": "linear", "params": {"alpha": 1.}, **representation}
    candidate = {"family": "xgboost", "params": {"max_depth": 4}, **representation,
        "parent_id": "a", "reference_ids": [], "origin": "llm", "evidence_audit": proof,
        "evidence_claims": facts, "family_transfer": {"schema_version": 1, "tool": "propose_family_transfer",
            "source_trial_id": "a", "source_family": "linear", "destination_family": "xgboost",
            "source_recipe_sha256": audit.canonical_sha(source_recipe, ensure_ascii=True),
            "representation_sha256": audit.canonical_sha(representation, ensure_ascii=True),
            "source_split_hash": "primary", "source_semantic_fingerprint": "a" * 16,
            "training_counts_inherited": False, "new_training_required": True,
            "quality_promotion": False, "publication_authorized": False}}
    trial = {"trial_id": "transfer", "candidate": candidate, "status": "ok", "origin": "llm",
        "purpose": "primary_search", "worker_started": True, "training_started": True, "training_completed": True,
        "score": .5, "utility": -.5, "split_hash": "primary", "execution": {"status": "ok", "returncode": 0}}
    result = {"trial_id": "research_0", "tool": "propose_family_transfer", "status": "compiled",
        "initiator": "llm", "new_training_performed": False, "action": action, "evidence_audit": proof,
        "transfer_proposal": {"source_trial_id": "a", "family": "xgboost",
            "requires_primary_and_secondary_validation": True, "publication_authorized": False}}
    write(path / "llm_events.jsonl", events); write(path / "research_results.json", [result])
    anchor_only(path, [parent, trial]); complete(path)
    return [parent, trial], events, result


class V32ToolsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        bound = patch.object(audit, "V32_ARCHIVE_SHA256", ARCHIVE)
        bound.start(); self.addCleanup(bound.stop)

    def check(self, passed=True):
        result = audit.audit_run(self.path, archive_sha256=ARCHIVE)
        self.assertIs(result["integrity"]["passed"], passed, result["integrity"])
        json.dumps(result, allow_nan=False)
        return result

    def test_null_empty_and_explicit_none_cleaning_only_are_admissible(self):
        for cleaning in (None, {}, {"method": "none"}):
            with self.subTest(cleaning=cleaning):
                normalization_fixture(self.path, cleaning)
                result = self.check()
                self.assertFalse(result["raw_before_v32_normalization_extension"]["integrity"]["passed"])
                self.assertEqual(result["counts"]["verified_accepted_tabm_proposals"], 1)

    def test_wrong_or_unbuilt_archive_fails_closed(self):
        normalization_fixture(self.path)
        self.assertFalse(audit.audit_run(self.path, archive_sha256="b" * 64)["integrity"]["passed"])
        with patch.object(audit, "V32_ARCHIVE_SHA256", "UNBUILT_V32_ARCHIVE"):
            self.assertFalse(audit.audit_run(self.path)["integrity"]["passed"])

    def test_offline_wire_integrity_does_not_claim_live_mimo(self):
        _, events, _ = normalization_fixture(self.path)
        for row in events:
            if row.get("event") == "response":
                row["model_requested"] = "controlled-fixture"
                row["response_model"] = "offline-engine-run-fixture"
        write(self.path / "llm_events.jsonl", events)
        result = self.check()
        self.assertFalse(result["provider_identity"]["exact_mimo_identity"])
        self.assertEqual(result["counts"]["direct_live_llm_tabm_trials"], 0)
        self.assertEqual(result["raw_legacy_tool_counts"]["direct_live_llm_tabm_trials"], 1)
        for row in events:
            if row.get("event") == "response":
                row["model_requested"] = row["response_model"] = "mimo-v2.6-flash"
        self.assertTrue(audit.provider_identity(events)["exact_mimo_identity"])

    def test_each_normalization_identity_component_is_required(self):
        for field, value in (("raw_proposal_sha256", "0" * 64), ("resolved_recipe_sha256", "0" * 64),
            ("normalized_recipe_sha256", "0" * 64), ("proposal_index", 1), ("call", 2),
            ("request_sha256", "0" * 64), ("raw_parent_id", "a"), ("documented_normalizations", [])):
            with self.subTest(field=field):
                _, events, _ = normalization_fixture(self.path)
                candidate = next(row for row in events if row.get("event") == "proposals")["accepted"][0]
                candidate["proposal_provenance"][field] = value
                write(self.path / "llm_events.jsonl", events)
                self.check(False)

    def test_missing_or_duplicate_normalization_event_is_failure(self):
        for duplicate in (False, True):
            _, events, _ = normalization_fixture(self.path)
            row = next(row for row in events if row.get("event") == "proposal_normalized")
            if duplicate:
                events.append(copy.deepcopy(row))
            else:
                events.remove(row)
            write(self.path / "llm_events.jsonl", events)
            self.check(False)

    def test_active_or_malformed_cleaning_may_never_disappear(self):
        for cleaning in ({"method": "mad"}, {"method": "none", "max_fraction": .05}, False, [], "none"):
            with self.subTest(cleaning=cleaning):
                normalization_fixture(self.path, cleaning)
                self.check(False)

    def test_noop_exception_does_not_authorize_other_changes_even_with_updated_trace(self):
        for key, value in (("target_transform", "log1p"), ("class_weight_power", .5),
                           ("features", {"missing_count": True}), ("params", {"k": 16})):
            with self.subTest(field=key):
                _, events, _ = normalization_fixture(self.path)
                candidate = next(row for row in events if row.get("event") == "proposals")["accepted"][0]
                candidate[key] = value
                receipt = candidate["proposal_provenance"]
                receipt["normalized_recipe_sha256"] = audit.canonical_sha({k: v for k, v in candidate.items() if k in audit._RECIPE_KEYS})
                next(row for row in events if row.get("event") == "proposal_normalized")["provenance"] = copy.deepcopy(receipt)
                write(self.path / "llm_events.jsonl", events)
                self.check(False)

    def test_fact_or_wire_tampering_remains_failure(self):
        for field in ("facts", "payload"):
            _, events, _ = normalization_fixture(self.path)
            if field == "facts":
                next(row for row in events if row.get("event") == "proposals")["accepted"][0]["evidence_claims"][0]["value"] = 99.
            else:
                next(row for row in events if row.get("event") == "request_context")["payload"]["unexpected"] = True
            write(self.path / "llm_events.jsonl", events)
            self.check(False)

    def test_whole_ensemble_policy_and_pinned_sources_are_preserved(self):
        frozen_digest = hashlib.sha256(Path(frozen.__file__).read_bytes()).hexdigest()
        ensemble_fixture(self.path)
        self.check()
        self.assertTrue(audit.audit_ensembles(self.path, archive_sha256=ARCHIVE)["integrity"]["passed"])
        self.assertEqual(hashlib.sha256(Path(frozen.__file__).read_bytes()).hexdigest(), frozen_digest)
        (self.path / "research_fits/pair_c_0_candidate/evidence.json").unlink()
        self.check(False)

    def test_transfer_has_direct_live_action_and_exact_source_binding(self):
        transfer_fixture(self.path)
        result = self.check()["family_transfer"]
        self.assertEqual(len(result["accepted_actions"]), 1)
        self.assertEqual(len(result["compiled"]), 1)
        self.assertEqual(len(result["primary_trials"]), 1)
        self.assertEqual(result["primary_trials"][0]["source_trial_id"], "a")

    def test_transfer_missing_action_source_or_representation_changes_fail(self):
        for change in ("action", "source", "feature", "hash", "ancestry", "count", "leakage", "fingerprint", "training", "exit"):
            with self.subTest(change=change):
                trials, events, result = transfer_fixture(self.path)
                if change == "action":
                    events[:] = [row for row in events if row.get("event") != "research_action_proposed"]
                elif change == "source":
                    trials[0]["training_started"] = False
                elif change == "feature":
                    trials[1]["candidate"]["features"] = {"missing_count": True}
                elif change == "hash":
                    trials[1]["candidate"]["family_transfer"]["source_recipe_sha256"] = "0" * 64
                elif change == "ancestry":
                    trials[1]["candidate"]["reference_ids"] = ["missing"]
                elif change == "count":
                    trials[1]["candidate"]["family_transfer"]["training_counts_inherited"] = True
                elif change == "leakage":
                    trials[0]["target_leakage_detected"] = True
                elif change == "fingerprint":
                    trials[0].pop("semantic_fingerprint")
                    trials[1]["candidate"]["family_transfer"].pop("source_semantic_fingerprint")
                elif change == "training":
                    trials[1]["training_completed"] = False
                else:
                    trials[1]["execution"]["returncode"] = 2
                write(self.path / "trials.json", trials); write(self.path / "llm_events.jsonl", events)
                self.check(False)

    def test_transfer_cannot_be_selected_without_own_admission(self):
        transfer_fixture(self.path)
        write(self.path / "submission_state.json", {"members": [{"trial_id": "transfer", "weight": 1.}]})
        self.check(False)

    def test_transfer_schema_and_later_visible_fact_have_exact_legacy_supplement(self):
        trials, events, result = transfer_fixture(self.path)
        visible = {key: copy.deepcopy(result[key]) for key in ("trial_id", "tool", "status", "action")}
        facts = [{"fact_id": "research_0:status", "value": "compiled"}]
        later = old.wire(2, {"observed_facts": facts, "research_results": [visible]}, raw_action={})
        compact_wire(later)
        next(row for row in later if row.get("event") == "request")["evidence_summary"]["research_result_evidence"] = [visible]
        events.extend(later); write(self.path / "llm_events.jsonl", events)
        raw = research_legacy.audit_research(trials, events, [result], [], "adaptive")
        self.assertEqual({row["reason"] for row in raw["errors"]}, {"unknown_recipe_trial", "research_fact_source_mismatch"})
        original = {"research_audit": raw, "checks": {"research_evidence_integrity": False}}
        adapted = audit.supplement_research_audit(original, self.path, archive_sha256=ARCHIVE)
        self.assertTrue(adapted["research_audit"]["passed"], adapted["research_audit"])
        self.assertFalse(adapted["raw_before_v32_family_transfer_schema"]["passed"])
        self.assertEqual(original["research_audit"], raw)
        # A correct result-ID supplement must not repair a different visible value.
        next(row for row in events if row.get("event") == "request" and row.get("call") == 2)["evidence_summary"]["observed_facts"][0]["value"] = "ok"
        write(self.path / "llm_events.jsonl", events)
        changed = audit.supplement_research_audit(original, self.path, archive_sha256=ARCHIVE)
        self.assertFalse(changed["research_audit"]["passed"])
        self.assertEqual(changed["research_audit"]["errors"][0]["reason"], "research_fact_source_mismatch")

    def test_unavailable_transfer_is_verified_feedback_never_a_trained_proposal(self):
        trials, events, result = transfer_fixture(self.path)
        result.pop("transfer_proposal"); result.update(status="unavailable", error="Insufficient time for transfer and protected validation/refit work")
        write(self.path / "research_results.json", [result]); anchor_only(self.path, trials[:1])
        raw = research_legacy.audit_research(trials[:1], events, [result], [], "adaptive")
        adapted = audit.supplement_research_audit({"research_audit": raw}, self.path, archive_sha256=ARCHIVE)
        self.assertTrue(adapted["research_audit"]["passed"])
        proof = adapted["v32_family_transfer_schema_audit"]["source_proof"]
        self.assertEqual(len(proof["unavailable"]), 1)
        self.assertEqual(proof["compiled"], []); self.assertEqual(proof["primary_trials"], [])
        # A simultaneous claimed trained transfer is inconsistent with this refusal.
        write(self.path / "trials.json", trials)
        adapted = audit.supplement_research_audit({"research_audit": raw}, self.path, archive_sha256=ARCHIVE)
        self.assertFalse(adapted["research_audit"]["passed"])

    def test_new_auditor_never_modifies_frozen_global_intent_match(self):
        original = frozen.prior._intent_matches
        original_archive = frozen.V30_ARCHIVE_SHA256
        normalization_fixture(self.path); self.check()
        self.assertIs(frozen.prior._intent_matches, original)
        self.assertEqual(frozen.V30_ARCHIVE_SHA256, original_archive)


if __name__ == "__main__":
    unittest.main()
