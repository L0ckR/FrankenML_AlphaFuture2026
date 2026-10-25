"""Synthetic JSON-only V30 audit contracts: no model imports, fits or API."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import audit_v30_tools as audit

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("_v30_fixture", ROOT / "tests/test_audit_v27_ensembles.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
write = old.write


def fixture(path, *, selected=True, code=False, tool="propose_blend", oof=False):
    trials, compiled, events = old.fixture(path, tool, oof)
    # Actual V30 request content uses compact JSON; sorted recipe/fact hashes
    # retain their independent encodings.
    for context in [row for row in events if row.get("event") == "request_context"]:
        digest = hashlib.sha256(json.dumps(context["payload"], ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
        context["payload_sha256"] = digest
        for row in events:
            if row.get("event") == "request" and row.get("call") == context.get("call"):
                row["payload_sha256"] = digest
    write(path / "llm_events.jsonl", events)
    if code:
        source = "def transform(X):\n    return X.copy()\n"
        digest = hashlib.sha256(source.encode()).hexdigest()
        trials[1]["candidate"].update(feature_code=source, feature_code_sha256=digest)
        trials[1].update(feature_applied=True, feature_code_sha256=digest,
            feature_isolation={"filesystem_denied": True, "network_denied": True, "input_contains_labels": False})
        trials[2]["candidate"]["ensemble"]["members"][1]["recipe"].update(feature_code=source, feature_code_sha256=digest)
        worker = copy.deepcopy(trials[2]["candidate"]["ensemble"])
        worker["members"][1]["recipe"].pop("feature_code")
        trials[2]["metadata"]["ensemble_recipe_sha256"] = audit.sha(worker)
    for row in trials:
        row["effective_config"] = {k: copy.deepcopy(v) for k, v in row["candidate"].items()
                                   if k in audit.prior.RECIPE_KEYS}
        row["semantic_fingerprint"] = "k_" + row["trial_id"]
    state = {"task_context": {"task_type": "regression", "metric": "rmse"},
        "admission_context": {"anchor_trial_id": "a", "split_hashes": ["secondary0", "secondary1"],
            "validation_policy": {"minimum_mean_gain": 0., "minimum_mean_gain_relative": 0.,
                "max_fold_deterioration": 0., "max_fold_deterioration_relative": 0.}},
        "trials": {row["trial_id"]: row["semantic_fingerprint"] for row in trials}, "recipes": {}}
    for row in trials:
        key = row["semantic_fingerprint"]
        state["recipes"][key] = {"recipe_fingerprint": key, "fatal_validity_failure": False,
            "validity_state": "valid", "eligible_for_final_comparison": row["trial_id"] != "b",
            "admission_state": "anchor" if row["trial_id"] == "a" else "rejected" if row["trial_id"] == "b" else "secondary_confirmed",
            "code_ablation_state": "rejected" if code and row["trial_id"] == "b" else "not_required",
            "admission_research_ids": ["pair_c"] if row["trial_id"] == "c" else []}
    pair = {"trial_id": "pair_c", "tool": "validate_recipe_pair", "status": "ok",
        "action": {"tool": "validate_recipe_pair", "trial_id": "c", "baseline_trial_id": "a"},
        "validation_plan": {"available": True, "folds_created": 2}, "evaluations": {"candidate": [], "baseline": []}}
    folds = []
    for i in range(2):
        for side, row in (("candidate", trials[2]), ("baseline", trials[0])):
            identity = {"recipe": row["effective_config"], "split_hash": "secondary" + str(i),
                "seed": 1, "threads": 1, "memory_mb": 1024, "time_cap_seconds": 30.}
            fit_id = "pair_c_" + str(i) + "_" + side
            evaluation = {"fold_id": "f" + str(i), "fit_trial_id": fit_id, "split_hash": identity["split_hash"],
                "status": "ok", "score": .5 if side == "candidate" else .6, "metric": "rmse",
                "execution_identity": identity, "execution_identity_sha256": audit.sha(identity)}
            pair["evaluations"][side].append(evaluation)
            fit = copy.deepcopy(row)
            fit.update(trial_id=fit_id, purpose="secondary_validation", score=evaluation["score"],
                split_hash=identity["split_hash"], execution_settings={k: v for k, v in identity.items() if k != "recipe"})
            write(path / "research_fits" / fit_id / "evidence.json", fit)
        folds.append({"fold_id": "f" + str(i), "split_hash": "secondary" + str(i), "utility_gain": .1})
    pair["diagnostics"] = {"validation_audit": {"available": True, "paired_folds": 2, "folds": folds}}
    guard = {"confirmation_used_for_search": False, "eligible_trial_ids": ["a", "c"],
        "proposal_members": [{"trial_id": "c", "weight": 1.}], "decision": {"accepted": selected}}
    write(path / "selection.json", {"selection_guard": guard})
    write(path / "decision_state.json", state)
    write(path / "trials.json", trials)
    write(path / "research_results.json", [compiled, pair])
    write(path / "report.json", {"status": "completed", "requested_llm": True})
    write(path / "submission_state.json", {"members": [{"trial_id": "c" if selected else "a", "weight": 1.}]})
    return trials, state, pair


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)

    def check(self, expected=True):
        trace = audit.audit_run(self.path)
        ensemble = audit.audit_ensembles(self.path, archive_sha256=audit.V30_ARCHIVE_SHA256)
        for result in (trace, ensemble):
            self.assertIs(result["integrity"]["passed"], expected, result["integrity"])
        return trace, ensemble

    def test_weak_successful_component_allowed_with_own_paired_admission(self):
        fixture(self.path)
        trace, _ = self.check()
        members = trace["whole_recipe_admission"]["components"][0]["members"]
        self.assertFalse(members[1]["standalone_eligible"])
        self.assertEqual(members[1]["standalone_admission_state"], "rejected")
        self.assertEqual(trace["whole_recipe_admission"]["verified_own_admission"][0]["trial_id"], "c")

    def test_code_efficacy_rejection_allowed_only_inside_valid_ensemble(self):
        fixture(self.path, code=True)
        self.check()

    def test_tabm_member_extension_retains_locked_measured_epochs(self):
        trials, state, pair = fixture(self.path, selected=False)
        member = trials[1]
        member["candidate"].update(family="tabm", params={"k": 2, "max_epochs": 3})
        member.update(best_iteration=2, metadata={"tabm": {"neural_model_trained": True, "device": "cpu",
            "no_runtime_downloads": True, "best_epoch": 2, "preprocessing": {"fit_rows_source": "training_only"}}})
        recipe = {key: copy.deepcopy(value) for key, value in member["candidate"].items() if key in audit.prior.previous.RECIPE_KEYS}
        recipe["params"]["best_iteration"] = 2
        spec = trials[2]["candidate"]["ensemble"]
        spec["members"][1]["recipe"] = recipe
        trials[2]["metadata"]["ensemble_recipe_sha256"] = audit.sha(spec)
        for row in trials[2]["metadata"]["base_fit_records"]:
            if row["member_index"] == 1:
                row["family"] = "tabm"
        state["recipes"]["k_c"].update(eligible_for_final_comparison=False, admission_research_ids=[])
        write(self.path / "trials.json", trials); write(self.path / "decision_state.json", state)
        write(self.path / "selection.json", {"selection_guard": {"eligible_trial_ids": ["a"]}})
        # These old synthetic comparison fits refer to the earlier linear spec;
        # they are irrelevant to an unadmitted, unselected training attempt.
        for path in (self.path / "research_fits").glob("*/evidence.json"):
            path.unlink()
        results = json.loads((self.path / "research_results.json").read_text())
        write(self.path / "research_results.json", results[:1])
        self.check()
        spec["members"][1]["recipe"]["params"]["best_iteration"] = 3
        write(self.path / "trials.json", trials)
        self.check(False)

    def test_oof_and_stack_keep_atomic_grid_checks(self):
        for tool, oof in (("propose_blend", True), ("propose_stack", False)):
            with self.subTest(tool=tool):
                fixture(self.path, tool=tool, oof=oof)
                self.check()

    def test_unselected_unconfirmed_recipe_is_valid_observed_experiment(self):
        _, state, _ = fixture(self.path, selected=False)
        state["recipes"]["k_c"].update(eligible_for_final_comparison=False,
            admission_research_ids=[], admission_state="untested")
        write(self.path / "decision_state.json", state)
        write(self.path / "selection.json", {"selection_guard": {"eligible_trial_ids": ["a"]}})
        self.check()

    def test_selected_without_own_measured_pair_fails(self):
        _, state, _ = fixture(self.path)
        state["recipes"]["k_c"]["admission_research_ids"] = []
        write(self.path / "decision_state.json", state)
        self.check(False)

    def test_forged_positive_summary_without_physical_fit_fails(self):
        fixture(self.path)
        (self.path / "research_fits/pair_c_0_candidate/evidence.json").unlink()
        self.check(False)

    def test_negative_own_measured_gain_cannot_be_relabeled_pass(self):
        _, _, pair = fixture(self.path)
        row = pair["evaluations"]["candidate"][0]
        row["score"] = .7
        pair["diagnostics"]["validation_audit"]["folds"][0]["utility_gain"] = -.1
        physical = self.path / "research_fits/pair_c_0_candidate/evidence.json"
        fit = json.loads(physical.read_text()); fit["score"] = .7; write(physical, fit)
        results = json.loads((self.path / "research_results.json").read_text()); results[-1] = pair
        write(self.path / "research_results.json", results)
        self.check(False)

    def test_wrong_canonical_split_or_resources_fails(self):
        for key, value in (("split_hash", "unapproved"), ("threads", 2)):
            with self.subTest(key=key):
                _, _, pair = fixture(self.path)
                row = pair["evaluations"]["candidate"][0]
                row["execution_identity"][key] = value
                row["execution_identity_sha256"] = audit.sha(row["execution_identity"])
                results = json.loads((self.path / "research_results.json").read_text()); results[-1] = pair
                write(self.path / "research_results.json", results)
                self.check(False)

    def test_missing_member_code_hash_fails(self):
        trials, _, _ = fixture(self.path, code=True)
        trials[1].pop("feature_code_sha256")
        write(self.path / "trials.json", trials)
        self.check(False)

    def test_member_primary_split_mismatch_fails(self):
        trials, _, _ = fixture(self.path)
        trials[1]["split_hash"] = "different"
        write(self.path / "trials.json", trials)
        self.check(False)

    def test_fatal_ancestor_cannot_be_hidden_by_good_component(self):
        for edge in ("parent_id", "reference_ids"):
            with self.subTest(edge=edge):
                trials, state, _ = fixture(self.path)
                bad = copy.deepcopy(trials[0]); bad.update(trial_id="bad", target_leakage_detected=True)
                trials.append(bad)
                trials[1]["candidate"][edge] = "bad" if edge == "parent_id" else ["bad"]
                state["trials"]["bad"] = "k_bad"
                state["recipes"]["k_bad"] = copy.deepcopy(state["recipes"]["k_a"])
                write(self.path / "trials.json", trials); write(self.path / "decision_state.json", state)
                self.check(False)

    def test_secondary_invalidity_survives_claimed_valid_decision(self):
        fixture(self.path)
        results = json.loads((self.path / "research_results.json").read_text())
        results.append({"trial_id": "invalid_b", "action": {"trial_id": "b"},
            "evaluations": {"candidate": [{"status": "error", "target_leakage_detected": True}]}})
        write(self.path / "research_results.json", results)
        self.check(False)

    def test_missing_or_cyclic_ancestry_fails(self):
        for parent in ("missing", "b"):
            trials, _, _ = fixture(self.path)
            trials[1]["candidate"]["parent_id"] = parent
            write(self.path / "trials.json", trials)
            self.check(False)

    def test_generated_component_isolation_is_mandatory(self):
        trials, _, _ = fixture(self.path, code=True)
        trials[1].pop("feature_isolation")
        write(self.path / "trials.json", trials)
        self.check(False)

    def test_weak_component_remains_rejected_standalone(self):
        fixture(self.path)
        write(self.path / "submission_state.json", {"members": [{"trial_id": "b", "weight": 1.}]})
        self.check(False)

    def test_selected_challenger_requires_final_guard(self):
        fixture(self.path)
        write(self.path / "selection.json", {"selection_guard": {"eligible_trial_ids": ["a", "c"]}})
        self.check(False)

    def test_unknown_archive_rejected(self):
        with self.assertRaisesRegex(ValueError, "exact frozen"):
            audit.audit_ensembles(self.path, archive_sha256=audit.prior.V29_ARCHIVE_SHA256)

    def test_private_extension_preserves_globals_and_raw(self):
        fixture(self.path)
        raw = audit.prior.previous.audit_run(self.path); before = copy.deepcopy(raw)
        result = audit.audit_ensembles(self.path, archive_sha256=audit.V30_ARCHIVE_SHA256, raw_audit=raw)
        self.assertEqual(result["raw_before_v30_extension"], before)
        self.assertEqual(raw, before)
        self.assertNotIn("tabm", audit.prior.previous.BASES)
        self.assertEqual(result["v30_extension"]["removed_legacy_errors"], [])
        self.assertFalse(raw["integrity"]["passed"])
        self.assertTrue(result["integrity"]["passed"])

    def test_old_spaced_wire_format_is_not_accepted_for_exact_v30(self):
        fixture(self.path)
        events = [json.loads(line) for line in (self.path / "llm_events.jsonl").read_text().splitlines()]
        context = next(row for row in events if row.get("event") == "request_context")
        digest = hashlib.sha256(json.dumps(context["payload"], ensure_ascii=False).encode()).hexdigest()
        for row in events:
            if row.get("event") in {"request", "request_context"}:
                row["payload_sha256"] = digest
        write(self.path / "llm_events.jsonl", events)
        self.check(False)

    def test_compact_payload_tampering_and_malformed_request_hash_fail(self):
        for change in ("payload", "request_hash"):
            fixture(self.path)
            events = [json.loads(line) for line in (self.path / "llm_events.jsonl").read_text().splitlines()]
            if change == "payload":
                next(row for row in events if row.get("event") == "request_context")["payload"]["observed_facts"][0]["value"] = 999.
            else:
                next(row for row in events if row.get("event") == "request")["request_sha256"] = "z" * 64
            write(self.path / "llm_events.jsonl", events)
            self.check(False)

    def test_compact_bounded_failure_keeps_recipe_and_error_hashes_strict(self):
        path = ROOT / ".local_setup/v21_audit_compat/legacy_adapter.py"
        original = audit._private(path, audit._COMPACT_READERS[path.name][0], "_v30_test_raw_failure")
        adapted = audit.compact_payload_module(original, archive_sha256=audit.V30_ARCHIVE_SHA256)
        record = {"trial_id": "failed", "status": "error", "candidate": old.recipe(1.),
            "effective_config": old.recipe(1.), "error": "prefix\n" + "frame\n" * 100 + "ValueError: synthetic error\n",
            "failure": {"category": "worker_execution", "quality_measured": False}}
        requested, effective = original._recipe(record), original._recipe(record, True)
        latest = {"trial_id": "failed", "status": "error", "family": "linear", "quality_measured": False,
            "failure": {"category": "worker_execution", "quality_measured": False}, "exception_type": "ValueError",
            "error": record["error"][-240:], "error_sha256": original.sha_text(record["error"]),
            "requested_recipe_sha256": original._recipe_sha(requested),
            "effective_recipe_sha256": original._recipe_sha(effective), "candidate": requested, "recipe_complete": True}
        payload = {"latest_execution_failure": latest}
        digest = original.sha_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
        request = {"event": "request", "call": 1, "purpose": "repair", "request_sha256": "a" * 64,
            "payload_sha256": digest, "evidence_summary": {"trial_evidence": [{"trial_id": "failed", "status": "error",
                "error_sha256": original.sha_text(latest["error"])}]}}
        events = [request, {"event": "request_context", "call": 1, "purpose": "repair", "payload_sha256": digest, "payload": payload}]
        self.assertFalse(original.verified_bounded_failure(record, request, events)["passed"])
        self.assertTrue(adapted.verified_bounded_failure(record, request, events)["passed"])
        self.assertEqual(original._recipe_sha(requested), adapted._recipe_sha(requested))
        changed = copy.deepcopy(record); changed["candidate"]["params"]["alpha"] = 2.
        self.assertFalse(adapted.verified_bounded_failure(changed, request, events)["passed"])
        changed = copy.deepcopy(record); changed["error"] = "changed prefix" + changed["error"]
        self.assertFalse(adapted.verified_bounded_failure(changed, request, events)["passed"])
        self.assertFalse(original.verified_bounded_failure(record, request, events)["passed"])

    def test_private_v20_wrapper_and_unapproved_reader_fail_closed(self):
        module = audit.compact_payload_module(ROOT / ".local_setup/v21_audit_compat/v20_adapter.py",
                                             archive_sha256=audit.V30_ARCHIVE_SHA256)
        self.assertTrue(module.audit_llm({}, [], [], "offline")["passed"])
        with self.assertRaises(ValueError):
            audit.compact_payload_module(audit.prior, archive_sha256=audit.V30_ARCHIVE_SHA256)
        with self.assertRaises(ValueError):
            audit.compact_payload_module(module, archive_sha256=audit.prior.V29_ARCHIVE_SHA256)

    def test_existing_completed_exact_release_synthetic_metadata(self):
        base = ROOT / "versions/v30_rev1_sequential/validation"
        paths = [*base.glob("tabm_engine_run_001/**/frankenml_runs/*/report.json"),
                 *base.glob("offline_package_full_001/**/frankenml_runs/*/report.json")]
        if not paths:
            self.skipTest("Existing release-validation evidence is not installed")
        self.assertEqual(len(paths), 3)
        for path in paths:
            with self.subTest(work=str(path.parent)):
                trace = audit.audit_run(path.parent)
                self.assertTrue(trace["integrity"]["passed"], trace["integrity"])
                self.assertTrue(audit.audit_ensembles(path.parent, archive_sha256=audit.V30_ARCHIVE_SHA256)["integrity"]["passed"])
                if "tabm_engine_run_001" in str(path):
                    self.assertFalse(trace["raw_before_v30_wire_extension"]["integrity"]["passed"])
                    self.assertEqual(trace["counts"]["direct_live_llm_tabm_trials"], 1)

    def test_malicious_repair_provenance_is_never_waived(self):
        fixture(self.path)
        supplemental = audit.audit_ensembles(self.path, archive_sha256=audit.V30_ARCHIVE_SHA256)
        raw = {"llm_audit": {"passed": False, "gates": {"trained_fact_citations_match_exact_request": False},
            "trained_claim_replay": [{"trial_id": "repair", "passed": False, "reason": "changed_parent"}]},
            "research_audit": {"passed": False, "errors": [{"reason": "secondary_fit_provenance_mismatch", "trial_id": "repair"}]},
            "checks": {"llm_evidence_integrity": False, "research_evidence_integrity": False}}
        corrected = audit.prior.previous.supplement_frozen_audit(raw, supplemental)
        self.assertFalse(corrected["checks"]["llm_evidence_integrity"])
        self.assertFalse(corrected["checks"]["research_evidence_integrity"])
        self.assertEqual(corrected["llm_audit"], raw["llm_audit"])

    def test_no_outer_arrays_models_or_predictions_are_read(self):
        fixture(self.path)
        original = Path.read_bytes
        def guarded(path):
            self.assertIn(path.suffix, {".py", ".json", ".jsonl"})
            self.assertNotIn(path.name, {"comparison.json", "outer_labels.json"})
            return original(path)
        with mock.patch.object(Path, "read_bytes", guarded):
            self.check()

    def test_malformed_and_empty_evidence_fail_closed(self):
        self.assertFalse(audit.audit_run(self.path)["integrity"]["passed"])
        write(self.path / "trials.json", [None])
        self.assertFalse(audit.audit_run(self.path)["integrity"]["passed"])


if __name__ == "__main__":
    unittest.main()
