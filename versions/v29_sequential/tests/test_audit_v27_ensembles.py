"""Pure JSON fixtures: no models, network, predictions or evaluator labels."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import audit_v27_ensembles as audit


def recipe(alpha):
    return {"family": "linear", "params": {"alpha": alpha}, "features": {},
            "class_weight_power": 0., "target_transform": "none"}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".jsonl":
        path.write_text("".join(json.dumps(r) + "\n" for r in value))
    else:
        path.write_text(json.dumps(value))


def wire(call, payload, raw_action=None):
    payload_sha = hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()
    request = {"event": "request", "purpose": "planner", "call": call,
        "payload_sha256": payload_sha, "request_sha256": str(call) * 64,
        "evidence_summary": {"observed_facts": payload.get("observed_facts", []),
            "observed_facts_sha256": audit.sha(payload.get("observed_facts", [])),
            "research_result_evidence": payload.get("research_results", [])}}
    rows = [request, {"event": "request_context", "call": call, "purpose": "planner",
                     "payload_sha256": payload_sha, "payload": payload}]
    if raw_action:
        rows.append({"event": "response", "call": call, "status": "ok", "response_model": "fake",
            "request_sha256": request["request_sha256"], "response": json.dumps({"research_actions": [raw_action]})})
    return rows


def metadata(spec):
    n = len(spec["members"])
    learned = spec["method"] == "stack" or spec.get("weight_mode") == "oof"
    folds = spec.get("folds", 0) if learned else 0
    summaries = [{"fold_index": f, "split_hash": f"fold{f}", "train_rows": 3,
                  "valid_rows": 3, "group_overlap": 0} for f in range(folds)]
    plan = {"available": True, "n_rows": 6, "created_folds": folds,
        "covered_indices": list(range(6)), "uncovered_indices": [], "fold_summaries": summaries}
    plan["plan_hash"] = audit.sha(plan)
    records = []
    for f in range(folds):
        for i, member in enumerate(spec["members"]):
            records.append({"phase": "oof", "member_index": i, "trial_id": member["trial_id"],
                "family": "linear", "fold_index": f, "split_hash": f"fold{f}", "training_rows": 3,
                "validation_rows": 3, "validation_labels_used": False, "fit_capacity_complete": True})
    for i, member in enumerate(spec["members"]):
        records.append({"phase": "full_base", "member_index": i, "trial_id": member["trial_id"],
            "family": "linear", "fold_index": None, "training_rows": 6,
            "validation_rows": 2, "validation_labels_used": False, "fit_capacity_complete": True})
    return {"method": spec["method"], "ensemble_recipe_sha256": audit.sha(spec), "member_count": n, "actual_base_fits": n * (folds + 1),
        "actual_oof_base_fits": n * folds, "actual_full_base_fits": n,
        "actual_meta_fits": int(spec["method"] == "stack"),
        "actual_weight_optimizations": int(spec.get("weight_mode") == "oof"),
        "fit_capacity_complete": True, "partial_publication_allowed": False,
        "cooperative_deadline_reached": False, "oof_validation_labels_used_for_base_fit": False,
        "primary_validation_labels_used_for_fit": False, "base_fit_records": records,
        "oof_fold_count": folds, "training_input_rows": 6,
        "oof_plan": plan if learned else None, "oof_plan_hash": plan["plan_hash"] if learned else None,
        "oof_coverage_fraction": 1. if learned else None, "oof_complete": True if learned else None,
        "oof_temporal_conditional": False if learned else None, "oof_rows": 6 if learned else 0,
        "meta_training_rows": 6 if spec["method"] == "stack" else 0,
        "weight_training_rows": 6 if spec.get("weight_mode") == "oof" else 0,
        "learned_weights": [.7, .3] if spec.get("weight_mode") == "oof" else None,
        "oof_fit_score": .4 if spec.get("weight_mode") == "oof" else None,
        "oof_fit_score_scope": "adaptive_training_oof_not_independent_validation" if spec.get("weight_mode") == "oof" else None}


def fixture(path, tool="propose_blend", oof=False):
    trials = [{"trial_id": key, "candidate": {**recipe(alpha), "origin": "builtin"}, "status": "ok",
               "worker_started": True, "training_completed": True, "purpose": "primary_search",
               "score": score, "utility": -score, "split_hash": "inner", "origin": "builtin"}
              for key, alpha, score in (("a", 1., .6), ("b", 2., .8))]
    facts = [{"fact_id": "a:score", "value": .6}]
    raw = {"tool": tool, "member_ids": ["a", "b"], "reason": "synthetic fixture", "evidence_claims": facts}
    if tool == "propose_stack":
        raw.update(folds=2, meta={"kind": "ridge", "alpha": 1})
    elif tool == "propose_blend":
        raw["weights"] = [1, 1]
        if oof:
            raw.update(weight_mode="oof", folds=2)
    events = wire(1, {"observed_facts": facts}, raw)
    action = {**copy.deepcopy(raw), **audit.action_identity(raw)}
    action["evidence_audit"] = {"call": 1, "request_sha256": "1" * 64,
        "observed_facts_sha256": audit.sha(facts), "passed": True}
    events.append({"event": "research_action_proposed", "action": action})
    result = {"trial_id": "research_000", "tool": tool,
        "action": {k: v for k, v in action.items() if k != "evidence_audit"},
        "evidence_audit": action["evidence_audit"], "initiator": "llm", "new_training_performed": False,
        "score": None, "utility": None}
    if tool == "inspect_ensemble":
        result.update(status="ok", model_training_performed=False, ensemble_inspection={
            "member_ids": ["a", "b"], "weights": [.5, .5], "scope": "primary_validation",
            "independent_confirmation": False, "oof": False, "new_training": False, "weight_optimization": False,
            "metric": "rmse", "split_hash": "inner", "validation_rows": 2,
            "individual_scores": [{"trial_id": "a", "score": .6}, {"trial_id": "b", "score": .8}],
            "blend_score": .5, "best_member_trial_id": "a", "best_member_score": .6,
            "utility_delta_vs_best": .1, "pairwise_correlations": [{"left_trial_id": "a", "right_trial_id": "b",
                "correlation": .2, "defined": True}]})
    else:
        spec = {"method": "stack" if tool == "propose_stack" else "blend",
                "members": [{"trial_id": "a", "recipe": recipe(1.)}, {"trial_id": "b", "recipe": recipe(2.)}]}
        if tool == "propose_stack":
            spec.update(folds=2, meta={"kind": "ridge", "alpha": 1.})
        else:
            spec["weights"] = [.5, .5]
            if oof:
                spec.update(weight_mode="oof", folds=2)
        result.update(status="compiled", ensemble_proposal={"method": spec["method"], "member_ids": ["a", "b"],
            "requires_primary_and_secondary_validation": True, "publication_authorized": False})
        candidate = {"family": "llm_ensemble", "ensemble": spec, "origin": "llm", "parent_id": "a",
            "reference_ids": ["b"], "evidence_audit": action["evidence_audit"], "evidence_claims": facts}
        trials.append({"trial_id": "c", "candidate": candidate, "status": "ok", "worker_started": True,
            "training_completed": True, "purpose": "primary_search", "origin": "llm", "score": .7,
            "utility": -.7, "split_hash": "inner", "metadata": metadata(spec)})
    write(path / "trials.json", trials); write(path / "research_results.json", [result])
    write(path / "llm_events.jsonl", events); write(path / "events.jsonl", [{"event": "finished"}])
    write(path / "submission_state.json", {"members": [{"trial_id": "a", "weight": 1.}], "source": "selected_validation_models"})
    return trials, result, events


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.path = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def test_no_tool_is_honest_valid_outcome(self):
        result = audit.audit_run(self.path)
        self.assertTrue(result["integrity"]["passed"])
        self.assertEqual(result["counts"]["successful_primary_atomic_recipes"], 0)

    def test_losing_unselected_blend_is_valid_not_quality_failure(self):
        fixture(self.path)
        result = audit.audit_run(self.path)
        self.assertTrue(result["integrity"]["passed"], result["integrity"])
        self.assertLess(result["atomic_primary_trials"][0]["utility_delta_vs_best_source_member"], 0)
        self.assertEqual(result["final_selection"]["atomic_weights"]["direct_atomic"], 0)

    def test_stack_and_oof_blend_physical_counts_are_not_primary_trials(self):
        for tool, oof in (("propose_stack", False), ("propose_blend", True)):
            with self.subTest(tool=tool):
                fixture(self.path, tool, oof)
                result = audit.audit_run(self.path)
                self.assertTrue(result["integrity"]["passed"], result["integrity"])
                self.assertEqual(result["counts"]["primary_atomic_attempts"], 1)
                count = result["physical_fit_counts_by_purpose"]["primary_search"]
                self.assertEqual(count["actual_base_fits"], 6)
                self.assertEqual(count["actual_oof_base_fits"], 4)

    def test_automatic_origin_does_not_prove_llm_action(self):
        _, result, _ = fixture(self.path)
        result["initiator"] = "automatic_first_phase"
        write(self.path / "research_results.json", [result])
        self.assertFalse(audit.audit_run(self.path)["integrity"]["passed"])

    def test_wrong_raw_action_and_stale_call_fail(self):
        for mutation in ("raw", "call", "payload", "claims"):
            with self.subTest(mutation=mutation):
                _, _, events = fixture(self.path)
                if mutation == "raw":
                    value = json.loads(events[2]["response"]); value["research_actions"][0]["weights"] = [1, 2]
                    events[2]["response"] = json.dumps(value)
                elif mutation == "call":
                    events[3]["action"]["evidence_audit"]["call"] = 999
                elif mutation == "payload":
                    events[1]["payload"]["extra"] = True
                else:
                    events[3]["action"]["evidence_claims"][0]["value"] = 9.
                write(self.path / "llm_events.jsonl", events)
                self.assertFalse(audit.audit_run(self.path)["integrity"]["passed"])

    def test_member_recipe_type_or_value_change_rejected(self):
        for value in (1, 5.):
            trials, _, _ = fixture(self.path)
            trials[2]["candidate"]["ensemble"]["members"][0]["recipe"]["params"]["alpha"] = value
            write(self.path / "trials.json", trials)
            self.assertFalse(audit.audit_run(self.path)["integrity"]["passed"])

    def test_partial_oof_or_label_use_fails(self):
        for key, value in (("actual_oof_base_fits", 3), ("primary_validation_labels_used_for_fit", True),
                           ("meta_training_rows", 5), ("fit_capacity_complete", False)):
            trials, _, _ = fixture(self.path, "propose_stack")
            trials[2]["metadata"][key] = value
            write(self.path / "trials.json", trials)
            self.assertFalse(audit.audit_run(self.path)["integrity"]["passed"], key)

    def test_oof_plan_tampering_fails(self):
        trials, _, _ = fixture(self.path, "propose_stack")
        trials[2]["metadata"]["oof_plan"]["fold_summaries"][0]["group_overlap"] = 1
        write(self.path / "trials.json", trials)
        self.assertFalse(audit.audit_run(self.path)["integrity"]["passed"])

    def test_inspection_fact_source_and_wire_exact(self):
        _, saved, events = fixture(self.path, "inspect_ensemble")
        facts = [{"fact_id": "research_000:ensemble_inspection.utility_delta_vs_best", "value": .1}]
        events += wire(2, {"observed_facts": facts, "research_results": [saved]})
        write(self.path / "llm_events.jsonl", events)
        result = audit.audit_run(self.path)
        self.assertTrue(result["integrity"]["passed"], result["integrity"])
        self.assertEqual(result["verified_new_tool_facts"], [{"call": 2, "fact_id": facts[0]["fact_id"]}])
        altered = copy.deepcopy(saved); altered["ensemble_inspection"]["utility_delta_vs_best"] = .2
        events = events[:4] + wire(2, {"observed_facts": facts, "research_results": [altered]})
        write(self.path / "llm_events.jsonl", events)
        self.assertFalse(audit.audit_run(self.path)["integrity"]["passed"])

    def test_cached_inspection_cannot_change_content(self):
        _, saved, _ = fixture(self.path, "inspect_ensemble")
        cache = copy.deepcopy(saved); cache.update(trial_id="research_001", cached_from="research_000")
        write(self.path / "research_results.json", [saved, cache])
        self.assertTrue(audit.audit_run(self.path)["integrity"]["passed"])
        cache["ensemble_inspection"]["blend_score"] = .1
        write(self.path / "research_results.json", [saved, cache])
        self.assertFalse(audit.audit_run(self.path)["integrity"]["passed"])

    def test_honest_error_inspection_is_outcome_not_integrity_failure(self):
        for status in ("unavailable", "error"):
            _, saved, _ = fixture(self.path, "inspect_ensemble")
            saved.pop("ensemble_inspection"); saved.pop("new_training_performed")
            saved.update(status=status, error="synthetic legitimate runtime error")
            write(self.path / "research_results.json", [saved])
            result = audit.audit_run(self.path)
            self.assertTrue(result["integrity"]["passed"], result["integrity"])
            self.assertEqual(result["verified_new_tool_result_ids"], ["research_000"])

    def test_ensemble_training_fact_matches_actual_wire_and_worker_metadata(self):
        trials, _, events = fixture(self.path, "propose_stack")
        fact = {"fact_id": "c:ensemble_training.actual_oof_base_fits", "value": 4}
        compact = {"trial_id": "c", "ensemble_training": {"actual_oof_base_fits": 4}}
        events += wire(2, {"observed_facts": [fact], "evidence": [compact]})
        write(self.path / "llm_events.jsonl", events)
        result = audit.audit_run(self.path)
        self.assertTrue(result["integrity"]["passed"], result["integrity"])
        self.assertEqual(len(result["verified_ensemble_training_facts"]), 1)
        compact["ensemble_training"]["actual_oof_base_fits"] = 40
        events = events[:4] + wire(2, {"observed_facts": [fact], "evidence": [compact]})
        write(self.path / "llm_events.jsonl", events)
        self.assertFalse(audit.audit_run(self.path)["integrity"]["passed"])

    def test_failed_atomic_compat_waiver_does_not_remove_other_errors(self):
        match = {"call": 3, "trial_id": "c", "reason": "error_mismatch"}
        other = {"call": 3, "trial_id": "c", "reason": "outcome_mismatch"}
        fresh = {"integrity": {"passed": True}, "verified_atomic_trial_ids": ["c"],
                 "verified_atomic_failure_feedback": [match]}
        old = {"research_audit": {"passed": True, "errors": []}, "llm_audit": {
            "feedback_mismatches": [match, other], "execution_failure_feedback_trial_ids": [],
            "prior_failed_trials_eligible_for_feedback": ["c"], "gates": {
                "feedback_outcomes_match_trials": False, "prior_execution_failure_feedback_when_applicable": False,
                "all_trained_fact_citations_match_exact_requests": False}}}
        result = audit.supplement_frozen_audit(old, fresh)
        self.assertEqual(result["llm_audit"]["feedback_mismatches"], [other])
        self.assertTrue(result["llm_audit"]["gates"]["prior_execution_failure_feedback_when_applicable"])
        self.assertFalse(result["llm_audit"]["passed"])

    def test_training_fact_without_wire_context_is_not_verified(self):
        _, _, events = fixture(self.path, "propose_stack")
        fact = {"fact_id": "c:ensemble_training.actual_oof_base_fits", "value": 4}
        request = wire(2, {"observed_facts": [fact]})[0]
        events.append(request)
        write(self.path / "llm_events.jsonl", events)
        self.assertFalse(audit.audit_run(self.path)["integrity"]["passed"])

    def test_supplement_retains_unrelated_errors_and_raw_audit(self):
        fixture(self.path)
        fresh = audit.audit_run(self.path)
        errors = [{"reason": "unknown_recipe_trial", "trial_id": "research_000"},
                  {"reason": "visible_result_identity_mismatch", "trial_id": "research_000"}]
        original = {"checks": {"source": False}, "research_audit": {"passed": False, "errors": errors}}
        before = copy.deepcopy(original)
        result = audit.supplement_frozen_audit(original, fresh)
        self.assertEqual(original, before)
        self.assertEqual(result["raw_frozen_audit"], before)
        self.assertEqual(result["research_audit"]["errors"], errors[1:])
        self.assertFalse(result["research_audit"]["passed"])
        self.assertFalse(result["checks"]["source"])

    def test_exact_schema_only_error_repaired_without_score_gate(self):
        fixture(self.path)
        old = {"research_audit": {"passed": False, "errors": [{"reason": "unknown_recipe_trial", "trial_id": "research_000"}]}}
        result = audit.supplement_frozen_audit(old, audit.audit_run(self.path))
        self.assertTrue(result["research_audit"]["passed"])

    def test_failed_new_audit_cannot_waive_legacy_error(self):
        fresh = {"integrity": {"passed": False}, "verified_new_tool_result_ids": ["research_000"]}
        old = {"research_audit": {"passed": False, "errors": [{"reason": "unknown_recipe_trial", "trial_id": "research_000"}]}}
        result = audit.supplement_frozen_audit(old, fresh)
        self.assertEqual(result["research_audit"], old["research_audit"])

    def test_selected_atomic_weight_and_descendant_are_separate(self):
        trials, _, _ = fixture(self.path)
        trials.append({"trial_id": "d", "candidate": {**recipe(3.), "parent_id": "c", "origin": "builtin"}, "status": "ok"})
        write(self.path / "trials.json", trials)
        write(self.path / "submission_state.json", {"members": [{"trial_id": "c", "weight": .3}, {"trial_id": "d", "weight": .7}]})
        result = audit.audit_run(self.path)
        self.assertEqual(result["final_selection"]["atomic_weights"], {"direct_atomic": .3, "any_atomic_ancestry": 1.})

    def test_json_only_scope_rejects_symlink_escape(self):
        outside = Path(self.tmp.name).parent / (self.path.name + "_outside.json")
        outside.write_text("[]"); self.addCleanup(outside.unlink)
        (self.path / "trials.json").symlink_to(outside)
        with self.assertRaises(ValueError):
            audit.audit_run(self.path)

    def test_rejection_delivery_uses_event_order_not_inherited_call(self):
        _, _, events = fixture(self.path)
        event = {"event": "proposal_rejection_feedback", "record_id": "r1", "reason": "duplicate",
                 "stage": "graph", "proposal_call": 999}
        events.append(event)
        events += wire(2, {"observed_facts": [], "recent_proposal_rejections": [event]})
        write(self.path / "llm_events.jsonl", events)
        result = audit.audit_run(self.path)
        self.assertEqual(result["rejections"][0]["later_delivered_calls"], [2])


if __name__ == "__main__":
    unittest.main()
