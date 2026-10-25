"""Synthetic owner/metadata contracts: no API, estimator fits or data files."""
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_candidates import effective_config, semantic_fingerprint
from frankenml_harness import (Observation, freeze_observation, revalidate_reply,
    revalidate_action, RecipeRegistry, CyclePhase, CycleCost, LiveBudget, CycleLease, reserve_cycle, HarnessJournal)


CONTEXT = {"task_type": "regression", "metric": "rmse", "task_metadata": {}}
PROFILE = {"task_type": "regression", "feature_names": ["x"]}


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def history():
    return [{"trial_id": name, "split_hash": "primary", "status": "ok", "score": score,
        "utility": -score, "origin": "builtin" if i == 0 else "llm",
        "candidate": {"family": "lightgbm", "params": {"num_leaves": 31 - i * 8},
                      "features": {}, **({"parent_id": "base"} if i else {})}}
        for i, (name, score) in enumerate((("base", 10.), ("child", 9.)))]


def negative(h, *, candidate="child", research_id="research_0"):
    indexed = {r["trial_id"]: r for r in h}
    r = {"trial_id": research_id, "tool": "validate_recipe_pair", "status": "ok",
        "action": {"tool": "validate_recipe_pair", "trial_id": candidate, "baseline_trial_id": "base"},
        "validation_plan": {"available": True, "folds_created": 2},
        "evaluations": {"candidate": [], "baseline": []}}
    rows = []
    for i in range(2):
        fold, split = "f" + str(i), "secondary" + str(i)
        for side, trial in (("candidate", candidate), ("baseline", "base")):
            identity = {"recipe": effective_config(indexed[trial]["candidate"], **CONTEXT),
                "split_hash": split, "seed": 2, "threads": 1, "memory_mb": 1024, "time_cap_seconds": 10.}
            r["evaluations"][side].append({"fold_id": fold, "split_hash": split,
                "fit_trial_id": "fit_" + fold + "_" + side, "status": "ok", "metric": "rmse",
                "score": 10.25 if side == "candidate" else 10.,
                "execution_identity": identity, "execution_identity_sha256": sha(identity)})
        rows.append({"fold_id": fold, "split_hash": split, "utility_gain": -.25})
    r["diagnostics"] = {"validation_audit": {"available": True, "paired_folds": 2,
        "missing_or_failed_folds": 0, "folds": rows}}
    return r


def freeze(h=None, results=(), **changes):
    kw = {"profile": PROFILE, "history": h or history(), "parents": ["child"],
          "research_results": list(results), "split_hash": "primary", **CONTEXT,
          "delivered_fact_ids": ("child:score",)}
    kw.update(changes)
    return freeze_observation(**kw)


def candidate(parent="child", leaves=17):
    return {"family": "lightgbm", "params": {"num_leaves": leaves}, "features": {}, "parent_id": parent}


def check(observation, h=None, results=(), **changes):
    kw = {"observation": observation, "candidate": candidate(), "history": h or history(),
          "research_results": list(results), "profile": PROFILE, "split_hash": "primary", **CONTEXT,
          "claimed_fact_ids": ("child:score",)}
    kw.update(changes)
    return revalidate_reply(**kw)


def cost(task="regression", *, code=True):
    return CycleCost.for_task(task, request_tokens=100, request_seconds=5., fit_seconds=10.,
        secondary_fit_seconds=3., coder_tokens=200 if code else 0, coder_seconds=7. if code else 0.,
        feedback_tokens=80, feedback_seconds=4.)


def budget(**changes):
    kw = dict(primary_remaining=4, secondary_remaining=8, api_remaining=8,
        output_remaining=2000, wall_remaining=100., finalization_seconds=20.,
        final_review_seconds=6., final_review_calls=1, final_review_tokens=300)
    kw.update(changes)
    return LiveBudget(**kw)


class AdmissionTests(unittest.TestCase):
    def test_snapshot_is_immutable_bounded_metadata_without_raw_source(self):
        h = history(); h[1]["candidate"]["feature_code"] = "def transform(X): return X.copy() # private source"
        profile = {**PROFILE, "private_key": "DO_NOT_EXPORT_SECRET"}
        snap = freeze(h, profile=profile)
        self.assertNotIn("private source", snap.payload_json)
        self.assertNotIn("DO_NOT_EXPORT_SECRET", snap.payload_json)
        self.assertTrue(snap.as_dict()["parents"]["child"]["feature_code_sha256"])
        detached = snap.as_dict(); detached["parents"].clear()
        self.assertIn("child", snap.as_dict()["parents"])
        h[1]["candidate"]["params"]["num_leaves"] = 200
        self.assertNotEqual(snap.as_dict()["history_sha256"], sha(h))
        with self.assertRaises(ValueError): Observation(snap.payload_json, "wrong")

    def test_future_unrelated_success_and_failure_do_not_force_refresh(self):
        snap = freeze(); h = history()
        for status in ("ok", "error"):
            row = copy.deepcopy(h[0]); row.update(trial_id="unrelated", status=status)
            row["candidate"]["params"]["num_leaves"] = 47
            result = check(snap, h + [row])
            self.assertTrue(result["accepted"], result)
            self.assertTrue(result["stale_history"])
            self.assertFalse(result["publication_authorized"])

    def test_parent_code_score_and_ancestor_mutation_are_rejected(self):
        for mutate in (lambda h: h[1]["candidate"].update(feature_code="def transform(X): return X"),
                       lambda h: h[1].update(score=999.),
                       lambda h: h[0]["candidate"]["params"].update(num_leaves=99)):
            h = history(); snap = freeze(h); mutate(h)
            self.assertEqual(check(snap, h)["reason"], "parent_or_ancestor_identity_changed")

    def test_profile_split_context_and_unseen_claim_cannot_change(self):
        snap = freeze()
        for changes, reason in (({"profile": {"new": 1}}, "profile_changed"),
            ({"split_hash": "other"}, "split_or_task_context_changed"),
            ({"task_metadata": {"new": 2}}, "split_or_task_context_changed"),
            ({"claimed_fact_ids": ("future:score",)}, "claim_not_in_frozen_observation"),
            ({"candidate": candidate(parent="base")}, "parent_not_in_frozen_observation")):
            with self.subTest(changes=changes): self.assertEqual(check(snap, **changes)["reason"], reason)

    def test_new_relevant_negative_requires_refresh_not_unrelated_negative(self):
        h = history(); snap = freeze(h)
        self.assertEqual(check(snap, h, [negative(h)])["reason"], "relevant_adverse_evidence_changed")
        other = copy.deepcopy(h[1]); other.update(trial_id="other")
        other["candidate"]["params"]["num_leaves"] = 55; h.append(other)
        self.assertTrue(check(snap, h, [negative(h, candidate="other")])["accepted"])

    def test_known_negative_ancestor_allows_changed_descendant_not_same_recipe(self):
        h = history(); r = negative(h); snap = freeze(h, [r])
        result = check(snap, h, [r]); self.assertTrue(result["accepted"])
        self.assertTrue(result["requires_revalidation"]); self.assertEqual(result["negative_ancestor_count"], 1)
        same = candidate(leaves=h[1]["candidate"]["params"]["num_leaves"])
        self.assertEqual(check(snap, h, [r], candidate=same)["reason"], "exact_recipe_rejected")

    def test_cached_replay_of_same_negative_is_not_new_measured_evidence(self):
        h = history(); r = negative(h); snap = freeze(h, [r])
        replay = copy.deepcopy(r); replay.update(trial_id="replayed", cached_from="research_0")
        result = check(snap, h, [r, replay])
        self.assertTrue(result["accepted"], result)

    def test_reference_ancestry_negative_is_relevant(self):
        h = history(); other = copy.deepcopy(h[1]); other["trial_id"] = "other"
        other["candidate"]["params"]["num_leaves"] = 55; h.append(other)
        c = candidate(); c["reference_ids"] = ["other"]
        snap = freeze(h)
        self.assertEqual(check(snap, h, [negative(h, candidate="other")], candidate=c)["reason"],
                         "relevant_adverse_evidence_changed")

    def test_semantic_duplicates_and_new_reference_are_rejected(self):
        snap = freeze(); c = candidate(); key = semantic_fingerprint(c, **CONTEXT)
        for field in ("seen", "pending"):
            self.assertEqual(check(snap, **{field: [key]})["reason"], "semantic_duplicate")
        h = history(); other = copy.deepcopy(h[0]); other["trial_id"] = "future"; h.append(other)
        c["reference_ids"] = ["future"]
        self.assertEqual(check(snap, h, candidate=c)["reason"], "parent_or_ancestor_identity_changed")

    def test_typed_count_fraction_identity_is_preserved(self):
        snap = freeze(); c = {**candidate(), "family": "extra_trees", "params": {"max_features": 1.0}}
        count = {**c, "params": {"max_features": 1}}
        self.assertTrue(check(snap, candidate=c, seen=[semantic_fingerprint(count, **CONTEXT)])["accepted"])

    def test_malformed_cyclic_ancestry_fails_closed_and_strict_nonfinite_rejected(self):
        h = history(); h[0]["candidate"]["parent_id"] = "child"
        with self.assertRaises(ValueError): freeze(h)
        self.assertFalse(check(freeze(), h)["accepted"])
        with self.assertRaises(ValueError): freeze(profile={"bad": float("nan")})

    def test_no_supervised_quality_is_invented_for_other_tasks(self):
        for task, metric in (("ranking", "ndcg@10"), ("clustering", "silhouette"), ("anomaly_detection", "roc_auc")):
            with self.subTest(task=task):
                snap = freeze(task_type=task, metric=metric)
                result = check(snap, task_type=task, metric=metric)
                self.assertTrue(result["accepted"])
                self.assertTrue(result["requires_revalidation"])
                self.assertFalse(result["publication_authorized"])


class RegistryTests(unittest.TestCase):
    def test_pending_bound_distinguishes_discard_from_attempted_failure(self):
        registry = RecipeRegistry(1)
        self.assertTrue(registry.reserve("recipe", "snapshot", "base")["accepted"])
        self.assertEqual(registry.reserve("other", "snapshot")["reason"], "pending_capacity")
        registry.finish("recipe", attempted=False)
        self.assertTrue(registry.reserve("recipe", "snapshot")["accepted"])
        registry.finish("recipe", attempted=True)
        self.assertEqual(registry.reserve("recipe", "snapshot")["reason"], "semantic_duplicate")
        self.assertEqual(registry.metadata()["attempted_count"], 1)

    def test_owner_guard_and_metadata_cannot_accept_raw_code_or_paths(self):
        registry = RecipeRegistry(); errors = []
        def foreign():
            try: registry.reserve("key", "snapshot")
            except RuntimeError as exc: errors.append(type(exc).__name__)
        t = threading.Thread(target=foreign); t.start(); t.join()
        self.assertEqual(errors, ["RuntimeError"])
        with self.assertRaises(ValueError): registry.reserve("key", "/private/config/path")


class ActionAdmissionTests(unittest.TestCase):
    def call(self, snapshot, action, h=None, **changes):
        kw = {"profile": PROFILE, "split_hash": "primary", **CONTEXT}
        kw.update(changes)
        return revalidate_action(snapshot, action, h or history(), **kw)

    def test_new_unrelated_history_allows_tool_but_not_new_target(self):
        snap = freeze(); h = history()
        future = copy.deepcopy(h[0]); future["trial_id"] = "future"; h.append(future)
        receipt = self.call(snap, {"tool": "inspect_trial", "trial_id": "child"}, h)
        self.assertTrue(receipt["accepted"])
        self.assertTrue(receipt["stale_history"])
        self.assertTrue(receipt["fresh_feedback_required"])
        self.assertFalse(receipt["model_candidate_admitted"])
        self.assertEqual(self.call(snap, {"tool": "inspect_trial", "trial_id": "future"}, h)["reason"],
                         "tool_target_not_in_frozen_history")

    def test_changed_target_baseline_or_ancestor_cannot_be_rebound(self):
        for target in ("base", "child"):
            h = history(); snap = freeze(h)
            next(r for r in h if r["trial_id"] == target)["candidate"]["params"]["num_leaves"] = 70
            action = {"tool": "validate_recipe_pair", "trial_id": "child", "baseline_trial_id": "base"}
            self.assertEqual(self.call(snap, action, h)["reason"], "tool_target_or_ancestor_identity_changed")

    def test_raw_inspection_has_no_trial_but_still_binds_profile_and_split(self):
        action = {"tool": "inspect_data", "columns": ["x"]}; snap = freeze()
        self.assertTrue(self.call(snap, action)["accepted"])
        self.assertEqual(self.call(snap, action, split_hash="other")["reason"], "split_or_task_context_changed")
        self.assertEqual(self.call(snap, action, profile={"features": ["other"]})["reason"], "profile_changed")

    def test_negative_evidence_does_not_ban_research_or_authorize_quality(self):
        h = history(); snap = freeze(h, [negative(h)])
        receipt = self.call(snap, {"tool": "inspect_errors", "trial_id": "child", "columns": ["x"]})
        self.assertTrue(receipt["accepted"]); self.assertFalse(receipt["publication_authorized"])
        self.assertEqual(self.call(snap, {"tool": "inspect_trial", "trial_id": "child"},
            claimed_fact_ids=["future:score"])["reason"], "claim_not_in_frozen_observation")


class CycleTests(unittest.TestCase):
    def test_complete_generated_code_cycle_and_final_reserves(self):
        c = cost(); self.assertEqual(c.totals(), {"primary_fits": 1, "secondary_fits": 4,
            "api_calls": 3, "output_tokens": 380, "wall_seconds": 38.})
        lease, receipt = reserve_cycle("cycle", c, budget())
        self.assertTrue(receipt["accepted"]); self.assertEqual(lease.held(), c.totals())
        self.assertEqual(receipt["available_after_existing_holds_and_final_reserves"]["wall_seconds"], 74.)

    def test_each_resource_gate_has_explicit_reason(self):
        for changes, key in (({"primary_remaining": 0}, "primary_fits"),
            ({"secondary_remaining": 3}, "secondary_fits"), ({"api_remaining": 3}, "api_calls"),
            ({"output_remaining": 679}, "output_tokens"), ({"wall_remaining": 63.}, "wall_seconds")):
            lease, receipt = reserve_cycle("c", cost(), budget(**changes))
            self.assertIsNone(lease); self.assertIn(key, receipt["insufficient"])

    def test_existing_lease_counts_only_remaining_holds_after_live_charge(self):
        first, _ = reserve_cycle("one", cost(), budget())
        consumed = first.consume("request", actual_output_tokens=80)
        self.assertEqual(consumed.held()["api_calls"], 2)
        self.assertEqual(consumed.held()["output_tokens"], 280)
        live = budget(api_remaining=7, output_remaining=1920, wall_remaining=95.)
        second, receipt = reserve_cycle("two", cost(), live, [consumed])
        self.assertIsNone(second); self.assertIn("wall_seconds", receipt["insufficient"])
        released = consumed.release("not_executable")
        second, receipt = reserve_cycle("two", cost(), live, [released])
        self.assertIsNotNone(second)

    def test_unknown_usage_and_known_overshoot_do_not_claim_zero_or_hard_cap(self):
        lease, _ = reserve_cycle("c", cost(), budget())
        unknown = lease.consume("request", status="timeout")
        receipt = json.loads(unknown.receipts_json[-1])
        self.assertFalse(receipt["output_usage_known"]); self.assertEqual(receipt["output_charge"], 100)
        overshoot = lease.consume("request", actual_output_tokens=250, status="failed")
        self.assertTrue(json.loads(overshoot.receipts_json[-1])["output_reservation_exceeded"])
        with self.assertRaises(ValueError): unknown.consume("request")

    def test_planner_accounted_charge_does_not_imply_measured_provider_usage(self):
        lease, _ = reserve_cycle("c", cost(), budget())
        consumed = lease.consume("request", actual_output_tokens=3200,
                                output_usage_known=False, status="timeout")
        receipt = json.loads(consumed.receipts_json[-1])
        self.assertEqual(receipt["output_charge"], 3200)
        self.assertFalse(receipt["output_usage_known"])
        self.assertEqual(receipt["output_charge_source"], "accounted_unknown_usage")
        with self.assertRaises(ValueError): lease.consume("request", output_usage_known=True)
        with self.assertRaises(ValueError): lease.consume("request", output_usage_known="false")

    def test_lease_has_no_mutable_nested_state_and_invalid_counts_are_rejected(self):
        c = cost(); lease, _ = reserve_cycle("c", c, budget())
        self.assertIsInstance(lease.remaining_phases, tuple)
        for make in (lambda: CyclePhase("bad", api_calls=True),
                     lambda: CyclePhase("bad", wall_seconds=float("inf")),
                     lambda: budget(primary_remaining=-1),
                     lambda: CycleCost((CyclePhase("same"), CyclePhase("same")))):
            with self.assertRaises(ValueError): make()
        with self.assertRaises(ValueError): reserve_cycle("c", c, budget(), [lease])

    def test_special_tasks_do_not_reserve_supervised_paired_fits(self):
        for task in ("ranking", "clustering", "anomaly_detection"):
            self.assertEqual(cost(task).totals()["secondary_fits"], 0)
        with self.assertRaises(ValueError): CycleCost.for_task("regression", request_tokens=10,
            request_seconds=1., fit_seconds=1., feedback_tokens=10, feedback_seconds=1.)

    def test_partial_failed_secondary_phase_releases_hold_without_quality_claim(self):
        lease, _ = reserve_cycle("c", cost(), budget())
        partial = lease.consume("secondary", status="partial")
        self.assertEqual(partial.held()["secondary_fits"], 0)
        self.assertFalse(json.loads(partial.receipts_json[-1])["paired_success_established"])
        self.assertEqual(lease.held()["secondary_fits"], 4)

    def test_skip_releases_only_one_phase_and_never_claims_execution(self):
        lease, _ = reserve_cycle("c", cost(), budget())
        skipped = lease.skip("coder", "no_generated_code_requested")
        self.assertEqual(skipped.held()["api_calls"], 2)
        self.assertEqual(skipped.held()["primary_fits"], 1)
        self.assertEqual(skipped.held()["secondary_fits"], 4)
        receipt = json.loads(skipped.receipts_json[-1])
        self.assertFalse(receipt["live_already_charged"])
        self.assertEqual(receipt["actual_api_calls"], 0)
        self.assertEqual(receipt["output_charge"], 0)
        self.assertFalse(skipped.closed)
        with self.assertRaises(ValueError): skipped.consume("coder")


class JournalTests(unittest.TestCase):
    def test_real_monotonic_boundaries_measure_union_overlap_not_sum(self):
        now = [0.]; events = []
        journal = HarnessJournal(lambda event, **row: events.append({"event": event, **row}), lambda: now[0])
        journal.start("http", "request_1", phase="planner", observation_sha256="hash")
        now[0] = 2.; journal.start("model", "trial_1")
        now[0] = 5.; journal.finish("model", "trial_1", "ok")
        now[0] = 6.; journal.start("secondary", "fold_0")
        now[0] = 8.; journal.finish("http", "request_1", "ok")
        now[0] = 9.; journal.finish("secondary", "fold_0", "failed")
        summary = journal.summary()
        self.assertEqual(summary["http_interval_seconds"], 8.)
        self.assertEqual(summary["model_interval_seconds"], 6.)
        self.assertEqual(summary["overlap_seconds"], 5.)
        self.assertFalse(summary["quality_improvement_established"])
        self.assertEqual([r["sequence"] for r in events], list(range(1, 7)))

    def test_active_intervals_not_presented_as_completed_and_no_double_finish(self):
        now = [0.]; journal = HarnessJournal(clock=lambda: now[0])
        journal.start("http", "request"); now[0] = 5.
        self.assertEqual(journal.summary()["overlap_seconds"], 0.)
        self.assertEqual(journal.summary()["completed_intervals"], 0)
        journal.finish("http", "request", "cancelled")
        with self.assertRaises(ValueError): journal.finish("http", "request", "ok")
        with self.assertRaises(ValueError): journal.start("http", "request")

    def test_nonallowlisted_metadata_and_backward_clock_fail(self):
        now = [2.]; journal = HarnessJournal(clock=lambda: now[0])
        with self.assertRaises(ValueError): journal.start("http", "request", api_key="secret")
        journal.start("model", "trial"); now[0] = 1.
        with self.assertRaises(ValueError): journal.finish("model", "trial", "ok")


if __name__ == "__main__":
    unittest.main()
