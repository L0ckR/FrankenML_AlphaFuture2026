"""Whole automatic recipe admission; synthetic evidence, no provider or model fit."""
import copy
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
from frankenml_candidates import effective_config
from frankenml_decisions import candidate_decision
from frankenml_ensemble_tools import resolve_automatic_blend, verify_ensemble_candidate
import test_ensemble_admission_v30 as fixture
import test_sequential_validation_v28 as temporal_fixture


class AutomaticWholeBlendTests(unittest.TestCase):
    def engine(self, directory):
        e = fixture.WholeEnsembleLifecycleTests().engine(directory)
        e.config = replace(e.config, ensemble=True, max_models=2, refit=False,
                           trial_seconds=90., max_trials=100)
        e.max_secondary_fits, e.secondary_fits_attempted = 40, 0
        e.graph.expected_cost.return_value = 5.
        e.remaining = Mock(return_value=1000.)
        e._review_wall_reserve = Mock(return_value=0.)
        e.reserve = Mock(return_value=10.)
        e._secondary_plan = lambda action=None: ([
            {"fold_id": "f0", "split_hash": "secondary_0"},
            {"fold_id": "f1", "split_hash": "secondary_1"}], {})
        # Deliberately weak singleton offsets the anchor's error. Its negative
        # own admission stays negative while the whole mixture may be useful.
        child = e.records[1]
        e.successes[1] = (child, e.y_valid - 3., np.full(2, -3.))
        e.confirmation_predictions["child"] = e.task.y[e.confirmation_idx] - 3.
        third = copy.deepcopy(e.records[0])
        third.update(trial_id="third", score=4., utility=-4.)
        third["candidate"]["params"]["num_leaves"] = 63
        e.records.append(third)
        e.successes.append((third, e.y_valid + 4., np.full(2, 4.)))
        e.confirmation_predictions["third"] = e.task.y[e.confirmation_idx] + 4.
        return e

    def install_fit(self, e, *, pair_pass=True, fit_pass=True):
        calls = []
        def primary(candidate, identity, cap):
            frozen = json.loads((e.directory / "automatic_ensemble_proposal.json").read_text())
            self.assertEqual(candidate, frozen["candidate"])
            self.assertTrue(frozen["weights_locked_before_secondary"])
            self.assertFalse(frozen["confirmation_labels_used"])
            self.assertEqual(cap, frozen["primary_time_cap_seconds"])
            calls.append(copy.deepcopy(candidate))
            record = {"trial_id": identity, "candidate": copy.deepcopy(candidate), "origin": "builtin",
                "status": "ok" if fit_pass else "timeout", "score": .1 if fit_pass else None,
                "utility": -.1 if fit_pass else None, "worker_started": True,
                "training_completed": fit_pass, "purpose": "primary_search", "split_hash": "primary",
                "elapsed_seconds": 2., "metadata": {"fit_capacity_complete": fit_pass}}
            e.confirmation_predictions[identity] = e.task.y[e.confirmation_idx] + .1
            return record, e.y_valid + .1, np.full(2, .1)
        def pair(action, *, automatic):
            self.assertTrue(automatic)
            record = e.records[-1]
            self.assertEqual(action["trial_id"], record["trial_id"])
            self.assertEqual(action["baseline_trial_id"], "base")
            self.assertEqual(record["candidate"], calls[-1])
            result = fixture.WholeEnsembleLifecycleTests.measured_pair(e, record, e.records[0])
            if not pair_pass:
                for row in result["evaluations"]["candidate"]: row["score"] = 4.
                for fold in result["diagnostics"]["validation_audit"]["folds"]: fold["utility_gain"] = -2.
            e.research_results.append(result)
            return True
        e.run_trial = Mock(side_effect=primary)
        e._research_action = Mock(side_effect=pair)
        return calls

    def test_components_passed_is_not_permission_for_new_weights(self):
        with tempfile.TemporaryDirectory() as d:
            e = self.engine(d)
            # Two individually positive admitted recipes still do not prove
            # any arbitrary blend of their cached primary predictions.
            child = e.records[1]
            child.update(score=1., utility=-1.)
            e.successes[1] = (child, e.y_valid - 1., np.full(2, -1.))
            e.confirmation_predictions["child"] = e.task.y[e.confirmation_idx] - 1.
            e.research_results = [fixture.WholeEnsembleLifecycleTests.measured_pair(e, child, e.records[0])]
            e._champion_selection = Mock(side_effect=AssertionError("Unmeasured mixture cannot publish"))
            e._ensemble_selection = Mock(side_effect=AssertionError("No fresh final weights"))
            state = e.select(final=True)
            self.assertEqual(len(state["members"]), 1)
            self.assertEqual(state["members"][0]["trial_id"], "child")
            self.assertEqual(state["members"][0]["weight"], 1.)
            self.assertEqual(state["postprocess"], {"kind": "identity"})

    def test_weak_component_allowed_but_whole_recipe_must_train_and_pass(self):
        with tempfile.TemporaryDirectory() as d:
            e = self.engine(d)
            self.assertFalse(candidate_decision(e.records[1]["candidate"], e._cached_decision_state())["eligible_for_final_comparison"])
            plan = e._automatic_blend_plan()
            self.assertIsNotNone(plan)
            self.assertEqual(plan["candidate"]["origin"], "builtin")
            self.assertEqual({m["trial_id"] for m in plan["candidate"]["ensemble"]["members"]}, {"base", "child"})
            self.assertFalse(plan["publication_authorized"])
            calls = self.install_fit(e)
            self.assertTrue(e._fit_automatic_blend())
            self.assertEqual(len(calls), 1)
            self.assertEqual(e._research_action.call_count, 1)
            self.assertFalse(e._fit_automatic_blend())
            state = e.select(final=True)
            self.assertEqual([m["trial_id"] for m in state["members"]], [e.records[-1]["trial_id"]])
            self.assertEqual(state["members"][0]["candidate"]["ensemble"], plan["candidate"]["ensemble"])
            self.assertFalse(candidate_decision(e.records[1]["candidate"], e._cached_decision_state())["eligible_for_final_comparison"])

    def test_primary_or_secondary_failure_retains_anchor_and_never_retries(self):
        for fit_pass, pair_pass in [(False, True), (True, False)]:
            with self.subTest(fit_pass=fit_pass), tempfile.TemporaryDirectory() as d:
                e = self.engine(d)
                self.install_fit(e, fit_pass=fit_pass, pair_pass=pair_pass)
                self.assertTrue(e._fit_automatic_blend())
                self.assertFalse(e._fit_automatic_blend())
                state = e.select(final=True)
                self.assertEqual([m["trial_id"] for m in state["members"]], ["base"])
                self.assertEqual(e.run_trial.call_count, 1)

    def test_finite_but_incomplete_joint_does_not_spend_paired_budget(self):
        for limited in ("training_incomplete", "cooperative_deadline"):
            with self.subTest(limited=limited), tempfile.TemporaryDirectory() as d:
                e = self.engine(d)
                self.install_fit(e)
                primary = e.run_trial.side_effect
                def incomplete(candidate, identity, cap):
                    record, valid, test = primary(candidate, identity, cap)
                    if limited == "training_incomplete":
                        record["training_completed"] = False
                    else:
                        record["metadata"]["cooperative_deadline_reached"] = True
                        record["metadata"]["fit_capacity_complete"] = False
                    return record, valid, test
                e.run_trial.side_effect = incomplete
                self.assertTrue(e._fit_automatic_blend())
                self.assertFalse(e._fit_automatic_blend())
                e._research_action.assert_not_called()
                state = e.select(final=True)
                self.assertEqual([m["trial_id"] for m in state["members"]], ["base"])

    def test_complete_action_preflight_does_not_start_partial_attempt(self):
        for change in ("wall", "fit_slots"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as d:
                e = self.engine(d)
                self.install_fit(e)
                if change == "wall": e.remaining.return_value = 20.
                else: e.max_secondary_fits = 1
                self.assertFalse(e._fit_automatic_blend())
                e.run_trial.assert_not_called()
                e._research_action.assert_not_called()
                self.assertFalse((e.directory / "automatic_ensemble_proposal.json").exists())

    def test_locked_weights_and_recipes_are_execution_identity(self):
        with tempfile.TemporaryDirectory() as d:
            e = self.engine(d)
            first = resolve_automatic_blend(["base", "child"], [.935, .065], e.records, "regression")
            changed = resolve_automatic_blend(["base", "child"], [.93, .07], e.records, "regression")
            self.assertNotEqual(effective_config(first), effective_config(changed))
            verified = verify_ensemble_candidate(first, e.records, "regression")
            self.assertEqual(verified["origin"], "builtin")
            bad = copy.deepcopy(first)
            bad["ensemble"]["members"][0]["recipe"]["params"]["best_iteration"] += 1
            with self.assertRaises(ValueError): verify_ensemble_candidate(bad, e.records, "regression")
            bad = copy.deepcopy(first); bad["evidence_audit"] = {"valid": True}
            with self.assertRaises(ValueError): verify_ensemble_candidate(bad, e.records, "regression")

    def test_no_reoptimization_or_fit_after_confirmation_consumed(self):
        with tempfile.TemporaryDirectory() as d:
            e = self.engine(d)
            e._supervised_confirmation_consumed = True
            self.assertIsNone(e._automatic_blend_plan())
            self.assertFalse(e._fit_automatic_blend())
            e.run_trial.assert_not_called()

    def test_nonfinal_publication_also_uses_one_measured_recipe(self):
        with tempfile.TemporaryDirectory() as d:
            e = self.engine(d)
            e._incremental_selection_enabled = True
            e._champion_selection = Mock(side_effect=AssertionError("Must not publish primary-only blend"))
            state = e.select()
            self.assertEqual([m["trial_id"] for m in state["members"]], ["base"])

    def test_last_primary_slot_runs_affordable_joint_before_ordinary_candidate(self):
        from frankenml_sequential import SequentialSearch
        with tempfile.TemporaryDirectory() as d:
            e = self.engine(d)
            e.config = replace(e.config, max_trials=len(e.records) + 1)
            self.install_fit(e)
            e._refresh_expansion_gate = Mock()
            e._search_reserve = Mock(return_value=20.)
            e._search_storage_available = Mock(return_value=True)
            e._ask = Mock(side_effect=AssertionError("Reserved last slot must reach the joint recipe first"))
            search = SequentialSearch(e)
            search.run()
            self.assertEqual(len(e.records), e.config.max_trials)
            self.assertEqual(e.records[-1]["candidate"]["family"], "llm_ensemble")
            self.assertEqual(search.phase_counts["automatic_whole_blend"], 1)
            self.assertEqual(e.run_trial.call_count, 1)
            e._ask.assert_not_called()
            e.graph.next.assert_not_called()

    def test_pending_joint_refit_reserve_survives_secondary_admission(self):
        from frankenml_engine import Engine
        with tempfile.TemporaryDirectory() as d:
            e = self.engine(d)
            e.config = replace(e.config, refit=True)
            e._incremental_selection_enabled = True
            e.graph.expected_cost.return_value = 80.
            e.reserve = lambda: Engine.reserve(e)
            anchor_reserve = e.reserve()
            plan = e._automatic_blend_plan()
            self.assertGreater(plan["refit_reserve_seconds"], anchor_reserve)
            self.install_fit(e)
            pair = e._research_action.side_effect
            def check_while_pending(action, *, automatic):
                self.assertEqual(e._automatic_recipe_refit_reserve, plan["refit_reserve_seconds"])
                self.assertGreaterEqual(e.reserve(), plan["refit_reserve_seconds"])
                return pair(action, automatic=automatic)
            e._research_action.side_effect = check_while_pending
            self.assertTrue(e._fit_automatic_blend())
            e._research_action.assert_called_once()
            self.assertEqual(e._automatic_recipe_refit_reserve, 0.)

    def test_temporal_guard_rejects_component_list_without_joint_recipe(self):
        with tempfile.TemporaryDirectory() as d:
            e = self.engine(d)
            _, _, _, info, plan = temporal_fixture.temporal_plan()
            hashes = [fold["split_hash"] for fold in plan[0]]
            pair = temporal_fixture.pair_on_plan(e.records, plan, identity="child_pair")
            result = temporal_fixture.guard(e.records, [pair], proposal_trial_ids=["base", "child"],
                baseline_score=2., proposal_score=.1, split_info=info, anchor_trial_id="base",
                admission_split_hashes=hashes, trusted_secondary_plans={"child_pair": plan})
            self.assertFalse(result["accepted"])
            self.assertEqual(result["reason"], "unmeasured_multi_recipe_composition")


if __name__ == "__main__":
    unittest.main()
