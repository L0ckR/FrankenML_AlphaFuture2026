"""Decomposed validation/publication tests; synthetic rows and mocked workers.

No provider, model training, original task data or external scores are used.
Two saved synthetic V35 worker records provide a real-shaped positive boundary.
"""
from __future__ import annotations
import copy
import importlib.util
import json
import pickle
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "versions/v36_component_quality/src"
sys.path.insert(0, str(SOURCE))
import frankenml_engine as engine_module
from frankenml_engine import Engine
import frankenml_submission_state as publication
from frankenml_validation import secondary_splits, summarize_paired_folds, _components
from frankenml_confirmation import reserve_supervised_confirmation, supervised_confirmation_decision
from frankenml_sequential_validation import assess_reserve_retention, adaptive_selection_guard
from frankenml_metrics import score_predictions
from frankenml_features import FeatureBuilder
from frankenml_fitted_transforms import FittedTransforms
from frankenml_supervised_features import TemporalHistoryEncoder
from frankenml_cleaning import clean_training_rows


def load_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


OLD = load_file(ROOT / "versions/v35_three_hour_search/src/frankenml_submission_state.py", "_v35_publication_before")
OLD_ENGINE = load_file(ROOT / "versions/v35_three_hour_search/src/frankenml_engine.py", "_v35_engine_before")
saved_path = list(sys.path)
REFIT_FIXTURE = load_file(ROOT / "versions/v33_adaptive_evidence/tests/test_refit_quality_guard_v18.py", "_v36_mock_refit_fixture")
sys.path[:] = saved_path


def successful_fit(identity, *, full=False, path=None):
    result = {"trial_id": identity, "status": "ok", "worker_started": True,
        "training_started": True, "training_completed": True,
        "execution": {"status": "ok", "returncode": 0},
        "purpose": "full_refit" if full else "primary_search",
        "split_hash": "full_training" if full else "a" * 64,
        "actual_training_rows": 100 if full else 80,
        "actual_training_target_rows": 100 if full else 80,
        "actual_validation_rows": 0 if full else 20, "actual_test_rows": 2,
        "metadata": {"cooperative_deadline_reached": False}}
    if path is not None:
        result["path"] = str(path)
    if full:
        result["refit_completion"] = {"full_training_rows": True, "complete": True,
            "iterations_complete": True, "fit_capacity_complete": True,
            "cooperative_deadline_reached": False}
    return result


class PublicationComponents(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="v36_publication_")
        self.addCleanup(temporary.cleanup); self.root = Path(temporary.name)
        self.task = self.root / "task.md"; self.task.write_text("Synthetic regression contract\n")
        self.output = self.root / "submission.csv"; self.output.write_text("target\n1\n2\n")
        self.run = "20261024T000000_" + "a" * 32
        self.directory = publication.run_directory(self.task, self.run)
        self.directory.mkdir(parents=True)

    def fixture(self, *, full=False, mutate_fit=None, mutate_state=None):
        trial_id = "t001_01234567"; fit_id = "refit_" + trial_id if full else trial_id
        path = self.directory / ("refits" if full else "trials") / fit_id
        path.mkdir(parents=True, exist_ok=True)
        evidence = successful_fit(fit_id, full=full, path=path)
        if mutate_fit: mutate_fit(evidence)
        publication.atomic_json(path / "evidence.json", evidence)
        state = {"run_id": self.run, "task_path": str(self.task),
            "task_sha256": publication.file_sha256(self.task), "output_path": str(self.output),
            "artifact_path": str(self.output), "written_at_unix": 100.,
            "csv_sha256": publication.file_sha256(self.output), "csv_bytes": self.output.stat().st_size,
            "source": "full_data_refit" if full else "selected_validation_models", "trained_prediction": True,
            "members": [{"trial_id": trial_id, "weight": 1., "full_data_refit": full,
                         "fit_evidence_sha256": publication.file_sha256(path / "evidence.json")}],
            "refits_successful": int(full), "full_refit_complete": full}
        if mutate_state: mutate_state(state)
        publication.write_state(self.directory / "submission_state.json", state)
        return evidence

    def inspect(self, module=publication):
        return module.inspect_submission(self.task, self.output, self.run, 99.)

    def test_saved_real_worker_and_refit_metadata_are_accepted(self):
        work = next((ROOT / "versions/v35_three_hour_search/validation/exact_zip_whole_blend_001/positive/task/frankenml_runs").iterdir())
        for full, relative in [(False, "trials/t003_a8549cad/evidence.json"),
                               (True, "refits/refit_t003_a8549cad/evidence.json")]:
            value = json.loads((work / relative).read_text())
            publication.validate_fit_provenance(value, value["trial_id"], full=full)

    def test_primary_and_complete_refit_positive_controls(self):
        for full in [False, True]:
            self.fixture(full=full)
            self.assertTrue(self.inspect()["submission_ready"])

    def test_reproduced_v35_accepts_missing_or_failed_worker_proof(self):
        changes = [lambda r: r.__setitem__("worker_started", False),
            lambda r: r.__setitem__("training_started", False),
            lambda r: r["execution"].__setitem__("returncode", 1),
            lambda r: r["execution"].__setitem__("returncode", False),
            lambda r: r["execution"].__setitem__("status", "timeout"),
            lambda r: r.pop("execution"), lambda r: r.__setitem__("purpose", "secondary_validation")]
        for change in changes:
            self.fixture(mutate_fit=change)
            self.assertTrue(self.inspect(OLD)["verified"], "Frozen V35 reproducer changed")
            self.assertFalse(self.inspect()["verified"])

    def test_reproduced_v35_accepts_unproven_full_refit_completion(self):
        for change in [lambda r: r.pop("refit_completion"),
                       lambda r: r["refit_completion"].__setitem__("complete", False),
                       lambda r: r["refit_completion"].__setitem__("full_training_rows", False),
                       lambda r: r["refit_completion"].__setitem__("fit_capacity_complete", False)]:
            self.fixture(full=True, mutate_fit=change)
            self.assertTrue(self.inspect(OLD)["verified"])
            self.assertFalse(self.inspect()["verified"])

    def test_explicit_invalid_execution_cannot_publish_a_completed_fit(self):
        for key, value in [("validity", {"valid": False}), ("outer_labels_used_for_fit", True),
                           ("worker_isolation", {"network_isolated": False}),
                           ("feature_isolation", {"input_contains_labels": True})]:
            for nested in [False, True]:
                def mutate(record):
                    (record["metadata"] if nested else record)[key] = value
                self.fixture(mutate_fit=mutate)
                self.assertTrue(self.inspect(OLD)["verified"])
                self.assertFalse(self.inspect()["verified"])

    def test_source_must_agree_with_actual_model_fit(self):
        for full in [False, True]:
            self.fixture(full=full, mutate_state=lambda s: s.__setitem__("source",
                "selected_validation_models" if full else "full_data_refit"))
            self.assertTrue(self.inspect(OLD)["verified"])
            self.assertFalse(self.inspect()["verified"])

    def test_boolean_weight_and_count_are_not_numeric_proof(self):
        for change in [lambda s: s["members"][0].__setitem__("weight", True),
                       lambda s: s.__setitem__("refits_successful", False)]:
            self.fixture(mutate_state=change)
            self.assertTrue(self.inspect(OLD)["verified"])
            self.assertFalse(self.inspect()["verified"])

    def test_changed_csv_task_or_fit_hash_is_rejected(self):
        self.fixture(); self.output.write_text("target\n3\n4\n")
        self.assertFalse(self.inspect()["verified"])
        self.fixture(); self.task.write_text("Different task\n")
        self.assertFalse(self.inspect()["verified"])
        self.fixture(mutate_state=lambda s: s["members"][0].__setitem__("fit_evidence_sha256", "0" * 64))
        self.assertFalse(self.inspect()["verified"])

    def writer_engine(self, evidence):
        e = Engine.__new__(Engine); e.task = SimpleNamespace(X_test=pd.DataFrame({"x": [1, 2]}),
            task_type="regression", classes=[], output_path=self.output, task_path=self.task,
            sample_submission=pd.DataFrame({"target": [0., 0.]}), test=pd.DataFrame({"x": [1, 2]}),
            id_columns=[], output_kind="regression")
        e.directory, e.run_id, e.task_sha256 = self.directory, self.run, publication.file_sha256(self.task)
        e.successes = [(evidence, np.array([1., 2.]), np.array([1., 2.]))]
        e.refitted_models = {}; e.start = time.monotonic(); e.first_submission_seconds = None
        e.journal = Mock()
        return e

    def test_writer_refuses_invalid_proof_or_weights_before_csv_write(self):
        evidence = self.fixture(mutate_fit=lambda r: r.__setitem__("worker_started", False))
        e = self.writer_engine(evidence)
        members = [{"trial_id": evidence["trial_id"], "weight": 1.}]
        with patch.object(engine_module, "write_submission") as writer:
            with self.assertRaises(ValueError): e._write(np.array([1., 2.]), "selected_validation_models", members=members)
            writer.assert_not_called()
        evidence = self.fixture(); e = self.writer_engine(evidence)
        for weights in [[], [{"trial_id": evidence["trial_id"], "weight": True}], members + members]:
            with patch.object(engine_module, "write_submission") as writer:
                with self.assertRaises(ValueError): e._write(np.array([1., 2.]), "selected_validation_models", members=weights)
                writer.assert_not_called()

    def test_writer_never_relabels_validation_predictions_as_refit(self):
        evidence = self.fixture(); e = self.writer_engine(evidence)
        refit_id = "refit_" + evidence["trial_id"]
        path = self.directory / "refits" / refit_id; path.mkdir(parents=True)
        refit = successful_fit(refit_id, full=True, path=path)
        publication.atomic_json(path / "evidence.json", refit)
        e.refitted_models[evidence["trial_id"]] = refit
        e._write(np.array([1., 2.]), "selected_validation_models",
                 members=[{"trial_id": evidence["trial_id"], "weight": 1.}])
        state = json.loads((self.directory / "submission_state.json").read_text())
        self.assertFalse(state["members"][0]["full_data_refit"])
        self.assertEqual(state["members"][0]["fit_evidence_sha256"], publication.file_sha256(Path(evidence["path"]) / "evidence.json"))


class SplitAndMetricComponents(unittest.TestCase):
    def test_transitive_duplicate_and_explicit_groups_remain_together(self):
        X = pd.DataFrame({"x": [0, 0, 1, 2] + list(range(3, 63))})
        groups = np.arange(len(X)); groups[1] = groups[2]
        components, _ = _components(X, groups)
        self.assertEqual(components[0], components[2])
        folds, metadata = secondary_splits(X, np.arange(len(X)), "regression", np.arange(56), np.arange(56, len(X)), {}, 7, groups=groups, max_folds=4, cv=True)
        self.assertTrue(metadata["full_cv_coverage"])
        for fold in folds:
            self.assertFalse(np.intersect1d(components[fold["train_idx"]], components[fold["valid_idx"]]).size)
        validated = np.concatenate([f["valid_idx"] for f in folds])
        np.testing.assert_array_equal(np.sort(validated), np.arange(56))

    def test_temporal_secondary_remains_past_only_and_excludes_primary_validation(self):
        X = pd.DataFrame({"when": np.repeat(np.arange(8), 8), "x": np.arange(64)})
        folds, metadata = secondary_splits(X, np.arange(64), "regression", np.arange(56), np.arange(56, 64),
            {"kind": "temporal", "details": {"column": "when"}}, 3)
        self.assertTrue(metadata["available"])
        for f in folds:
            self.assertLess(X.iloc[f["train_idx"]].when.max(), X.iloc[f["valid_idx"]].when.min())
            self.assertTrue(set(f["train_idx"]) | set(f["valid_idx"]) <= set(range(56)))
        self.assertFalse(metadata["full_cv_coverage"])

    def test_infeasible_time_split_never_falls_back_to_random(self):
        X = pd.DataFrame({"when": ["not a time"] * 20, "x": np.arange(20)})
        folds, metadata = secondary_splits(X, np.arange(20), "regression", np.arange(16), np.arange(16, 20),
            {"kind": "temporal", "details": {"column": "when"}}, 3)
        self.assertFalse(folds); self.assertFalse(metadata["available"])
        self.assertIn("time", metadata["reason"])

    def test_validation_labels_do_not_affect_secondary_assignment(self):
        X = pd.DataFrame({"x": np.arange(100)})
        y = np.arange(100) % 2
        args = (X, y, "classification", np.arange(80), np.arange(80, 100), {}, 9)
        before, _ = secondary_splits(*args)
        other = y.astype(object); other[80:] = "sealed-label-sentinel"
        after, _ = secondary_splits(X, other, *args[2:])
        self.assertEqual([x["split_hash"] for x in before], [x["split_hash"] for x in after])

    def test_split_overlap_duplicate_and_boolean_indices_rejected(self):
        X = pd.DataFrame({"x": np.arange(12)})
        for train, valid in [([0, 1, 2], [2, 3]), ([0, 0, 1], [2, 3]), ([True, False], [2, 3])]:
            with self.assertRaises(ValueError): secondary_splits(X, np.arange(12), "regression", train, valid, {}, 2)

    def test_paired_metric_direction_and_missing_folds_fail_closed(self):
        candidate = [{"fold_id": f"f{i}", "split_hash": str(i), "score": 1., "metric": "rmse"} for i in range(2)]
        baseline = [{**r, "score": 2.} for r in candidate]
        self.assertEqual(summarize_paired_folds(candidate, baseline)["mean_utility_gain"], 1.)
        incomplete = summarize_paired_folds(candidate, baseline, validation_plan={"requested_folds": 3, "folds_created": 2})
        self.assertFalse(incomplete["complete_requested_folds"])
        self.assertEqual(incomplete["stability"], "insufficient_evidence")
        for key, value in [("split_hash", "wrong"), ("score", True), ("metric", "mae"), ("score", float("nan"))]:
            changed = copy.deepcopy(candidate); changed[0][key] = value
            with self.assertRaises(ValueError): summarize_paired_folds(changed, baseline)


class ConfirmationComponents(unittest.TestCase):
    def test_reserve_is_component_disjoint_and_stable_under_row_permutation(self):
        X = pd.DataFrame({"x": np.repeat(np.arange(200), 2)})
        dev, confirm, units, meta = reserve_supervised_confirmation(X, {}, seed=7, min_rows=20, min_units=5)
        self.assertTrue(meta["enabled"])
        self.assertFalse(set(X.iloc[dev].x) & set(X.iloc[confirm].x))
        permuted = X.sample(frac=1., random_state=4).reset_index(drop=True)
        _, second, _, _ = reserve_supervised_confirmation(permuted, {}, seed=7, min_rows=20, min_units=5)
        self.assertEqual(set(X.iloc[confirm].x), set(permuted.iloc[second].x))

    def test_macro_f1_bootstrap_matches_row_expanding_reference(self):
        y = np.tile(np.arange(3), 20); units = np.repeat(np.arange(20), 3)
        candidate = np.eye(3)[y]; baseline = np.eye(3)[np.where(np.arange(60) % 5 == 0, (y + 1) % 3, y)]
        result = supervised_confirmation_decision(y, candidate, baseline, "macro_f1", task_type="classification",
            units=units, unit_kind="group_components", n_classes=3, seed=13, n_bootstrap=20, min_units=5)
        rng = np.random.default_rng(13); gains = []
        for _ in range(20):
            selected = rng.integers(0, 20, size=20)
            rows = np.concatenate([np.flatnonzero(units == i) for i in selected])
            gains.append(score_predictions(y[rows], candidate[rows], "macro_f1", 3) - score_predictions(y[rows], baseline[rows], "macro_f1", 3))
        np.testing.assert_allclose(result["utility_delta_interval"], np.quantile(gains, [.05, .95]), atol=1e-12)
        self.assertEqual(result["valid_bootstrap_draws"], 20)

    def test_temporal_confirmation_rejects_bad_period_despite_aggregate_gain(self):
        result = supervised_confirmation_decision(np.zeros(8), np.r_[np.zeros(4), np.full(4, 2.1)], np.full(8, 2.),
            "rmse", task_type="regression", units=np.repeat([0, 1], 4), unit_kind="future_periods",
            temporal_evidence_confirmed=True, n_bootstrap=20)
        self.assertGreater(result["utility_delta"], 0)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["reason"], "reserved_future_period_did_not_improve")

    def test_confirmation_budget_and_missing_class_do_not_reseed(self):
        result = supervised_confirmation_decision(np.zeros(40), np.zeros(40), np.ones(40), "rmse", task_type="regression",
            units=np.arange(40), unit_kind="iid_rows", max_bootstrap_row_evaluations=10, n_bootstrap=20)
        self.assertFalse(result["accepted"]); self.assertEqual(result["valid_bootstrap_draws"], 0)
        result = supervised_confirmation_decision(np.zeros(40, dtype=int), np.zeros(40, dtype=int), np.zeros(40, dtype=int),
            "macro_f1", task_type="classification", n_classes=2, units=np.arange(40), unit_kind="iid_rows", n_bootstrap=20)
        self.assertEqual(result["reason"], "insufficient_confirmation_class_support")
        self.assertEqual(result["valid_bootstrap_draws"], 0)

    def test_retention_rejects_duplicate_crossing_and_wrong_temporal_order(self):
        X = pd.DataFrame({"x": np.arange(100), "when": np.repeat(np.arange(10), 10)})
        result = assess_reserve_retention(X, np.arange(80), np.arange(60), np.arange(80, 90), np.arange(60, 80),
            {"kind": "temporal", "details": {"column": "when"}})
        self.assertFalse(result["use_reserve"]); self.assertEqual(result["reason"], "prospective_time_order_unavailable")
        X.loc[80] = X.loc[0]
        result = assess_reserve_retention(X, np.arange(80), np.arange(70), np.arange(70, 80), np.arange(80, 100), {})
        self.assertEqual(result["reason"], "prospective_group_or_duplicate_overlap")

    def test_final_lock_blocks_adaptive_fit_and_second_selection(self):
        e = Engine.__new__(Engine); e._supervised_confirmation_consumed = True; e.successes = [1]
        with self.assertRaises(RuntimeError): e.run_trial({}, "unused", 10.)
        with self.assertRaises(RuntimeError): e._ask()
        with self.assertRaises(RuntimeError): e._research_action({})
        e._supervised_selection_lock = (1, {"members": ["locked"]})
        self.assertEqual(e.select(final=True), {"members": ["locked"]})
        with self.assertRaises(RuntimeError): e.select(final=False)

    def test_adaptive_guard_rejects_unmeasured_multi_recipe_composition(self):
        result = adaptive_selection_guard([], [], ["a", "b"], 2., 1., baseline_trial_ids=["anchor"],
            task_type="regression", metric="rmse", anchor_trial_id="anchor")
        self.assertFalse(result["accepted"]); self.assertEqual(result["reason"], "unmeasured_multi_recipe_composition")


class FitOnlyDataComponents(unittest.TestCase):
    def test_feature_statistics_remain_training_only_and_batch_independent(self):
        X = pd.DataFrame({"x": [1., 3., np.nan, 5.], "group": ["a", "a", "b", None]})
        original = X.copy(deep=True)
        builder = FeatureBuilder({"frequency_encoding": True, "missing_indicators": True}, "linear").fit(X)
        self.assertEqual(builder.medians_["x"], 3.)
        state = pickle.dumps(builder)
        query = pd.DataFrame({"x": [np.nan, 1.e12, -1.e12], "group": ["unseen", "a", "another"]})
        whole = builder.transform(query)
        pd.testing.assert_frame_equal(whole.iloc[[0]].reset_index(drop=True),
                                      builder.transform(query.iloc[[0]]).reset_index(drop=True))
        self.assertEqual(state, pickle.dumps(builder))
        pd.testing.assert_frame_equal(X, original)
        pd.testing.assert_frame_equal(whole, pickle.loads(state).transform(query))

    def test_fitted_numeric_and_group_transforms_never_learn_from_inference(self):
        X = pd.DataFrame({"x": [0., 1., 2., 3., 4.], "g": ["a", "a", "b", "b", "b"]})
        transform = FittedTransforms({"numeric": [
            {"column": "x", "kind": "quantile_uniform", "n_quantiles": 5},
            {"column": "x", "kind": "winsorize", "lower": .25, "upper": .75}],
            "groups": [{"by": ["g"], "columns": ["x"], "statistics": ["mean", "count"]}]}).fit(X)
        state = pickle.dumps(transform)
        query = pd.DataFrame({"x": [-1000., 2., 1000.], "g": ["a", "new", "b"]})
        result = transform.transform(query)
        np.testing.assert_allclose(result[transform.output_columns_[0]], [0., .5, 1.])
        np.testing.assert_allclose(result[transform.output_columns_[1]], [1., 2., 3.])
        for row in range(3):
            pd.testing.assert_frame_equal(result.iloc[[row]].reset_index(drop=True),
                transform.transform(query.iloc[[row]]).reset_index(drop=True))
        self.assertEqual(state, pickle.dumps(transform))
        pd.testing.assert_frame_equal(result, pickle.loads(state).transform(query))

    def test_history_strictly_past_targets_and_same_period_exclusion(self):
        X = pd.DataFrame({"entity": ["a", "a", "a", "a", "b"], "kind": ["x"] * 5,
            "time": [1, 1, 2, 3, 1], "driver": [2., 4., 7., 11., 20.]})
        y = np.array([10., 14., 20., 32., 50.])
        config = {"time_column": "time", "keys": [["entity", "kind"]], "lag_columns": ["driver"],
                  "include_time_gap": True, "include_target_trend": True}
        encoder = TemporalHistoryEncoder(config).fit(X, y)
        names = encoder.groups_[0].feature_names
        result = encoder.transform(X)
        self.assertTrue(result.loc[:1, names["lag0_previous"]].isna().all())
        self.assertEqual(result.loc[2, names["lag0_previous"]], 3.)
        self.assertEqual(result.loc[3, names["target_delta"]], 8.)
        altered_y = y.copy(); altered_y[X.time.to_numpy() >= 2] = 999999.
        changed = TemporalHistoryEncoder(config).fit(X, altered_y)
        pd.testing.assert_frame_equal(encoder.transform(X.iloc[[2]]), changed.transform(X.iloc[[2]]))
        state = pickle.dumps(encoder)
        query = pd.DataFrame({"entity": ["new", "a"], "kind": ["x", "x"], "time": [4., np.nan], "driver": [5., 5.]})
        cold = encoder.transform(query)
        self.assertEqual(cold[names["lag0_missing"]].tolist(), [1., 1.])
        self.assertTrue(cold[names["time_gap"]].isna().all())
        self.assertEqual(state, pickle.dumps(encoder))

    def test_training_cleaning_is_target_free_aligned_and_bounded(self):
        X = pd.DataFrame({"x": np.r_[np.linspace(-1., 1., 38), 1.e6, -1.e6]}, index=np.arange(40) * 7)
        original = X.copy(deep=True); y = np.arange(40.)
        config = {"method": "mad", "action": "drop", "columns": ["x"], "max_fraction": .1, "min_rows": 20}
        a, weights, metadata = clean_training_rows(X, y, config, task_type="regression")
        b, other_weights, _ = clean_training_rows(X, -y ** 3, config, task_type="regression")
        np.testing.assert_array_equal(a, b); np.testing.assert_array_equal(weights, other_weights)
        self.assertEqual(len(a), 38); self.assertEqual(len(weights), len(a))
        self.assertTrue(np.all(weights > 0)); self.assertEqual(list(a), list(range(38)))
        self.assertFalse(metadata["detector_uses_target"])
        self.assertFalse(metadata["input_frames_mutated"])
        self.assertFalse(metadata["validation_or_test_rows_filtered"])
        self.assertEqual(metadata["actual_detector_fits"], 0)
        pd.testing.assert_frame_equal(X, original)

    def test_cleaning_class_retention_veto_does_not_choose_alternative_rows(self):
        X = pd.DataFrame({"x": np.r_[np.linspace(-1., 1., 38), 1.e6, -1.e6]})
        y = np.r_[np.zeros(38, dtype=int), [1, 1]]
        positions, weights, metadata = clean_training_rows(X, y,
            {"method": "mad", "action": "drop", "columns": ["x"], "max_fraction": .1,
             "min_rows": 20, "min_per_class": 2}, task_type="classification")
        np.testing.assert_array_equal(positions, np.arange(40))
        np.testing.assert_allclose(weights, np.ones(40))
        self.assertFalse(metadata["detector_uses_target"])


class RefitComponents(unittest.TestCase):
    def test_incomplete_supervised_joint_refit_does_not_replace_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            e = REFIT_FIXTURE.RefitQualityGuardTests().engine(d, [np.arange(20.), np.arange(20.) + 1.], [.5, .5],
                task_type="regression", failures=[1])
            e._supervised_guard_enabled = True; e.finalize()
            self.assertFalse(e.writes)
            for name, digest in e.initial_hashes.items(): self.assertEqual(REFIT_FIXTURE.sha(e.directory / name), digest)

    def test_explicit_capacity_failure_overrides_iteration_counter(self):
        for metadata in [{"fit_capacity_complete": False}, {"cooperative_deadline_reached": True},
                         {"child": {"stop_reason": "deadline"}}]:
            for old in [True, False]:
                with self.subTest(metadata=metadata, old=old), tempfile.TemporaryDirectory() as d:
                    e = REFIT_FIXTURE.RefitQualityGuardTests().engine(d, [np.arange(20.)], [1.], task_type="regression")
                    e._supervised_guard_enabled = True; worker = e.run_trial
                    def incomplete(*args, **kwargs):
                        record, valid, pred = worker(*args, **kwargs)
                        record["metadata"].update(metadata)
                        return record, valid, pred
                    e.run_trial = incomplete
                    (OLD_ENGINE.Engine.finalize if old else Engine.finalize)(e)
                    if old:
                        self.assertTrue(e.writes, "Frozen V35 failure reproducer changed")
                    else:
                        self.assertFalse(e.writes, "Explicit incomplete capacity cannot publish through an iteration counter")
                        self.assertEqual(e.refit_records[0]["status"], "incomplete_refit")


if __name__ == "__main__":
    unittest.main()
