"""Tiny ensemble contracts: no external data, networking or generated execution."""
import copy
import hashlib
import pickle
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_models import fit_predict, predict_bundle
from frankenml_stacking import (pack_ensemble_views, unpack_ensemble_views,
    _requested_iterations, _prediction)


def sample(task="regression", rows=72):
    rng = np.random.default_rng(627)
    X = pd.DataFrame({"x": rng.normal(size=rows), "z": rng.normal(size=rows),
                      "cat": pd.Categorical(np.tile(["a", "b", "c"], rows // 3))})
    y = 2 * X.x.to_numpy() - .6 * X.z.to_numpy() + rng.normal(0, .05, rows)
    if task == "classification":
        y = np.tile([0, 2, 4], rows // 3)
        X.loc[:, "x"] = y + rng.normal(0, .15, rows)
    return X, y


def candidate(task="regression", method="stack", folds=3):
    from frankenml_candidates import normalize_ensemble_spec
    members = []
    for name, amount in [("a", .2), ("b", 12.)]:
        params = {"alpha": amount} if task == "regression" else {"C": amount, "solver": "lbfgs", "max_iter": 1000, "tol": 1e-5}
        members.append({"trial_id": name, "recipe": {"family": "linear", "params": params,
            "features": {}, "target_transform": "none", "class_weight_power": 0.}})
    spec = {"method": method, "members": members}
    if method == "blend":
        spec["weights"] = [.25, .75]
    else:
        spec.update(folds=folds, meta={"kind": "ridge", "alpha": .1} if task == "regression" else {"kind": "logistic", "C": 1.})
    return {"family": "llm_ensemble", "params": {}, "features": {}, "target_transform": "none",
            "ensemble": normalize_ensemble_spec(spec, task_type=task)}


def run(task="regression", method="stack", *, full=False, candidate_override=None, **extra):
    X, y = sample(task)
    c = candidate_override or candidate(task, method)
    train = pack_ensemble_views(X, [X.copy(), X.copy()])
    valid = pack_ensemble_views(X.iloc[:9], [X.iloc[:9].copy(), X.iloc[:9].copy()])
    result = fit_predict(train, y, None if full else valid, valid,
        task_type=task, metric="rmse" if task == "regression" else "macro_f1",
        n_classes=6 if task == "classification" else 0, candidate=c, seed=7,
        threads=1, max_seconds=30, y_valid=None if full else y[:9], **extra)
    return result, X, y, valid


class StackingContracts(unittest.TestCase):
    def test_pack_restores_dtype_attrs_names_and_positional_row_order(self):
        raw = pd.DataFrame({"__ensemble_0_0": [1., 2.], "label_like": pd.Categorical(["a", "b"], categories=["a", "b", "c"])}, index=[10, 8])
        raw.attrs = {"protected": ["label_like"], "nested": {"tag": 1}}
        first = raw.rename(columns={"label_like": "custom feature"})
        first.attrs = {"feature_schema": {"revision": 2}}
        second = pd.DataFrame({"text": ["hello", "мир"]}, index=raw.index)
        packed = pack_ensemble_views(raw, [first, second])
        restored, members = unpack_ensemble_views(pickle.loads(pickle.dumps(packed)))
        pd.testing.assert_frame_equal(restored, raw)
        pd.testing.assert_frame_equal(members[0], first)
        pd.testing.assert_frame_equal(members[1], second)
        self.assertEqual(restored.attrs, raw.attrs)
        self.assertEqual(members[0].attrs, first.attrs)
        restored.attrs["nested"]["tag"] = 9
        self.assertEqual(raw.attrs["nested"]["tag"], 1)
        self.assertEqual(len(set(packed.columns)), len(packed.columns))

    def test_pack_alignment_and_transport_tampering_rejected(self):
        X, _ = sample()
        with self.assertRaisesRegex(ValueError, "indices"):
            pack_ensemble_views(X, [X.iloc[::-1], X])
        packed = pack_ensemble_views(X, [X, X])
        with self.assertRaisesRegex(ValueError, "Nested"):
            pack_ensemble_views(packed, [packed, packed])
        damaged = packed.copy()
        damaged.attrs = copy.deepcopy(packed.attrs)
        damaged.attrs["_ensemble_views"]["views"][1]["packed_columns"][0] = "wrong"
        with self.assertRaisesRegex(ValueError, "mapping"):
            unpack_ensemble_views(damaged)
        with self.assertRaisesRegex(ValueError, "order"):
            unpack_ensemble_views(packed.iloc[:, ::-1])

    def test_blend_has_fixed_weights_no_oof_and_exact_pickle_prediction(self):
        for task in ("classification", "regression"):
            with self.subTest(task=task):
                result, X, y, valid = run(task, "blend")
                m = result["metadata"]
                self.assertEqual((m["actual_base_fits"], m["actual_meta_fits"], m["actual_oof_base_fits"]), (2, 0, 0))
                _, views = unpack_ensemble_views(valid)
                expected = sum(w * predict_bundle(base, view) for w, base, view in
                    zip(result["model"].weights, result["model"].bases, views))
                np.testing.assert_allclose(result["test_pred"], expected)
                np.testing.assert_allclose(predict_bundle(pickle.loads(pickle.dumps(result["model"])), valid), expected)
                self.assertFalse(m["primary_validation_labels_used_for_fit"])

    def test_stacking_refit_rebuilds_oof_and_all_training_bases(self):
        for task in ("classification", "regression"):
            with self.subTest(task=task):
                result, X, y, valid = run(task, full=True)
                m = result["metadata"]
                self.assertIsNone(result["valid_pred"])
                self.assertEqual((m["actual_base_fits"], m["actual_oof_base_fits"], m["actual_full_base_fits"], m["actual_meta_fits"]), (8, 6, 2, 1))
                self.assertEqual(m["meta_training_rows"], len(X))
                self.assertTrue(m["oof_plan"]["complete_oof"])
                self.assertTrue(m["fit_capacity_complete"])
                self.assertTrue(all(r["training_rows"] == len(X) for r in m["base_fit_records"] if r["phase"] == "full_base"))
                restored = pickle.loads(pickle.dumps(result["model"]))
                np.testing.assert_allclose(predict_bundle(restored, valid), result["test_pred"])
                if task == "classification":
                    self.assertEqual(result["test_pred"].shape, (9, 6))
                    np.testing.assert_allclose(result["test_pred"].sum(axis=1), 1.)
                    np.testing.assert_allclose(result["test_pred"][:, [1, 3, 5]], 0.)

    def test_oof_base_calls_never_receive_heldout_or_outer_labels(self):
        X, y = sample()
        c = candidate()
        packed = pack_ensemble_views(X, [X, X])
        captured = []
        original = fit_predict
        def spy(train, target, valid, test, **kwargs):
            self.assertIsNone(kwargs["y_valid"])
            np.testing.assert_array_equal(target, y[train.index.to_numpy()])
            if len(train) < len(X):
                self.assertEqual(len(set(train.index) & set(valid.index)), 0)
                pd.testing.assert_frame_equal(test, valid)
            captured.append((len(train), len(valid) if valid is not None else 0))
            return original(train, target, valid, test, **kwargs)
        with patch("frankenml_models.fit_predict", side_effect=spy):
            result = original(packed, y, packed.iloc[:9], packed.iloc[:9], task_type="regression", metric="rmse",
                n_classes=0, candidate=c, seed=7, threads=1, max_seconds=30, y_valid=np.full(9, np.nan))
        self.assertEqual(len(captured), 8)
        self.assertEqual(sum(rows == len(X) for rows, _ in captured), 2)
        self.assertTrue(np.isfinite(result["test_pred"]).all())

    def test_cleaning_and_imputation_train_only_in_each_base_fold(self):
        X, y = sample()
        X.loc[:5, "x"] = np.nan
        packed = pack_ensemble_views(X, [X, X])
        calls = []
        def clean(frame, target, config, **kwargs):
            self.assertNotIn("X_valid", kwargs)
            calls.append(frame.index.to_list())
            np.testing.assert_array_equal(target, y[frame.index.to_numpy()])
            return np.arange(len(frame)), np.ones(len(frame)), {"status": "disabled"}
        with patch("frankenml_cleaning.clean_training_rows", side_effect=clean):
            result = fit_predict(packed, y, None, packed.iloc[:9], task_type="regression", metric="rmse", n_classes=0,
                candidate=candidate(), seed=7, threads=1, max_seconds=30)
        self.assertEqual(len(calls), 8)
        self.assertTrue(all(len(rows) < len(X) for rows in calls[:6]))
        self.assertEqual(calls[-2:], [X.index.to_list(), X.index.to_list()])
        self.assertTrue(np.isfinite(result["test_pred"]).all())

    def test_temporal_meta_uses_only_covered_future_rows(self):
        X, y = sample(rows=72)
        X["period"] = np.repeat(np.arange(6), 12)
        packed = pack_ensemble_views(X, [X, X])
        result = fit_predict(packed, y, None, packed.iloc[:3], task_type="regression", metric="rmse", n_classes=0,
            candidate=candidate(), seed=7, threads=1, max_seconds=30, task_metadata={"_ensemble_time_column": "period"})
        m = result["metadata"]
        self.assertTrue(m["oof_plan"]["temporal_conditional"])
        self.assertFalse(m["oof_plan"]["complete_oof"])
        self.assertEqual(m["meta_training_rows"], len(m["oof_plan"]["covered_indices"]))
        self.assertLess(m["meta_training_rows"], len(X))
        for fold in m["oof_plan"]["fold_summaries"]:
            self.assertLess(fold["details"]["train_time_max"], fold["details"]["valid_time_min"])

    def test_invalid_predictions_and_incomplete_capacity_are_not_published(self):
        import frankenml_models
        original = frankenml_models.fit_predict
        for failure in ("nan", "deadline", "missing"):
            with self.subTest(failure=failure):
                def damaged(*args, **kwargs):
                    result = original(*args, **kwargs)
                    if failure == "nan":
                        result["test_pred"][0] = np.nan
                    elif failure == "deadline":
                        result["metadata"]["cooperative_deadline_reached"] = True
                    else:
                        result["model"] = None
                    return result
                with patch("frankenml_models.fit_predict", side_effect=damaged):
                    with self.assertRaises((ValueError, TimeoutError)):
                        run(candidate_override=candidate(method="blend"))
        with self.assertRaises(ValueError):
            _prediction(np.array([[.2, .2]]), 1, "classification", 2)

    def test_infeasible_oof_budget_and_memory_fail_before_any_base_fit(self):
        X, y = sample()
        packed = pack_ensemble_views(X, [X, X])
        original = fit_predict
        common = dict(task_type="regression", metric="rmse", n_classes=0, candidate=candidate(), seed=7, threads=1)
        with patch("frankenml_models.fit_predict", side_effect=AssertionError("base fit forbidden")):
            with self.assertRaisesRegex(ValueError, "OOF plan unavailable"):
                original(packed, y, None, packed, groups_train=np.ones(len(X)), max_seconds=30, **common)
            with self.assertRaises(TimeoutError):
                original(packed, y, None, packed, max_seconds=.01, **common)
            with patch("frankenml_stacking.MAX_META_CELLS", 3), self.assertRaisesRegex(ValueError, "memory"):
                original(packed, y, None, packed, max_seconds=30, **common)

    def test_tree_iteration_aliases_match_existing_worker(self):
        from frankenml_models import _boosting_count
        for family, default in (("catboost", 600), ("lightgbm", 1200), ("xgboost", 1000), ("extra_trees", 256), ("histgb", 400)):
            for params in ({}, {"iterations": 11, "n_estimators": 13}, {"best_iteration": 7, "iterations": 11, "n_estimators": 13, "max_iter": 15}):
                self.assertEqual(_requested_iterations({"family": family, "params": params}), _boosting_count(copy.deepcopy(params), family, default))

    def test_generated_blend_uses_only_materialized_views_and_preserves_order(self):
        from frankenml_candidates import normalize_ensemble_spec
        X, y = sample()
        spec = candidate(method="blend")["ensemble"]
        source = "def transform(train, valid, test):\n    raise RuntimeError('worker must never execute this')\n"
        members = copy.deepcopy(spec["members"])
        members[0]["recipe"].update(feature_code=source, feature_code_sha256=hashlib.sha256(source.encode()).hexdigest())
        spec["members"] = members
        spec = normalize_ensemble_spec(spec, task_type="regression")
        code_id = next(m["trial_id"] for m in spec["members"] if m["recipe"].get("feature_code"))
        views = []
        for member in spec["members"]:
            frame = X.copy()
            if member["trial_id"] == code_id:
                frame["materialized_square"] = frame.x ** 2
            views.append(frame)
            member["recipe"].pop("feature_code", None)
        with self.assertRaises(ValueError):
            normalize_ensemble_spec(spec, task_type="regression")
        normalized = normalize_ensemble_spec(spec, task_type="regression", allow_materialized_code=True)
        self.assertEqual([m["trial_id"] for m in normalized["members"]], [m["trial_id"] for m in spec["members"]])
        packed = pack_ensemble_views(X, views)
        result = fit_predict(packed, y, None, packed.iloc[:9], task_type="regression", metric="rmse", n_classes=0,
            candidate={"family": "llm_ensemble", "params": {}, "features": {}, "ensemble": spec}, seed=7,
            threads=1, max_seconds=30)
        self.assertEqual(result["metadata"]["actual_base_fits"], 2)
        np.testing.assert_allclose(predict_bundle(pickle.loads(pickle.dumps(result["model"])), packed.iloc[:9]), result["test_pred"])
        bad_spec = copy.deepcopy(spec)
        bad_spec["members"].reverse()
        bad_spec["weights"].reverse()
        with self.assertRaisesRegex(ValueError, "canonical"):
            fit_predict(packed, y, None, packed.iloc[:9], task_type="regression", metric="rmse", n_classes=0,
                candidate={"family": "llm_ensemble", "ensemble": bad_spec}, seed=7, threads=1, max_seconds=30)

    def test_stack_rejects_precomputed_code_transduction_and_one_temporal_window(self):
        from frankenml_candidates import normalize_ensemble_spec
        spec = candidate()["ensemble"]
        for change in ({"feature_code_sha256": "a" * 64}, {"features": {"domain_weighting": "conditional"}}):
            bad = copy.deepcopy(spec)
            bad["members"][0]["recipe"].update(change)
            with self.assertRaisesRegex(ValueError, "fold-local"):
                normalize_ensemble_spec(bad, task_type="regression", allow_materialized_code=True)
        X, y = sample()
        X["period"] = np.repeat([0, 1], 36)
        packed = pack_ensemble_views(X, [X, X])
        with patch("frankenml_models.fit_predict", side_effect=AssertionError("no fit")), self.assertRaisesRegex(ValueError, "fewer than two"):
            fit_predict(packed, y, None, packed.iloc[:9], task_type="regression", metric="rmse", n_classes=0,
                candidate=candidate(), seed=7, threads=1, max_seconds=30, task_metadata={"_ensemble_time_column": "period"})

    def test_corrupt_oof_plan_cannot_start_a_fit(self):
        from frankenml_oof import make_oof_plan
        X, y = sample()
        plan, meta = make_oof_plan(X, y, "regression", 7)
        plan[0]["valid_idx"] = plan[0]["train_idx"][:2]
        packed = pack_ensemble_views(X, [X, X])
        with patch("frankenml_oof.make_oof_plan", return_value=(plan, meta)), \
                patch("frankenml_models.fit_predict", side_effect=AssertionError("no fit")), \
                self.assertRaisesRegex(ValueError, "overlap|hash"):
            fit_predict(packed, y, None, packed.iloc[:9], task_type="regression", metric="rmse", n_classes=0,
                candidate=candidate(), seed=7, threads=1, max_seconds=30)

    def test_no_label_leakage_from_outer_labels_and_empty_inference(self):
        X, y = sample()
        packed = pack_ensemble_views(X, [X, X])
        args = dict(task_type="regression", metric="rmse", n_classes=0, candidate=candidate(), seed=7, threads=1, max_seconds=30)
        first = fit_predict(packed, y, packed.iloc[:9], packed.iloc[:9], y_valid=np.arange(9.), **args)
        second = fit_predict(packed, y, packed.iloc[:9], packed.iloc[:9], y_valid=np.full(9, 1.e20), **args)
        np.testing.assert_array_equal(first["test_pred"], second["test_pred"])
        self.assertEqual(predict_bundle(first["model"], packed.iloc[:0]).shape, (0,))

    def test_oof_blend_learns_convex_weights_and_refits_even_zero_weight_bases(self):
        from frankenml_candidates import normalize_ensemble_spec
        for task in ("regression", "classification"):
            with self.subTest(task=task):
                c = candidate(task, "blend")
                c["ensemble"].update(weight_mode="oof", folds=3)
                c["ensemble"] = normalize_ensemble_spec(c["ensemble"], task_type=task)
                result, X, y, valid = run(task, "blend", candidate_override=c, full=True)
                m = result["metadata"]
                self.assertEqual((m["actual_base_fits"], m["actual_oof_base_fits"], m["actual_full_base_fits"]), (8, 6, 2))
                self.assertEqual((m["actual_meta_fits"], m["actual_weight_optimizations"]), (0, 1))
                self.assertEqual((m["meta_training_rows"], m["weight_training_rows"]), (0, len(X)))
                self.assertIsNone(result["model"].meta)
                self.assertEqual(len(result["model"].bases), 2)
                learned = np.asarray(m["learned_weights"])
                self.assertTrue(np.all(learned >= 0))
                self.assertAlmostEqual(learned.sum(), 1.)
                if task == "regression":
                    self.assertFalse(np.allclose(learned, c["ensemble"]["weights"]))
                    self.assertEqual(np.count_nonzero(learned), 1)
                self.assertEqual(m["oof_fit_score_scope"], "adaptive_training_oof_not_independent_validation")
                np.testing.assert_allclose(predict_bundle(pickle.loads(pickle.dumps(result["model"])), valid), result["test_pred"])

    def test_oof_blend_optimizer_only_receives_covered_training_labels(self):
        from frankenml_candidates import normalize_ensemble_spec
        from frankenml_ensemble import incremental_ensemble
        X, y = sample()
        X["period"] = np.repeat(np.arange(6), 12)
        packed = pack_ensemble_views(X, [X, X])
        c = candidate(method="blend")
        c["ensemble"].update(weight_mode="oof", folds=3)
        c["ensemble"] = normalize_ensemble_spec(c["ensemble"], task_type="regression")
        captured = []
        def optimize(target, predictions, metric, **kwargs):
            captured.append(np.asarray(target).copy())
            np.testing.assert_array_equal(kwargs["initial_weights"], c["ensemble"]["weights"])
            return incremental_ensemble(target, predictions, metric, **kwargs)
        common = dict(task_type="regression", metric="rmse", n_classes=0, candidate=c, seed=7, threads=1,
                      max_seconds=30, task_metadata={"_ensemble_time_column": "period"})
        with patch("frankenml_ensemble.incremental_ensemble", side_effect=optimize):
            first = fit_predict(packed, y, packed.iloc[:9], packed.iloc[:9], y_valid=np.zeros(9), **common)
            second = fit_predict(packed, y, packed.iloc[:9], packed.iloc[:9], y_valid=np.full(9, 1.e20), **common)
        covered = first["metadata"]["oof_plan"]["covered_indices"]
        self.assertLess(len(covered), len(y))
        self.assertEqual(len(captured), 2)
        for received in captured:
            np.testing.assert_array_equal(received, y[covered])
        np.testing.assert_array_equal(first["model"].weights, second["model"].weights)
        np.testing.assert_array_equal(first["test_pred"], second["test_pred"])


if __name__ == "__main__":
    unittest.main()
