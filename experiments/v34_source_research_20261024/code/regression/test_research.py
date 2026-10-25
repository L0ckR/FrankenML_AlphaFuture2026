"""Leakage, paired design and tiny CPU execution contracts. No task data/API."""
import copy
import json
import os
from pathlib import Path
import sys
import time
import unittest

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(HERE), str(ROOT / "versions/v33_adaptive_evidence/src")]
import numpy as np
import pandas as pd
import research
from wids_blocks import InputBlocks


def sample():
    rng = np.random.default_rng(17)
    n = 160
    x = np.tile(np.linspace(-3, 3, 40), 4)
    frame = pd.DataFrame({"period": np.repeat([1., 2., 3., 4.], 40),
        "entity": np.tile([f"entity_{i}" for i in range(40)], 4),
        "site": np.tile([f"site_{i % 2}" for i in range(40)], 4),
        "a": x, "b": 2 * x + rng.normal(0, .01, n),
        "c": 3 * x + rng.normal(0, .01, n)})
    frame.loc[[5, 45, 85, 125], "b"] = np.nan
    target = 10 + x * 2 + .3 * frame.period.to_numpy()
    metadata = {"time_column": "period", "execution_device": "cpu",
        "regression_schema": {"temporal_history": {"time_column": "period",
            "keys": [["entity", "site"]], "smoothing": 2.}}}
    return frame, target, metadata


class BlockContracts(unittest.TestCase):
    def test_finite_balanced_matched_schedule(self):
        recipes = research.initial_candidates()
        self.assertEqual(len(recipes), 15)
        self.assertEqual(len({r["recipe_id"] for r in recipes}), 15)
        for start in range(0, 15, 3):
            self.assertEqual([r["family"] for r in recipes[start:start + 3]], list(research.FAMILIES))
        for family in research.FAMILIES:
            variants = [r for r in recipes if r["family"] == family]
            self.assertTrue(all(r["params"] == variants[0]["params"] for r in variants))
        self.assertTrue(research.study_recipe_groups()["combined_does_not_inherit_single_block_evidence"])
        with self.assertRaises(ValueError): research.suggest_candidate(None, "xgboost", 1)

    def test_fit_only_blocks_ignore_query_distribution_and_preserve_raw(self):
        x, _, _ = sample()
        block = InputBlocks(pca=True, imputation=True, threads=1, time_column="period")
        original = block.fit_transform(x.iloc[:120])
        before = block.pca_groups_[0][2].mean_.copy()
        extreme = x.iloc[120:].copy(); extreme[["a", "b", "c"]] *= 1e7
        block.transform(extreme)
        np.testing.assert_array_equal(before, block.pca_groups_[0][2].mean_)
        pd.testing.assert_frame_equal(original[x.columns], x.iloc[:120].reset_index(drop=True))
        self.assertTrue(np.isfinite(original.filter(regex="^__v34_").to_numpy(float)).all())
        self.assertNotIn("period", block.evidence_["imputation"]["predictors"])
        self.assertFalse(block.evidence_["target_labels_used"])
        self.assertFalse(block.evidence_["query_statistics_used"])

    def test_unavailable_block_and_schema_collision_fail_explicitly(self):
        x, _, _ = sample()
        with self.assertRaisesRegex(ValueError, "Imputation block unavailable"):
            InputBlocks(imputation=True).fit(x.drop(columns="b"))
        with self.assertRaisesRegex(ValueError, "PCA block unavailable"):
            InputBlocks(pca=True).fit(x[["a"]])
        with self.assertRaisesRegex(ValueError, "namespace collision"):
            InputBlocks().fit(x.assign(__v34_bad=1))
        block = InputBlocks().fit(x)
        with self.assertRaisesRegex(ValueError, "schema"):
            block.transform(x.assign(unexpected_target=1))

    def test_history_is_explicit_past_only_and_query_batch_invariant(self):
        from frankenml_supervised_features import TemporalHistoryEncoder
        x, y, metadata = sample()
        schema = research.schema_from_training(x, metadata)
        history = schema["temporal_history"]
        encoder = TemporalHistoryEncoder(history).fit(x, y)
        first = encoder.transform(x)
        changed = y.copy(); changed[x.period.to_numpy() >= 3] += 1e6
        altered = TemporalHistoryEncoder(history).fit(x, changed).transform(x)
        pd.testing.assert_frame_equal(first[x.period <= 3], altered[x.period <= 3])
        one = encoder.transform(x.iloc[[159]]).reset_index(drop=True)
        many = encoder.transform(x.iloc[120:]).iloc[[-1]].reset_index(drop=True)
        pd.testing.assert_frame_equal(one, many)
        with self.assertRaisesRegex(ValueError, "explicit available"):
            research.schema_from_training(x, {})
        bad = copy.deepcopy(metadata); bad["regression_schema"]["temporal_history"]["keys"] = [["absent", "site"]]
        with self.assertRaisesRegex(ValueError, "unavailable"):
            research.schema_from_training(x, bad)

    def test_selector_only_uses_positive_exact_single_block_pairs(self):
        recipes = research.initial_candidates()
        records = {r["recipe_id"]: {"recipe": r, "score": 40.} for r in recipes}
        records["xgboost__residual_pca"]["score"] = 38.
        records["lightgbm__residual_imputation"]["score"] = 37.
        records["catboost__residual_combined"]["score"] = 20.
        selected = research.select_block_pairs(records)
        self.assertEqual([r["candidate_id"] for r in selected],
            ["xgboost__residual_pca", "lightgbm__residual_imputation"])
        self.assertEqual(selected, research.select_block_pairs(dict(reversed(list(records.items())))))
        records["xgboost__residual_pca"]["recipe"]["params"]["max_depth"] += 1
        records["lightgbm__residual_imputation"]["score"] = float("nan")
        self.assertEqual(research.select_block_pairs(records), [])


class TinyNativeExecution(unittest.TestCase):
    def test_three_cpu_families_combined_blocks_and_fixed_refit(self):
        x, y, metadata = sample()
        for family in research.FAMILIES:
            with self.subTest(family=family):
                recipe = next(r for r in research.initial_candidates()
                    if r["family"] == family and r["method_tag"] == "residual_combined")
                recipe["params"] = ({"iterations": 4, "depth": 2} if family == "catboost" else
                    {"n_estimators": 4, "num_leaves": 3, "min_child_samples": 5} if family == "lightgbm" else
                    {"n_estimators": 4, "max_depth": 2})
                out = research.fit_predict(x[:120], y[:120], x[120:], y[120:],
                    {"first": x.iloc[:3], "second": x.iloc[3:5]}, recipe=recipe,
                    threads=1, max_seconds=30, task_metadata=metadata)
                self.assertEqual(out["valid_pred"].shape, (40,))
                self.assertEqual(out["test_pred"]["first"].shape, (3,))
                self.assertTrue(out["metadata"]["fit_capacity_complete"])
                self.assertEqual(out["metadata"]["device"], "cpu")
                json.dumps(out["metadata"], allow_nan=False)
                locked = research.lock_recipe_for_refit(recipe, out)
                self.assertEqual(locked["resolved_history"], out["metadata"]["schema"]["temporal_history"])
                changed = copy.deepcopy(recipe); changed["params"]["unexpected"] = 1
                with self.assertRaisesRegex(ValueError, "exact successful"):
                    research.lock_recipe_for_refit(changed, out)
                final = research.fit_predict(x, y, None, None, x.iloc[:5], recipe=locked,
                    threads=1, max_seconds=300, refit=True, task_metadata=metadata)
                self.assertEqual(final["valid_pred"].size, 0)
                self.assertEqual(final["test_pred"].shape, (5,))
                self.assertEqual(final["metadata"]["fixed_iterations_requested"], out["best_iteration"])
                self.assertEqual(final["metadata"]["early_stop_rows"], 0)
                self.assertTrue(np.isfinite(final["test_pred"]).all())

    def test_rejects_leaky_stop_refit_labels_wrong_device_or_unknown_parameter(self):
        x, y, metadata = sample(); recipe = research.initial_candidates()[0]
        for refit, cap in ((False, 241.), (True, 1201.)):
            with self.subTest(refit=refit), self.assertRaisesRegex(ValueError, "positive wall ceiling"):
                research.fit_predict(x[:120], y[:120], None, None, x[:5], recipe=recipe,
                    threads=1, max_seconds=cap, refit=refit, task_metadata=metadata)
        with self.assertRaisesRegex(ValueError, "strictly later"):
            research.fit_predict(x[:120], y[:120], x[:20], y[:20], x[:5], recipe=recipe,
                threads=1, max_seconds=30, task_metadata=metadata)
        with self.assertRaisesRegex(ValueError, "no stopping"):
            research.fit_predict(x[:120], y[:120], x[120:], y[120:], x[:5], recipe=recipe,
                threads=1, max_seconds=30, refit=True, task_metadata=metadata)
        with self.assertRaisesRegex(ValueError, "CPU-only"):
            research.schema_from_training(x, {**metadata, "execution_device": "cuda"})
        recipe["params"]["invented_parameter"] = 123
        with self.assertRaisesRegex(ValueError, "Unsupported model parameter"):
            research.compile_candidate(recipe, research.schema_from_training(x, metadata))


if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    unittest.main()
