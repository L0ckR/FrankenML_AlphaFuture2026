"""Synthetic feature/candidate integration; no predictor fits or network."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import pickle
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_candidates import effective_config, normalize_fitted_feature_config, semantic_fingerprint
from frankenml_features import FeatureBuilder


class FittedIntegrationTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({"x": [1., 3., 10., 14., np.nan, 20.], "other": [5., 4., 3., 2., 1., 0.],
                             "group": ["a", "a", "b", "b", None, "c"], "drop": [1., 2., 3., 4., 5., 6.]})

    def controls(self):
        return {"drop_columns": ["drop"], "frequency_encoding": True, "missing_count": True,
                "missing_indicators": True, "row_aggregates": True, "log_skew": ["x"],
                "pairwise": [{"left": "x", "right": "other", "op": "product"}]}

    def fitted(self):
        return {"numeric": [{"column": "x", "kind": "quantile_normal"}],
                "groups": [{"by": ["group"], "columns": ["x"], "statistics": ["mean", "deviation", "count"]}]}

    def candidate(self, features=None, family="lightgbm"):
        return {"family": family, "params": {}, "features": features or {}, "hypothesis": "synthetic"}

    def test_disabled_output_and_metadata_match_frozen_legacy_golden(self):
        # Captured from unmodified production FeatureBuilder on this synthetic
        # frame before integration; JSON frame + metadata + categorical indices.
        expected = {"catboost": "4ae97f05c2c00fb86843a90413e8e91d106b7bb5bb9ddc573bc9c9e1bd30bec9",
                    "lightgbm": "4ae97f05c2c00fb86843a90413e8e91d106b7bb5bb9ddc573bc9c9e1bd30bec9",
                    "xgboost": "4ae97f05c2c00fb86843a90413e8e91d106b7bb5bb9ddc573bc9c9e1bd30bec9",
                    "extra_trees": "e58d5465569dc236891e492edbbac2042a19226e3c076161b55fde9e858592a5",
                    "histgb": "258032b4eae3fc5a3b73c10da83a4d5482d81aff5af918a821a4cce83ec9cda5",
                    "linear": "e530a26337085a75d22b82a95b95254ede2b607b8850f0ea2b02c022d2b88c82"}
        for family, digest in expected.items():
            for off in ["absent", None, {}, {"numeric": [], "groups": []}]:
                with self.subTest(family=family, off=off):
                    config = self.controls()
                    if off != "absent": config["fitted_transforms"] = off
                    builder = FeatureBuilder(config, family=family); z = builder.fit_transform(self.frame())
                    payload = {"frame": z.to_json(orient="split"), "metadata": builder.metadata(),
                               "categorical_indices": builder.categorical_indices_}
                    self.assertEqual(hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest(), digest)

    def test_derived_features_are_appended_after_explicit_source_selection(self):
        cfg = {"selected_columns": ["x", "group"], "fitted_transforms": self.fitted()}
        builder = FeatureBuilder(cfg, "lightgbm").fit(self.frame())
        self.assertEqual(builder.source_columns_, ["x", "group"])
        meta = builder.metadata()["fitted_transforms"]
        self.assertEqual(meta["input_schema"], [["x", "numeric"], ["group", "categorical"]])
        self.assertEqual(len(meta["output_columns"]), 4)
        self.assertTrue(set(meta["output_columns"]).issubset(builder.display_feature_names_))
        self.assertNotIn("other", builder.display_feature_names_)
        self.assertNotIn("drop", builder.display_feature_names_)
        self.assertEqual(meta["fit_scope"], "training_X_only")

    def test_requested_excluded_source_rejected_before_fit(self):
        for controls in [{"drop_columns": ["x"]}, {"selected_columns": ["x"]}]:
            cfg = {**controls, "fitted_transforms": self.fitted()}
            with self.assertRaisesRegex(ValueError, "excluded source"):
                normalize_fitted_feature_config(cfg, "lightgbm")
            with self.assertRaisesRegex(ValueError, "excluded source"):
                FeatureBuilder(cfg).fit(self.frame())

    def test_state_reused_before_generate_and_pickle_inference(self):
        builder = FeatureBuilder({"fitted_transforms": self.fitted()}, "catboost").fit(self.frame())
        before = pickle.dumps(builder)
        q = self.frame().iloc[[0, 1]].copy(); q.x = [1000., -1000.]
        q.group = ["a", "new"]
        z = builder.transform(q)
        names = builder.fitted_transforms_.group_states_[0]["names"]
        display = {v: k for k, v in builder.feature_name_map_.items()}
        np.testing.assert_allclose(z[display[names[("x", "mean")]]], [2., np.nan], equal_nan=True)
        np.testing.assert_allclose(z[display[names[("x", "deviation")]]], [998., np.nan], equal_nan=True)
        self.assertEqual(before, pickle.dumps(builder))
        pd.testing.assert_frame_equal(z, pickle.loads(before).transform(q))

    def test_missing_source_is_not_silently_imputed_when_fitted_active(self):
        builder = FeatureBuilder({"fitted_transforms": self.fitted()}).fit(self.frame())
        with self.assertRaisesRegex(ValueError, "Missing fitted transform source"):
            builder.transform(self.frame().drop(columns="group"))
        wrong = self.frame(); wrong.x = wrong.x.astype(str)
        with self.assertRaisesRegex(ValueError, "schema"): builder.transform(wrong)

    def test_failed_refit_disables_stale_builder_and_reports_constant_outputs(self):
        cfg = {"fitted_transforms": {"groups": [{"by": ["group"], "columns": ["x"], "statistics": ["count"]}]}}
        X = pd.DataFrame({"group": ["a", "a", "b", "b"], "x": [1., 2., 3., 4.]})
        builder = FeatureBuilder(cfg).fit(X)
        meta = builder.metadata()["fitted_transforms"]
        self.assertEqual(meta["retained_output_columns"], [])
        self.assertEqual(meta["dropped_output_columns"], meta["output_columns"])
        with self.assertRaises(ValueError): builder.fit(X.drop(columns="x"))
        with self.assertRaisesRegex(RuntimeError, "must be fitted"): builder.transform(X)

    def test_empty_config_identity_and_strict_invalid_configs(self):
        base = semantic_fingerprint(self.candidate(), task_type="regression")
        for value in [None, {}, {"numeric": [], "groups": []}]:
            self.assertEqual(base, semantic_fingerprint(self.candidate({"fitted_transforms": value}), task_type="regression"))
        for value in [False, True, [], {"numeric": [{"column": "x", "kind": "quantile_normal", "n_quantiles": True}]},
                      {"numeric": [{"column": "x", "kind": "unknown"}]}]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_fitted_feature_config({"fitted_transforms": value}, "lightgbm")

    def test_equivalent_defaults_order_and_merged_group_specs_share_fingerprint(self):
        a = {"numeric": [{"column": "x", "kind": "winsorize"}, {"column": "other", "kind": "quantile_uniform"}],
             "groups": [{"by": ["group"], "columns": ["x", "other"], "statistics": ["deviation", "mean"]}]}
        b = {"numeric": [{"column": "other", "kind": "quantile_uniform", "n_quantiles": 128},
                          {"column": "x", "kind": "winsorize", "lower": .01, "upper": .99}],
             "groups": [{"by": ["group"], "columns": ["other"], "statistics": ["mean", "deviation"]},
                        {"by": ["group"], "columns": ["x"], "statistics": ["mean", "deviation"]}]}
        ca, cb = self.candidate({"fitted_transforms": a}), self.candidate({"fitted_transforms": b})
        self.assertEqual(semantic_fingerprint(ca, task_type="regression"), semantic_fingerprint(cb, task_type="regression"))
        self.assertEqual(effective_config(ca, task_type="regression"), effective_config(cb, task_type="regression"))
        fa, fb = FeatureBuilder(ca["features"]), FeatureBuilder(cb["features"])
        pd.testing.assert_frame_equal(fa.fit_transform(self.frame()), fb.fit_transform(self.frame()))
        changed = deepcopy(cb); changed["features"]["fitted_transforms"]["numeric"][0]["n_quantiles"] = 64
        self.assertNotEqual(semantic_fingerprint(ca, task_type="regression"), semantic_fingerprint(changed, task_type="regression"))

    def test_unsupported_builders_reject_active_transform_in_validator(self):
        for family in ["text_linear", "kmeans", "isolation_forest", "ecod", "lof"]:
            with self.subTest(family=family), self.assertRaisesRegex(ValueError, "not supported"):
                normalize_fitted_feature_config({"fitted_transforms": self.fitted()}, family)
            self.assertEqual(normalize_fitted_feature_config({"fitted_transforms": None}, family), {})
        for family in ["catboost_ranker", "lightgbm_ranker", "linear"]:
            self.assertIn("fitted_transforms", normalize_fitted_feature_config({"fitted_transforms": self.fitted()}, family))

    def test_config_is_copied_and_unknown_transform_fields_reject(self):
        cfg = {"fitted_transforms": self.fitted()}; saved = deepcopy(cfg)
        normalized = normalize_fitted_feature_config(cfg, "lightgbm")
        normalized["fitted_transforms"]["numeric"].clear()
        self.assertEqual(cfg, saved)
        cfg["fitted_transforms"]["future_option"] = True
        with self.assertRaises(ValueError): normalize_fitted_feature_config(cfg, "lightgbm")


if __name__ == "__main__":
    unittest.main()
