"""Synthetic transformer contract tests: no estimators, APIs or real datasets."""
from copy import deepcopy
import inspect
import json
from pathlib import Path
import pickle
import sys
import unittest

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer

_source = Path(__file__).resolve().parents[1] / "staged_source"
if not _source.is_dir():
    _source = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(_source))
from frankenml_fitted_transforms import FittedTransforms, MAX_QUANTILE_ROWS


class FittedTransformTests(unittest.TestCase):
    def data(self):
        X = pd.DataFrame({"x": [1., 3., 10., 14., np.nan, 20.],
                          "other": [5., 4., 3., 2., 1., 0.],
                          "group": ["a", "a", "b", "b", None, "__MISSING__"],
                          "text": pd.Series(["abc"] * 6, dtype="string")})
        X.index = pd.Index([7, 7, 3, 4, 2, 1], name="row")
        X.attrs = {"dictionary": {"x": {"unit": "metres"}}}
        return X

    def config(self):
        return {"numeric": [{"column": "x", "kind": "quantile_uniform", "n_quantiles": 4},
                            {"column": "other", "kind": "quantile_normal"},
                            {"column": "x", "kind": "winsorize", "lower": .25, "upper": .75}],
                "groups": [{"by": ["group"], "columns": ["x"]}]}

    def group_name(self, fitted, stat):
        return next(v["name"] for v in fitted.metadata()["groups"][0]["outputs"] if v["statistic"] == stat)

    def test_x_only_interface_and_identity_default(self):
        X = self.data()
        self.assertEqual(list(inspect.signature(FittedTransforms.fit).parameters), ["self", "X"])
        self.assertEqual(list(inspect.signature(FittedTransforms.fit_transform).parameters), ["self", "X"])
        out = FittedTransforms().fit_transform(X)
        pd.testing.assert_frame_equal(X, out)
        self.assertIsNot(out, X)

    def test_original_values_dtypes_index_and_nested_attrs_unchanged(self):
        X = self.data(); before = deepcopy(X)
        out = FittedTransforms(self.config()).fit_transform(X)
        pd.testing.assert_frame_equal(X, before)
        pd.testing.assert_frame_equal(out[X.columns], X)
        self.assertEqual(out.attrs, X.attrs)
        self.assertEqual(out.index.tolist(), X.index.tolist())
        out.attrs["dictionary"]["x"]["unit"] = "changed"
        out.iloc[0, 0] = 999
        self.assertEqual(X.iloc[0, 0], 1.)
        self.assertEqual(X.attrs["dictionary"]["x"]["unit"], "metres")

    def test_group_population_moments_and_finite_count(self):
        X = self.data(); fitted = FittedTransforms(self.config()).fit(X); z = fitted.transform(X)
        np.testing.assert_allclose(z[self.group_name(fitted, "mean")], [2, 2, 12, 12, np.nan, 20], equal_nan=True)
        np.testing.assert_allclose(z[self.group_name(fitted, "std")], [1, 1, 2, 2, np.nan, 0], equal_nan=True)
        np.testing.assert_allclose(z[self.group_name(fitted, "count")], [2, 2, 2, 2, 0, 1])
        np.testing.assert_allclose(z[self.group_name(fitted, "deviation")], [-1, 1, -2, 2, np.nan, 0], equal_nan=True)
        self.assertTrue(fitted.metadata()["group_self_inclusion"])
        self.assertEqual(fitted.metadata()["group_std_ddof"], 0)

    def test_known_missing_key_and_unseen_key_are_distinct(self):
        X = self.data(); X.iloc[4, 0] = 50
        fitted = FittedTransforms(self.config()).fit(X)
        query = X.iloc[[4, 5, 0]].copy()
        query.iloc[2, 2] = "new"
        z = fitted.transform(query)
        np.testing.assert_allclose(z[self.group_name(fitted, "mean")], [50, 20, np.nan], equal_nan=True)
        np.testing.assert_allclose(z[self.group_name(fitted, "count")], [1, 1, 0])

    def test_typed_key_collisions_and_composite_separator(self):
        X = pd.DataFrame({"g": pd.Series([True, 1, "1", None, "missing", "a|b", "a"], dtype=object),
                          "h": ["c", "c", "c", "c", "c", "c", "b|c"], "x": np.arange(7, dtype=float)})
        fitted = FittedTransforms({"groups": [{"by": ["g", "h"], "columns": ["x"], "statistics": ["mean"]}]}).fit(X)
        self.assertEqual(fitted.metadata()["groups"][0]["key_count"], 7)
        np.testing.assert_allclose(fitted.transform(X)[self.group_name(fitted, "mean")], X.x)

    def test_numeric_integer_float_keys_match_without_large_integer_collision(self):
        X = pd.DataFrame({"g": pd.Series([1, 2**53, 2**53 + 1], dtype=object), "x": [10., 20., 30.]})
        f = FittedTransforms({"groups": [{"by": ["g"], "columns": ["x"], "statistics": ["mean"]}]}).fit(X)
        q = pd.DataFrame({"g": pd.Series([1., 2**53, 2**53 + 1], dtype=object), "x": [0., 0., 0.]})
        np.testing.assert_allclose(f.transform(q)[self.group_name(f, "mean")], [10., 20., 30.])

    def test_extreme_inference_and_batch_do_not_update_fit_or_existing_rows(self):
        X = self.data(); fitted = FittedTransforms(self.config()).fit(X)
        initial = fitted.transform(X); state = pickle.dumps(fitted); meta = fitted.metadata()
        q = X.iloc[[0, 1]].copy(); q.x = [1e308, -1e308]; q.other = [-1e308, 1e308]
        q.group = ["a", "never_seen"]
        combined = pd.concat([X, q], axis=0)
        actual = fitted.transform(combined)
        pd.testing.assert_frame_equal(initial, actual.iloc[:len(X)])
        pd.testing.assert_frame_equal(fitted.transform(q), actual.iloc[len(X):])
        self.assertEqual(state, pickle.dumps(fitted))
        self.assertEqual(meta, fitted.metadata())

    def test_train_support_fits_only_training_not_query_quantiles(self):
        X = pd.DataFrame({"x": [0., 1., 2., 3., 4.]})
        cfg = {"numeric": [{"column": "x", "kind": "quantile_uniform", "n_quantiles": 5},
                           {"column": "x", "kind": "winsorize", "lower": .25, "upper": .75}]}
        f = FittedTransforms(cfg).fit(X); q = pd.DataFrame({"x": [-1000., 2., 1000.]})
        z = f.transform(q); names = f.output_columns_
        np.testing.assert_allclose(z[names[0]], [0., .5, 1.])
        np.testing.assert_allclose(z[names[1]], [1., 2., 3.])

    def test_constant_all_missing_and_nonfinite_metadata(self):
        X = pd.DataFrame({"constant": [5., 5., np.nan, np.inf], "empty": [np.nan, np.inf, -np.inf, np.nan]})
        cfg = {"numeric": [{"column": "constant", "kind": "quantile_uniform"},
                           {"column": "constant", "kind": "quantile_normal"},
                           {"column": "constant", "kind": "winsorize"},
                           {"column": "empty", "kind": "quantile_normal"}]}
        f = FittedTransforms(cfg).fit(X)
        q = pd.DataFrame({"constant": [-1e10, 1e10, np.nan, np.inf], "empty": [1., 2., 3., 4.]})
        z = f.transform(q)
        for name, val in zip(f.output_columns_, [0., .5, 5., np.nan]):
            np.testing.assert_allclose(z[name], [val, val, np.nan, np.nan] if not np.isnan(val) else [np.nan] * 4, equal_nan=True)
        self.assertEqual([s["status"] for s in f.metadata()["numeric"]], ["constant"] * 3 + ["all_missing"])
        self.assertEqual(next(s for s in f.metadata()["numeric"] if s["spec"]["column"] == "constant")["finite_count"], 2)
        json.dumps(f.metadata(), allow_nan=False)

    def test_deterministic_bounded_quantile_subsample(self):
        X = pd.DataFrame({"x": np.random.default_rng(8).normal(size=MAX_QUANTILE_ROWS + 1000)})
        cfg = {"numeric": [{"column": "x", "kind": "quantile_normal", "n_quantiles": 64}]}
        a = FittedTransforms(cfg).fit(X); b = FittedTransforms(cfg).fit(X)
        self.assertEqual(a.metadata(), b.metadata())
        self.assertEqual(a.metadata()["numeric"][0]["fit_rows"], MAX_QUANTILE_ROWS)
        self.assertEqual(a.metadata()["numeric"][0]["effective_n_quantiles"], 64)
        pd.testing.assert_frame_equal(a.transform(X.iloc[::50]), b.transform(X.iloc[::50]))

    def test_outlier_does_not_collapse_distinct_normal_quantiles(self):
        X = pd.DataFrame({"x": [0., 1., 2., 3., 1e12]})
        f = FittedTransforms({"numeric": [{"column": "x", "kind": "quantile_normal", "n_quantiles": 5}]}).fit(X)
        direct = QuantileTransformer(n_quantiles=5, output_distribution="normal", subsample=None, random_state=0).fit_transform(X)
        actual = f.transform(X)[f.output_columns_[0]].to_numpy()
        np.testing.assert_allclose(actual, direct.ravel())
        self.assertEqual(len(np.unique(actual)), 5)

    def test_unrepresentable_quantile_interpolation_fails_explicitly(self):
        X = pd.DataFrame({"x": [-1e308, 1e308]})
        with self.assertRaisesRegex(ValueError, "Quantile interpolation overflow"):
            FittedTransforms({"numeric": [{"column": "x", "kind": "quantile_normal"}]}).fit(X)

    def test_pickle_roundtrip(self):
        X = self.data(); a = FittedTransforms(self.config()).fit(X)
        b = pickle.loads(pickle.dumps(a))
        self.assertEqual(a.metadata(), b.metadata())
        pd.testing.assert_frame_equal(a.transform(X), b.transform(X))

    def test_full_refit_replaces_old_state(self):
        X = self.data(); f = FittedTransforms(self.config()).fit(X)
        changed = X.copy(); changed.x = changed.x * 10
        f.fit(changed); new = FittedTransforms(self.config()).fit(changed)
        self.assertEqual(f.metadata(), new.metadata())
        pd.testing.assert_frame_equal(f.transform(X), new.transform(X))

    def test_failed_refit_cannot_reuse_old_state(self):
        f = FittedTransforms(self.config()).fit(self.data())
        with self.assertRaises(ValueError): f.fit(self.data().drop(columns="x"))
        with self.assertRaisesRegex(ValueError, "not fitted"): f.transform(self.data())

    def test_empty_transform_preserves_schema(self):
        X = self.data(); f = FittedTransforms(self.config()).fit(X); out = f.transform(X.iloc[:0])
        self.assertEqual(list(out.columns), list(X.columns) + f.output_columns_)
        self.assertEqual(out.shape[0], 0)

    def test_strict_schema_missing_extra_reorder_wrong_family(self):
        X = self.data(); f = FittedTransforms(self.config()).fit(X)
        wrong = X.copy(); wrong.x = wrong.x.astype("string")
        for q in [X.drop(columns="other"), X.assign(extra=1), X[list(reversed(X.columns))], wrong]:
            with self.subTest(columns=list(q.columns)), self.assertRaisesRegex(ValueError, "schema"):
                f.transform(q)

    def test_nullable_numeric_and_evolving_categorical_schema(self):
        X = pd.DataFrame({"x": pd.Series([1, 2, 3], dtype="Int64"), "g": pd.Categorical(["a", "a", "b"])})
        f = FittedTransforms({"groups": [{"by": ["g"], "columns": ["x"], "statistics": ["mean"]}]}).fit(X)
        q = pd.DataFrame({"x": [1., np.nan], "g": ["a", "unseen"]})
        np.testing.assert_allclose(f.transform(q)[self.group_name(f, "mean")], [1.5, np.nan], equal_nan=True)

    def test_numeric_boolean_and_complex_rejected(self):
        for values in [[True, False], [1+2j, 3+4j], ["1", "2"]]:
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, "numeric"):
                FittedTransforms({"numeric": [{"column": "x", "kind": "quantile_normal"}]}).fit(pd.DataFrame({"x": values}))

    def test_duplicate_or_nonstring_input_columns_rejected(self):
        for X in [pd.DataFrame([[1, 2]], columns=["x", "x"]), pd.DataFrame({0: [1]}), pd.DataFrame({"": [1]})]:
            with self.assertRaises(ValueError): FittedTransforms().fit(X)

    def test_missing_column_and_empty_fit_rejected(self):
        f = FittedTransforms({"numeric": [{"column": "missing", "kind": "winsorize"}]})
        with self.assertRaisesRegex(ValueError, "Missing configured"): f.fit(self.data())
        with self.assertRaisesRegex(ValueError, "empty"): FittedTransforms().fit(self.data().iloc[:0])

    def test_unfitted_rejected(self):
        with self.assertRaisesRegex(ValueError, "not fitted"): FittedTransforms().transform(self.data())
        with self.assertRaisesRegex(ValueError, "not fitted"): FittedTransforms().metadata()

    def test_numeric_config_strictness(self):
        base = {"column": "x", "kind": "quantile_normal"}
        invalid = [{**base, "n_quantiles": value} for value in [True, False, 2., 1, 257, "64", None]]
        invalid += [{**base, "lower": .1}, {**base, "random_state": 1}, {**base, "kind": "power"},
                    {**base, "column": True}, {"column": "x", "kind": "winsorize", "lower": True},
                    {"column": "x", "kind": "winsorize", "lower": .9, "upper": .1},
                    {"column": "x", "kind": "winsorize", "lower": np.nan},
                    {"column": "x", "kind": "winsorize", "n_quantiles": 10}]
        for spec in invalid:
            with self.subTest(spec=spec), self.assertRaises(ValueError): FittedTransforms({"numeric": [spec]})

    def test_top_level_group_and_output_caps_strictness(self):
        invalid = [[], True, {"unknown": True}, {"numeric": {}}, {"groups": {}},
                   {"numeric": [{"column": str(i), "kind": "winsorize"} for i in range(9)]},
                   {"groups": [{"by": ["g"], "columns": [str(i)]} for i in range(5)]},
                   {"groups": [{"by": ["g"], "columns": [str(i) for i in range(7)]}]},
                   {"groups": [{"by": ["a", "b", "c"], "columns": ["x"]}]},
                   {"groups": [{"by": ["g"], "columns": ["g"]}]},
                   {"groups": [{"by": ["g"], "columns": ["x"], "statistics": ["median"]}]},
                   {"groups": [{"by": ["g"], "columns": ["x"], "statistics": []}]},
                   {"groups": [{"by": ["g"], "columns": ["x"], "ddof": 1}]}]
        for cfg in invalid:
            with self.subTest(cfg=cfg), self.assertRaises(ValueError): FittedTransforms(cfg)

    def test_duplicate_specs_rejected_including_reordered_keys(self):
        spec = {"column": "x", "kind": "winsorize"}
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            FittedTransforms({"numeric": [spec, {**spec, "lower": .1}]})
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            FittedTransforms({"groups": [{"by": ["a", "b"], "columns": ["x"]},
                                         {"by": ["b", "a"], "columns": ["x"], "statistics": ["mean"]}]})

    def test_group_retained_key_cap_rejects_without_silent_dropping(self):
        X = pd.DataFrame({"g": np.arange(10001), "x": np.ones(10001)})
        f = FittedTransforms({"groups": [{"by": ["g"], "columns": ["x"], "statistics": ["mean"]}]})
        with self.assertRaisesRegex(ValueError, "Group key cap exceeded"): f.fit(X)
        f.fit(X.iloc[:10000])
        self.assertEqual(f.metadata()["groups"][0]["key_count"], 10000)

    def test_invalid_group_scalar_and_string_bound(self):
        for value in [["nested"], {"a": 1}, "a" * 4097]:
            X = pd.DataFrame({"g": [value], "x": [1.]})
            with self.subTest(kind=type(value).__name__), self.assertRaises(ValueError):
                FittedTransforms({"groups": [{"by": ["g"], "columns": ["x"]}]}).fit(X)

    def test_stable_names_and_collision_rejection(self):
        X = self.data(); f = FittedTransforms(self.config()).fit(X)
        reordered = self.config(); reordered["numeric"].reverse()
        other = FittedTransforms(reordered).fit(X)
        self.assertEqual(set(f.output_columns_), set(other.output_columns_))
        colliding = X.copy(); colliding[f.output_columns_[0]] = 123.
        before = deepcopy(colliding)
        with self.assertRaisesRegex(ValueError, "collision"): FittedTransforms(self.config()).fit(colliding)
        pd.testing.assert_frame_equal(colliding, before)

    def test_config_and_metadata_are_detached(self):
        cfg = self.config(); f = FittedTransforms(cfg); cfg["numeric"].clear()
        f.fit(self.data()); self.assertEqual(len(f.metadata()["numeric"]), 3)
        public = f.config; public["numeric"].clear()
        meta = f.metadata(); meta["numeric"][0]["spec"]["kind"] = "changed"
        self.assertEqual(f.metadata()["numeric"][0]["spec"]["kind"], "quantile_normal")


if __name__ == "__main__":
    unittest.main()
