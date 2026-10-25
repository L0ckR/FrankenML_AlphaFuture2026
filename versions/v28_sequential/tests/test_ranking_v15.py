"""Ranking evidence and untouched-query confirmation; synthetic tasks only."""
from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path
import pickle
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
from sklearn.metrics import ndcg_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frankenml_metrics import score_predictions
from frankenml_ranking import (make_ranking_confirmation_split, paired_query_comparison,
                               partition_queries, querywise_ndcg, ranking_confirmation_decision)
from frankenml_special_models import _fit_ranker
from frankenml_engine import Engine
from frankenml_llm import compact_profile
from frankenml_sandbox import run_worker as real_run_worker


class RankingEvidenceTests(unittest.TestCase):
    def test_fast_grouping_matches_previous_definition_with_interleaved_queries(self):
        rng = np.random.default_rng(418)
        for _ in range(8):
            groups = np.repeat([f"q-{i}" for i in range(17)], rng.integers(1, 22, 17))
            rng.shuffle(groups)
            y = rng.integers(0, 5, len(groups)).astype(float)
            p = rng.integers(-2, 4, len(groups)).astype(float)
            cutoff = int(rng.integers(1, 10))
            expected = []
            for group in pd.unique(groups):
                ix = np.flatnonzero(groups == group)
                gain = np.exp2(y[ix]) - 1
                expected.append(1. if len(ix) == 1 or not gain.any() else
                                ndcg_score(gain[None], p[ix][None], k=cutoff, ignore_ties=False))
            self.assertEqual(score_predictions(y, p, f"ndcg_at_{cutoff}", groups=groups), float(np.mean(expected)))

    def test_query_scores_match_exponential_gain_ties_and_equal_query_weight(self):
        y = np.array([3, 0, 1, 0, 0, 2, 0, 1, 3], dtype=float)
        p = np.array([.5, .5, .1, 9, -4, 2, .4, .9, .1])
        groups = np.array(["large", "large", "large", "zero", "zero", "singleton", "tail", "tail", "tail"])
        details = querywise_ndcg(y, p, groups, "ndcg@2")
        expected = [ndcg_score((2 ** y[:3] - 1)[None], p[:3][None], k=2), 1., 1.,
                    ndcg_score((2 ** y[6:] - 1)[None], p[6:][None], k=2)]
        np.testing.assert_allclose(details["scores"], expected, atol=1e-14)
        self.assertAlmostEqual(details["scores"].mean(), score_predictions(y, p, "ndcg@2", groups=groups))
        self.assertEqual(details["informative"].tolist(), [True, False, False, True])
        self.assertEqual(details["zero_gain"].tolist(), [False, True, False, False])

    def test_paired_evidence_is_query_weighted_and_contains_no_identifiers(self):
        y = np.tile([0, 1, 2, 3], 20)
        groups = np.repeat([f"private-query-{i}" for i in range(20)], 4)
        good, bad = y.astype(float), -y.astype(float)
        comparison = paired_query_comparison(y, good, bad, groups, "ndcg@3")
        self.assertEqual(comparison["improved_queries"], 20)
        self.assertEqual(comparison["worsened_queries"], 0)
        self.assertEqual(comparison["informative_queries"], 20)
        self.assertGreater(comparison["descriptive_interval"][0], 0.)
        self.assertNotIn("private-query", json.dumps(comparison))
        same = paired_query_comparison(y, good, good, groups, "ndcg@3")
        self.assertEqual(same["mean_delta"], 0.)
        self.assertEqual(same["standard_error"], 0.)
        self.assertEqual(same["unchanged_queries"], 20)

    def test_confirmation_rejects_negative_tied_and_inconsistent_changes(self):
        y = np.tile([0., 1., 2., 3.], 20)
        groups = np.repeat(np.arange(20), 4)
        best, worst = y.copy(), -y
        self.assertTrue(ranking_confirmation_decision(y, best, worst, groups, "ndcg@3")["accepted"])
        self.assertFalse(ranking_confirmation_decision(y, worst, best, groups, "ndcg@3")["accepted"])
        self.assertFalse(ranking_confirmation_decision(y, best, best, groups, "ndcg@3")["accepted"])
        # 11 wins and 9 losses give a positive point estimate, but insufficient
        # evidence to replace the baseline in a single held-out comparison.
        candidate = np.where(groups < 11, best, worst)
        baseline = np.where(groups < 11, worst, best)
        evidence = ranking_confirmation_decision(y, candidate, baseline, groups, "ndcg@3")
        self.assertGreater(evidence["mean_delta"], 0.)
        self.assertFalse(evidence["accepted"])
        self.assertEqual(evidence["comparison_count"], 1)
        self.assertEqual(evidence["scope"], "reserved_confirmation_queries")
        self.assertLess(evidence["query_t_interval"][0], 0.)

    def test_constant_relevance_does_not_inflate_confirmation_sample_size(self):
        y = np.r_[np.tile([0., 1.], 5), np.zeros(200)]
        groups = np.r_[np.repeat(np.arange(5), 2), np.repeat(np.arange(5, 105), 2)]
        evidence = ranking_confirmation_decision(y, y, -y, groups, "ndcg@2")
        self.assertEqual(evidence["queries"], 105)
        self.assertEqual(evidence["informative_queries"], 5)
        self.assertFalse(evidence["accepted"])

    def test_invalid_metric_group_and_prediction_inputs_are_rejected(self):
        for metric, groups, pred in (("rmse", [0, 0], [1, 2]),
                                      ("ndcg@2", [0, None], [1, 2]),
                                      ("ndcg@2", [0, 0], [1, np.nan])):
            with self.subTest(metric=metric, groups=groups, pred=pred), self.assertRaises(ValueError):
                paired_query_comparison([0, 1], pred, [0, 1], groups, metric)


class ConfirmationSplitTests(unittest.TestCase):
    def test_confirmation_partition_is_query_disjoint_complete_and_label_free(self):
        # Unequal query sizes prevent a row-based split from passing by accident.
        groups = np.concatenate([np.repeat(f"query-{i}", i % 7 + 2) for i in range(100)])
        train = np.flatnonzero(~np.isin(groups, [f"query-{i}" for i in range(80, 100)]))
        valid = np.setdiff1d(np.arange(len(groups)), train)
        fit, confirmation, info = make_ranking_confirmation_split(train, valid, groups, seed=19)
        self.assertTrue(info["enabled"])
        self.assertEqual(info["confirmation_queries"], 16)
        np.testing.assert_array_equal(np.sort(np.r_[fit, confirmation]), train)
        self.assertFalse(set(groups[fit]) & set(groups[confirmation]))
        self.assertFalse(set(groups[valid]) & set(groups[confirmation]))
        self.assertFalse(set(groups[fit]) & set(groups[valid]))
        fit2, confirmation2, info2 = make_ranking_confirmation_split(train[::-1], valid[::-1], groups, seed=19)
        np.testing.assert_array_equal(fit, fit2)
        np.testing.assert_array_equal(confirmation, confirmation2)
        self.assertEqual(info, info2)

    def test_row_reordering_does_not_change_confirmation_query_membership(self):
        groups = np.repeat(np.arange(100), 3)
        train, valid = np.arange(240), np.arange(240, 300)
        _, held, _ = make_ranking_confirmation_split(train, valid, groups, seed=4)
        order = np.random.default_rng(2).permutation(len(groups))
        reordered = groups[order]
        _, new_held, _ = make_ranking_confirmation_split(np.flatnonzero(reordered < 80),
                                                        np.flatnonzero(reordered >= 80), reordered, seed=4)
        self.assertEqual(set(groups[held]), set(reordered[new_held]))

    def test_insufficient_or_overlapping_groups_never_create_false_confirmation(self):
        groups = np.repeat(np.arange(20), 3)
        original = np.arange(45)
        fit, held, info = make_ranking_confirmation_split(original, np.arange(45, 60), groups)
        self.assertFalse(info["enabled"])
        self.assertEqual(len(held), 0)
        np.testing.assert_array_equal(fit, original)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            make_ranking_confirmation_split(np.arange(44), np.arange(44, 60), groups)

    def test_blocks_keep_queries_intact_and_are_order_invariant(self):
        groups = np.repeat(np.arange(21), 3)
        blocks = partition_queries(groups, 71)
        self.assertTrue(all(len(np.unique(blocks[groups == q])) == 1 for q in np.unique(groups)))
        self.assertEqual(np.bincount(blocks).tolist(), [21, 21, 21])
        np.testing.assert_array_equal(partition_queries(groups[::-1], 71)[::-1], blocks)


class MetricAlignedRankerTests(unittest.TestCase):
    def fit(self, params, metric="ndcg_at_5"):
        rng = np.random.default_rng(13)
        x = pd.DataFrame(rng.normal(size=(120, 3)), columns=list("abc"))
        y = np.digitize(x.a, [-.6, 0., .6])
        groups = np.repeat(np.arange(20), 6)
        return _fit_ranker(x.iloc[:90], y[:90], x.iloc[90:], y[90:], groups[:90], groups[90:],
                           "lightgbm_ranker", {"n_estimators": 20, "min_child_samples": 2, **params},
                           {}, {}, 12, 1, time.monotonic() + 20, metric)

    def test_default_lambda_truncation_tracks_metric_and_xendcg_really_trains(self):
        estimator, _, best, _, _ = self.fit({})
        self.assertEqual(estimator.get_params()["lambdarank_truncation_level"], 8)
        self.assertTrue(estimator.get_params()["lambdarank_norm"])
        self.assertGreater(best, 0)
        other, _, other_best, _, _ = self.fit({"objective": "rank_xendcg", "lambdarank_truncation_level": 16})
        self.assertEqual(other.booster_.params["objective"], "rank_xendcg")
        self.assertNotIn("lambdarank_truncation_level", other.get_params())
        self.assertGreater(other_best, 0)

    def test_forbidden_objective_and_ambiguous_boolean_are_rejected(self):
        for params in ({"objective": "regression"}, {"lambdarank_norm": "false"},
                       {"lambdarank_truncation_level": 0}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                self.fit(params)


class RankingEngineIntegrationTests(unittest.TestCase):
    @staticmethod
    def task_file(root: Path) -> Path:
        data = root / "data"
        data.mkdir()
        groups = np.repeat([f"query_{i:03d}" for i in range(100)], 4)
        values = np.tile(np.arange(4), 100)
        train = pd.DataFrame({"row_id": np.arange(400), "query": groups,
                              "signal": values, "relevance": values})
        test = pd.DataFrame({"row_id": np.arange(400, 412),
                             "query": np.repeat(["new_a", "new_b", "new_c"], 4),
                             "signal": np.tile(np.arange(4), 3)})
        train.to_csv(data / "train.csv", index=False)
        test.to_csv(data / "test.csv", index=False)
        pd.DataFrame([("row_id", "id", "numeric"), ("query", "group", "category"),
                      ("signal", "feature", "numeric"), ("relevance", "target", "numeric")],
                     columns=["feature", "role", "dtype"]).to_csv(data / "data_dictionary.csv", index=False)
        pd.DataFrame({"row_id": test.row_id, "score": 0.}).to_csv(data / "sample_submission.csv", index=False)
        path = root / "task.md"
        path.write_text("Task type: learning to rank. Primary metric: NDCG@3. Keep whole queries together.\nWrite submission.csv.\n")
        return path

    @staticmethod
    def env():
        return patch.dict(os.environ, {"FRANKEN_LLM": "0", "FRANKEN_SECONDS": "90",
            "FRANKEN_THREADS": "1", "FRANKEN_MEMORY_MB": "8192", "FRANKEN_SEED": "613",
            "FRANKEN_MAX_TRIALS": "1", "FRANKEN_REFIT": "0", "FRANKEN_METRIC": "", "FRANKEN_TARGET": ""})

    def test_reserved_labels_cannot_change_planner_profile_or_fit_payload(self):
        with tempfile.TemporaryDirectory() as directory, self.env():
            path = self.task_file(Path(directory))
            original = Engine(path, time.monotonic())
            self.assertGreater(len(original.confirmation_idx), 0)
            original_profile = compact_profile(original.task.profile)
            train = pd.read_csv(path.parent / "data/train.csv")
            train.loc[original.confirmation_idx, "relevance"] = 29
            train.to_csv(path.parent / "data/train.csv", index=False)
            changed = Engine(path, time.monotonic())
            np.testing.assert_array_equal(original.confirmation_idx, changed.confirmation_idx)
            self.assertEqual(original_profile, compact_profile(changed.task.profile))
            self.assertEqual(original.planner.task, changed.planner.task)
            self.assertEqual(changed.task.profile["target_summary"]["scope"], "search_training_only")
            self.assertEqual(changed.task.profile["duplicates"]["conflicting_target_groups"], 0)
            expected_hash = hashlib.sha256(changed.train_idx.astype(np.int64).tobytes()
                                          + changed.valid_idx.astype(np.int64).tobytes()
                                          + changed.confirmation_idx.astype(np.int64).tobytes()).hexdigest()
            self.assertEqual(changed.split_hash, expected_hash)
            self.assertEqual(changed.split_info["n_train"], len(changed.train_idx))
            self.assertEqual(changed.split_info["n_confirmation"], len(changed.confirmation_idx))
            payloads = []
            def capture_then_run(request_path, work_dir, package_root, **options):
                with (Path(work_dir) / "input.pkl").open("rb") as handle:
                    payloads.append(pickle.load(handle))
                return real_run_worker(request_path, work_dir, package_root, **options)
            candidate = {"family": "lightgbm_ranker", "params": {"n_estimators": 20, "num_leaves": 7,
                         "min_child_samples": 2}, "features": {}}
            with patch("frankenml_engine.run_worker", side_effect=capture_then_run):
                record, _, _ = changed.run_trial(candidate, "probe", 30.)
            self.assertEqual(record["status"], "ok", record.get("error"))
            payload = payloads[0]
            self.assertIn("X_confirmation", payload)
            self.assertNotIn("y_confirmation", payload)
            self.assertNotIn("groups_confirmation", payload)
            self.assertFalse(np.any(payload["y_train"] == 29))
            self.assertFalse(np.any(payload["y_valid"] == 29))
            self.assertEqual(len(payload["X_train"]), len(changed.train_idx))
            self.assertEqual(len(payload["X_confirmation"]), len(changed.confirmation_idx))
            self.assertFalse(set(payload["groups_train"]) & set(changed.task.groups[changed.confirmation_idx]))
            self.assertFalse(set(payload["groups_valid"]) & set(changed.task.groups[changed.confirmation_idx]))
            self.assertIn("probe", changed.confirmation_predictions)
            self.assertNotIn("confirmation", json.dumps(record.get("diagnostics", {})))
            result = json.loads((Path(record["path"]) / "result.json").read_text())
            self.assertEqual(result["actual_confirmation_rows"], len(changed.confirmation_idx))
            # Refit intentionally reincorporates all available training rows,
            # but it has no validation/confirmation compartment and no new gate.
            self.assertEqual(len(changed._frames(candidate, full=True)), 2)

    def selection_engine(self, directory, *, confirmation=True):
        engine = Engine.__new__(Engine)
        engine.config = SimpleNamespace(ensemble=False)
        engine.directory = Path(directory)
        engine.best_state = None
        engine._write = MagicMock()
        y = np.tile([0., 1., 2., 3.], 20)
        query = np.repeat(np.arange(20), 4)
        engine.task = SimpleNamespace(task_type="ranking", metric="ndcg_at_3", y=y, groups=query)
        engine.valid_idx = np.arange(len(y))
        engine.y_valid = y
        engine.confirmation_idx = np.arange(len(y)) if confirmation else np.array([], dtype=int)
        engine.initial_recipe_keys = {"clean"}
        candidate = {"family": "lightgbm_ranker", "params": {}, "features": {}}
        baseline = {"trial_id": "baseline", "origin": "builtin", "semantic_fingerprint": "clean",
                    "candidate": candidate, "utility": .4, "score": .4,
                    "elapsed_seconds": 1., "best_iteration": 3}
        challenger = {"trial_id": "challenger", "origin": "llm", "semantic_fingerprint": "new",
                      "candidate": {**candidate, "parent_id": "baseline", "origin": "llm"},
                      "utility": .9, "score": .9, "elapsed_seconds": 1., "best_iteration": 3}
        engine.successes = [(baseline, -y, -y), (challenger, y, y)]
        engine.confirmation_predictions = {"baseline": -y, "challenger": y}
        return engine

    def test_final_choice_locks_proposal_before_one_confirmation_and_never_uses_it_during_search(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.selection_engine(directory)
            with patch("frankenml_engine.ranking_confirmation_decision", wraps=ranking_confirmation_decision) as gate:
                initial = engine.select(final=False)
                self.assertEqual(gate.call_count, 0)
                self.assertEqual(initial["members"][0]["trial_id"], "challenger")
                final = engine.select(final=True)
                self.assertEqual(gate.call_count, 1)
                guard = final["selection_guard"]
                self.assertEqual(guard["proposal_weights_locked_before_labels"], [0., 1.])
                self.assertEqual(final["weights"].tolist(), [0., 1.])
                self.assertTrue(guard["decision"]["accepted"])
                np.testing.assert_array_equal(gate.call_args.args[1], engine.confirmation_predictions["challenger"])
                # Finalization is idempotent: asking twice cannot open a second
                # comparison or adapt weights against the reserved labels.
                second = engine.select(final=True)
                self.assertEqual(gate.call_count, 1)
                self.assertEqual(second["members"], final["members"])
                engine.successes.append(engine.successes[-1])
                with self.assertRaisesRegex(RuntimeError, "already consumed"):
                    engine.select(final=True)

    def test_search_selected_blend_weights_are_not_retuned_on_confirmation(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.selection_engine(directory)
            engine.config = SimpleNamespace(ensemble=True, max_models=3)
            def selected_pool(indices, class_counts, groups):
                weights = np.array([.25, .75]) if len(indices) == 2 else np.array([1., 0.])
                prediction = sum(w * item[1] for w, item in zip(weights, engine.successes))
                return {"weights": weights, "prediction": prediction,
                        "score": .95 if len(indices) == 2 else .4,
                        "single_best_index": 1, "single_best_score": .9,
                        "postprocess": {"kind": "identity"}}
            with patch.object(engine, "_ensemble_selection", side_effect=selected_pool) as search, \
                    patch("frankenml_engine.ranking_confirmation_decision", wraps=ranking_confirmation_decision) as gate:
                final = engine.select(final=True)
                self.assertEqual(gate.call_count, 1)
                self.assertEqual(search.call_count, 2)
                np.testing.assert_allclose(final["weights"], [.25, .75])
                expected = (.25 * engine.confirmation_predictions["baseline"]
                            + .75 * engine.confirmation_predictions["challenger"])
                np.testing.assert_array_equal(gate.call_args.args[1], expected)
                self.assertEqual(final["selection_guard"]["proposal_weights_locked_before_labels"], [.25, .75])

    def test_builtin_descendant_of_llm_cannot_be_the_clean_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = self.selection_engine(directory)
            record = {**engine.successes[0][0], "trial_id": "descendant", "utility": 1., "score": 1.,
                      "candidate": {**engine.successes[0][0]["candidate"], "parent_id": "challenger"}}
            engine.successes.append((record, engine.y_valid, engine.y_valid))
            engine.confirmation_predictions["descendant"] = -engine.y_valid
            selected = engine.select(final=True)
            self.assertEqual(selected["selection_guard"]["baseline_trial_id"], "baseline")
            self.assertEqual(selected["members"][0]["trial_id"], "baseline")

    def test_negative_or_unavailable_confirmation_falls_back_to_clean_baseline(self):
        for available in (True, False):
            with self.subTest(available=available), tempfile.TemporaryDirectory() as directory:
                engine = self.selection_engine(directory, confirmation=available)
                if available:
                    engine.confirmation_predictions["baseline"], engine.confirmation_predictions["challenger"] = (
                        engine.confirmation_predictions["challenger"], engine.confirmation_predictions["baseline"])
                with patch("frankenml_engine.ranking_confirmation_decision", wraps=ranking_confirmation_decision) as gate:
                    final = engine.select(final=True)
                self.assertEqual(gate.call_count, int(available))
                self.assertEqual(final["weights"].tolist(), [1., 0.])
                self.assertFalse(final["selection_guard"]["decision"]["accepted"])
                self.assertEqual(final["members"][0]["trial_id"], "baseline")


if __name__ == "__main__":
    unittest.main()
