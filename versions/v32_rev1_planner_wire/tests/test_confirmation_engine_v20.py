"""Prospective guard integration; synthetic arrays and mocked workers only."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import pickle
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
from frankenml_config import Config
from frankenml_data import TaskData, _build_profile, _metadata, make_split
from frankenml_engine import Engine
from frankenml_confirmation import supervised_confirmation_decision
from frankenml_llm import compact_profile
from frankenml_candidates import effective_config
from frankenml_evidence_memory import sha256
import test_refit_quality_guard_v18 as refit_fixtures


class _QuietPlanner:
    available = False

    def __init__(self, **kwargs):
        self.task = copy.deepcopy(kwargs["task"])
        self.enabled = kwargs["enabled"]


def synthetic_task(root, task_type="regression", *, temporal=False, constant_development_time=False):
    n = 5000 if temporal else 1000
    X = pd.DataFrame({"feature": np.arange(n, dtype=float), "another": np.arange(n) % 13})
    test = pd.DataFrame({"feature": [n + 1., n + 2.], "another": [1, 2]})
    dictionary = [("feature", "feature", "numeric"), ("another", "feature", "numeric")]
    if temporal:
        dates = pd.date_range("2020-01-01", periods=n, freq="h")
        if constant_development_time:
            dates = pd.DatetimeIndex([dates[0]] * 4000 + list(dates[1:1001]))
        X["when"] = dates
        test["when"] = [dates.max() + pd.Timedelta(days=1), dates.max() + pd.Timedelta(days=2)]
        dictionary.append(("when", "time", "datetime"))
    classes = ["first", "second", "third"] if task_type == "classification" else []
    y = np.arange(n) % 3 if classes else np.arange(n, dtype=float) / 10.
    path = root / "task.md"
    path.write_text(f"Task type: {task_type}. Primary metric: {'Macro F1' if classes else 'RMSE'}.\n")
    dictionary.append(("target", "target", "category" if classes else "numeric"))
    task = TaskData(path, root, path.read_text(), X.assign(target=y), test,
        pd.DataFrame(dictionary, columns=["feature", "role", "dtype"]),
        pd.DataFrame({"target": [0, 0]}), "target", [], task_type,
        "macro_f1" if classes else "rmse", classes, X, y, test,
        root / "submission.csv", {}, "labels" if classes else "regression", task_metadata={})
    task.profile = _build_profile(task, _metadata(task.dictionary))
    return task


def construct(task, *, split=make_split):
    writes = []
    with patch("frankenml_engine.Config.from_env", return_value=Config(
            seconds=3600, threads=1, memory_mb=8192, llm=False, refit=False)), \
            patch("frankenml_engine.load_task", return_value=task), \
            patch("frankenml_engine.Planner", _QuietPlanner), \
            patch("frankenml_engine.Journal", return_value=Mock()), \
            patch("frankenml_engine.make_split", side_effect=split), \
            patch.object(Engine, "_write", side_effect=lambda p, source, *a, **k: writes.append((p.copy(), source))):
        engine = Engine(task.task_path, time.monotonic())
    engine.test_initial_writes = writes
    return engine


def paired(record, baseline):
    context = {"task_type": "regression", "metric": "rmse", "task_metadata": {}}
    result = {"trial_id": "research_0", "tool": "validate_recipe_pair", "status": "ok",
        "action": {"tool": "validate_recipe_pair", "trial_id": record["trial_id"],
                   "baseline_trial_id": baseline["trial_id"]},
        "validation_plan": {"available": True, "folds_created": 2},
        "evaluations": {"candidate": [], "baseline": []}}
    summary = []
    for i in range(2):
        fold, split = f"f{i}", f"secondary_{i}"
        for side, primary, score in (("candidate", record, 1.), ("baseline", baseline, 2.)):
            identity = {"recipe": effective_config(primary["candidate"], **context),
                "split_hash": split, "seed": 2026, "threads": 1, "memory_mb": 1024,
                "time_cap_seconds": 30.}
            result["evaluations"][side].append({"fold_id": fold, "split_hash": split,
                "fit_trial_id": f"research_0_{fold}_{side}", "status": "ok", "metric": "rmse",
                "score": score, "execution_identity": identity, "execution_identity_sha256": sha256(identity)})
        summary.append({"fold_id": fold, "split_hash": split, "utility_gain": 1.,
                        "candidate_status": "ok", "parent_status": "ok"})
    result["diagnostics"] = {"validation_audit": {"available": True, "paired_folds": 2,
        "missing_or_failed_folds": 0, "folds": summary}}
    return result


def selection_engine(directory, *, confirmed=True):
    engine = Engine.__new__(Engine)
    engine.config = Config(ensemble=False, threads=1, llm=False, refit=False)
    engine.directory = Path(directory)
    engine.best_state = None
    engine._write = Mock()
    engine.journal = Mock()
    engine._supervised_guard_enabled = True
    y = np.linspace(1., 40., 400)
    engine.task = SimpleNamespace(task_type="regression", metric="rmse", y=y, groups=None,
        classes=[], X=pd.DataFrame({"feature": np.arange(400)}), task_metadata={})
    engine.train_idx = np.arange(200)
    engine.valid_idx = np.arange(200, 280)
    engine.y_valid = y[engine.valid_idx]
    engine.confirmation_idx = np.arange(280, 400)
    engine.confirmation_units = np.arange(120)
    engine.split_info = {"confirmation": {"unit_kind": "iid_rows", "enabled": True}}
    records = []
    for name, origin, leaves, error in (("base", "builtin", 31, 2.), ("child", "llm", 15, .2)):
        candidate = {"family": "lightgbm", "params": {"num_leaves": leaves}, "features": {}}
        if origin == "llm":
            candidate.update(origin="llm", parent_id="base")
        records.append({"trial_id": name, "status": "ok", "origin": origin,
            "candidate": candidate, "score": error, "utility": -error,
            "elapsed_seconds": 1., "best_iteration": 3, "split_hash": "primary"})
    engine.records = records
    engine.successes = [(r, engine.y_valid + r["score"], np.full(2, r["score"])) for r in records]
    engine.confirmation_predictions = {r["trial_id"]: y[engine.confirmation_idx] + r["score"] for r in records}
    engine.research_results = [paired(records[1], records[0])] if confirmed else []
    return engine


class ConfirmationEngineTests(unittest.TestCase):
    def test_reserved_y_cannot_change_profile_planner_split_or_initial_prior(self):
        for task_type in ("classification", "regression"):
            with self.subTest(task_type=task_type), tempfile.TemporaryDirectory() as directory:
                task = synthetic_task(Path(directory), task_type)
                first = construct(copy.deepcopy(task))
                self.assertGreater(len(first.confirmation_idx), 0)
                changed = copy.deepcopy(task)
                changed.y[first.confirmation_idx] = ((changed.y[first.confirmation_idx] + 1) % 3
                    if task_type == "classification" else 1_000_000.)
                changed.train["target"] = changed.y
                changed.profile = _build_profile(changed, _metadata(changed.dictionary))
                second = construct(changed)
                for a, b in ((first.train_idx, second.train_idx), (first.valid_idx, second.valid_idx),
                             (first.confirmation_idx, second.confirmation_idx)):
                    np.testing.assert_array_equal(a, b)
                self.assertEqual(compact_profile(first.task.profile), compact_profile(second.task.profile))
                self.assertEqual(first.planner.task, second.planner.task)
                self.assertEqual(first.split_info, second.split_info)
                np.testing.assert_array_equal(first.test_initial_writes[0][0], second.test_initial_writes[0][0])

    def test_actual_forward_development_split_precedes_reserved_future(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = construct(synthetic_task(Path(directory), temporal=True))
            times = engine.task.X.when
            self.assertGreater(len(engine.confirmation_idx), 0)
            self.assertLess(times.iloc[engine.train_idx].max(), times.iloc[engine.valid_idx].min())
            self.assertLess(times.iloc[engine.valid_idx].max(), times.iloc[engine.confirmation_idx].min())
            self.assertEqual(engine.split_info["n_confirmation"], len(engine.confirmation_idx))

    def test_temporal_development_cannot_silently_change_to_random(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = construct(synthetic_task(Path(directory), temporal=True, constant_development_time=True))
            self.assertFalse(engine.split_info["confirmation"]["enabled"])
            self.assertFalse(engine.config.llm)
            self.assertFalse(engine.planner.enabled)

    def test_development_split_failure_uses_declared_builtin_fallback_without_reroll(self):
        with tempfile.TemporaryDirectory() as directory:
            calls = []
            def split(task, **kwargs):
                calls.append(len(task.X))
                if len(calls) == 2:
                    raise ValueError("synthetic infeasible development")
                return make_split(task, **kwargs)
            engine = construct(synthetic_task(Path(directory)), split=split)
            self.assertEqual(len(calls), 2)
            self.assertFalse(engine.config.llm)
            self.assertFalse(engine.split_info["confirmation"]["enabled"])
            self.assertTrue(len(engine.train_idx) and len(engine.valid_idx))

    def test_supervised_worker_payload_never_contains_reserved_y_or_rank_normalizes(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = construct(synthetic_task(Path(directory)))
            captured = []
            def worker(request_path, work_dir, package_root, **kwargs):
                work = Path(work_dir)
                with (work / "input.pkl").open("rb") as handle:
                    data = pickle.load(handle)
                captured.append(data)
                np.savez_compressed(work / "predictions.npz",
                    valid_pred=np.zeros(len(data["X_valid"])), test_pred=np.zeros(len(data["X_test"])),
                    confirmation_pred=np.arange(len(data["X_confirmation"]), dtype=float) + 10.)
                (work / "result.json").write_text(json.dumps({"best_iteration": 3, "metadata": {},
                    "actual_training_rows": len(data["X_train"]), "actual_training_target_rows": len(data["y_train"]),
                    "actual_validation_rows": len(data["X_valid"]), "actual_test_rows": len(data["X_test"])}))
                return {"status": "ok", "returncode": 0}
            with patch("frankenml_engine.run_worker", side_effect=worker):
                record, _, _ = engine.run_trial({"family": "lightgbm", "params": {}, "features": {}}, "probe", 30.)
            self.assertEqual(record["status"], "ok", record.get("error"))
            self.assertNotIn("y_confirmation", captured[0])
            np.testing.assert_array_equal(captured[0]["y_train"], engine.task.y[engine.train_idx])
            np.testing.assert_array_equal(captured[0]["y_valid"], engine.task.y[engine.valid_idx])
            np.testing.assert_array_equal(engine.confirmation_predictions["probe"], np.arange(len(engine.confirmation_idx)) + 10.)
            self.assertNotIn("confirmation", json.dumps(record.get("diagnostics", {})))

    def test_primary_only_llm_never_enters_final_comparison_or_provisional_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = selection_engine(directory, confirmed=False)
            with patch("frankenml_engine.supervised_confirmation_decision") as guard:
                provisional = engine.select(final=False)
                final = engine.select(final=True)
            self.assertFalse(guard.called)
            self.assertEqual([m["trial_id"] for m in provisional["members"]], ["base"])
            self.assertEqual([m["trial_id"] for m in final["members"]], ["base"])

    def test_secondary_pass_enters_one_locked_comparison_then_research_closes(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = selection_engine(directory)
            with patch("frankenml_engine.supervised_confirmation_decision", wraps=supervised_confirmation_decision) as guard:
                first = engine.select(final=True)
                second = engine.select(final=True)
                self.assertEqual(guard.call_count, 1)
            self.assertEqual(first["members"], second["members"])
            self.assertEqual([m["trial_id"] for m in first["members"]], ["child"])
            self.assertTrue(first["selection_guard"]["decision"]["accepted"])
            with self.assertRaises(RuntimeError):
                engine.select(final=False)
            with self.assertRaises(RuntimeError):
                engine._ask()
            with self.assertRaises(RuntimeError):
                engine._research_action({})

    def test_publication_failure_cannot_reopen_reserved_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = selection_engine(directory)
            engine._write.side_effect = OSError("synthetic unavailable publication path")
            with patch("frankenml_engine.supervised_confirmation_decision", wraps=supervised_confirmation_decision) as guard:
                with self.assertRaises(OSError):
                    engine.select(final=True)
                second = engine.select(final=True)
                self.assertEqual(guard.call_count, 1)
            self.assertEqual([m["trial_id"] for m in second["members"]], ["child"])

    @staticmethod
    def automatic_engine(directory):
        engine = selection_engine(directory, confirmed=False)
        engine.research_cache, engine.research_fit_cache = {}, {}
        engine.secondary_fits_attempted, engine.max_secondary_fits = 0, 8
        engine.remaining = lambda: 1000.
        engine.reserve = lambda: 30.
        engine._review_wall_reserve = lambda: 0.
        folds = [{"fold_id": f"secondary_{i}", "split_hash": f"secondary_hash_{i}",
                  "train_idx": np.arange(80 + 20 * i),
                  "valid_idx": np.arange(100 + 20 * i, 120 + 20 * i)} for i in range(2)]
        metadata = {"available": True, "folds_created": 2, "scope": "primary_training_only"}
        action = {"tool": "validate_recipe_pair", "trial_id": "child", "baseline_trial_id": "base"}
        return engine, folds, metadata, action

    def test_real_automatic_action_schema_confirms_four_fits_and_reuses_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            engine, folds, metadata, action = self.automatic_engine(directory)
            observed_counts = []
            def worker(candidate, trial_id, allowance, *, evaluation):
                observed_counts.append(engine.secondary_fits_attempted)
                return {"trial_id": trial_id, "status": "ok", "candidate": candidate,
                        "score": 1. if candidate.get("parent_id") else 2.}, None, None
            with patch("frankenml_engine.secondary_splits", return_value=(folds, metadata)) as splits, \
                    patch.object(engine, "run_trial", side_effect=worker) as fits:
                self.assertTrue(engine._research_action(action, automatic=True))
                self.assertEqual(fits.call_count, 4)
                self.assertEqual(observed_counts, [1, 2, 3, 4])
                self.assertEqual(engine.research_results[-1]["actual_model_fits"], 4)
                state = engine._decision_state()
                self.assertEqual(state["recipes"][state["trials"]["child"]]["state"], "secondary_confirmed")
                # Exact action cache, then physical fit cache with a fresh action
                # receipt. Neither is a new model fit or consumes the fit cap.
                engine._research_action(action, automatic=True)
                self.assertEqual(fits.call_count, 4)
                engine.research_cache.clear()
                self.assertTrue(engine._research_action(action, automatic=True))
                self.assertEqual(fits.call_count, 4)
                replay = engine.research_results[-1]
                self.assertEqual(replay["actual_model_fits"], 0)
                self.assertEqual(replay["reused_model_fits"], 4)
                self.assertEqual(engine.secondary_fits_attempted, 4)
                for call in splits.call_args_list:
                    np.testing.assert_array_equal(call.args[3], engine.train_idx)
                    np.testing.assert_array_equal(call.args[4], engine.valid_idx)

    def test_secondary_cap_counts_failure_and_success_before_each_physical_fit(self):
        with tempfile.TemporaryDirectory() as directory:
            engine, folds, metadata, action = self.automatic_engine(directory)
            engine.secondary_fits_attempted = 6
            observed_counts = []
            def worker(candidate, trial_id, allowance, *, evaluation):
                observed_counts.append(engine.secondary_fits_attempted)
                return {"trial_id": trial_id, "status": "ok" if candidate.get("parent_id") else "timeout",
                        "score": 1. if candidate.get("parent_id") else None}, None, None
            with patch("frankenml_engine.secondary_splits", return_value=(folds, metadata)), \
                    patch.object(engine, "run_trial", side_effect=worker) as fits:
                engine._research_action(action, automatic=True)
            self.assertEqual(fits.call_count, 2)
            self.assertEqual(observed_counts, [7, 8])
            self.assertEqual(engine.secondary_fits_attempted, 8)
            self.assertEqual(engine.research_results[-1]["actual_model_fits"], 2)
            state = engine._decision_state()
            self.assertFalse(state["recipes"][state["trials"]["child"]]["eligible_for_final_comparison"])

    @staticmethod
    def midsearch_engine(directory):
        engine, folds, metadata, action = ConfirmationEngineTests.automatic_engine(directory)
        engine.config = Config(seconds=3600, max_trials=8, ensemble=False, threads=1,
                               llm=True, llm_features=False, refit=False)
        third = copy.deepcopy(engine.records[0])
        third.update(trial_id="third", score=3., utility=-3.)
        engine.records.append(third)
        engine.successes.append((third, engine.y_valid + 3., np.full(2, 3.)))
        engine.task.profile = {}
        engine.graph = SimpleNamespace(pending_count=0, ranked=lambda: engine.records,
            expected_cost=lambda candidate: 10., enqueue=Mock(return_value=0),
            last_enqueue_rejections=[], remaining_builtin_recipes=lambda: [])
        engine.planner = SimpleNamespace(available=True, _can_call=lambda purpose: True,
            propose=Mock(return_value=[]), pending_research_actions=[], _extra_reserved_calls=0)
        engine._last_plan_record_count = len(engine.records)
        engine._planning_rounds = engine._proposals_enqueued = engine._planning_skipped_pending = 0
        engine._coding_phase_attempted = False
        clock = [100.]
        engine.remaining = lambda: 900. - (clock[0] - 100.)
        return engine, folds, metadata, clock

    def test_midsearch_negative_pair_reaches_ordinary_planner_with_followup_fit_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            engine, folds, metadata, clock = self.midsearch_engine(directory)
            def fit(candidate, trial_id, allowance, **kwargs):
                clock[0] += allowance  # Spend the entire permitted fit budget.
                return {"trial_id": trial_id, "status": "ok", "candidate": candidate,
                        "score": 3. if candidate.get("parent_id") else 2.}, None, None
            with patch("frankenml_engine.time.monotonic", side_effect=lambda: clock[0]), \
                    patch("frankenml_engine.secondary_splits", return_value=(folds, metadata)), \
                    patch.object(engine, "run_trial", side_effect=fit) as fits:
                self.assertTrue(engine._automatic_recipe_checks(final=False))
                self.assertEqual(fits.call_count, 4)
                state = engine._decision_state()
                self.assertEqual(state["recipes"][state["trials"]["child"]]["state"], "rejected")
                self.assertGreaterEqual(engine._llm_allowance(), 180.)
                engine._ask(idle=True)
                engine.planner.propose.assert_called_once()
                context = engine.planner.propose.call_args.kwargs["context"]
                self.assertEqual(context["research_results"][-1]["initiator"], "automatic_midsearch_check")
                self.assertEqual(context["research_results"][-1]["actual_model_fits"], 4)
                clock[0] += 180.  # Full ordinary call, including any retries.
                self.assertGreaterEqual(engine.remaining() - engine._search_reserve() - 8.,
                                        engine._followup_fit_reserve())

    def test_midsearch_check_cannot_spend_fits_after_the_last_primary_slot(self):
        with tempfile.TemporaryDirectory() as directory:
            engine, _, _, _ = self.midsearch_engine(directory)
            engine.config = Config(max_trials=len(engine.records), llm=True, llm_features=False)
            with patch.object(engine, "_research_action", return_value=True) as action:
                self.assertFalse(engine._automatic_recipe_checks(final=False))
            action.assert_not_called()

    def test_failed_or_unaffordable_refit_retains_exact_validated_artifacts(self):
        factory = refit_fixtures.RefitQualityGuardTests()
        truth = np.arange(20, dtype=float)
        for options in ({"failures": (1,)}, {"costs": [100., 5.], "seconds": 60.}):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as directory:
                engine = factory.engine(directory, [truth + .2, truth + .5], [.6, .4], task_type="regression", **options)
                engine._supervised_guard_enabled = True
                engine.finalize()
                self.assertFalse(engine.writes)
                for name, digest in engine.initial_hashes.items():
                    self.assertEqual(refit_fixtures.sha(engine.directory / name), digest)
                self.assertEqual([m["trial_id"] for m in engine.best_state["members"]], ["t0", "t1"])
                self.assertFalse(engine.best_state["refit_selection"]["complete"])
                plan = json.loads((engine.directory / "refit_plan.json").read_text())
                self.assertFalse(plan["published_trial_ids"])

    def test_complete_locked_refit_publishes_all_members_once(self):
        factory = refit_fixtures.RefitQualityGuardTests()
        truth = np.arange(20, dtype=float)
        with tempfile.TemporaryDirectory() as directory:
            engine = factory.engine(directory, [truth + .2, truth + .5], [.6, .4], task_type="regression")
            engine._supervised_guard_enabled = True
            engine.finalize()
            self.assertEqual(len(engine.writes), 1)
            self.assertEqual([m["trial_id"] for m in engine.writes[0]["members"]], ["t0", "t1"])
            np.testing.assert_allclose([m["weight"] for m in engine.writes[0]["members"]], [.6, .4])


if __name__ == "__main__":
    unittest.main()
