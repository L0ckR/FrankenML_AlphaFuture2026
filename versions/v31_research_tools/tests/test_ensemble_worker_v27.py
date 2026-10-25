"""Real isolated Engine -> atomic stacking workers on synthetic regression only.

This is a runtime/provenance contract, not an ensemble quality comparison. No
network/LLM request or external data is used; selection/finalization is not run.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
from frankenml_config import Config
from frankenml_engine import Engine
from frankenml_models import predict_bundle
from frankenml_oof import make_oof_plan
from frankenml_search import sanitize
from test_confirmation_engine_v20 import synthetic_task


class EnsembleWorkerTests(unittest.TestCase):
    def assert_worker(self, record, *, rows, validation_rows, full=False):
        self.assertEqual(record["status"], "ok", record.get("error"))
        self.assertTrue(record["worker_started"])
        self.assertTrue(record["training_started"])
        self.assertTrue(record["training_completed"])
        self.assertEqual(record["actual_training_rows"], rows)
        self.assertEqual(record["actual_training_target_rows"], rows)
        self.assertEqual(record["actual_validation_rows"], validation_rows)
        path = Path(record["path"])
        self.assertFalse((path / "input.pkl").exists())
        self.assertEqual((path / "model.pkl").exists(), full)
        output = json.loads((path / "result.json").read_text())
        self.assertTrue(output["isolation"]["network_isolated"])
        self.assertTrue(output["isolation"]["landlock_abi"] >= 1)
        self.assertTrue(output["isolation"]["filesystem_isolated"])
        self.assertTrue(output["isolation"]["sandboxed"])
        return output

    def assert_oof(self, engine, record, indices):
        meta = record["metadata"]
        self.assertEqual(meta["family"], "llm_ensemble")
        self.assertEqual(meta["method"], "stack")
        self.assertEqual(meta["actual_base_fits"], 8)
        self.assertEqual(meta["actual_oof_base_fits"], 6)
        self.assertEqual(meta["actual_full_base_fits"], 2)
        self.assertEqual(meta["actual_meta_fits"], 1)
        self.assertTrue(meta["fit_capacity_complete"])
        self.assertFalse(meta["partial_publication_allowed"])
        self.assertFalse(meta["oof_validation_labels_used_for_base_fit"])
        self.assertFalse(meta["primary_validation_labels_used_for_fit"])
        self.assertEqual(meta["meta_training_rows"], len(indices))
        # Exact source/hash equality independently proves nested local OOF uses
        # only THIS worker's training frame, including secondary-worker subsets.
        source = engine.task.X.iloc[indices].reset_index(drop=True)
        plan, expected = make_oof_plan(source, engine.task.y[indices], "regression",
                                       engine.config.seed, folds=3)
        self.assertEqual(meta["oof_plan"], expected)
        self.assertEqual(expected["covered_indices"], list(range(len(indices))))
        allowed_hashes = {fold["split_hash"] for fold in plan}
        for fit in meta["base_fit_records"]:
            self.assertFalse(fit["validation_labels_used"])
            self.assertTrue(fit["fit_capacity_complete"])
            if fit["phase"] == "oof":
                self.assertIn(fit["split_hash"], allowed_hashes)
                self.assertLess(fit["training_rows"], len(indices))
            else:
                self.assertEqual(fit["phase"], "full_base")
                self.assertEqual(fit["training_rows"], len(indices))

    def test_real_worker_primary_full_and_nested_secondary_stack(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
                "FRANKEN_LLM_TOOLKIT": "1", "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}, clear=False):
            root = Path(directory)
            task = synthetic_task(root, "regression")
            config = Config(seconds=600, threads=1, memory_mb=4096, llm=False,
                            refit=True, trial_seconds=60, llm_execution="sync")
            with patch("frankenml_engine.Config.from_env", return_value=config), \
                    patch("frankenml_engine.load_task", return_value=task):
                engine = Engine(task.task_path, time.monotonic())
            self.assertEqual(engine.package_root.resolve(), (ROOT / "src").resolve())
            self.assertGreater(len(engine.confirmation_idx), 0)
            before_output = task.output_path.read_bytes() if task.output_path.exists() else None
            for index, alpha in enumerate((.3, 9.)):
                candidate = sanitize({"family": "linear", "params": {"alpha": alpha},
                                      "features": {}, "origin": "builtin"})
                record, valid, test = engine.run_trial(candidate, f"base_{index}", 60.)
                self.assert_worker(record, rows=len(engine.train_idx), validation_rows=len(engine.valid_idx))
                engine.records.append(record)
                engine.successes.append((record, valid, test))
                engine.graph.observe(record)
            action = {"tool": "propose_stack", "member_ids": ["base_0", "base_1"],
                "folds": 3, "meta": {"kind": "ridge", "alpha": 1.},
                "reason": "Runtime contract on synthetic training data", "evidence_claims": [],
                "evidence_audit": {"call": 1, "request_id": "synthetic_action", "valid": True}}
            candidate = engine._compile_ensemble_action(action)
            self.assertIsNotNone(candidate, engine.research_results[-1])
            self.assertEqual(engine.research_results[-1]["status"], "compiled")
            self.assertFalse(engine.research_results[-1]["new_training_performed"])

            primary, valid, test = engine.run_trial(candidate, "stack_primary", 60.)
            output = self.assert_worker(primary, rows=len(engine.train_idx), validation_rows=len(engine.valid_idx))
            self.assert_oof(engine, primary, engine.train_idx)
            self.assertEqual(valid.shape, (len(engine.valid_idx),))
            self.assertEqual(test.shape, (len(task.X_test),))
            self.assertTrue(np.isfinite(valid).all())
            self.assertTrue(np.isfinite(test).all())
            self.assertEqual(output["actual_confirmation_rows"], len(engine.confirmation_idx))
            self.assertEqual(engine.confirmation_predictions["stack_primary"].shape, (len(engine.confirmation_idx),))
            with np.load(Path(primary["path"]) / "predictions.npz", allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["confirmation_pred"], engine.confirmation_predictions["stack_primary"])

            full, valid_full, full_test = engine.run_trial(candidate, "stack_full", 60., full=True)
            output_full = self.assert_worker(full, rows=len(task.X), validation_rows=0, full=True)
            self.assert_oof(engine, full, np.arange(len(task.X)))
            self.assertIsNone(valid_full)
            self.assertEqual(output_full["actual_confirmation_rows"], 0)
            self.assertEqual(full["purpose"], "full_refit")
            with (Path(full["path"]) / "model.pkl").open("rb") as stream:
                bundle = pickle.load(stream)
            inference = engine._frames(candidate, full=True, allowance=10.)[-1]
            np.testing.assert_allclose(predict_bundle(bundle, inference), full_test, rtol=0., atol=1e-12)

            folds, metadata = engine._secondary_plan({"folds": 2})
            self.assertTrue(metadata["available"])
            evaluation = folds[0]
            self.assertTrue(set(evaluation["train_idx"]) < set(engine.train_idx))
            self.assertFalse(set(evaluation["train_idx"]) & set(engine.valid_idx))
            self.assertFalse(set(evaluation["train_idx"]) & set(engine.confirmation_idx))
            confirmations_before = copy.deepcopy(engine.confirmation_predictions)
            secondary, secondary_valid, secondary_test = engine.run_trial(candidate, "stack_secondary", 60., evaluation=evaluation)
            output_secondary = self.assert_worker(secondary, rows=len(evaluation["train_idx"]),
                                                    validation_rows=len(evaluation["valid_idx"]))
            self.assert_oof(engine, secondary, evaluation["train_idx"])
            self.assertEqual(secondary["purpose"], "secondary_validation")
            self.assertEqual(secondary["split_hash"], evaluation["split_hash"])
            self.assertEqual(output_secondary["actual_confirmation_rows"], 0)
            self.assertEqual(output_secondary["actual_test_rows"], len(evaluation["valid_idx"]))
            np.testing.assert_allclose(secondary_valid, secondary_test, rtol=0., atol=1e-12)
            self.assertEqual(set(engine.confirmation_predictions), set(confirmations_before))
            for key in confirmations_before:
                np.testing.assert_array_equal(engine.confirmation_predictions[key], confirmations_before[key])
            # No call to select/finalize, no model/metric winner claim, and none
            # of these separately executed stacks were admitted or published.
            self.assertEqual([r["trial_id"] for r in engine.records], ["base_0", "base_1"])
            self.assertEqual(len(engine.successes), 2)
            self.assertEqual(task.output_path.read_bytes() if task.output_path.exists() else None, before_output)
            self.assertEqual(engine.planner.calls, 0)


if __name__ == "__main__":
    unittest.main()
