#!/usr/bin/env python3
"""Offline, CPU1, synthetic functional contracts for the V34 LightGBM objective.

Only the planner transport is replaced by explicitly synthetic JSON. Native
models, workers, validation, ensemble construction, refits and publication are
real. No benchmark data, provider, quality claim or forced final selection.
Supports source verification first and an exact flat ZIP verification later.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
SHARED_PATH = ROOT / "versions/v33_adaptive_evidence/scripts/verify_tabm_lifecycle.py"
SPEC = importlib.util.spec_from_file_location("objective_shared_verifier", SHARED_PATH)
shared = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(shared)
OUTPUT = None
PACKAGE = None
DETAILS = {}


def recipe(objective=...):
    params = {"n_estimators": 20, "learning_rate": .15, "num_leaves": 7,
              "min_child_samples": 5, "max_bin": 31}
    if objective is not ...:
        params["objective"] = objective
    return {"family": "lightgbm", "params": params, "features": {},
            "target_transform": "none", "class_weight_power": 0.}


def synthetic(n=360, seed=231):
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(n, 3))
    x = pd.DataFrame(values, columns=["x", "z", "noise"])
    y = np.where(values[:, 0] < -.4, 0, np.where(values[:, 0] > .4, 2, 1))
    return x, y


def fit(candidate, x, y, xv, yv, xt, *, classes=3, metric="macro_f1"):
    from frankenml_models import fit_predict
    return fit_predict(x, y, xv, xt, task_type="classification", metric=metric,
        n_classes=classes, candidate=candidate, seed=271, threads=1,
        max_seconds=30., y_valid=yv)


def install_transport(planner, proposal, capture):
    async def transport(body, timeout_seconds):
        user = next(m["content"] for m in reversed(body["messages"]) if m["role"] == "user")
        payload, _ = json.JSONDecoder().raw_decode(user.lstrip())
        raw = copy.deepcopy(proposal)
        raw["evidence_claims"] = [{"fact_id": f["fact_id"], "value": copy.deepcopy(f["value"])}
                                  for f in payload.get("observed_facts", [])[:2]]
        response = {"id": "synthetic-objective-contract", "object": "chat.completion",
            "model": "controlled-objective-fixture-NOT-LIVE",
            "choices": [{"index": 0, "message": {"role": "assistant",
                "content": json.dumps({"candidates": [raw]})}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
        capture.append({"request": copy.deepcopy(body), "response": response,
                        "raw_proposal": raw, "usage_is_synthetic": True})
        return response
    planner._sdk_chat = transport


class ObjectivePath(unittest.TestCase):
    def test_01_invalid_values_and_regression_reject_before_training(self):
        from frankenml_llm import sanitize_candidate
        from frankenml_search import sanitize
        from frankenml_models import _clean_parameters
        from frankenml_candidates import effective_config
        from frankenml_context import resolve_recipe_override
        invalid = [None, True, False, 0, 1., [], {}, ["multiclassova"],
                   {"mode": "multiclassova"}, "binary", "ova", "ovr", "multiclass_ova", "Multiclass", ""]
        for value in invalid:
            with self.subTest(value=value):
                candidate = recipe(value)
                self.assertIsNone(sanitize_candidate(candidate))
                with self.assertRaises((ValueError, TypeError)):
                    sanitize(candidate)
                with self.assertRaises((ValueError, TypeError)):
                    _clean_parameters("lightgbm", candidate["params"], "classification")
                with self.assertRaises((ValueError, TypeError)):
                    sanitize(resolve_recipe_override(candidate, []))
        for objective in ("multiclass", "multiclassova"):
            with self.subTest(regression=objective):
                candidate = recipe(objective)
                with self.assertRaisesRegex(ValueError, "classification"):
                    effective_config(candidate, task_type="regression", metric="rmse")
                with self.assertRaisesRegex(ValueError, "classification"):
                    _clean_parameters("lightgbm", candidate["params"], "regression")
        for alias in ("application", "objective_type", "objective_name"):
            bad = recipe(); bad["params"][alias] = "multiclassova"
            with self.subTest(alias=alias), self.assertRaises(ValueError):
                resolve_recipe_override(bad, [])
        DETAILS["invalid_parameters"] = {"invalid_objective_values": len(invalid),
            "invalid_alias_keys": 3, "regression_objectives_rejected": 2}

    def test_02_legacy_vocabulary_and_effective_defaults_unchanged(self):
        from frankenml_candidates import effective_config
        from frankenml_llm_vocabulary import experiment_vocabulary
        old_source = ROOT / "versions/v33_adaptive_evidence/src"
        code = """import json
from frankenml_llm_vocabulary import experiment_vocabulary
from frankenml_candidates import effective_config
candidate = json.loads(__import__('sys').argv[1])
print(json.dumps({'vocabulary':experiment_vocabulary('regression'),
 'regression':effective_config(candidate,task_type='regression',metric='rmse'),
 'classification':effective_config(candidate,task_type='classification',metric='macro_f1')},sort_keys=True))
"""
        env = dict(os.environ, PYTHONPATH=str(old_source), PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run([sys.executable, "-c", code, json.dumps(recipe())], env=env,
            text=True, capture_output=True, timeout=30, check=True)
        old = json.loads(result.stdout)
        self.assertEqual(experiment_vocabulary("regression"), old["vocabulary"])
        for task, metric in (("regression", "rmse"), ("classification", "macro_f1")):
            self.assertEqual(effective_config(recipe(), task_type=task, metric=metric), old[task])
        self.assertNotIn("objective", experiment_vocabulary("regression")["model_parameters"]["by_family"]["lightgbm"])
        self.assertIn("objective", experiment_vocabulary("classification")["model_parameters"]["by_family"]["lightgbm"])
        DETAILS["legacy_equivalence"] = {"regression_vocabulary_exact": True,
            "omitted_objective_effective_configs_exact": True,
            "v33_reference_inventory": {p.name: shared.sha(p) for p in sorted(old_source.glob("*.py"))}}

    def test_03_native_class_axes_default_and_fixed_round_refit(self):
        import numpy as np
        from frankenml_search import sanitize
        from frankenml_models import predict_bundle
        from frankenml_metrics import validate_predictions
        x, y = synthetic(); xt, _ = synthetic(17, 329)
        rows = []
        for mode in ("global_three", "retained_two_global_three", "ordinary_binary"):
            train = np.arange(240)
            yy = y.copy(); classes = 3
            if mode == "retained_two_global_three":
                train = train[y[train] != 1]
            elif mode == "ordinary_binary":
                yy = (y == 2).astype(int); classes = 2
            for objective in (..., "multiclass", "multiclassova"):
                candidate = sanitize(recipe(objective))
                result = fit(candidate, x.iloc[train], yy[train], x.iloc[240:], yy[240:], xt, classes=classes)
                expected = ("binary" if mode != "global_three" else "multiclass") if objective is ... else objective
                self.assertEqual(result["metadata"]["training_objective"], expected)
                self.assertEqual(result["model"].estimator.get_params()["objective"], expected)
                for key, nrows in (("valid_pred", 120), ("test_pred", 17)):
                    pred = validate_predictions(result[key], nrows, "classification", classes)
                    self.assertEqual(pred.shape, (nrows, classes))
                    np.testing.assert_allclose(pred.sum(axis=1), 1., atol=1e-12)
                    if mode == "retained_two_global_three":
                        self.assertTrue(np.all(pred[:, 1] < 1e-8))
                if mode == "retained_two_global_three":
                    self.assertEqual(result["model"].classes_seen.tolist(), [0, 2])
                    self.assertGreater(result["metadata"]["validation_rows_with_unseen_training_class"], 0)
                fixed = copy.deepcopy(candidate)
                fixed["params"]["best_iteration"] = 7
                fixed = sanitize(fixed, refit=True)
                refit = fit(fixed, x, yy, None, None, xt, classes=classes)
                self.assertEqual(refit["metadata"]["training_objective"],
                    "multiclass" if objective is ... and classes == 3 else expected)
                self.assertEqual(refit["best_iteration"], 7)
                self.assertEqual(refit["model"].estimator.booster_.current_iteration(), 7)
                self.assertIsNone(refit["valid_pred"])
                restored = pickle.loads(pickle.dumps(refit["model"]))
                np.testing.assert_allclose(predict_bundle(restored, xt), refit["test_pred"], rtol=0, atol=0)
                rows.append({"case": mode, "requested_objective": None if objective is ... else objective,
                    "observed_objective": expected, "primary_best_iteration": result["best_iteration"],
                    "full_refit_iterations": refit["best_iteration"], "global_class_count": classes,
                    "measured_primary_fit_seconds": result["fit_seconds"],
                    "measured_refit_fit_seconds": refit["fit_seconds"]})
        DETAILS["native_matrix"] = rows

    def test_04_planner_to_engine_secondary_atomic_blend_refit_submission(self):
        import numpy as np
        import pandas as pd
        from frankenml_config import Config
        from frankenml_engine import Engine
        from frankenml_search import sanitize
        from frankenml_context import resolve_recipe_override
        from frankenml_candidates import effective_config, semantic_fingerprint
        from frankenml_ensemble_tools import resolve_automatic_blend
        from frankenml_models import predict_bundle

        root = OUTPUT / "engine_contract"; root.mkdir()
        inputs = shared.prepare_task(root / "task", "classification")
        config = Config(seconds=360, threads=1, memory_mb=4096, llm=False, llm_features=False,
            refit=True, ensemble=True, max_models=2, max_trials=6, trial_seconds=30, max_secondary_fits=24)
        with patch.object(Config, "from_env", return_value=config):
            engine = Engine(root / "task/task.md", time.monotonic())
        self.assertGreater(len(engine.confirmation_idx), 0)
        capture = []
        for index, objective in enumerate(("multiclass", "multiclassova")):
            if index:
                proposal = {"parent_id": "objective_0", "overrides": {"params": {"objective": objective}},
                    "hypothesis": "Synthetic controlled child objective; quality is not asserted"}
                install_transport(engine.planner, proposal, capture)
                engine.planner.enabled = True
                proposed = engine.planner.propose(engine.task.profile, engine.records, engine.records[-1:],
                    engine.remaining(), {"max_new_candidates": 1}, evidence_key=f"synthetic-objective-{index}")
                self.assertEqual(len(proposed), 1, engine.planner.candidate_rejections_by_reason)
                candidate = sanitize(proposed[0])
                self.assertEqual(candidate["params"]["objective"], objective)
                raw = capture[-1]["raw_proposal"]
                replay = sanitize(resolve_recipe_override(raw, engine.records))
                self.assertEqual(effective_config(replay, task_type="classification", metric="macro_f1"),
                                 effective_config(candidate, task_type="classification", metric="macro_f1"))
                self.assertIn("proposal_provenance", candidate)
                self.assertNotEqual(semantic_fingerprint(candidate), semantic_fingerprint(engine.records[0]["candidate"]))
                self.assertEqual(candidate["parent_id"], "objective_0")
            else:
                candidate = sanitize(dict(recipe(objective), origin="builtin",
                    hypothesis="Predeclared synthetic functional anchor, not the production initial portfolio"))
            record, valid, test = engine.run_trial(candidate, f"objective_{index}", 30.)
            self.assertEqual(record["status"], "ok", record.get("error"))
            self.assertTrue(record["worker_started"] and record["training_completed"])
            self.assertEqual(record["metadata"]["training_objective"], objective)
            engine.records.append(record); engine.successes.append((record, valid, test)); engine.graph.observe(record)
        engine.planner.enabled = False
        self.assertTrue(engine._research_action({"tool": "validate_recipe_pair", "trial_id": "objective_1",
            "baseline_trial_id": "objective_0", "reason": "Synthetic objective replay on physical matched splits"}, automatic=True))
        pair = copy.deepcopy(engine.research_results[-1])
        self.assertEqual(pair["status"], "ok", pair)
        secondary = []
        for side, objective in (("baseline", "multiclass"), ("candidate", "multiclassova")):
            self.assertEqual(len(pair["evaluations"][side]), 2)
            for row in pair["evaluations"][side]:
                self.assertEqual(row["status"], "ok")
                self.assertTrue(row["completion_evidence"]["complete"])
                path = engine.directory / "research_fits" / row["fit_trial_id"] / "evidence.json"
                record = json.loads(path.read_text())
                self.assertTrue(record["worker_started"] and record["training_completed"])
                self.assertEqual(record["metadata"]["training_objective"], objective)
                self.assertEqual(record["candidate"]["params"]["objective"], objective)
                secondary.append({"path": str(path), "sha256": shared.sha(path), "objective": objective})
        joint = resolve_automatic_blend(["objective_0", "objective_1"], [.4, .6], engine.records, "classification")
        self.assertEqual({m["recipe"]["params"]["objective"] for m in joint["ensemble"]["members"]},
                         {"multiclass", "multiclassova"})
        joint_record, valid, test = engine.run_trial(joint, "objective_joint", 30.)
        self.assertEqual(joint_record["status"], "ok", joint_record.get("error"))
        self.assertEqual(joint_record["metadata"]["actual_full_base_fits"], 2)
        self.assertTrue(joint_record["metadata"]["fit_capacity_complete"])
        engine.records.append(joint_record); engine.successes.append((joint_record, valid, test)); engine.graph.observe(joint_record)
        self.assertTrue(engine._research_action({"tool": "validate_recipe_pair", "trial_id": "objective_joint",
            "baseline_trial_id": "objective_0", "reason": "Synthetic atomic blend recipe contract"}, automatic=True))
        joint_pair = copy.deepcopy(engine.research_results[-1])
        self.assertEqual(joint_pair["status"], "ok", joint_pair)
        # Explicit coverage branch, recorded separately from normal final selection.
        # The fixed member rounds are the production resolve_automatic_blend recipe.
        forced, _, forced_pred = engine.run_trial(joint, "objective_joint_full_contract", 30., full=True)
        self.assertEqual(forced["status"], "ok", forced.get("error"))
        self.assertEqual(forced["actual_training_rows"], len(engine.task.X))
        self.assertEqual(forced["candidate"]["ensemble"], joint["ensemble"])
        with (Path(forced["path"]) / "model.pkl").open("rb") as handle:
            bundle = pickle.load(handle)
        self.assertEqual({b.estimator.get_params()["objective"] for b in bundle.bases}, {"multiclass", "multiclassova"})
        frames = engine._frames(joint, True, allowance=30.)
        np.testing.assert_allclose(predict_bundle(bundle, frames[-1]), forced_pred, atol=0, rtol=0)
        engine.select(); engine.finalize()
        plan = json.loads((engine.directory / "refit_plan.json").read_text())
        self.assertEqual(plan["status"], "complete_selection_published", plan)
        self.assertTrue(engine._supervised_confirmation_consumed)
        self.assertEqual(len(engine.refit_records), 1)
        final = engine.refit_records[0]
        self.assertEqual(final["status"], "ok", final)
        self.assertTrue(final["refit_completion"]["complete"])
        self.assertEqual(final["actual_training_rows"], len(engine.task.X))
        if final["candidate"]["family"] == "lightgbm":
            self.assertEqual(final["metadata"]["training_objective"], final["candidate"]["params"]["objective"])
        else:
            self.assertEqual(final["candidate"]["family"], "llm_ensemble")
            self.assertEqual({m["recipe"]["params"]["objective"] for m in final["candidate"]["ensemble"]["members"]},
                             {"multiclass", "multiclassova"})
        submission = pd.read_csv(engine.task.output_path, dtype=str, keep_default_na=False)
        self.assertEqual(list(submission), ["sample_key", "outcome"])
        self.assertEqual(submission.sample_key.tolist(), engine.task.test.sample_key.astype(str).tolist())
        self.assertEqual(len(submission), 17)
        self.assertTrue(set(submission.outcome).issubset(set(engine.task.classes)))
        shared.write(root / "synthetic_planner_transport.json", capture)
        DETAILS["engine_contract"] = {"input_sha256": inputs, "run_directory": str(engine.directory),
            "provider_calls": 0, "synthetic_transport_responses": len(capture), "forced_branch_is_quality_evidence": False,
            "primary_objectives": [{"trial_id": r["trial_id"], "objective": r["metadata"].get("training_objective")}
                                   for r in engine.records if r["candidate"]["family"] == "lightgbm"],
            "physical_secondary": secondary, "pair": pair, "joint_pair": joint_pair,
            "joint_primary": joint_record, "joint_forced_full_refit": forced,
            "normal_final_refit": final, "normal_selected": engine.best_state["members"],
            "refit_plan": plan, "submission_sha256": shared.sha(engine.task.output_path)}


def main():
    global OUTPUT, PACKAGE
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source", type=Path)
    source.add_argument("--archive", type=Path)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    OUTPUT = args.output.resolve(); OUTPUT.mkdir(exist_ok=False)
    if args.archive:
        if not args.expected_sha256 or shared.sha(args.archive) != args.expected_sha256:
            raise ValueError("Exact ZIP SHA mismatch or missing expected SHA")
        PACKAGE = OUTPUT / "package"
        inventory = shared.extract_flat_archive(args.archive, PACKAGE)
    else:
        PACKAGE = args.source.resolve()
        inventory = {p.name: shared.sha(p) for p in sorted(PACKAGE.glob("*.py"))}
    sys.path.insert(0, str(PACKAGE))
    cpu = min(os.sched_getaffinity(0)); os.sched_setaffinity(0, {cpu}); os.nice(19)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", FRANKEN_LLM_TOOLKIT="1",
        OPENAI_API_KEY="synthetic-nonsecret-not-a-provider-key", OPENAI_MODEL="controlled-objective-fixture-NOT-LIVE",
        OPENAI_BASE_URL="https://example.invalid/v1")
    network = shared.deny_network_keep_local_asyncio()
    receipt = {"scope": "Synthetic offline functional contract; no quality/live-LLM claim",
        "provider_calls": 0, "source": str(PACKAGE), "source_inventory": inventory,
        "archive": str(args.archive.resolve()) if args.archive else None,
        "archive_sha256": args.expected_sha256 if args.archive else None,
        "helper_sha256": shared.sha(Path(__file__)), "shared_helper_sha256": shared.sha(SHARED_PATH),
        "cpu": cpu, "network": network, "passed": False}
    started = time.monotonic()
    try:
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ObjectivePath))
        receipt.update(passed=result.wasSuccessful(), tests_run=result.testsRun,
            failures=[{"test": str(case), "traceback": error} for case, error in result.failures],
            errors=[{"test": str(case), "traceback": error} for case, error in result.errors])
    finally:
        receipt.update(wall_seconds=time.monotonic() - started, details=DETAILS)
        receipt["source_unchanged"] = inventory == {p.name: shared.sha(p) for p in sorted(PACKAGE.glob("*.py"))}
        receipt["passed"] = receipt["passed"] and receipt["source_unchanged"]
        shared.write(OUTPUT / "verification.json", receipt)
    print(json.dumps({"passed": receipt["passed"], "tests": receipt.get("tests_run"), "output": str(OUTPUT)}))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
