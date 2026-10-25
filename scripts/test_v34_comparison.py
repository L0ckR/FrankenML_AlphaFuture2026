"""Synthetic orchestration contracts: no model fits, provider calls or outer reads."""
import copy
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import run_v34_comparison as runner


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return runner.file_record(path)


def artifact_hashes(directory):
    return {str(p.relative_to(directory)): runner.sha(p) for p in sorted(directory.rglob("*.json"))
            if p.name != "harness_receipt.json"}


def proc_snapshot():
    result = {}
    for path in Path("/proc").iterdir():
        if not path.name.isdigit():
            continue
        try:
            parts = (path / "stat").read_text().rsplit(")", 1)[1].split()
            if parts[0] != "Z":
                result[int(path.name)] = {"identity": int(parts[19]), "ppid": int(parts[1])}
        except (OSError, IndexError, ValueError):
            pass
    return result


def rows():
    result = []
    for job in runner.schedule():
        metric = "rmse" if job["case"] == runner.CASES[0] else "macro_f1"
        value = ({"v33": 40., "v34": 29.}[job["arm"]] if metric == "rmse"
                 else {"v33": .65, "v34": .69}[job["arm"]])
        result.append({**job, "metrics": {metric: value}, "metrics_status": "qualified_live_llm"})
    return result


class V34ComparisonTests(unittest.TestCase):
    def test_exact_matrix_and_balanced_disjoint_cpu_assignments(self):
        jobs = runner.schedule()
        self.assertEqual(len(jobs), 16)
        self.assertEqual(len({j["attempt_id"] for j in jobs}), 16)
        self.assertEqual({j["seed"] for j in jobs}, {20261028, 20261029, 20261030, 20261031})
        for batch in range(8):
            a, b = [j for j in jobs if j["batch"] == batch]
            self.assertEqual((a["case"], a["seed"]), (b["case"], b["seed"]))
            self.assertEqual({a["arm"], b["arm"]}, {"v33", "v34"})
            self.assertFalse(set(a["cpus"]) & set(b["cpus"]))
            self.assertEqual(len(a["cpus"]), 8)
        for arm in runner.ARMS:
            self.assertEqual(sum(j["pool"] == 0 for j in jobs if j["arm"] == arm), 4)
        self.assertEqual(runner.design()["outer_read_barrier"], 16)
        self.assertTrue(runner.design()["predecessor_outer_results_read_for_design"])
        self.assertFalse(runner.design()["forced_tabm_or_ensemble"])

    def test_real_inherited_environment_receives_each_seed_without_credentials(self):
        old = runner.load_module("_v34_test_old", runner.HERE / "run_v29_comparison.py")
        provider = {"provider_headers": "{}"}
        for job in runner.schedule():
            env = runner.environment({"provider": provider}, Path("/tmp/unused_v34_constructor"), job, old, constructor=True)
            self.assertEqual(env["FRANKEN_SEED"], str(job["seed"]))
            self.assertEqual(env["PYTHONHASHSEED"], str(job["seed"]))
            self.assertEqual(env["FRANKEN_SECONDS"], "3600")
            self.assertEqual(env["FRANKEN_MEMORY_MB"], "24576")
            self.assertEqual(env["FRANKEN_LLM_EXECUTION"], "sync")
            self.assertNotIn("OPENAI_API_KEY", env)
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")

    def constructor_fixture(self, root):
        archives = {a: {"sha256": a + "-sha", "source_files": {"solution.py": a + "-source"}} for a in runner.ARMS}
        cases, contracts = {}, {}
        for case in runner.CASES:
            cases[case] = {"input_sha256": {"data/train.csv": case + "-train"}, "metadata": {
                "task_type": "regression" if case == runner.CASES[0] else "classification",
                "metric": "rmse" if case == runner.CASES[0] else "macro_f1", "target": "target",
                "id_columns": ["id"], "train_rows": 8, "test_rows": 2, "output_columns": ["id", "target"]}}
        for job in runner.schedule():
            key = runner.job_id(job); out = root / "contracts" / key
            # Vary the positions by seed, while keeping paired arms exactly equal.
            rotate = job["replicate"]
            ix = list(range(8)); ix = ix[rotate:] + ix[:rotate]
            arrays = [ix[:4], ix[4:6], ix[6:7], ix[7:]]
            split = dict(zip(("train_indices", "valid_indices", "confirmation_indices", "excluded_indices"), arrays))
            split.update(seed=job["seed"], source_train_sha256=cases[job["case"]]["input_sha256"]["data/train.csv"])
            record = save(out / "split.json", split)
            record["engine_split_hash"] = hashlib.sha256(b"".join(struct.pack("<" + str(len(a)) + "q", *a) for a in arrays[:3])).hexdigest()
            config = {"seconds": 3600, "threads": 8, "memory_mb": 24576, "seed": job["seed"],
                "policy": "portfolio", "refit": True, "llm": True, "llm_features": True,
                "trial_seconds": 720, "max_trials": 10000, "max_secondary_fits": 40000,
                "llm_execution": "sync", "budget_mode": "time"}
            report = {"case": job["case"], "arm": job["arm"], "archive_sha256": archives[job["arm"]]["sha256"],
                "source_files": archives[job["arm"]]["source_files"], "input_sha256": cases[job["case"]]["input_sha256"],
                "worker_sha256": runner.sha(runner.HERE / "prepare_v26_constructor.py"),
                "models_fitted": 0, "provider_calls": 0, "outer_labels_read": False,
                "credential_free": True, "network_blocked": True, "common_split": record,
                "canonical_metadata": cases[job["case"]]["metadata"], "effective_config": config,
                "planner_limits": {"max_calls": 1000, "max_output_tokens": 16000000}}
            contracts[key] = save(out / "constructor.json", report)
        save(root / "contracts.json", contracts)
        return archives, cases, contracts

    def test_constructor_contracts_seed_is_real_not_just_job_label(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); archives, cases, contracts = self.constructor_fixture(root)
            runner.validate_contracts(root / "contracts.json", archives, cases)
            job = runner.schedule()[-1]; key = runner.job_id(job)
            report = runner.read(contracts[key]["path"])
            report["effective_config"]["seed"] = runner.SEEDS[0]
            contracts[key] = save(contracts[key]["path"], report)
            save(root / "contracts.json", contracts)
            with self.assertRaisesRegex(ValueError, "effective configuration"):
                runner.validate_contracts(root / "contracts.json", archives, cases)

    def test_constructor_rejects_resealed_but_different_paired_partitions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); archives, cases, contracts = self.constructor_fixture(root)
            key = runner.job_id(runner.schedule()[1]); report = runner.read(contracts[key]["path"])
            split = runner.read(report["common_split"]["path"])
            split["train_indices"][0], split["valid_indices"][0] = split["valid_indices"][0], split["train_indices"][0]
            report["common_split"].update(save(report["common_split"]["path"], split))
            report["common_split"]["engine_split_hash"] = hashlib.sha256(b"".join(
                struct.pack("<" + str(len(split[k])) + "q", *split[k]) for k in
                ("train_indices", "valid_indices", "confirmation_indices"))).hexdigest()
            contracts[key] = save(contracts[key]["path"], report); save(root / "contracts.json", contracts)
            with self.assertRaisesRegex(ValueError, "B/C partition"):
                runner.validate_contracts(root / "contracts.json", archives, cases)

    def test_duplicate_and_nonfinite_json_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "data.json"
            for text in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":1e999}'):
                path.write_text(text)
                with self.assertRaises(ValueError): runner.read(path)

    def test_exact_qualifier_archive_binding_and_narrow_consumer_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); dependency = root / "dependency.py"; dependency.write_text("value = 1\n")
            archives = {a: {"sha256": a} for a in runner.ARMS}
            path = root / "qualifier.py"
            text = "QUALIFIER_API_VERSION=1\nFULL_RUN_QUALIFIER=True\nARCHIVE_SHA256={'v33':'v33','v34':'v34'}\n"
            text += f"DEPENDENCY_SHA256={{{str(dependency)!r}:{runner.sha(dependency)!r}}}\ndef audit_attempt(*a, **k): pass\n"
            path.write_text(text)
            result = runner.qualifier_record(path, runner.sha(path), archives)
            self.assertEqual(result["api_version"], 1)
            path.write_text(text.replace("FULL_RUN_QUALIFIER=True", "FULL_RUN_QUALIFIER=False"))
            with self.assertRaisesRegex(ValueError, "narrow consumer"):
                runner.qualifier_record(path, runner.sha(path), archives)
            path.write_text(text)
            dependency.write_text("value = 2\n")
            with self.assertRaisesRegex(ValueError, "dependency changed"):
                runner.qualifier_record(path, runner.sha(path), archives)

    def test_audit_preserves_unknown_failure_and_rejects_wrong_seed_binding(self):
        job = runner.schedule()[0]; key = runner.job_id(job)
        plan = {"qualifier": {"path": "unused"}, "archives": {job["arm"]: {"sha256": "archive"}},
                "contracts": {key: {"sha256": "constructor"}}}
        result = {"full_run_qualification_performed": True,
            "binding": {"attempt_id": key, "seed": job["seed"], "archive_sha256": "archive", "constructor_sha256": "constructor"},
            "checks": {**dict.fromkeys(runner.QUALIFIER_CHECKS, True), "unknown_real_failure": False},
            "actual_llm_treatment": {"passed": True}, "diagnostic_scoring_allowed": True}
        module = SimpleNamespace(audit_attempt=Mock(return_value=result))
        with patch.object(runner, "load_module", return_value=module):
            actual = runner.audit_attempt(Path("/tmp/unused"), job, plan, None, "protocol")
            self.assertFalse(actual["checks"]["unknown_real_failure"])
            result["binding"]["seed"] += 1
            with self.assertRaisesRegex(ValueError, "identity differs"):
                runner.audit_attempt(Path("/tmp/unused"), job, plan, None, "protocol")

    def test_all_or_nothing_promotion_and_raw_goal_scale(self):
        items = rows(); decision = runner.promotion(items)
        self.assertTrue(decision["promote_v34"])
        self.assertTrue(decision["both_development_targets_attained"])
        items[0]["metrics_status"] = "diagnostic_unqualified"
        decision = runner.promotion(items)
        self.assertFalse(decision["promote_v34"])
        self.assertIsNone(decision["recommended_arm"])
        self.assertEqual(decision["retained_engineering_baseline"], "v33")
        self.assertFalse(decision["independent_holdout_claimed"])

    def test_promotion_worst_seed_veto_and_three_of_four_target_qualified(self):
        items = rows()
        candidate = [r for r in items if r["arm"] == "v34" and r["case"] == runner.CASES[0]]
        candidate[0]["metrics"]["rmse"] = 41.
        result = runner.promotion(items)
        self.assertFalse(result["promote_v34"])
        task = result["tasks"][0]
        self.assertEqual(task["nonworse_seed_count"], 3)
        self.assertFalse(task["no_catastrophic_seed"])
        self.assertEqual(task["qualified_target_seed_count"], 3)
        candidate[1]["metrics_status"] = "diagnostic_unqualified"
        self.assertFalse(runner.promotion(items)["tasks"][0]["target_attained"])

    def test_raw_metric_median_gate_is_separate_from_median_paired_gain(self):
        items = rows()
        for arm, values in (("v33", [1., 2., 100., 101.]), ("v34", [.99, 2.02, 99.99, 100.])):
            matching = sorted([r for r in items if r["arm"] == arm and r["case"] == runner.CASES[0]], key=lambda r: r["seed"])
            for row, value in zip(matching, values): row["metrics"]["rmse"] = value
        result = runner.promotion(items); regression = result["tasks"][0]
        self.assertTrue(regression["nonworse_and_consistent"])
        self.assertTrue(regression["no_catastrophic_seed"])
        self.assertFalse(regression["raw_metric_median_nonworse"])
        self.assertGreater(regression["raw_candidate_median"], regression["raw_baseline_median"])
        self.assertFalse(result["promote_v34"])

    def test_historical_submission_fallback_is_separate_from_paired_promotion(self):
        items = rows()
        historical = {"scope": "synthetic_historical_test_only", "summary_sha256": "fixture",
            "metrics": {runner.CASES[0]: {"metric": "rmse", "value": 28., "metrics_status": "qualified_live_llm"},
                        runner.CASES[1]: {"metric": "macro_f1", "value": .66, "metrics_status": "qualified_live_llm"}}}
        result = runner.promotion(items, historical)
        self.assertTrue(result["promote_v34"])
        self.assertEqual(result["recommended_arm"], "v34")
        self.assertEqual(result["submission_release_gate"]["recommended_arm"], "v28")
        historical["metrics"][runner.CASES[0]]["value"] = 42.
        self.assertEqual(runner.promotion(items, historical)["submission_release_gate"]["recommended_arm"], "v34")
        historical["metrics"][runner.CASES[1]]["metrics_status"] = "diagnostic_unqualified"
        with self.assertRaisesRegex(ValueError, "Unqualified historical"):
            runner.promotion(items, historical)

    def test_historical_snapshot_verify_never_decodes_external_results_again(self):
        root = Path("/tmp/v34_synthetic_historical")
        metrics = {"fixture": {"value": 1.}}
        digest = hashlib.sha256(json.dumps(metrics, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
        files = {str(root / name): value for name, value in runner.HISTORICAL_FILES.items()}
        prior = {"archives": {"v28": {"sha256": "archive"}}}
        snapshot = {"arm": "v28", "archive": prior["archives"]["v28"], "source_files": files,
            "metrics": metrics, "summary_sha256": digest,
            "scope": "previously_exposed_single_seed_historical_release_safety_gate; not_paired_causal_evidence"}
        with patch.object(runner, "HISTORICAL_SUMMARY_SHA", digest), \
             patch.object(runner, "sha", side_effect=lambda path: files[str(path)]), \
             patch.object(runner, "read", side_effect=AssertionError("Do not decode historical metrics during attempts")) as read:
            self.assertEqual(runner.historical_reference(root / "comparison_plan.json", prior, snapshot), snapshot)
            read.assert_not_called()
            corrupted = copy.deepcopy(snapshot); corrupted["metrics"]["fixture"]["value"] = 2.
            with self.assertRaisesRegex(ValueError, "summary differs"):
                runner.historical_reference(root / "comparison_plan.json", prior, corrupted)

    def test_attempt_coordinate_and_row_relabeling_rejected(self):
        with self.assertRaises(ValueError): runner.job_id({"arm": "v33", "case": "../../escape", "seed": runner.SEEDS[0]})
        items = rows(); items[0]["seed"] += 1
        with self.assertRaises(ValueError): runner.promotion(items)

    def test_exact_machine_deadline_scope_and_no_future_reset(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); receipt = save(root / "manual.json", {"completed": True})
            start = datetime.now(timezone.utc) - timedelta(hours=2)
            item = {"schema_version": 1, "manual_phase_completed": True, "manual_wall_seconds": 7200,
                "manual_budget_seconds": 7200, "manual_cleanup_grace_seconds": 30,
                "machine_started_utc": start.isoformat(), "deadline_utc": (start + timedelta(hours=12)).isoformat(),
                "host_namespace": {"boot_id": "boot"}, "prerequisite_files": [receipt], "registered_processes": []}
            anchor_path = root / "original_clock.json"
            anchor = {k:item[k] for k in ("machine_started_utc", "deadline_utc", "host_namespace")}
            anchor["total_seconds"] = 43200
            item["machine_clock_anchor"] = save(anchor_path, anchor)
            for key, value in (("MANUAL_CLOCK_ANCHOR_PATH", anchor_path),
                               ("MANUAL_CLOCK_ANCHOR_SHA256", runner.sha(anchor_path))):
                patcher=patch.object(runner,key,value);patcher.start();self.addCleanup(patcher.stop)
            path = root / "budget.json"; save(path, item)
            old = SimpleNamespace(namespace_identity=lambda: {"boot_id": "boot"})
            self.assertEqual(runner.machine_budget(path, old), item)
            item["manual_wall_seconds"] = 7230; save(path, item)
            runner.machine_budget(path, old)
            item["manual_wall_seconds"] = 7230.001; save(path, item)
            with self.assertRaisesRegex(ValueError, "cleanup grace"):
                runner.machine_budget(path, old)
            item["manual_wall_seconds"] = 7200
            item["deadline_utc"] = (start + timedelta(hours=13)).isoformat(); save(path, item)
            with self.assertRaisesRegex(ValueError, "twelve hours"):
                runner.machine_budget(path, old)
            self.assertTrue(runner.can_dispatch((start + timedelta(hours=3, minutes=5)).isoformat(), now=start.timestamp()))
            self.assertFalse(runner.can_dispatch((start + timedelta(seconds=3899)).isoformat(), now=start.timestamp()))
            # A later self-consistent twelve-hour window must not reset the clock.
            item["machine_started_utc"] = (start + timedelta(minutes=30)).isoformat()
            item["deadline_utc"] = (start + timedelta(hours=12, minutes=30)).isoformat()
            save(path, item)
            with self.assertRaisesRegex(ValueError, "reset forbidden"):
                runner.machine_budget(path, old)
            # Nor may a newly invented source receipt lend it a new anchor.
            replacement=root/"replacement_clock.json"
            item["machine_clock_anchor"]=save(replacement,{**anchor,"machine_started_utc":item["machine_started_utc"],
                "deadline_utc":item["deadline_utc"]})
            save(path,item)
            with self.assertRaisesRegex(ValueError, "anchor identity differs"):
                runner.machine_budget(path, old)

    def test_dependencies_require_own_tests_and_refuse_pin_replacement(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "qualifier.py"; path.write_text("# fixture\n")
            qualifier = {**runner.file_record(path), "dependency_sha256": {}}
            dependencies = runner.dependencies({"dependency_sha256": {}}, qualifier)
            for name in ("run_v34_comparison.py", "test_v34_comparison.py", "prepare_v26_constructor.py", "probe_v30_provider.py"):
                self.assertEqual(dependencies[str((runner.HERE / name).resolve())], runner.sha(runner.HERE / name))
            qualifier["dependency_sha256"][str((runner.HERE / "prepare_v26_constructor.py").resolve())] = "bad"
            with self.assertRaisesRegex(ValueError, "replace"):
                runner.dependencies({"dependency_sha256": {}}, qualifier)

    def completed_fixture(self, root):
        protocol = root / "comparison_plan.json"; save(protocol, {"fixture": True}); digest = runner.sha(protocol)
        plan = {"schedule": runner.schedule(), "host_namespace": {"boot_id": "boot"},
            "machine_budget": {"registered_processes": []},
            "archives": {a: {"sha256": a} for a in runner.ARMS}}
        base = SimpleNamespace(artifacts=artifact_hashes)
        processes = SimpleNamespace(active_process=Mock(return_value=False), process_identity=Mock(return_value=None))
        old = SimpleNamespace(assert_process_namespace=Mock(), legacy=lambda: processes)
        save(root / "all_phase_completed.json", {"plan_sha256": digest, "attempt_count": 16, "all_phase_attempts_completed": True})
        save(root / "detached_launch_000.json", {"plan_sha256": digest, "process": {"pid": 99100, "start_ticks": "1"},
            "host_namespace": plan["host_namespace"]})
        for i, job in enumerate(plan["schedule"]):
            key = runner.job_id(job); directory = root / "runs" / key; directory.mkdir(parents=True)
            identity = {"pid": 99200 + i, "start_ticks": str(i + 1)}
            registration = {"plan_sha256": digest, "job": job, "process": identity, "host_namespace": plan["host_namespace"]}
            save(runner.registry_path(root, job), registration)
            save(root / "retirement_records" / (key.replace("/", "__") + ".json"), {**registration,
                "known_processes": [identity], "process_tree_retired": True, "watchdog_or_orphan_reason": None, "returncode": 0})
            runner.terminal(directory, job, plan, digest, base, resource={}, evidence={"diagnostic_scoring_allowed": False},
                checks={"synthetic_only": False}, error="fixture", kind="executed", started=time.monotonic())
        return protocol, plan, old, base, processes

    def test_barrier_requires_every_receipt_and_no_registered_process(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); protocol, plan, old, base, processes = self.completed_fixture(root)
            self.assertEqual(len(runner.completed(protocol, plan, old, base)), 16)
            processes.active_process.return_value = True
            with self.assertRaisesRegex(ValueError, "still active"):
                runner.completed(protocol, plan, old, base)
            processes.active_process.return_value = False
            receipt = root / "runs" / runner.job_id(plan["schedule"][-1]) / "harness_receipt.json"
            receipt.unlink()
            with self.assertRaises(FileNotFoundError): runner.completed(protocol, plan, old, base)

    def test_completed_barrier_rechecks_original_predecessor_retirement(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);protocol,plan,old,base,processes=self.completed_fixture(root)
            prior={"pid":99001,"start_ticks":"44"}
            plan["machine_budget"]["registered_processes"]=[prior]
            processes.process_identity.side_effect=lambda pid: prior if pid==prior["pid"] else None
            with self.assertRaisesRegex(ValueError,"predecessor processes still active"):
                runner.completed(protocol,plan,old,base)
            processes.process_identity.side_effect=lambda pid: {**prior,"start_ticks":"45"} if pid==prior["pid"] else None
            self.assertEqual(len(runner.completed(protocol,plan,old,base)),16)

    def test_barrier_checks_descendant_retirement_and_immutable_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); protocol, plan, old, base, processes = self.completed_fixture(root)
            processes.process_identity.side_effect = lambda pid: {"pid": pid, "start_ticks": "1"} if pid == 99200 else None
            with self.assertRaisesRegex(ValueError, "descendant still active"):
                runner.completed(protocol, plan, old, base)
            processes.process_identity.side_effect = None
            save(root / "runs" / runner.job_id(plan["schedule"][0]) / "evidence.json", {"changed": True})
            with self.assertRaisesRegex(ValueError, "artifacts changed"):
                runner.completed(protocol, plan, old, base)

    def test_evaluator_never_opens_predictions_before_completed_barrier(self):
        base = SimpleNamespace(scoring=Mock())
        with patch.object(runner, "verify", return_value=({}, None, base)), \
             patch.object(runner, "completed", side_effect=ValueError("pending barrier")):
            with self.assertRaisesRegex(ValueError, "pending barrier"):
                runner.evaluate(SimpleNamespace(protocol=Path("/tmp/no_such_v34_plan")))
        base.scoring.prediction_frame.assert_not_called()
        base.scoring.metric_values.assert_not_called()

    def test_remember_tree_never_claims_reused_pid_or_unrelated_process(self):
        known = {10: 100, 11: 101}
        snapshot = {10: {"identity": 200, "ppid": 1}, 11: {"identity": 101, "ppid": 1},
            12: {"identity": 102, "ppid": 11}, 13: {"identity": 103, "ppid": 10},
            14: {"identity": 104, "ppid": 2}}
        self.assertEqual(set(runner.remember_tree(snapshot, known)), {11, 12})
        self.assertEqual(known[10], 100)

    def test_real_dummy_process_timeout_is_terminal_without_retry(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); (root / "retirement_records").mkdir()
            job = runner.schedule()[0]
            plan = {"host_namespace": {}, "archives": {job["arm"]: {"sha256": "fixture"}}}
            base = SimpleNamespace(proc_snapshot=proc_snapshot, artifacts=artifact_hashes)
            log = (root / "dummy.log").open("wb")
            process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], stdout=log, stderr=log, start_new_session=True)
            try:
                ticks = proc_snapshot()[process.pid]["identity"]
                item = {"job": job, "process": process, "log": log, "identity": {"pid": process.pid, "start_ticks": str(ticks)},
                    "known": {process.pid: ticks}, "deadline": time.monotonic() - 1}
                self.assertEqual(runner.wait_batch([item], root, plan, "fixture-plan", base), 1)
                self.assertIsNotNone(process.poll())
                receipt = runner.read(root / "runs" / runner.job_id(job) / "harness_receipt.json")
                self.assertFalse(receipt["passed"])
                self.assertEqual(receipt["terminal_kind"], "attempt_supervisor_watchdog")
                self.assertFalse(receipt["retry_or_fallback"])
                with self.assertRaisesRegex(ValueError, "already exists"):
                    runner.skipped(root, job, plan, "fixture-plan", base, "retry_attempt")
            finally:
                if process.poll() is None: process.kill(); process.wait()
                log.close()

    def test_normal_dummy_exit_is_not_mislabeled_orphan(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); (root / "retirement_records").mkdir()
            job = runner.schedule()[0]
            plan = {"host_namespace": {}, "archives": {job["arm"]: {"sha256": "fixture"}}}
            base = SimpleNamespace(proc_snapshot=proc_snapshot, artifacts=artifact_hashes)
            log = (root / "dummy.log").open("wb")
            process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(.05)"], stdout=log, stderr=log, start_new_session=True)
            try:
                ticks = proc_snapshot()[process.pid]["identity"]
                item = {"job": job, "process": process, "log": log, "identity": {"pid": process.pid, "start_ticks": str(ticks)},
                    "known": {process.pid: ticks}, "deadline": time.monotonic() + 5}
                runner.wait_batch([item], root, plan, "fixture-plan", base)
                retirement = runner.read(root / "retirement_records" / (runner.job_id(job).replace("/", "__") + ".json"))
                self.assertIsNone(retirement["watchdog_or_orphan_reason"])
                self.assertEqual(retirement["returncode"], 0)
            finally:
                if process.poll() is None: process.kill(); process.wait()
                log.close()

    def test_dispatch_launch_failure_marks_remaining_slots_and_never_retries(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); (root / "launch_records").mkdir(); (root / "retirement_records").mkdir()
            protocol = root / "comparison_plan.json"; save(protocol, {"fixture": True})
            plan = {"schedule": runner.schedule(), "host_namespace": {},
                "archives": {a: {"sha256": a} for a in runner.ARMS},
                "machine_budget": {"deadline_utc": (datetime.now(timezone.utc) + timedelta(hours=10)).isoformat()}}
            base = SimpleNamespace(artifacts=artifact_hashes)
            with patch.object(runner.subprocess, "Popen", side_effect=OSError("launch fixture")) as popen:
                runner.dispatch_batches(root, plan, protocol, "fixture", None, base, [], time.monotonic() + 36000)
            self.assertEqual(popen.call_count, 1)
            receipts = [runner.read(root / "runs" / runner.job_id(j) / "harness_receipt.json") for j in plan["schedule"]]
            self.assertEqual(len(receipts), 16)
            self.assertTrue(all(r["completed"] and not r["passed"] and not r["retry_or_fallback"] for r in receipts))
            self.assertEqual(receipts[0]["terminal_kind"], "launch_failure_without_retry")
            self.assertTrue(all(r["terminal_kind"] == "not_started_infrastructure" for r in receipts[1:]))

    def test_dispatch_registration_failure_retires_owned_child_before_terminal(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); (root / "launch_records").mkdir(); (root / "retirement_records").mkdir()
            protocol = root / "comparison_plan.json"; save(protocol, {})
            plan = {"schedule": runner.schedule(), "host_namespace": {},
                "archives": {a: {"sha256": a} for a in runner.ARMS},
                "machine_budget": {"deadline_utc": (datetime.now(timezone.utc) + timedelta(hours=10)).isoformat()}}
            process = Mock(pid=99901); process.poll.return_value = None
            old = SimpleNamespace(legacy=lambda: SimpleNamespace(process_identity=lambda pid: None))
            base = SimpleNamespace(artifacts=artifact_hashes)
            with patch.object(runner.subprocess, "Popen", return_value=process) as popen:
                runner.dispatch_batches(root, plan, protocol, "fixture", old, base, [], time.monotonic() + 36000)
            self.assertEqual(popen.call_count, 1)
            process.terminate.assert_called_once()
            process.wait.assert_called_once_with(timeout=2)

    def test_exhausted_machine_budget_creates_terminal_slots_without_spawn(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); (root / "launch_records").mkdir(); (root / "retirement_records").mkdir()
            protocol = root / "comparison_plan.json"; save(protocol, {})
            plan = {"schedule": runner.schedule(), "host_namespace": {},
                "archives": {a: {"sha256": a} for a in runner.ARMS},
                "machine_budget": {"deadline_utc": datetime.now(timezone.utc).isoformat()}}
            with patch.object(runner.subprocess, "Popen") as popen:
                runner.dispatch_batches(root, plan, protocol, "fixture", None, SimpleNamespace(artifacts=artifact_hashes), [], time.monotonic())
            popen.assert_not_called()
            for job in plan["schedule"]:
                record = runner.read(root / "runs" / runner.job_id(job) / "harness_receipt.json")
                self.assertEqual(record["terminal_kind"], "not_started_machine_budget")
                self.assertFalse(record["passed"])

    def test_probe_dispatch_claim_is_exclusive_even_after_failed_api(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); (root / "preflight").mkdir()
            protocol = root / "comparison_plan.json"; save(protocol, {"fixture": True})
            save(root / "launch_intent.json", {"plan_sha256": runner.sha(protocol)})
            plan = {"archives": {"v34": {"sha256": "candidate", "path": "unused.zip",
                "source_files": {"frankenml_providers.py": "provider"}}}}
            old = SimpleNamespace(assert_process_namespace=Mock())
            module = SimpleNamespace(probe=Mock(return_value=1))
            args = SimpleNamespace(protocol=protocol, output=root / "preflight/provider.json", credentials_env_file=root / "unused-credential-path")
            with patch.object(runner, "verify", return_value=(plan, old, None)), \
                 patch.object(runner, "load_module", return_value=module):
                self.assertEqual(runner.probe(args), 1)
                with self.assertRaises(FileExistsError): runner.probe(args)
            module.probe.assert_called_once()
            self.assertEqual(runner.read(root / "probe_dispatch_claimed.json")["attempts"], 1)

    def test_probe_receipt_must_match_wire_model_exact_archive_and_credential_digest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); credentials = root / "credential-fixture.json"; credentials.write_text("{}")
            plan = {"provider": {"model": "mimo-v2.6-flash", "api_format": "chat_completions",
                "provider_headers": "{}", "base_url_sha256": "endpoint"},
                "archives": {"v34": {"sha256": "candidate", "source_files": {"frankenml_providers.py": "provider"}}}}
            value = {**plan["provider"], "candidate_sha256": "candidate", "provider_source_sha256": "provider",
                "probe_source_sha256": runner.PROBE_SHA, "credential_envmap_sha256": runner.sha(credentials),
                "passed": True, "response_model": "mimo-v2.6-flash", "attempts": 1,
                "benchmark_rows_sent": False, "credentials_saved": False, **runner.WIRE_POLICY,
                "completed_utc": datetime.now(timezone.utc).isoformat()}
            path = root / "probe.json"; save(path, value)
            runner.validate_probe(path, plan, credentials)
            for key, replacement in (("response_model", "offline-fixture"), ("sdk_max_retries", 1),
                    ("wire_limit", 65536), ("candidate_sha256", "other"), ("passed", 1)):
                changed = {**value, key: replacement}; save(path, changed)
                with self.assertRaisesRegex(ValueError, "identity/policy"):
                    runner.validate_probe(path, plan, credentials)

    def test_existing_launch_intent_prevents_second_probe_or_dispatch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); protocol = root / "comparison_plan.json"; save(protocol, {})
            save(root / "launch_intent.json", {"plan_sha256": runner.sha(protocol)})
            legacy = SimpleNamespace(credential_environment=Mock(return_value={}), public_provider_identity=Mock(return_value={}), resource_preflight=Mock())
            old = SimpleNamespace(legacy=lambda: legacy)
            plan = {"provider": {}, "machine_budget": {"deadline_utc": (datetime.now(timezone.utc) + timedelta(hours=10)).isoformat()}}
            args = SimpleNamespace(protocol=protocol, credentials_env_file=root / "unused")
            with patch.object(runner, "verify", return_value=(plan, old, None)), \
                 patch.object(runner, "ready", return_value=True), \
                 patch.object(runner.subprocess, "run") as run, patch.object(runner.subprocess, "Popen") as popen:
                with self.assertRaisesRegex(ValueError, "already attempted"):
                    runner.launch(args)
            run.assert_not_called(); popen.assert_not_called(); legacy.resource_preflight.assert_not_called()


if __name__ == "__main__":
    unittest.main()
