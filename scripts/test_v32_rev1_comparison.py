"""Synthetic orchestration and immutable-proof tests; no fits, API or outer reads."""
import ast
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import run_v32_rev1_comparison as runner
import audit_v32_rev1_tools as audit


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream)


class Rev1ComparisonTests(unittest.TestCase):
    def test_new_arm_same_controller_resources_and_combined_barrier(self):
        module = runner.runtime(); design = module.design()
        self.assertEqual(module.ARMS, ("v32_rev1",))
        self.assertEqual(module.CASES, ("original_regression", "original_classification_shift"))
        jobs = module.schedule()
        self.assertEqual(len(jobs), 2)
        self.assertEqual({row["arm"] for row in jobs}, {"v32_rev1"})
        self.assertFalse(set(jobs[0]["cpus"]) & set(jobs[1]["cpus"]))
        self.assertEqual(module.SETTINGS, runner.original().SETTINGS)
        self.assertEqual(design["outer_read_barrier"], {"preceding_v32": 2, "current": 2})
        self.assertTrue(design["separate_release_not_retry"])
        self.assertFalse(design["queue_created"])
        self.assertFalse(design["preceding_v32_series"]["outer_results_read_for_design"])
        self.assertTrue(design["predecessor_outer_results_read_for_design"])
        self.assertEqual(design["private_adapter"]["architecture_unchanged"], "sequential_v32")
        self.assertEqual(design["private_adapter"]["proof_checks_removed"], [])
        self.assertFalse(design["targets"]["regression"]["metric_rescaled"])

    def test_source_pins_and_exact_arm_transform_fail_closed(self):
        source = (runner.HERE / "run_v32_comparison.py").read_text()
        transformed = runner._arm_tree(source)
        values = [node.value for node in ast.walk(transformed) if isinstance(node, ast.Constant)]
        self.assertIn("sequential_v32", values)
        self.assertNotIn("sequential_v32_rev1", values)
        with self.assertRaises(ValueError):
            runner._arm_tree(source.replace("ARMS=('v32',)", "ARMS=('other',)"))
        with patch.object(runner, "V32_RUNNER_SHA256", "0" * 64):
            with self.assertRaisesRegex(ValueError, "Frozen V32 runner changed"):
                runner.runtime()

    def test_private_runner_keeps_wire_and_controller_proof_bytecode(self):
        old, new = runner.original(), runner.runtime()
        for name in ("live_wire_audit", "synchronous_audit", "validate_control_status", "provider_probe"):
            self.assertEqual(getattr(old, name).__code__.co_code, getattr(new, name).__code__.co_code)
        self.assertEqual(old.ARMS, ("v32",))
        self.assertNotEqual(old.CANDIDATE_SHA, new.CANDIDATE_SHA)
        self.assertEqual(runner.original().ARMS, ("v32",))

    def test_all_new_wrappers_and_old_helpers_are_in_dependency_seal(self):
        result = runner.runtime().dependencies({"dependency_sha256": {}})
        for name in ("run_v32_rev1_comparison.py", "audit_v32_rev1_tools.py", "test_v32_rev1_comparison.py",
                "run_v32_comparison.py", "audit_v32_tools.py", "test_v32_comparison.py",
                "test_v32_tools.py", "test_v32_cache_audit.py", "test_v32_capacity_audit.py"):
            path = runner.HERE / name
            self.assertEqual(result[str(path.resolve())], runner.sha(path))
        for relative, digest in runner.CONTRACT_FILES.items():
            self.assertEqual(result[str((runner.CONTRACT_ROOT / relative).resolve())], digest)

    def test_preparatory_binding_preserves_failed_raw_check_and_no_quality_claim(self):
        result = runner.preparatory_contract()
        self.assertFalse(result["original"]["passed"])
        self.assertEqual(result["original"]["status"], "raw_unfenced_json_check_failed")
        self.assertTrue(result["supplement"]["passed"])
        self.assertEqual(result["supplement"]["status"], "production_contract_passed")
        self.assertEqual(result["supplement"]["api_calls"], 0)
        self.assertFalse(result["quality_claim"])
        self.assertEqual(len(result["file_sha256"]), 13)
        self.assertFalse(any("replay_rev2/" in key for key in result["file_sha256"]))
        original_sha = runner.sha
        for filename in ("prepared_request.json", "llm_events.jsonl", "child_receipt.json", "verify_live_planner_contract_rev2.py"):
            with patch.object(runner, "sha", side_effect=lambda path: "0" * 64 if Path(path).name == filename else original_sha(path)):
                with self.assertRaisesRegex(ValueError, "Preparatory contract file changed"):
                    runner.preparatory_contract()

    def test_preparatory_binding_does_not_heal_original_failed_receipt(self):
        original_read = runner.read
        def healed(path):
            value = original_read(path)
            if str(path).endswith("live_planner_contract_001/contract_check.json"):
                value["passed"] = True
            return value
        with patch.object(runner, "read", side_effect=healed):
            with self.assertRaisesRegex(ValueError, "Original failure must remain"):
                runner.preparatory_contract()

    def test_prompt_only_inventory_rejects_other_changes_or_unchanged_release(self):
        old = {"frankenml_llm.py": "old", "frankenml_engine.py": "same", "solution.py": "same"}
        runner.prompt_inventory({**old, "frankenml_llm.py": "new"}, old)
        for value in (old, {**old, "frankenml_engine.py": "new"},
                {**old, "frankenml_llm.py": "new", "frankenml_engine.py": "new"},
                {**old, "extra.py": "new"}):
            with self.assertRaises(ValueError):
                runner.prompt_inventory(value, old)

    def test_final_zip_only_changes_planner_source(self):
        path = runner.ROOT / "submissions/frankenml_solution_v32_rev1_planner_wire_candidate_flat.zip"
        value = runner.runtime().archive_record(path)
        self.assertEqual(value["sha256"], runner.CANDIDATE_SHA)
        self.assertEqual(len(value["source_files"]), 56)
        self.assertEqual(audit.ARCHIVE_SHA256, runner.CANDIDATE_SHA)

    def test_unbuilt_archive_identity_cannot_start_preparation(self):
        with patch.object(runner, "CANDIDATE_SHA", "PENDING"):
            with self.assertRaisesRegex(ValueError, "not finalized"):
                runner.runtime().archive_record(Path("missing.zip"))

    def fixture(self, root):
        protocol = root / "comparison_plan.json"
        namespace = {"boot_id": "boot", "pid_namespace": "pid:[17]", "pid1_comm": "systemd"}
        jobs = [{"arm": "v32", "case": name} for name in runner.original().CASES]
        prior = {"host_namespace": namespace, "attempt_count": 2, "schedule": jobs}
        write(protocol, prior); digest = runner.sha(protocol)
        reference = {"protocol": str(protocol), "plan_sha256": digest}
        write(root / "detached_launch_000.json", {"plan_sha256": digest, "process": {"pid": 10, "start_ticks": "11"}})
        for index, job in enumerate(jobs):
            write(root / "launch_records" / f"{index}.json", {"plan_sha256": digest, "job": job,
                "process": {"pid": 20 + index, "start_ticks": str(30 + index)}})
        write(root / "all_phase_completed.json", {"all_phase_attempts_completed": True, "attempt_count": 2})
        outcomes = {"v32/" + job["case"]: {"receipt": {"passed": False}, "receipt_sha256": str(i)}
            for i, job in enumerate(jobs)}
        legacy = SimpleNamespace(active_process=Mock(return_value=False))
        old = SimpleNamespace(assert_process_namespace=Mock(), legacy=lambda: legacy,
            verify=Mock(return_value=(prior, object())), completed=Mock(return_value=outcomes), CASES=runner.original().CASES)
        return protocol, digest, reference, {"host_namespace": namespace, "preceding_v32_series": reference}, old

    def test_current_process_blocks_even_with_terminal_receipts(self):
        with tempfile.TemporaryDirectory() as temp:
            path, digest, reference, plan, old = self.fixture(Path(temp))
            old.legacy().active_process.return_value = True
            with patch.object(runner, "V32_PROTOCOL", path), patch.object(runner, "V32_PLAN_SHA256", digest), \
                    patch.object(runner, "current_reference", return_value=reference), patch.object(runner, "original", return_value=old):
                self.assertFalse(runner.current_ready(plan))
                old.verify.assert_not_called(); old.completed.assert_not_called()

    def test_terminal_failure_counts_but_missing_receipt_or_identity_does_not(self):
        with tempfile.TemporaryDirectory() as temp:
            path, digest, reference, plan, old = self.fixture(Path(temp))
            with patch.object(runner, "V32_PROTOCOL", path), patch.object(runner, "V32_PLAN_SHA256", digest), \
                    patch.object(runner, "current_reference", return_value=reference), patch.object(runner, "original", return_value=old):
                self.assertTrue(runner.current_ready(plan))
                old.completed.return_value = dict(list(old.completed.return_value.items())[:1])
                with self.assertRaisesRegex(ValueError, "terminal receipts"):
                    runner.current_ready(plan)
                registry = path.parent / "launch_records/0.json"
                value = runner.read(registry); value["process"]["start_ticks"] = None
                registry.write_text(json.dumps(value))
                with self.assertRaisesRegex(ValueError, "PID/start-ticks"):
                    runner.current_ready(plan)

    def test_launch_refuses_before_retirement_without_probe_or_worker(self):
        module = runner.runtime()
        with tempfile.TemporaryDirectory() as temp:
            args = SimpleNamespace(protocol=Path(temp) / "plan.json", credentials_env_file=Path(temp) / "private")
            module.verify = Mock(return_value=({}, object()))
            module.assert_process_namespace = Mock()
            module.predecessor_ready = Mock(return_value=False)
            with patch.object(module.subprocess, "run") as probe, patch.object(module.subprocess, "Popen") as worker:
                with self.assertRaisesRegex(ValueError, "Historical processes"):
                    module.launch(args)
                probe.assert_not_called(); worker.assert_not_called()

    def test_combined_barrier_records_four_receipts_before_outer_read(self):
        module = runner.runtime()
        previous = {"v32/" + case: {"receipt_sha256": "old" + str(i)} for i, case in enumerate(module.CASES)}
        current = {"v32_rev1/" + case: {"receipt_sha256": "new" + str(i)} for i, case in enumerate(module.CASES)}
        module.predecessor_ready = Mock(return_value=True)
        module.partition_reference_ready = Mock(return_value=True)
        module.completed = Mock(return_value=current)
        old = SimpleNamespace(verify=lambda p: ({}, None), completed=lambda *a: previous)
        with tempfile.TemporaryDirectory() as temp, patch.object(runner, "original", return_value=old):
            path = Path(temp) / "plan.json"; path.write_text("{}")
            base = SimpleNamespace(write_new=write)
            self.assertEqual(module.require_combined_barrier(path, {}, base), current)
            receipt = runner.read(path.parent / "combined_outer_read_barrier.json")
            self.assertTrue(receipt["all_two_preceding_and_two_current_terminal"])
            self.assertEqual(len(receipt["preceding_receipt_sha256"]), 2)
            self.assertEqual(len(receipt["current_receipt_sha256"]), 2)
            self.assertFalse(receipt["outer_results_opened_before_this_marker"])
            with self.assertRaises(FileExistsError):
                module.require_combined_barrier(path, {}, base)

    def test_new_evaluation_cannot_read_historical_outer_before_barrier(self):
        module = runner.runtime()
        module.verify = Mock(return_value=({}, object()))
        module.require_combined_barrier = Mock(side_effect=ValueError("waiting for four"))
        module.load_control_comparison = Mock()
        with self.assertRaisesRegex(ValueError, "waiting for four"):
            module.evaluate(SimpleNamespace(protocol=Path("unread.json")))
        module.load_control_comparison.assert_not_called()

    def test_selection_uses_new_arm_and_never_trades_away_an_original_task(self):
        module = runner.runtime()
        rows = [{"case": case, "metric": metric, "arms": {arm: {"metrics_status": "qualified_live_llm",
            "outer_metrics": {metric: value if arm == "v32_rev1" else baseline}}
            for arm in module.COMPARISON_ARMS}}
            for case, metric, value, baseline in ((module.CASES[0], "rmse", 40., 41.),
                (module.CASES[1], "macro_f1", .66, .66))]
        self.assertEqual(module.selection(rows)["recommended_arm"], "v32_rev1")
        rows[1]["arms"]["v32_rev1"]["outer_metrics"]["macro_f1"] = .659
        self.assertEqual(module.selection(rows)["recommended_arm"], "v28")
        self.assertFalse(module.selection(rows)["four_task_global_claim"])

    def test_auditor_only_rebinds_archive_identity_and_keeps_proof_code(self):
        private = audit._reader(runner.CANDIDATE_SHA)
        previous = audit.loader._private(audit.Path(audit.__file__).with_name("audit_v32_tools.py"),
            audit.V32_AUDITOR_SHA256, "_test_unchanged_v32_audit",
            import_overrides={"audit_v30_tools": audit.loader})
        self.assertNotEqual(previous.V32_ARCHIVE_SHA256, private.V32_ARCHIVE_SHA256)
        for name in ("_normalization_match", "audit_family_transfers", "audit_run", "audit_ensembles", "supplement_research_audit"):
            self.assertEqual(getattr(previous, name).__code__.co_code, getattr(private, name).__code__.co_code)
        with self.assertRaises(ValueError):
            audit._reader(previous.V32_ARCHIVE_SHA256)
        with patch.object(audit, "V32_AUDITOR_SHA256", "0" * 64):
            with self.assertRaisesRegex(ValueError, "source_changed"):
                audit._reader(runner.CANDIDATE_SHA)


if __name__ == "__main__":
    unittest.main()
