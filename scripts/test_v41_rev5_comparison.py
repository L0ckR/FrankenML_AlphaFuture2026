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
import zipfile
from unittest.mock import Mock, patch

import run_v41_rev5_comparison as runner
import probe_v41_rev5_provider as probe_helper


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
        value = ({"v33": 40., "v41": .29}[job["arm"]] if metric == "rmse"
                 else {"v33": .65, "v41": .69}[job["arm"]])
        result.append({**job, "metrics": {metric: value}, "metrics_status": "qualified_live_llm"})
    return result


class V41ComparisonTests(unittest.TestCase):

    def extension_fixture(self, root):
        start=runner.timestamp('2026-10-25T00:00:00+00:00')
        budget={'machine_started_utc':'2026-10-24T14:49:15.232960+00:00',
            'deadline_utc':'2026-10-25T02:49:15.232960+00:00'}
        value={'schema':'v41_rev5_user_extension_v1','authorization_origin':'latest_direct_user_message',
            'user_explicitly_authorized':True,'user_quote':'Explicit synthetic authorization fixture',
            'candidate_sha256':runner.CANDIDATE_SHA256,'protocol_output_directory':str(runner.PROTOCOL_OUTPUT.resolve()),
            'original_machine_started_utc':budget['machine_started_utc'],'original_deadline_utc':budget['deadline_utc'],
            'wave_count':1,'attempt_count':2,'attempt_seconds':10800,'audit_seconds':300,'setup_seconds':300,
            'no_retry':True,'no_resume':True,'created_utc':datetime.fromtimestamp(start-1,timezone.utc).isoformat(),
            'extension_started_utc':datetime.fromtimestamp(start,timezone.utc).isoformat(),
            'extension_deadline_utc':datetime.fromtimestamp(start+11400,timezone.utc).isoformat(),
            'original_elapsed_seconds_at_extension':start-runner.timestamp(budget['machine_started_utc'])}
        return root/'authorization.json',value,budget,start

    def test_explicit_extension_retains_old_clock_and_one_full_wave(self):
        with tempfile.TemporaryDirectory() as temporary:
            path,value,budget,start=self.extension_fixture(Path(temporary));save(path,value)
            with patch.object(runner,'USER_EXTENSION_PATH',path),patch.object(runner.time,'time',return_value=start+1):
                result=runner.validate_user_extension(path,{'sha256':runner.CANDIDATE_SHA256},budget)
            self.assertEqual(result['original_deadline_utc'],budget['deadline_utc'])
            self.assertGreater(result['original_elapsed_seconds_at_extension'],30000)
            plan={'machine_budget':budget,'user_extension':result}
            self.assertEqual(runner.effective_deadline(plan),value['extension_deadline_utc'])
            self.assertTrue(runner.can_dispatch(runner.effective_deadline(plan),now=start+300))
            self.assertFalse(runner.can_dispatch(runner.effective_deadline(plan),now=start+300.001))
            self.assertEqual(runner.effective_deadline({'machine_budget':budget}),budget['deadline_utc'])
            save(path,{**value,'setup_seconds':0})
            with self.assertRaisesRegex(ValueError,'Sealed file changed'):runner.check_file(result['record'])

    def test_extension_rejects_missing_authority_reset_wrong_archive_extra_wave_and_setup(self):
        changes=[('authorization_origin','inferred'),('user_explicitly_authorized',False),('user_quote',''),
            ('candidate_sha256','other'),('wave_count',2),('attempt_count',4),('attempt_seconds',10799),
            ('audit_seconds',0),('setup_seconds',301),('no_retry',False),('no_resume',False),
            ('original_deadline_utc','2026-10-26T02:49:15+00:00'),('original_elapsed_seconds_at_extension',0),
            ('extension_deadline_utc','2026-10-25T05:00:00+00:00'),
            ('protocol_output_directory','/tmp/other-wave'),('created_utc','2026-10-26T00:00:00+00:00')]
        for key,replacement in changes:
            with self.subTest(key=key),tempfile.TemporaryDirectory() as temporary:
                path,value,budget,start=self.extension_fixture(Path(temporary));value[key]=replacement;save(path,value)
                with patch.object(runner,'USER_EXTENSION_PATH',path),patch.object(runner.time,'time',return_value=start+1):
                    with self.assertRaises(ValueError):runner.validate_user_extension(path,{'sha256':runner.CANDIDATE_SHA256},budget)

    def test_extension_record_cannot_be_reused_from_another_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            path,value,budget,start=self.extension_fixture(Path(temporary));save(path,value)
            with patch.object(runner,'USER_EXTENSION_PATH',path.with_name('declared.json')):
                with self.assertRaisesRegex(ValueError,'declared human authorization'):
                    runner.validate_user_extension(path,{'sha256':runner.CANDIDATE_SHA256},budget)

    def test_launch_entry_and_postprobe_budget_keep_full_attempt_and_existing_audit_grace(self):
        self.assertEqual(runner.OUTER_WALL_SECONDS,10800)
        self.assertEqual(runner.AUDIT_GRACE_SECONDS,300)
        self.assertEqual(runner.design()['launch_entry_reserve_seconds'],300)
        epoch=1800000000.;deadline=datetime.fromtimestamp(epoch+11100,timezone.utc).isoformat()
        self.assertTrue(runner.can_dispatch(deadline,now=epoch))
        self.assertFalse(runner.can_dispatch(deadline,now=epoch+.001))
        for initial_remaining in (11099,11200):
            with tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);protocol=root/'comparison_plan.json';save(protocol,{'scope':'synthetic'})
                current=[epoch]
                plan={'provider':{},'machine_budget':{'deadline_utc':datetime.fromtimestamp(epoch+initial_remaining,timezone.utc).isoformat()}}
                legacy=SimpleNamespace(credential_environment=Mock(return_value={}),public_provider_identity=Mock(return_value={}),resource_preflight=Mock())
                old=SimpleNamespace(legacy=lambda:legacy)
                base=SimpleNamespace(legacy=SimpleNamespace(redactor=lambda _:lambda value:value),safe_error=str)
                args=SimpleNamespace(protocol=protocol,credentials_env_file=root/'unused_credentials')
                def probe(*a,**kw):current[0]+=150;return SimpleNamespace(returncode=0)
                with patch.object(runner,'verify',return_value=(plan,old,base)),patch.object(runner,'ready',return_value=True),\
                     patch.object(runner,'require_monitor',return_value={}),patch.object(runner.time,'time',side_effect=lambda:current[0]),\
                     patch.object(runner,'validate_probe',return_value={'passed':True}),patch.object(runner.subprocess,'run',side_effect=probe) as called,\
                     patch.object(runner.subprocess,'Popen') as popen:
                    with self.assertRaises((ValueError,RuntimeError)):runner.launch(args)
                    popen.assert_not_called()
                    self.assertEqual(called.call_count,int(initial_remaining==11200))
                self.assertFalse((root/'launch_started.json').exists())
                self.assertFalse((root/'detached_launch_000.json').exists())

    def test_dispatch_rechecks_budget_after_batch_admission_before_each_job(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);plan={'schedule':runner.schedule(),'machine_budget':{'deadline_utc':'unused'}}
            with patch.object(runner,'can_dispatch',side_effect=[True,False]),patch.object(runner,'skipped') as skipped,\
                 patch.object(runner,'wait_batch',return_value=0),patch.object(runner.subprocess,'Popen') as popen:
                runner.dispatch_batches(root,plan,root/'protocol.json','digest',None,None,[],time.monotonic()+20000)
                popen.assert_not_called();self.assertEqual(skipped.call_count,2)
                self.assertTrue(all(x.args[-1]=='not_started_machine_budget' for x in skipped.call_args_list))


    def test_monitor_requires_live_source_bound_recent_arm_before_dispatch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)/'comparison';root.mkdir();output=root.parent/'live_tracing';output.mkdir()
            protocol=root/'comparison_plan.json';save(protocol,{'test':'monitor'})
            sources={str((runner.HERE/name).resolve()):runner.sha(runner.HERE/name) for name in (
                'watch_v41_rev5_trace.py','v41_rev5_monitor_safety.py','observe_v41_rev5_early_chain.py','export_frankenml_trace_v41_rev5.py')}
            identity={'pid':333,'start_ticks':'123','boot_id':'boot','namespace':'ns'}
            plan={'host_namespace':{'boot_id':'boot','pid_namespace':'ns'},'dependency_sha256':sources}
            registration={'protocol_sha256':runner.sha(protocol),'process':identity,'source_sha256':sources,
                'fail_stop_enabled':True,'poll_seconds':2.}
            armed={'protocol_sha256':runner.sha(protocol),'armed':True,'epoch':time.time()}
            save(output/'registration.json',registration);save(output/'armed.json',armed)
            safety=SimpleNamespace(process=lambda _:dict(identity,state='S'),same_identity=lambda a,b:all(a.get(k)==v for k,v in b.items()))
            with patch.object(runner,'load_module',return_value=safety):
                runner.require_monitor(protocol,plan)
                for mutation in ('stale','unarmed','wrong_source','changed_pid','stopped'):
                    reg=copy.deepcopy(registration);arm=dict(armed)
                    if mutation=='stale':arm['epoch']=time.time()-11
                    if mutation=='unarmed':arm['armed']=False
                    if mutation=='wrong_source':reg['source_sha256'][next(iter(sources))]='0'*64
                    if mutation=='changed_pid':reg['process']['start_ticks']='999'
                    if mutation=='stopped':save(output/'fail_stop_intent.json',{'failed':True})
                    save(output/'registration.json',reg);save(output/'armed.json',arm)
                    with self.assertRaises(ValueError):runner.require_monitor(protocol,plan)
                    (output/'fail_stop_intent.json').unlink(missing_ok=True)

    def test_real_inherited_environment_receives_each_seed_without_credentials(self):
        old = runner.load_module("_v41_test_old", runner.HERE / "run_v29_comparison.py")
        provider = {"provider_headers": "{}", "model":"mimo-v2.6-flash",
            "base_url_sha256":hashlib.sha256(b"https://opencode.ai/inference/go/openai/v1").hexdigest()}
        for job in runner.schedule():
            env = runner.environment({"provider": provider}, Path("/tmp/unused_v41_constructor"), job, old, constructor=True)
            self.assertEqual(env["FRANKEN_SEED"], str(job["seed"]))
            self.assertEqual(env["PYTHONHASHSEED"], str(job["seed"]))
            self.assertEqual(env["FRANKEN_SECONDS"], "10620")
            self.assertEqual(env["FRANKEN_MEMORY_MB"], "24576")
            self.assertEqual(env["FRANKEN_LLM_EXECUTION"], "sync")
            self.assertEqual(env["FRANKEN_LLM_WIRE_POLICY"], "fast_json")
            self.assertEqual(env["FRANKEN_LLM_THINKING"], "default")
            self.assertNotIn("OPENAI_API_KEY", env)
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
            exact=probe_helper.exact_provider(runner.ROOT/'submissions/frankenml_solution_v41_rev10_cleaning_wire_candidate_flat.zip')
            self.assertEqual(exact.resolve_wire_policy(env['OPENAI_BASE_URL'],env['OPENAI_MODEL'],env['FRANKEN_LLM_WIRE_POLICY']),'fast_json')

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
            config = {"seconds": 10620, "threads": 8, "memory_mb": 24576, "seed": job["seed"],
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
        previous = {key: save(root / 'previous' / key / 'constructor.json', runner.read(record['path']))
                    for key, record in contracts.items()}
        patched = patch.object(runner, "revision_predecessor_plan", return_value={"contracts": previous})
        patched.start(); self.addCleanup(patched.stop)
        return archives, cases, contracts

    def test_constructor_contracts_seed_is_real_not_just_job_label(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); archives, cases, contracts = self.constructor_fixture(root)
            runner.validate_contracts(root / "contracts.json", archives, cases)
            job = runner.schedule()[-1]; key = runner.job_id(job)
            report = runner.read(contracts[key]["path"])
            report["effective_config"]["seed"] = runner.SEEDS[0] + 1
            contracts[key] = save(contracts[key]["path"], report)
            save(root / "contracts.json", contracts)
            with self.assertRaisesRegex(ValueError, "effective configuration"):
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
            text = "QUALIFIER_API_VERSION=1\nFULL_RUN_QUALIFIER=True\nARCHIVE_SHA256={'v41':'v41'}\n"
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





    def test_historical_snapshot_verify_never_decodes_external_results_again(self):
        root = Path("/tmp/v41_synthetic_historical")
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


    def test_dependencies_require_own_tests_and_refuse_pin_replacement(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "qualifier.py"; path.write_text("# fixture\n")
            qualifier = {**runner.file_record(path), "dependency_sha256": {}}
            dependencies = runner.dependencies({"dependency_sha256": {}}, qualifier)
            for name in ("run_v41_rev5_comparison.py", "test_v41_rev5_comparison.py", "prepare_v26_constructor.py", "probe_v41_rev5_provider.py"):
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
        save(root / "all_phase_completed.json", {"plan_sha256": digest, "attempt_count": 2, "all_phase_attempts_completed": True})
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
            self.assertEqual(len(runner.completed(protocol, plan, old, base)), 2)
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
            self.assertEqual(len(runner.completed(protocol,plan,old,base)),2)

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
                runner.evaluate(SimpleNamespace(protocol=Path("/tmp/no_such_v41_plan")))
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
            self.assertEqual(len(receipts), 2)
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
            plan = {"archives": {"v41": {"sha256": "candidate", "path": "unused.zip",
                "source_files": {"frankenml_providers.py": "provider"}}}}
            old = SimpleNamespace(assert_process_namespace=Mock())
            module = SimpleNamespace(probe=Mock(return_value=1), CANDIDATE_SHA="candidate", PROVIDER_SOURCE_SHA="provider")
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
                "archives": {"v41": {"sha256": "candidate", "source_files": {"frankenml_providers.py": "provider", "frankenml_llm.py": "decoder"}}}}
            value = {**{k:v for k,v in plan["provider"].items() if k != "provider_headers"}, "candidate_sha256": "candidate", "provider_source_sha256": "provider",
                "probe_source_sha256": runner.PROBE_SHA, "credential_envmap_sha256": runner.sha(credentials),
                "passed": True, "response_model": "mimo-v2.6-flash", "attempts": 1,
                "benchmark_rows_sent": False, "credentials_saved": False, "headers_saved": False,
                "provider_headers_sha256": hashlib.sha256(b"{}").hexdigest(),
                "native_wire_sha256": probe_helper.canonical_sha(probe_helper.NATIVE_BODY),
                "stop_reason": "stop", "decoder_source_sha256": "decoder",
                "response_decoder": "frankenml_llm._extract_json", **runner.WIRE_POLICY,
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
                 patch.object(runner, "require_monitor", return_value={}), \
                 patch.object(runner.subprocess, "run") as run, patch.object(runner.subprocess, "Popen") as popen:
                with self.assertRaisesRegex(ValueError, "already attempted"):
                    runner.launch(args)
            run.assert_not_called(); popen.assert_not_called(); legacy.resource_preflight.assert_not_called()








    def test_only_candidate_and_original_two_tasks_once(self):
        jobs=runner.schedule()
        self.assertEqual(len(jobs),2)
        self.assertEqual({j['arm'] for j in jobs},{'v41'})
        self.assertEqual({j['case'] for j in jobs},set(runner.CASES))
        self.assertFalse(set(jobs[0]['cpus']) & set(jobs[1]['cpus']))
        self.assertEqual(runner.SETTINGS['seconds'],10620)
        self.assertEqual(runner.OUTER_WALL_SECONDS,10800)
        self.assertEqual(runner.design()['outer_read_barrier'],2)
        self.assertFalse(runner.can_dispatch('2026-10-25T02:49:15+00:00',now=runner.timestamp('2026-10-24T23:45:00+00:00')))

    def test_release_is_one_version_on_both_tasks_and_qualified(self):
        values=rows()
        historical={'metrics':{runner.CASES[0]:{'metric':'rmse','value':40.,'metrics_status':'qualified_live_llm'},runner.CASES[1]:{'metric':'macro_f1','value':.66,'metrics_status':'qualified_live_llm'}}}
        self.assertEqual(runner.promotion(values,historical)['selected_submission_arm'],'v41')
        self.assertTrue(runner.promotion(values,historical)['both_targets_reached'])
        values[0]['metrics_status']='diagnostic_unqualified'
        self.assertEqual(runner.promotion(values,historical)['selected_submission_arm'],'v28')
        values[0]['metrics_status']='qualified_live_llm'; values[0]['metrics']['rmse']=41.
        self.assertEqual(runner.promotion(values,historical)['selected_submission_arm'],'v28')
        historical['metrics'][runner.CASES[1]]['metrics_status']='diagnostic_unqualified'
        with self.assertRaisesRegex(ValueError,'Unqualified historical'):
            runner.promotion(values,historical)

    def test_failed_cancelled_receipts_are_preserved_and_deadline_not_reset(self):
        root=runner.CANCELLED_PLAN.parent
        cancellation=runner.read(runner.CANCELLATION)
        self.assertEqual(cancellation['status'],'cancelled_by_explicit_user_request')
        self.assertTrue(runner.read(runner.CANCELLATION_RETIRED)['process_tree_retired'])
        for path,digest in cancellation['preserved_terminal_receipt_hashes'].items():
            self.assertEqual(runner.sha(root/path),digest)
        anchor=runner.read(runner.MANUAL_CLOCK_ANCHOR_PATH)
        self.assertEqual(anchor['machine_started_utc'],'2026-10-24T14:49:15.232960+00:00')
        self.assertEqual(anchor['deadline_utc'],'2026-10-25T02:49:15.232960+00:00')

    def test_raw_rmse_point_three_target_is_not_silently_rescaled(self):
        values = rows()
        historical = {'metrics': {
            runner.CASES[0]: {'metric': 'rmse', 'value': 40., 'metrics_status': 'qualified_live_llm'},
            runner.CASES[1]: {'metric': 'macro_f1', 'value': .66, 'metrics_status': 'qualified_live_llm'}}}
        self.assertEqual(runner.PROMOTION['target_rmse_raw'], .30)
        for value, expected in ((.29, True), (.30, True), (.300001, False), (29., False), (30., False)):
            with self.subTest(raw_rmse=value):
                values[0]['metrics']['rmse'] = value
                decision = runner.promotion(values, historical)
                self.assertEqual(decision['both_targets_reached'], expected)
                self.assertEqual(decision['tasks'][runner.CASES[0]]['value'], value)
                # Historical release safety and the new numerical target are distinct decisions.
                self.assertEqual(decision['selected_submission_arm'], 'v41')
        values[0]['metrics']['rmse'] = .29
        values[1]['metrics']['macro_f1'] = .679999
        self.assertFalse(runner.promotion(values, historical)['both_targets_reached'])

    def test_component_publication_check_is_mandatory_not_an_optional_addendum(self):
        job = runner.schedule()[0]
        key = runner.job_id(job)
        plan = {'qualifier': {'path': 'unused'}, 'archives': {'v41': {'sha256': 'archive'}},
                'contracts': {key: {'sha256': 'constructor'}}}
        result = {'full_run_qualification_performed': True,
            'binding': {'attempt_id': key, 'seed': job['seed'], 'archive_sha256': 'archive',
                        'constructor_sha256': 'constructor'},
            'checks': dict.fromkeys(runner.QUALIFIER_CHECKS, True),
            'actual_llm_treatment': {'passed': True}, 'diagnostic_scoring_allowed': True}
        self.assertIn('component_publication_integrity', result['checks'])
        del result['checks']['component_publication_integrity']
        with patch.object(runner, 'load_module', return_value=SimpleNamespace(audit_attempt=lambda *a, **k: result)):
            with self.assertRaisesRegex(ValueError, 'Incomplete/nonboolean full audit checks'):
                runner.audit_attempt(Path('/tmp/unused'), job, plan, None, 'protocol')

    def current_validation_fixture(self, root):
        previous=runner.immediate_predecessor_plan();old_archive=previous['archives']['v41']
        archive_path=runner.ROOT/'submissions/frankenml_solution_v41_rev10_cleaning_wire_candidate_flat.zip'
        with zipfile.ZipFile(archive_path) as z:
            sources={n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}
        archive={'sha256':runner.CANDIDATE_SHA256,'source_files':sources}
        raw=save(root/'raw.json',{'metadata_only':'synthetic'})
        names=('regression_temporal_01','regression_temporal_02','regression_primary','regression_full_refit')
        actual={'schema':'v41_rev10_cleaning_execution_validation_v1','status':'PASS','candidate_sha256':archive['sha256'],
            'source_sha256':sources,'temporal_windows':2,'primary_cases':1,'full_refits':1,'api_calls':0,
            'physical_base_fits':4,'canonical_recipe_identity_equal':True,
            'external_data_read':False,'evidence_files':[raw],'cases':[{'name':n,'status':'PASS',
                'fit_completed':True,'reload_prediction_equal':True,'finite_predictions':True,'full_refit_complete':True} for n in names]}
        base=runner.ROOT/'versions/v41_rev10_cleaning_wire/validation'
        def fixture(filename):
            data=runner.read(base/filename);data['evidence_files']=[raw];return data
        values={
            'fresh_execution_contract':actual,
            'execution_equivalence':{'schema':'v41_rev10_execution_equivalence_v1','status':'PASS',
                'candidate_sha256':archive['sha256'],'source_sha256':sources,
                'source_actual_archive':{k:old_archive[k] for k in ('path','sha256')},
                'source_actual_source_sha256':old_archive['source_files'],'identical_execution_modules':56,
                'changed_files':['frankenml_llm.py'],'execution_equivalent':True,
                'quality_equivalent':False,'live_behavior_equivalent':False,'evidence_files':[raw]},
            'parser_contract':fixture('source_contract_002.json'),
            'cleaning_wire_replay':fixture('captured_cleaning_replay_001/summary.json'),
            'cleaning_observer_contract':fixture('cleaning_wire_auditor_validation_002.json'),
            'independent_auditor_review':fixture('independent_auditor_review_001/summary.json'),
            'canonical_observer_contract':{'schema':'v41_rev10_canonical_observer_contract_v1','status':'PASS',
                'candidate_sha256':archive['sha256'],'qualifier_sha256':runner.sha(runner.HERE/'audit_v41_rev10_tools.py'),
                'canonical_tests_passed':31,'cleaning_tests_passed':14,'captured_classification_chain_issues':[],
                'captured_regression_chain_issues':[],'api_calls':0,'fits':0,'external_data_read':False,'evidence_files':[raw]},
            'independent_review':{'status':'PASS_REVIEW','candidate_sha256':archive['sha256'],
                'source_sha256':{str(Path(__file__).resolve()):runner.sha(__file__)},'evidence_files':[raw]}}
        refs={key:save(root/(key+'.json'),v) for key,v in values.items()}
        refs['fresh_execution_retirement']=save(root/'retirement.json',{'candidate_sha256':archive['sha256'],
            'summary_sha256':refs['fresh_execution_contract']['sha256'],
            'no_owned_validation_workers_remaining':True,'remaining':[]})
        record={'schema':'v41_rev5_prelaunch_stage_validation_v1','candidate_sha256':archive['sha256'],
            'source_sha256':sources,'quality_claim':False,'new_live_provider_calls':0,
            'historical_preparation_live_calls':48,'new_physical_base_fits':4,'new_full_refit_workers':1,
            'new_classification_fits':0,
            'checks':dict.fromkeys(('historical_validation_preserved','execution_equivalence','fresh_execution_contract',
                'parser_contract','cleaning_wire_replay','cleaning_observer_contract','canonical_observer_contract',
                'independent_auditor_review','independent_review','runner_contract'),True),
            'historical_validation':runner.file_record(runner.HISTORICAL_VALIDATION_PATH),**refs}
        record['evidence_files']=[raw,record['historical_validation'],*refs.values()]
        path=root/'prelaunch.json';save(path,record)
        return path,record,archive

    def rewrite_bound(self, record, key, mutation):
        old=record[key];obj=runner.read(old['path']);mutation(obj)
        new=save(old['path'],obj);record[key]=new
        record['evidence_files']=[new if r==old else r for r in record['evidence_files']]

    def test_current_validation_preserves_full_historical_gate_and_separate_fresh_scope(self):
        with tempfile.TemporaryDirectory() as temporary:
            path,record,archive=self.current_validation_fixture(Path(temporary));historical=Mock()
            with patch.object(runner,'load_module',return_value=SimpleNamespace(validation_record=historical)):
                self.assertEqual(runner.validation_record(path,archive),runner.file_record(path))
            historical.assert_called_once_with(runner.HISTORICAL_VALIDATION_PATH,runner.immediate_predecessor_plan()['archives']['v41'])
            with patch.object(runner,'load_module',return_value=SimpleNamespace(validation_record=Mock(side_effect=ValueError('old proof changed')))):
                with self.assertRaisesRegex(ValueError,'old proof changed'):runner.validation_record(path,archive)

    def test_current_validation_requires_every_actual_record(self):
        keys=('execution_equivalence','fresh_execution_contract','fresh_execution_retirement','parser_contract',
            'cleaning_wire_replay','cleaning_observer_contract','independent_auditor_review','canonical_observer_contract','independent_review','historical_validation')
        for key in keys:
            with self.subTest(key=key),tempfile.TemporaryDirectory() as temporary:
                path,record,archive=self.current_validation_fixture(Path(temporary));record.pop(key);save(path,record)
                with patch.object(runner,'load_module',return_value=SimpleNamespace(validation_record=Mock())):
                    with self.assertRaises(ValueError):runner.validation_record(path,archive)

    def test_fresh_case_windows_refits_reload_and_source_cannot_be_skipped(self):
        mutations=[lambda v:v['cases'].pop(0),lambda v:v['cases'][0].update(reload_prediction_equal=False),
            lambda v:v['cases'][3].update(full_refit_complete=False),lambda v:v.update(source_sha256={}),
            lambda v:v.update(candidate_sha256='old'),lambda v:v.update(full_refits=0),lambda v:v.update(api_calls=1)]
        for mutate in mutations:
            with tempfile.TemporaryDirectory() as temporary:
                path,record,archive=self.current_validation_fixture(Path(temporary));self.rewrite_bound(record,'fresh_execution_contract',mutate);save(path,record)
                with patch.object(runner,'load_module',return_value=SimpleNamespace(validation_record=Mock())):
                    with self.assertRaises(ValueError):runner.validation_record(path,archive)

    def test_equivalence_must_not_claim_live_quality_equivalence_or_mask_execution_changes(self):
        for key,replacement in (('quality_equivalent',True),('live_behavior_equivalent',True),
                ('execution_equivalent',False),('identical_execution_modules',55),('changed_files',['frankenml_engine.py']),
                ('source_actual_source_sha256',{})):
            with self.subTest(key=key),tempfile.TemporaryDirectory() as temporary:
                path,record,archive=self.current_validation_fixture(Path(temporary));self.rewrite_bound(record,'execution_equivalence',lambda v:v.update({key:replacement}));save(path,record)
                with patch.object(runner,'load_module',return_value=SimpleNamespace(validation_record=Mock())):
                    with self.assertRaises(ValueError):runner.validation_record(path,archive)

    def test_observer_failure_live_schema_failure_and_unretired_validation_block(self):
        mutations=[('canonical_observer_contract',lambda v:v.update(captured_classification_chain_issues=['failure'])),
            ('canonical_observer_contract',lambda v:v.update(qualifier_sha256='wrong')),
            ('cleaning_wire_replay',lambda v:v.update(production_rejected=1)),
            ('fresh_execution_retirement',lambda v:v.update(remaining=[{'pid':1}])),
            ('parser_contract',lambda v:v['checks'].update(explicit_duplicates_rejected_even_equal=False)),
            ('cleaning_observer_contract',lambda v:v.update(source_repair_split_ancestry_guards_waived=True)),
            ('independent_auditor_review',lambda v:v.update(remaining_findings=['failure']))]
        for key,mutate in mutations:
            with self.subTest(key=key),tempfile.TemporaryDirectory() as temporary:
                path,record,archive=self.current_validation_fixture(Path(temporary));self.rewrite_bound(record,key,mutate);save(path,record)
                with patch.object(runner,'load_module',return_value=SimpleNamespace(validation_record=Mock())):
                    with self.assertRaises(ValueError):runner.validation_record(path,archive)

    def test_latest_rev3_retirement_watch_identity_and_full_host_cannot_be_waived(self):
        path,value,old=self.readiness_fixture();original_read=runner.read
        gone=original_read(runner.RECENT_STOP_ROOT/'fail_stop_retired.json')
        watcher=original_read(runner.RECENT_INDEPENDENT_RETIREMENT)['watcher_identity']
        for full in (gone['owned_processes'][-1],watcher):
            identity={k:full[k] for k in ('pid','start_ticks')}
            changed=copy.deepcopy(value);changed['registered_processes'].remove(identity)
            with patch.object(runner,'read',side_effect=lambda p:changed if Path(p)==path else original_read(p)):
                with self.assertRaises(ValueError):runner.machine_budget(path,old)
        identity={k:watcher[k] for k in ('pid','start_ticks')}
        old.legacy=lambda:SimpleNamespace(process_identity=lambda pid:identity if pid==identity['pid'] else None)
        with self.assertRaisesRegex(ValueError,'remains active'):runner.recent_cancelled_series_evidence(old)

    def test_latest_rev4_retirement_owned_and_watcher_are_mandatory(self):
        path,value,old=self.readiness_fixture();original_read=runner.read
        gone=original_read(runner.IMMEDIATE_STOP_ROOT/'fail_stop_retired.json')
        watcher=original_read(runner.IMMEDIATE_STOP_ROOT/'registration.json')['process']
        for full in (gone['owned_processes'][-1],watcher):
            identity={k:full[k] for k in ('pid','start_ticks')}
            changed=copy.deepcopy(value);changed['registered_processes'].remove(identity)
            with patch.object(runner,'read',side_effect=lambda p:changed if Path(p)==path else original_read(p)):
                with self.assertRaises(ValueError):runner.machine_budget(path,old)
        identity={k:watcher[k] for k in ('pid','start_ticks')}
        old.legacy=lambda:SimpleNamespace(process_identity=lambda pid:identity if pid==identity['pid'] else None)
        with self.assertRaisesRegex(ValueError,'remains active'):runner.immediate_cancelled_series_evidence(old)

    def test_rev4_retirement_proof_requires_full_coverage_and_current_host(self):
        _,_,old=self.readiness_fixture();original_read=runner.read
        original=original_read(runner.IMMEDIATE_INDEPENDENT_RETIREMENT)
        changes=[lambda x:x['retired_host_identities'].pop(),
            lambda x:x['retired_host_identities'][0].update(namespace='pid:[999]'),
            lambda x:x.update(all_owned_and_watcher_retired_at_observation=False),
            lambda x:x['fail_stop_retired'].update(sha256='wrong')]
        for mutation in changes:
            changed=copy.deepcopy(original);mutation(changed)
            with patch.object(runner,'read',side_effect=lambda p:changed if Path(p)==runner.IMMEDIATE_INDEPENDENT_RETIREMENT else original_read(p)):
                with self.assertRaises(ValueError):runner.immediate_cancelled_series_evidence(old)

    def test_no_new_api_or_classification_fit_claims_for_cleaning_validation(self):
        for field,val in (('new_live_provider_calls',1),('new_classification_fits',1),
                ('historical_preparation_live_calls',47),('new_full_refit_workers',2)):
            with self.subTest(field=field),tempfile.TemporaryDirectory() as temporary:
                path,record,archive=self.current_validation_fixture(Path(temporary));record[field]=val;save(path,record)
                with patch.object(runner,'load_module',return_value=SimpleNamespace(validation_record=Mock())):
                    with self.assertRaises(ValueError):runner.validation_record(path,archive)

    def test_functional_cleaning_validation_does_not_promote_negative_quality(self):
        with tempfile.TemporaryDirectory() as temporary:
            path,record,archive=self.current_validation_fixture(Path(temporary))
            self.rewrite_bound(record,'fresh_execution_contract',lambda v:v.update(
                quality_diagnostics={'all_window_nonworse_predicate':False}))
            self.rewrite_bound(record,'fresh_execution_retirement',lambda v:v.update(
                summary_sha256=record['fresh_execution_contract']['sha256']))
            save(path,record)
            with patch.object(runner,'load_module',return_value=SimpleNamespace(validation_record=Mock())):
                self.assertEqual(runner.validation_record(path,archive),runner.file_record(path))
            self.assertTrue(runner.PROMOTION['historical_nonworse_each_task'])

    def readiness_fixture(self):
        temporary = tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / 'machine_readiness.json'
        value = copy.deepcopy(runner.immediate_predecessor_plan()['machine_budget'])
        old = SimpleNamespace(namespace_identity=lambda: value['host_namespace'],
            legacy=lambda: SimpleNamespace(process_identity=lambda pid: None))
        _, processes, records = runner.immediate_cancelled_series_evidence(old)
        value['registered_processes'] = processes
        pins = {r['path']: r for r in value['prerequisite_files']}
        pins.update({r['path']: r for r in records}); value['prerequisite_files'] = list(pins.values())
        save(path, value)
        return path, value, old

    def test_v35_and_earlier_processes_remain_in_sealed_retirement_barrier(self):
        path, value, old = self.readiness_fixture()
        original_read = runner.read
        opened = []
        def metadata_only(path):
            path = Path(path)
            self.assertNotEqual(path.name, 'comparison.json')
            self.assertNotEqual(path.suffix, '.npz')
            self.assertNotEqual(path.suffix, '.csv')
            opened.append(path)
            return original_read(path)
        with patch.object(runner, 'read', side_effect=metadata_only):
            actual = runner.machine_budget(path, old)
        inherited = original_read(runner.SUPERSEDED_PLAN)['machine_budget']['registered_processes']
        stopped = original_read(runner.SUPERSEDED_CANCELLATION)['owned_processes']
        self.assertTrue(all(item in actual['registered_processes'] for item in inherited + stopped))
        self.assertIn(runner.SUPERSEDED_PLAN, opened)
        self.assertIn(runner.CANCELLED_PLAN.parent / 'observer_user_cancellation_20261024.json', opened)
        self.assertEqual(actual['machine_started_utc'], '2026-10-24T14:49:15.232960+00:00')
        self.assertEqual(actual['deadline_utc'], '2026-10-25T02:49:15.232960+00:00')

    def test_rev1_preserves_model_arm_and_declares_pipeline_revision(self):
        self.assertEqual(runner.ARMS,('v41',))
        self.assertEqual(runner.design()['orchestration_revision'],'v41_rev5')
        self.assertEqual(runner.design()['model_revision'],'v41_rev10')

    def test_stopped_v41_owned_identities_and_watcher_are_mandatory(self):
        path,value,old=self.readiness_fixture();original_read=runner.read
        gone=original_read(runner.OBSERVED_STOP_ROOT/'fail_stop_retired.json')
        watcher=original_read(runner.OBSERVED_STOP_ROOT/'watcher_retired.json')['expected']
        for full in (gone['owned_processes'][-1],watcher):
            identity={k:full[k] for k in ('pid','start_ticks')};changed=copy.deepcopy(value)
            changed['registered_processes'].remove(identity)
            with patch.object(runner,'read',side_effect=lambda p:changed if Path(p)==path else original_read(p)):
                with self.assertRaises(ValueError):runner.machine_budget(path,old)
        identity={k:watcher[k] for k in ('pid','start_ticks')}
        old.legacy=lambda:SimpleNamespace(process_identity=lambda pid:identity if pid==identity['pid'] else None)
        with self.assertRaisesRegex(ValueError,'V41 owned process remains active'):
            runner.observed_cancelled_series_evidence(old)

    def test_stopped_v41_full_host_identity_and_retirement_cannot_be_relaxed(self):
        path,value,old=self.readiness_fixture();original_read=runner.read
        target=runner.OBSERVED_STOP_ROOT/'fail_stop_retired.json';gone=original_read(target)
        for kind in ('host','remaining','frozen'):
            changed=copy.deepcopy(gone)
            if kind=='host':changed['owned_processes'][-1]['namespace']='other'
            elif kind=='remaining':changed['remaining']=[changed['owned_processes'][0]]
            else:changed['ownership_frozen']=False
            with patch.object(runner,'read',side_effect=lambda p:changed if Path(p)==target else original_read(p)):
                with self.assertRaises(ValueError):runner.observed_cancelled_series_evidence(old)

    def test_missing_stopped_v35_identity_or_registration_pin_blocks_readiness(self):
        path, value, old = self.readiness_fixture()
        original_read = runner.read
        stopped = original_read(runner.SUPERSEDED_CANCELLATION)['owned_processes']
        for label, message in (('process', 'V35 process missing'), ('registration', 'launch registrations not sealed')):
            mutated = copy.deepcopy(value)
            if label == 'process':
                mutated['registered_processes'].remove(stopped[0])
            else:
                registration = str((runner.SUPERSEDED_PLAN.parent / 'detached_launch_000.json').resolve())
                mutated['prerequisite_files'] = [r for r in mutated['prerequisite_files'] if r['path'] != registration]
            with self.subTest(mutation=label), patch.object(runner, 'read', side_effect=lambda p:
                    mutated if Path(p).resolve() == path.resolve() else original_read(p)):
                with self.assertRaisesRegex(ValueError, message):
                    runner.machine_budget(path, old)

    def test_v35_cancellation_retirement_and_original_clock_cannot_be_relaxed(self):
        path, value, old = self.readiness_fixture()
        original_read = runner.read
        gone = original_read(runner.SUPERSEDED_CANCELLATION_RETIRED)
        for key, changed in (('process_tree_retired', False), ('original_terminal_receipts_unchanged', False),
                             ('owned_live_processes_remaining', [{'pid': 123, 'start_ticks': '4'}])):
            with self.subTest(field=key), patch.object(runner, 'read', side_effect=lambda p:
                    {**gone, key: changed} if Path(p) == runner.SUPERSEDED_CANCELLATION_RETIRED else original_read(p)):
                with self.assertRaisesRegex(ValueError, 'V35 cancellation and complete retirement'):
                    runner.machine_budget(path, old)
        reset = {**value, 'machine_started_utc': '2026-10-24T15:49:15.232960+00:00',
                 'deadline_utc': '2026-10-25T03:49:15.232960+00:00'}
        with patch.object(runner, 'read', side_effect=lambda p:
                reset if Path(p).resolve() == path.resolve() else original_read(p)):
            with self.assertRaisesRegex(ValueError, 'reset forbidden'):
                runner.machine_budget(path, old)

    def test_v36_manual_process_and_registration_are_mandatory(self):
        path, value, old = self.readiness_fixture()
        original_read = runner.read
        owned = original_read(runner.PREDECESSOR_CANCELLATION)['processes'][0]
        identity = {k: owned[k] for k in ('pid', 'start_ticks')}
        for kind in ('identity','manual_registration'):
            changed=copy.deepcopy(value)
            if kind=='identity': changed['registered_processes'].remove(identity)
            else: changed['prerequisite_files']=[r for r in changed['prerequisite_files']
                if r['path'] != str((runner.MANUAL_ROOT/'queued_launch.json').resolve())]
            with self.subTest(kind=kind), patch.object(runner,'read',side_effect=lambda p:
                    changed if Path(p).resolve()==path.resolve() else original_read(p)):
                with self.assertRaises(ValueError): runner.machine_budget(path,old)
        old.legacy=lambda: SimpleNamespace(process_identity=lambda pid: identity if pid==identity['pid'] else None)
        with self.assertRaisesRegex(ValueError,'Cancelled owned process remains active'):
            runner.cancelled_series_evidence(old)

    def test_cancellation_boot_namespace_checked_before_identity_normalization(self):
        path,value,old=self.readiness_fixture();original_read=runner.read
        stopped=original_read(runner.MANUAL_CANCELLATION);gone=original_read(runner.MANUAL_RETIRED)
        for field in ('boot_id','namespace'):
            bad_stop=copy.deepcopy(stopped);bad_gone=copy.deepcopy(gone)
            bad_stop['processes'][0][field]='foreign';bad_gone['processes'][0][field]='foreign'
            bad_stop['registered_roots'][0]['expected'][field]='foreign'
            bad_stop['registered_roots'][0]['observed'][field]='foreign'
            with self.subTest(field=field),patch.object(runner,'read',side_effect=lambda p:
                    bad_stop if Path(p)==runner.MANUAL_CANCELLATION else
                    bad_gone if Path(p)==runner.MANUAL_RETIRED else original_read(p)):
                with self.assertRaisesRegex(ValueError,'boot/namespace differs'):
                    runner.cancelled_series_evidence(old)

    def test_probe_uses_exact_production_decoder_and_native_wire_without_network(self):
        candidate=runner.ROOT/'submissions/frankenml_solution_v41_rev10_cleaning_wire_candidate_flat.zip'
        provider=probe_helper.exact_provider(candidate)
        env={'OPENAI_MODEL':'mimo-v2.6-flash','OPENAI_BASE_URL':'https://opencode.ai/zen/go/v1'}
        body,sdk=probe_helper.payload(provider,env)
        self.assertEqual(body,probe_helper.NATIVE_BODY)
        self.assertEqual(sdk,{**{k:v for k,v in body.items() if k!='thinking'},'extra_body':{'thinking':{'type':'disabled'}}})
        self.assertEqual(body['thinking'],{'type':'disabled'});self.assertEqual(body['response_format'],{'type':'json_object'})
        for text in ('{"ready":true}', '```json\n{"ready":true}\n```'):
            self.assertEqual(provider.decode_response(text),{'ready':True})
        for text in ('{"ready":true,"ready":false}','{"ready":NaN}','{"ready":1e999}',
                     'explanation {"ready":true}','{"ready":true} {}'):
            with self.subTest(text=text),self.assertRaises(ValueError): provider.decode_response(text)
        with self.assertRaises(ValueError): probe_helper.payload(provider,{**env,'OPENAI_BASE_URL':'https://unknown.invalid/v1'})

    def test_native_wire_integrity_is_a_mandatory_full_qualifier_check(self):
        self.assertIn('native_json_wire_integrity',runner.QUALIFIER_CHECKS)
        self.assertEqual(runner.WIRE_POLICY['wire_policy_requested'],'fast_json')
        self.assertEqual(runner.WIRE_POLICY['thinking_mode'],'default')

    def test_latest_v37_cancellation_chain_is_not_optional(self):
        path,value,old=self.readiness_fixture();original_read=runner.read
        latest=original_read(runner.LATEST_CANCELLATION)
        identity={k:latest['processes'][0][k] for k in ('pid','start_ticks')}
        for kind in ('process','plan','retirement','registration'):
            changed=copy.deepcopy(value)
            if kind=='process': changed['registered_processes'].remove(identity)
            else:
                missing={'plan':runner.LATEST_PREDECESSOR_PLAN,'retirement':runner.LATEST_RETIRED,
                         'registration':runner.LATEST_PREDECESSOR_PLAN.parent/'detached_launch_000.json'}[kind]
                changed['prerequisite_files']=[r for r in changed['prerequisite_files'] if r['path']!=str(missing)]
            with self.subTest(kind=kind),patch.object(runner,'read',side_effect=lambda p:
                    changed if Path(p).resolve()==path.resolve() else original_read(p)):
                with self.assertRaises(ValueError):runner.machine_budget(path,old)
        old.legacy=lambda:SimpleNamespace(process_identity=lambda pid:identity if pid==identity['pid'] else None)
        with self.assertRaisesRegex(ValueError,'V37 cancelled process remains active'):
            runner.latest_cancelled_series_evidence(old)

    def test_current_v38_cancellation_chain_is_not_optional(self):
        path,value,old=self.readiness_fixture();original_read=runner.read
        latest=original_read(runner.CURRENT_CANCELLATION)
        identity={k:latest['processes'][0][k] for k in ('pid','start_ticks')}
        for kind in ('process','plan','retirement','registration'):
            changed=copy.deepcopy(value)
            if kind=='process': changed['registered_processes'].remove(identity)
            else:
                missing={'plan':runner.CURRENT_PREDECESSOR_PLAN,'retirement':runner.CURRENT_RETIRED,
                         'registration':runner.CURRENT_PREDECESSOR_PLAN.parent/'detached_launch_000.json'}[kind]
                changed['prerequisite_files']=[r for r in changed['prerequisite_files'] if r['path']!=str(missing)]
            with self.subTest(kind=kind),patch.object(runner,'read',side_effect=lambda p:
                    changed if Path(p).resolve()==path.resolve() else original_read(p)):
                with self.assertRaises(ValueError):runner.machine_budget(path,old)
        old.legacy=lambda:SimpleNamespace(process_identity=lambda pid:identity if pid==identity['pid'] else None)
        with self.assertRaisesRegex(ValueError,'V38 cancelled process remains active'):
            runner.current_cancelled_series_evidence(old)

    def test_last_v39_cancellation_chain_is_not_optional(self):
        path,value,old=self.readiness_fixture();original_read=runner.read
        latest=original_read(runner.LAST_CANCELLATION)
        identity={k:latest['processes'][0][k] for k in ('pid','start_ticks')}
        for kind in ('process','plan','retirement','registration'):
            changed=copy.deepcopy(value)
            if kind=='process': changed['registered_processes'].remove(identity)
            else:
                missing={'plan':runner.LAST_PREDECESSOR_PLAN,'retirement':runner.LAST_RETIRED,
                         'registration':runner.LAST_PREDECESSOR_PLAN.parent/'detached_launch_000.json'}[kind]
                changed['prerequisite_files']=[r for r in changed['prerequisite_files'] if r['path']!=str(missing)]
            with self.subTest(kind=kind),patch.object(runner,'read',side_effect=lambda p:
                    changed if Path(p).resolve()==path.resolve() else original_read(p)):
                with self.assertRaises(ValueError):runner.machine_budget(path,old)
        old.legacy=lambda:SimpleNamespace(process_identity=lambda pid:identity if pid==identity['pid'] else None)
        with self.assertRaisesRegex(ValueError,'V39 cancelled process remains active'):
            runner.last_cancelled_series_evidence(old)


    def test_latest_predecessor_names_preserve_older_chain(self):
        self.assertIn('/v39_three_hour_',str(runner.LAST_PREDECESSOR_PLAN))
        self.assertEqual(runner.LAST_PREDECESSOR_PLAN_SHA,'697b43585a1e8c41a4514b4e62cbe7b279096274150d8390d3631e14fec52ba8')
        self.assertIn('/v38_three_hour_',str(runner.CURRENT_PREDECESSOR_PLAN))
        self.assertEqual(runner.CURRENT_PREDECESSOR_PLAN_SHA,'53d9601ddbb11cb5717f5e59d46a595a0ee2710c9f69aae2b079c0b66f609319')
        self.assertIn('/v36_three_hour_',str(runner.PREDECESSOR_PLAN))
        self.assertIn('/v37_three_hour_',str(runner.LATEST_PREDECESSOR_PLAN))
        self.assertIn('/v37_source_reproduction_',str(runner.MANUAL_ROOT))
        self.assertEqual(runner.LATEST_PREDECESSOR_PLAN_SHA,'e6e36dd80134866c7fb4b5aa2f78a7537db1e0ecba5f75570b7f8757744acc3d')



    def test_evaluation_started_marker_prevents_any_second_outer_read(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            protocol = root / 'comparison_plan.json'
            save(protocol, {})
            save(root / 'evaluation_started.json', {'incomplete_previous_evaluation': True})
            scoring = Mock()
            with patch.object(runner, 'verify', return_value=({}, None, SimpleNamespace(scoring=scoring))), \
                 patch.object(runner, 'completed', return_value={}):
                with self.assertRaises(FileExistsError):
                    runner.evaluate(SimpleNamespace(protocol=protocol))
            scoring.prediction_frame.assert_not_called()
            scoring.metric_values.assert_not_called()


if __name__ == "__main__":
    unittest.main()
