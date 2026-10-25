#!/usr/bin/env python3
"""Two new V32 rev1 attempts after immutable V32 retirement, without retries.

The only production change is planner prompt rendering and envelope/error
handling. This wrapper reuses the exact sealed V32 experiment implementation
in a private namespace. It never edits, resumes or relaunches the V32 series.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import types

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
V32_RUNNER_SHA256 = "5039d6004da0a302744d3fb5828444d9f86d0f0dc4d51be92b87d7dc2bed79fb"
V32_AUDITOR_SHA256 = "2f1655c3994672a0ba90d2bef6a8e1b203ee40644f21506792ddd727405168b2"
V32_PLAN_SHA256 = "1a9bdf988fefc4aa64870708fe7796ae155809e56e9c346217e60041548540ce"
V32_PROTOCOL = ROOT / "experiments/v32_hourly_20261024/comparison_hourly/comparison_plan.json"
CANDIDATE_SHA = "44c9292f68e5b8f23602fcad0cfe5d618ad168b7a82a4427deaea431eb9b76d9"
ARM = "v32_rev1"
ARM_LITERAL_SITES = {"v32": 38, "v32/": 2, "v32_tools_audit": 1,
    "v32_normalized_error_gain_vs_v28": 1}
PURPOSE = "v32_rev1_two_original_live_mimo_hourly_development_attempts_after_v32_retirement"
CONTRACT_ROOT = ROOT / "versions/v32_rev1_planner_wire"
CONTRACT_FILES = {
    "scripts/verify_live_planner_contract.py": "4d8be7cabcc3a4e8d8e3f30b0680f66ea7402d14a5b77bb2b77025b3966bb436",
    "scripts/verify_live_planner_contract_rev2.py": "559304a105a57d3d09b9b98a40b764ffb56120631144899a11b65048014b2719",
    "validation/live_planner_contract_001/contract_check.json": "c7a46fc278450f39fe3e23e4f44ea5c01f2832d2ed0095e54663613f6c6e68a7",
    "validation/live_planner_contract_001_replay_final/contract_check.json": "dadbcde8fbb148813a3532b1707b0108c58f934f69381f00e4ba3c99427b6b02",
    "validation/live_planner_contract_001/child_receipt.json": "b67231dd64c7951924b640dc791b54cf37a7c1039c957b9421fb86adcbd524b3",
    "validation/live_planner_contract_001/child/llm_events.jsonl": "e4d5e4a07c51a097f788d6b743db2fcce0f1210400805b28269f6603a236d704",
    "validation/live_planner_contract_001/child/prepared_request.json": "94c6ede484e5b39f19c085986ddaac6f7f666b57c042875f5df2d84e1a29c058",
    "validation/live_planner_contract_001/standalone_receipt.json": "1c183ef6f75387908fabb0bffab35789a6be1304da789b73945769f0b56ab254",
    "validation/live_planner_contract_001/standalone/llm_events.jsonl": "0b76f4d3194083193a42b220a87d9366570c9dc847a493366697871232adf969",
    "validation/live_planner_contract_001/standalone/prepared_request.json": "55528b341d1e671eed56078264482f1b0bbdfd2994f276087d9048842b76f3b5",
    "validation/live_planner_contract_001/inspect_ensemble_receipt.json": "5977df245281d5d03d6f873c6c72794a4453312f7beb1f5ce7f410154d80c17a",
    "validation/live_planner_contract_001/inspect_ensemble/llm_events.jsonl": "1792b4487eb0049a9935b9f73463021e511b99042318248e87af4a2fd9b536ea",
    "validation/live_planner_contract_001/inspect_ensemble/prepared_request.json": "1791939b7c09e24b8b0ba05cd895d2429940353791890e6408025987bd6cb323",
}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 ** 2), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def original():
    path = HERE / "run_v32_comparison.py"
    require(sha(path) == V32_RUNNER_SHA256, "Frozen V32 runner changed")
    spec = importlib.util.spec_from_file_location("_v32_rev1_immutable_predecessor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def current_reference():
    require(sha(V32_PROTOCOL) == V32_PLAN_SHA256, "Exact preceding V32 protocol required")
    require(sha(HERE / "run_v32_comparison.py") == V32_RUNNER_SHA256,
        "Frozen V32 runner changed")
    require(sha(HERE / "audit_v32_tools.py") == V32_AUDITOR_SHA256,
        "Frozen V32 auditor changed")
    return {"protocol": str(V32_PROTOCOL.resolve()), "plan_sha256": V32_PLAN_SHA256,
        "runner_sha256": V32_RUNNER_SHA256, "auditor_sha256": V32_AUDITOR_SHA256,
        "attempt_count": 2, "outer_results_read_for_design": False,
        "inner_runtime_metadata_read_for_design": True}


def preparatory_contract():
    """Read only fixed metadata; preserve the failed raw-presentation check."""
    for relative, digest in CONTRACT_FILES.items():
        require(sha(CONTRACT_ROOT / relative) == digest, "Preparatory contract file changed: " + relative)
    raw_path = "validation/live_planner_contract_001/contract_check.json"
    replay_path = "validation/live_planner_contract_001_replay_final/contract_check.json"
    raw, replay = read(CONTRACT_ROOT / raw_path), read(CONTRACT_ROOT / replay_path)
    require(raw.get("candidate_sha256") == replay.get("candidate_sha256") == CANDIDATE_SHA
        and raw.get("source_sha256") == replay.get("source_sha256"), "Preparatory candidate/source mismatch")
    require(raw.get("helper_sha256") == CONTRACT_FILES["scripts/verify_live_planner_contract.py"]
        and replay.get("helper_sha256") == CONTRACT_FILES["scripts/verify_live_planner_contract_rev2.py"]
        and replay.get("original_helper_sha256") == raw.get("helper_sha256")
        and replay.get("original_receipt_sha256") == CONTRACT_FILES[raw_path], "Preparatory helper/replay binding differs")
    require(raw.get("passed") is False and replay.get("original_passed") is False
        and replay.get("passed") is True, "Original failure must remain separate from production replay pass")
    require(raw.get("live_requested") is True and replay.get("live_requested") is False
        and replay.get("mode") == "offline_presentation_replay" and replay.get("api_calls_during_replay") == 0
        and raw.get("synthetic_only") is True and replay.get("synthetic_only") is True
        and raw.get("model_fits") == replay.get("model_fits") == 0, "Preparatory replay scope differs")
    names = {"child", "standalone", "inspect_ensemble"}
    require(len(raw.get("cases", [])) == len(replay.get("cases", [])) == 3
        and {row.get("case") for row in raw["cases"]} == {row.get("case") for row in replay["cases"]} == names,
        "Three declared synthetic contract cases required")
    originals = {row["case"]: row for row in raw["cases"]}
    for row in replay["cases"]:
        name = row["case"]; old = originals[name]; prefix = "validation/live_planner_contract_001/"
        require(row.get("passed") is True and row.get("exact_production_parse_and_semantics") is True
            and row.get("first_attempt_valid") is True and row.get("model") == "mimo-v2.6-flash"
            and row.get("response_presentation") == "single_json_fence"
            and row.get("original_passed") is False and row.get("original_raw_shape_valid") is False
            and row.get("api_calls_during_replay") == row.get("model_fits") == row.get("tools_executed") == 0,
            "Replay must prove only exact production parsing of the original first response")
        require(row.get("original_case_receipt_sha256") == CONTRACT_FILES[prefix + name + "_receipt.json"]
            and row.get("events_sha256") == old.get("events_sha256") == CONTRACT_FILES[prefix + name + "/llm_events.jsonl"]
            and old.get("request_sha256") == [row.get("request_sha256")]
            and old.get("passed") is False and old.get("raw_shape_valid") is False
            and old.get("semantic_and_evidence_valid") is True and old.get("exact_model") is True
            and old.get("request_count") == old.get("response_count") == 1
            and old.get("benchmark_rows_sent") is False, "Original live contract case binding changed")
    return {"candidate_sha256": CANDIDATE_SHA,
        "original": {"path": str(CONTRACT_ROOT / raw_path), "sha256": CONTRACT_FILES[raw_path],
            "passed": False, "status": "raw_unfenced_json_check_failed"},
        "supplement": {"path": str(CONTRACT_ROOT / replay_path), "sha256": CONTRACT_FILES[replay_path],
            "passed": True, "status": "production_contract_passed", "api_calls": 0},
        "file_sha256": {str((CONTRACT_ROOT / path).resolve()): digest for path, digest in CONTRACT_FILES.items()},
        "synthetic_cases": sorted(names), "model_fits": 0, "benchmark_rows_sent": False,
        "quality_claim": False, "scope": "Three directed data-free planner contract cases; original failed check preserved, exact production JSON-fence replay only."}


def current_ready(plan):
    """Registered process/receipt metadata only; never parses outer results."""
    require(plan["preceding_v32_series"] == current_reference(), "Preceding V32 binding changed")
    prior = read(V32_PROTOCOL)
    root = V32_PROTOCOL.parent
    old = original()
    old.assert_process_namespace(plan)
    require(prior["host_namespace"] == plan["host_namespace"], "V32 host boot/namespace differs")
    require(prior["attempt_count"] == 2 and len(prior["schedule"]) == 2,
        "Preceding V32 must contain exactly two attempts")
    supervisors = [read(path) for path in root.glob("detached_launch_*.json")]
    jobs = [read(path) for path in (root / "launch_records").glob("*.json")
        if ".intent." not in path.name]
    require(supervisors, "Preceding V32 supervisor registration missing")
    records = supervisors + jobs
    require(all(row.get("plan_sha256") == V32_PLAN_SHA256 for row in records),
        "Preceding V32 process registration changed")
    require(all(row.get("job") in prior["schedule"] for row in jobs), "Unplanned V32 process")
    for row in records:
        identity = row.get("process", {})
        require(type(identity.get("pid")) is int and identity["pid"] > 0
            and isinstance(identity.get("start_ticks"), str) and identity["start_ticks"].isdigit(),
            "Preceding V32 exact PID/start-ticks missing")
    legacy = old.legacy()
    if any(legacy.active_process(row) for row in records):
        return False
    require(len(jobs) == 2 and len({(row["job"]["arm"], row["job"]["case"]) for row in jobs}) == 2,
        "Preceding V32 registry incomplete; no resume or bypass")
    done = read(root / "all_phase_completed.json")
    require(done.get("all_phase_attempts_completed") is True and done.get("attempt_count") == 2,
        "Preceding V32 did not terminate all attempts")
    prior, base = old.verify(V32_PROTOCOL)
    outcomes = old.completed(V32_PROTOCOL, prior, base)
    require(set(outcomes) == {"v32/" + name for name in old.CASES},
        "Both original V32 terminal receipts required")
    return True


def _arm_tree(source):
    tree = ast.parse(source)
    counts = {key: 0 for key in ARM_LITERAL_SITES}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in counts:
            counts[node.value] += 1
            node.value = node.value.replace("v32", ARM, 1)
    require(counts == ARM_LITERAL_SITES, "Unexpected frozen arm discriminator sites")
    return ast.fix_missing_locations(tree)


def prompt_inventory(new, previous):
    require(set(new) == set(previous), "Prompt revision file inventory changed")
    changed = [name for name in previous if previous[name] != new[name]]
    require(changed == ["frankenml_llm.py"], "Only the planner prompt/envelope source may change")


def runtime():
    """Fresh private module; exact old proofs with only declared new bindings."""
    path = HERE / "run_v32_comparison.py"
    require(sha(path) == V32_RUNNER_SHA256, "Frozen V32 runner changed")
    module = types.ModuleType("_v32_rev1_exact_private_runner")
    module.__file__ = str(Path(__file__).resolve())
    exec(compile(_arm_tree(path.read_text()), str(path), "exec"), module.__dict__)
    module.CANDIDATE_SHA = CANDIDATE_SHA
    module.PURPOSE = PURPOSE
    module.LIMITATIONS = [text.replace("V32", "V32 rev1") for text in module.LIMITATIONS]
    module.LIMITATIONS += [
        "This is a separately registered release validation, not a retry of V32. Only frankenml_llm.py may differ: planner prompt rendering, strict response-envelope discrimination and associated error feedback; model, feature, split and selection sources remain identical.",
        "The preceding two V32 attempts and all registered V32 processes must terminate before either rev1 attempt starts. No queue, duplicate, automatic resume or retry is created; direct launch is refused while V32 runs.",
        "The observer and rev1 evaluator wait for both preceding V32 and both new rev1 terminal receipts. The preceding frozen V32 evaluator remains unchanged. Neither V32 nor historical outer comparisons are opened by this wrapper before the combined barrier.",
        "V29/V30/manual historical outer results were exposed before design; current V32 inner error metadata informed this prompt repair, while its outer results remain unread for design. Both tasks remain development diagnostics."
    ]
    old_load = module.load_module

    def load(name, target):
        if Path(target).resolve() == (HERE / "audit_v32_tools.py").resolve():
            target = HERE / "audit_v32_rev1_tools.py"
        return old_load(name, target)

    module.load_module = load
    old_design, old_dependencies, old_archive = module.design, module.dependencies, module.archive_record
    old_verify, old_retirement, old_barrier = module.verify, module.predecessor_ready, module.require_combined_barrier

    def design():
        result = old_design()
        result.update(preceding_v32_series=current_reference(),
            preparatory_planner_contract=preparatory_contract(),
            outer_read_barrier={"preceding_v32": 2, "current": 2},
            separate_release_not_retry=True, queue_created=False,
            production_change_scope={"allowed_changed_files": ["frankenml_llm.py"],
                "prompt_rendering": True, "response_envelope_and_error_feedback": True,
                "model_feature_split_selection_sources_changed": False},
            private_adapter={"runner_sha256": V32_RUNNER_SHA256,
                "auditor_sha256": V32_AUDITOR_SHA256, "arm_literal_sites": ARM_LITERAL_SITES,
                "architecture_unchanged": "sequential_v32", "proof_checks_removed": []})
        result["global_selection_rule"] = result["global_selection_rule"].replace("v32", ARM)
        return result

    def dependencies(prior):
        result = old_dependencies(prior)
        for name in ("run_v32_rev1_comparison.py", "audit_v32_rev1_tools.py", "test_v32_rev1_comparison.py"):
            item = HERE / name
            require(item.is_file(), "Missing new immutable dependency " + str(item))
            result[str(item.resolve())] = sha(item)
        require(result[str(path.resolve())] == V32_RUNNER_SHA256
            and result[str((HERE / "audit_v32_tools.py").resolve())] == V32_AUDITOR_SHA256,
            "Immutable V32 helper bindings differ")
        result.update(preparatory_contract()["file_sha256"])
        return result

    def archive_record(candidate):
        current_reference()
        result = old_archive(candidate)
        auditor = old_load("_v32_rev1_candidate_audit_binding", HERE / "audit_v32_rev1_tools.py")
        require(auditor.ARCHIVE_SHA256 == CANDIDATE_SHA
            and auditor.V32_AUDITOR_SHA256 == V32_AUDITOR_SHA256,
            "New auditor is not bound to the exact new archive and old proof source")
        previous = read(V32_PROTOCOL)["archives"]["v32"]["source_files"]
        prompt_inventory(result["source_files"], previous)
        return result

    def verify(protocol, *, require_candidate=True, full_runtime=False):
        plan, base = old_verify(protocol, require_candidate=require_candidate, full_runtime=full_runtime)
        previous = read(V32_PROTOCOL)
        require(plan["host_namespace"] == previous["host_namespace"]
            and plan["runtime_seal"] == previous["runtime_seal"], "V32 shared host/runtime differs")
        require(plan["preceding_v32_series"] == current_reference(), "V32 preceding-series seal differs")
        return plan, base

    def predecessor_ready(plan, *, verify_artifacts=True):
        return old_retirement(plan, verify_artifacts=verify_artifacts) and current_ready(plan)

    def require_combined_barrier(protocol, plan, base):
        outcomes = old_barrier(protocol, plan, base)
        # old_barrier calls the strengthened retirement guard before reading
        # any outer comparison. Record all four immutable receipt bindings.
        old = original()
        previous, previous_base = old.verify(V32_PROTOCOL)
        previous_outcomes = old.completed(V32_PROTOCOL, previous, previous_base)
        base.write_new(Path(protocol).resolve().parent / "combined_outer_read_barrier.json", {
            "plan_sha256": sha(protocol), "preceding_v32_plan_sha256": V32_PLAN_SHA256,
            "all_two_preceding_and_two_current_terminal": True,
            "preceding_receipt_sha256": {key: value["receipt_sha256"] for key, value in previous_outcomes.items()},
            "current_receipt_sha256": {key: value["receipt_sha256"] for key, value in outcomes.items()},
            "outer_results_opened_before_this_marker": False})
        return outcomes

    module.design, module.dependencies, module.archive_record = design, dependencies, archive_record
    module.verify, module.predecessor_ready = verify, predecessor_ready
    module.require_combined_barrier = require_combined_barrier
    return module


def main():
    return runtime().main()


if __name__ == "__main__":
    raise SystemExit(main())
