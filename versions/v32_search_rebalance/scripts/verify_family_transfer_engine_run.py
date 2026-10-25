#!/usr/bin/env python3
"""One exact-ZIP family-transfer Engine.run smoke with a controlled offline Chat transport.

Uses verify_tabm_lifecycle.py helpers: the real run loop owns planning, queueing,
fits, automatic secondary checks, review, confirmation and publication. The
declared fixture uses three tiny LightGBM baselines and an explicit four-attempt
limit. No quality gate, model output, Planner method other than _sdk_chat, or
Engine method is replaced. No live-provider or spontaneous tool-choice claim.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import verify_tabm_lifecycle as shared


def response_content(payload):
    facts = payload.get("observed_facts", [])
    requirements = payload.get("review_requirements")
    if requirements is not None:
        needed = requirements.get("reviewed_trial_ids", []) + requirements.get("reviewed_research_ids", [])
        chosen = {}
        for identity in needed:
            fact = next((row for row in facts if row["fact_id"].startswith(identity + ":")), None)
            if fact is None:
                raise AssertionError("The controlled review lacks its required delivered fact")
            chosen[fact["fact_id"]] = fact
        if not chosen and facts:
            chosen[facts[0]["fact_id"]] = facts[0]
        return "review", {"summary": "Controlled offline review fixture: observed development scores are not external quality evidence.",
            "reviewed_trial_ids": requirements.get("reviewed_trial_ids", []),
            "reviewed_research_ids": requirements.get("reviewed_research_ids", []),
            "evidence_claims": [{"fact_id": row["fact_id"], "value": row["value"]} for row in chosen.values()]}
    anchor = payload.get("budget", {}).get("anchor_trial_id")
    if not isinstance(anchor, str) or not anchor or not facts:
        raise AssertionError("Engine._ask did not provide a measured anchor and observed facts")
    return "planner", {"research_actions": [{"tool": "propose_family_transfer",
        "source_trial_id": anchor, "family": "xgboost",
        "params": {"n_estimators": 30, "max_depth": 3, "learning_rate": .1},
        "reason": "Controlled offline transport fixture: transfer a measured representation; no quality claim.",
        "evidence_claims": [{"fact_id": row["fact_id"], "value": row["value"]} for row in facts[:2]]}]}


def install_transport(planner, captures, path):
    async def transport(body, timeout_seconds):
        text = next(row["content"] for row in reversed(body["messages"]) if row["role"] == "user")
        payload, _ = json.JSONDecoder().raw_decode(text.lstrip())
        role, content = response_content(payload)
        response = {"id": "offline-engine-run-fixture-" + str(len(captures)),
            "object": "chat.completion", "model": "offline-engine-run-fixture",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": json.dumps(content)},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
        captures.append({"role": role, "synthetic_transport": True, "usage_is_synthetic": True,
            "request": copy.deepcopy(body), "response": response, "timeout_seconds": timeout_seconds})
        shared.write(path, captures)
        return response
    planner._sdk_chat = transport


def child(package, output, cpu, kind):
    os.sched_setaffinity(0, {cpu}); os.nice(19)
    sys.path.insert(0, str(package))
    network = shared.deny_network_keep_local_asyncio()
    from frankenml_engine import Engine
    from frankenml_search import sanitize
    from frankenml_decisions import candidate_decision
    output.mkdir(exist_ok=False)
    hashes = shared.prepare_task(output / "task", kind)
    engine = Engine(output / "task/task.md", time.monotonic())
    assert engine.config.max_trials == 4 and engine.config.primary_limit_source == "explicit"
    assert engine._supervised_guard_enabled is True and len(engine.confirmation_idx) > 0
    engine.graph.drafts = [sanitize({"family": "lightgbm", "params": {"n_estimators": n,
        "num_leaves": 7, "learning_rate": .1}, "features": {"frequency": True}, "origin": "builtin",
        "parent_id": None, "hypothesis": "Predeclared tiny full-run verifier baseline"})
        for n in (12, 20, 28)]
    engine.initial_recipe_keys = {engine.graph.semantic_fingerprint(row) for row in engine.graph.drafts}
    captures = []
    install_transport(engine.planner, captures, output / "controlled_chat.json")
    engine.run()  # The entire production orchestrator; no manually stepped methods.
    report = json.loads((engine.directory / "report.json").read_text())
    assert report["status"] == "completed"
    assert report["trials_attempted"] == report["trials_successful"] == 4
    assert report["sequential_search"]["stop_reason"] == "explicit_primary_limit"
    activity = report["llm_activity"]
    assert activity["planning_rounds"] >= 1 and activity["proposals_enqueued"] == 1
    assert activity["llm_trials_attempted"] == activity["llm_trials_trained"] == activity["llm_trials_successful"] == 1
    assert len(engine.records) == len(engine.graph.records) == 4
    assert [row["candidate"]["family"] for row in engine.records] == ["lightgbm"] * 3 + ["xgboost"]
    for record in engine.records:
        shared.assert_real_primary(record, engine)
    primary = engine.records[-1]
    assert primary["candidate"]["origin"] == "llm" and primary["candidate"]["evidence_audit"]["passed"] is True
    source = next(r for r in engine.records if r["trial_id"] == primary["candidate"]["parent_id"])
    assert primary["candidate"]["features"] == source["candidate"]["features"]
    assert primary["candidate"]["target_transform"] == source["candidate"]["target_transform"]
    compiled = [r for r in engine.research_results if r.get("tool") == "propose_family_transfer"]
    assert len(compiled) == 1 and compiled[0]["status"] == "compiled"
    assert compiled[0]["transfer_proposal"]["publication_authorized"] is False
    context = engine._admission_context()
    paired = [row for row in engine.research_results if row.get("tool") == "validate_recipe_pair"
        and row.get("action", {}).get("trial_id") == primary["trial_id"]
        and row["action"].get("baseline_trial_id") == context["anchor_trial_id"]
        and "folds" not in row["action"]]
    expected = set(context["admission_split_hashes"])
    assert len(expected) >= 2
    anchor_record = next(r for r in engine.records if r["trial_id"] == context["anchor_trial_id"])
    if primary["utility"] > anchor_record["utility"]:
        assert len(paired) == 1 and paired[0]["status"] == "ok"
        for side in ("candidate", "baseline"):
            rows = paired[0]["evaluations"][side]
            assert len(rows) == len(expected) and {row["split_hash"] for row in rows} == expected
            assert all(row["status"] == "ok" for row in rows)
        assert paired[0]["actual_model_fits"] + paired[0]["reused_model_fits"] == 2 * len(expected)
    else:
        # A tied or weaker singleton is still explored and trained, but does
        # not consume final admission fits or acquire publication permission.
        assert paired == []
    assert report["llm_usage"]["final_review"]["status"] == "accepted"
    assert report["llm_usage"]["final_review"]["selection_changed"] is False
    assert {row["role"] for row in captures} == {"planner", "review"}
    assert engine._supervised_confirmation_consumed is True
    admission = candidate_decision(primary["candidate"], engine._cached_decision_state())
    if not paired:
        assert admission["eligible_for_final_comparison"] is False
    publication = shared.verify_published(engine)
    if publication["family"] == "xgboost":
        assert admission["eligible_for_final_comparison"] is True
    # Exercise the transferred learner's fixed-count refit even when normal
    # quality selection prefers a baseline. This branch cannot publish or
    # promote it: the real selected CSV is hashed and must remain unchanged.
    import pickle
    import numpy as np
    import pandas as pd
    from frankenml_models import predict_bundle
    from frankenml_metrics import write_submission
    published_sha = shared.sha(engine.task.output_path)
    refit_recipe = copy.deepcopy(primary["candidate"])
    refit_recipe["params"].pop("best_iteration", None)
    refit_recipe["params"]["n_estimators"] = int(primary["best_iteration"])
    refit, _, prediction = engine.run_trial(sanitize(refit_recipe, refit=True),
        "contract_transfer_refit", 30., full=True)
    assert refit["status"] == "ok", refit.get("error")
    assert refit["actual_training_rows"] == refit["actual_training_target_rows"] == len(engine.task.X)
    assert refit["actual_validation_rows"] == 0
    assert refit["best_iteration"] == primary["best_iteration"]
    bundle = pickle.loads((Path(refit["path"]) / "model.pkl").read_bytes())
    restored = pickle.loads(pickle.dumps(bundle, protocol=pickle.HIGHEST_PROTOCOL))
    np.testing.assert_allclose(predict_bundle(restored, engine.task.X_test), prediction, rtol=1e-7, atol=1e-7)
    contract_csv = output / "transfer_contract_only.csv"
    write_submission(engine.task, prediction, path=contract_csv)
    frame = pd.read_csv(contract_csv, dtype={"sample_key": str}, keep_default_na=False)
    assert frame.sample_key.tolist() == engine.task.test.sample_key.astype(str).tolist()
    assert list(frame.columns) == ["sample_key", "outcome"]
    if kind == "classification":
        assert frame.outcome.tolist() == np.asarray(engine.task.classes)[prediction.argmax(axis=1)].tolist()
    else:
        np.testing.assert_allclose(frame.outcome, prediction, rtol=1e-7, atol=1e-7)
    assert shared.sha(engine.task.output_path) == published_sha
    transfer_contract = {"full_training_rows": len(engine.task.X), "validation_rows": 0,
        "fixed_iterations": int(refit["best_iteration"]), "serialized_predictions_equal": True,
        "csv_schema_order_and_class_mapping_verified": True, "selected_submission_unchanged": True,
        "scope": "isolated learner execution contract; no selection override or quality claim"}
    for relative, digest in hashes.items():
        assert shared.sha(output / "task" / relative) == digest
    shared.write(output / "verification.json", {"passed": True, "invocation": "Engine.run()",
        "scope": "controlled transport and predeclared tiny portfolio; real unchanged search/admission/publication",
        "quality_gates_modified": False, "forced_learner_branch": False,
        "network": network, "task": kind, "threads": 1, "cpu_affinity": [cpu],
        "primary_trials": 4, "planning_rounds": activity["planning_rounds"], "proposals_enqueued": 1,
        "transfer_primary_trial_id": primary["trial_id"], "transfer_admission": admission,
        "own_paired_research_id": paired[0]["trial_id"] if paired else None,
        "secondary_deferred_without_primary_gain": not paired, "final_review_accepted": True,
        "confirmation_consumed": True, "publication": publication, "transfer_refit_contract": transfer_contract,
        "input_sha256": hashes, "production_report_sha256": shared.sha(engine.directory / "report.json")})


def verify(args):
    archive, output = args.archive.resolve(), args.output.resolve()
    if shared.sha(archive) != args.expected_sha256:
        raise ValueError("Exact archive SHA mismatch")
    if args.cpu not in os.sched_getaffinity(0):
        raise ValueError("Unavailable CPU")
    output.mkdir(parents=True, exist_ok=False)
    sources = shared.extract_flat_archive(archive, output / "package")
    receipt = {"passed": False, "archive_sha256": args.expected_sha256,
        "source_sha256": sources, "verifier_sha256": shared.sha(__file__),
        "shared_verifier_sha256": shared.sha(shared.__file__), "python": sys.executable,
        "live_provider_called": False, "external_dataset_or_test_targets_used": False}
    shared.write(output / "verification.json", receipt)
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--child",
        "--package", str(output / "package"), "--output", str(output / "engine"), "--cpu", str(args.cpu), "--task", args.task]
    env = shared.clean_child_environment(); env["FRANKEN_MAX_TRIALS"] = "4"
    started = time.monotonic()
    try:
        with (output / "engine.log").open("w") as log:
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                close_fds=True, start_new_session=True)
            try:
                code = process.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                import psutil
                try:
                    children = psutil.Process(process.pid).children(recursive=True)
                except psutil.Error:
                    children = []
                for item in reversed(children):
                    try: item.terminate()
                    except psutil.Error: pass
                process.terminate()
                try: process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill(); process.wait()
                for item in children:
                    try:
                        if item.is_running(): item.kill()
                    except psutil.Error: pass
                raise RuntimeError("Full Engine.run smoke exceeded its outer wall budget") from None
        if code:
            raise RuntimeError(f"Engine.run smoke failed ({code}); inspect {output / 'engine.log'}")
        result = json.loads((output / "engine/verification.json").read_text())
        assert result["passed"] is True
        assert {name: shared.sha(output / "package" / name) for name in sources} == sources
        assert shared.sha(archive) == args.expected_sha256
        receipt.update(passed=True, result=result, archive_and_sources_unchanged=True)
    except BaseException as exc:
        receipt["error"] = type(exc).__name__ + ": " + str(exc)
        raise
    finally:
        receipt["wall_seconds"] = time.monotonic() - started
        shared.write(output / "verification.json", receipt)
    print(json.dumps({"passed": True, "output": str(output), "wall_seconds": receipt["wall_seconds"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=("regression", "classification"), default="regression")
    parser.add_argument("--cpu", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=120.)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--package", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        child(args.package.resolve(), args.output.resolve(), args.cpu, args.task)
    else:
        if args.archive is None or args.expected_sha256 is None or args.timeout <= 0:
            parser.error("Require --archive, --expected-sha256 and positive --timeout")
        verify(args)


if __name__ == "__main__":
    main()
