#!/usr/bin/env python3
"""Exact-ZIP TabM lifecycle contracts on synthetic, training-labelled rows only.

This is an offline integration verifier, not a benchmark or evidence that a live
provider spontaneously chooses TabM. Only Planner._sdk_chat is replaced: a
labelled synthetic Chat response passes through the real parser, evidence audit,
queue, scheduler, workers, paired admission and final confirmation. Three tiny
linear recipes form a predeclared verifier portfolio. Normal quality decisions
are never changed. If normal selection does not publish TabM, a separate,
explicitly forced learner branch covers its actual full refit and serialization.

Use an already provisioned CPU torch runtime. No downloads or installations.
The caller coordinates CPU availability; this script never acquires study locks.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import time
import zipfile


TABM_PARAMS = {"k": 2, "d_block": 8, "n_blocks": 1, "batch_size": 64,
    "prediction_batch_size": 64, "max_epochs": 2, "patience": 2,
    "numeric_transform": "standard", "learning_rate": .002}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    # Exact package receipts can contain numpy scalars; use its serializer only
    # in the child, after the package identity and network policy are fixed.
    def default(item):
        if hasattr(item, "tolist"):
            return item.tolist()
        if isinstance(item, Path):
            return str(item)
        raise TypeError(type(item).__name__)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False, default=default) + "\n")


def extract_flat_archive(archive, package):
    """Validate the complete archive before writing any member."""
    with zipfile.ZipFile(archive) as source:
        entries = source.infolist()
        names = [entry.filename for entry in entries]
        if not names or len(names) != len(set(names)):
            raise ValueError("Empty archive or duplicate member names")
        if not {"solution.py", "frankenml_engine.py", "frankenml_tabm.py"}.issubset(names):
            raise ValueError("Not a complete flat release")
        for entry in entries:
            name = entry.filename
            if (Path(name).name != name or "/" in name or "\\" in name
                    or not name.endswith(".py") or entry.is_dir()
                    or stat.S_ISLNK(entry.external_attr >> 16)):
                raise ValueError("Release must contain only regular, flat Python files")
            if entry.file_size > 8 * 1024 * 1024:
                raise ValueError("Unexpectedly large source member")
        if sum(entry.file_size for entry in entries) > 32 * 1024 * 1024:
            raise ValueError("Unexpectedly large release")
        package.mkdir(exist_ok=False)
        for entry in entries:
            (package / entry.filename).write_bytes(source.read(entry))
    return {name: sha(package / name) for name in sorted(names)}


def deny_network_keep_local_asyncio():
    """Kernel denial inherited by workers; local socketpair serves asyncio only.

    The production worker sandbox additionally denies socketpair. Installing
    that stricter filter in the coordinator would break asyncio.run before the
    controlled transport is reached. No production sandbox is changed here.
    """
    import socket
    from frankenml_sandbox import _architecture, _set_filter
    architecture = _architecture()[0]
    blocked = ({41, 42, 43, 49, 50, 288, 425, 426, 427} if architecture == "x86_64"
        else {198, 200, 201, 202, 203, 242, 425, 426, 427})
    _set_filter(blocked, allowlist=False)
    for family in (socket.AF_INET, socket.AF_INET6):
        try:
            channel = socket.socket(family, socket.SOCK_STREAM)
        except PermissionError:
            continue
        channel.close()
        raise AssertionError("Kernel network denial is inactive")
    left, right = socket.socketpair()
    try:
        left.send(b"x")
        assert right.recv(1) == b"x"
    finally:
        left.close(); right.close()
    return {"kernel_network_denied": True, "ipv4_socket_denied": True,
        "ipv6_socket_denied": True, "local_socketpair_available": True,
        "policy": "deny socket/connect/bind/listen/accept/io_uring; permit local socketpair",
        "production_worker_sandbox_unchanged": True}


def install_chat_fixture(planner, parent_id, capture, mode="tabm"):
    """The sole Planner seam: replace transport, never propose or its parser."""
    if mode not in {"tabm", "empty", "malformed"}:
        raise ValueError("Unknown controlled transport fixture")

    async def transport(body, timeout_seconds):
        user_content = next(m["content"] for m in reversed(body["messages"]) if m["role"] == "user")
        # Schema retries append a correction hint after the same JSON payload.
        payload, _ = json.JSONDecoder().raw_decode(user_content.lstrip())
        facts = payload.get("observed_facts", [])
        claims = [{"fact_id": row["fact_id"], "value": copy.deepcopy(row["value"])}
                  for row in facts[:2]]
        candidate = {"family": "tabm", "params": dict(TABM_PARAMS), "features": {},
            "target_transform": "none", "class_weight_power": 0., "parent_id": None,
            "reference_ids": [parent_id] if parent_id is not None else [],
            "hypothesis": "Synthetic transport fixture: exercise optional TabM lifecycle; no performance claim.",
            "evidence_claims": claims}
        content = ("malformed controlled response" if mode == "malformed" else
            json.dumps({"candidates": [candidate] if mode == "tabm" else []}))
        response = {"id": "synthetic-controlled-chat-" + str(len(capture)),
            "object": "chat.completion", "model": "controlled-tabm-fixture",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
        capture.append({"mode": mode, "fixture_kind": "synthetic_chat_json_not_provider_replay",
            "usage_is_synthetic": True, "request": copy.deepcopy(body), "response": response,
            "observed_fact_count": len(facts), "timeout_seconds": timeout_seconds})
        return response

    planner._sdk_chat = transport


def prepare_task(work, kind):
    import numpy as np
    import pandas as pd
    work.mkdir(); (work / "data").mkdir()
    rng = np.random.default_rng(20261024)
    n, n_test = 600, 17
    values = rng.normal(size=(n + n_test, 3))
    frame = pd.DataFrame(values, columns=["x", "z", "noise"])
    frame.insert(0, "sample_key", [f"train_{i:05d}" for i in range(n)]
        + ["0009", "NA", "0012"] + [f"test_{i:05d}" for i in range(n_test - 3)])
    frame["category"] = np.asarray(["one", "two", "three"], dtype=object)[np.arange(len(frame)) % 3]
    frame.loc[np.arange(len(frame)) % 29 == 0, "noise"] = np.nan
    frame.loc[np.arange(len(frame)) % 31 == 0, "category"] = None
    frame.loc[n:, "category"] = "unseen_test_category"
    train, test = frame.iloc[:n].copy(), frame.iloc[n:].copy()
    # No test target is ever generated; no external data or evaluation service.
    train["outcome"] = (np.asarray(["amber", "middle", "zebra"])[np.where(values[:n, 0] < -.4, 0,
        np.where(values[:n, 0] > .4, 2, 1))] if kind == "classification"
        else 2 * values[:n, 0] + .7 * values[:n, 1])
    train.to_csv(work / "data/train.csv", index=False)
    test.to_csv(work / "data/test.csv", index=False)
    sample = test[["sample_key"]].copy()
    sample["outcome"] = "amber" if kind == "classification" else 0.
    sample.to_csv(work / "data/sample_submission.csv", index=False)
    dictionary = [{"feature": col, "role": "id" if col == "sample_key" else
        "target" if col == "outcome" else "feature", "dtype": "category"
        if col in {"sample_key", "category"} or (col == "outcome" and kind == "classification")
        else "numeric"} for col in train]
    pd.DataFrame(dictionary).to_csv(work / "data/data_dictionary.csv", index=False)
    contract = ("Classification. Predict original string class labels, not probabilities. Primary metric: Macro F1."
        if kind == "classification" else "Regression. Predict values on original scale. Primary metric: RMSE.")
    (work / "task.md").write_text("# Synthetic offline lifecycle contract\n" + contract
        + "\nTarget: `outcome`. Identifier: `sample_key`.\nInput files:\n"
        + "- `data/train.csv`\n- `data/test.csv`\n- `data/data_dictionary.csv`\n"
        + "- `data/sample_submission.csv`\nWrite `submission.csv`, columns sample_key,outcome, "
        + "matching test row order. Test targets are unavailable.\n")
    return {str(path.relative_to(work)): sha(path)
            for path in [work / "task.md", *sorted((work / "data").glob("*.csv"))]}


def assert_real_primary(record, engine):
    assert record["status"] == "ok", record.get("error", record)
    assert record["training_completed"] is True
    assert record["actual_training_rows"] == len(engine.train_idx)
    assert record["actual_validation_rows"] == len(engine.valid_idx)
    if record["candidate"]["family"] == "tabm":
        neural = record["metadata"]["tabm"]
        assert neural["model"] == "TabM" and neural["neural_model_trained"] is True
        assert neural["validation_labels_used"] is True
        assert neural["best_epoch"] == record["best_iteration"] > 0
        assert neural["preprocessing"]["fit_rows_source"] == "training_only"
        assert neural["device"] == "cpu" and neural["no_runtime_downloads"] is True
    isolation = record["worker_isolation"]
    assert isolation["network_isolated"] is True and isolation["filesystem_isolated"] is True


def verify_published(engine, *, require_tabm=False):
    import pickle
    import numpy as np
    import pandas as pd
    from dataclasses import replace
    from frankenml_models import predict_bundle
    from frankenml_ensemble import apply_postprocess
    from frankenml_metrics import write_submission
    state, submission = engine.best_state, engine.submission_state
    assert submission["source"] == "full_data_refit" and submission["full_refit_complete"] is True
    assert len(state["members"]) == 1
    member = state["members"][0]
    primary = next(r for r in engine.records if r["trial_id"] == member["trial_id"])
    refit = engine.refitted_models[member["trial_id"]]
    family = member["candidate"]["family"]
    if require_tabm:
        assert family == "tabm"
    assert refit["status"] == "ok" and refit["refit_completion"]["complete"] is True
    assert refit["actual_training_rows"] == refit["actual_training_target_rows"] == len(engine.task.X)
    assert refit["actual_validation_rows"] == 0
    path = Path(refit["path"])
    # Engine deliberately deletes transient worker input.pkl, including labels.
    # Check the actual worker's durable row counts and model output; do not
    # retain inputs or modify the production cleanup merely for this verifier.
    result = json.loads((path / "result.json").read_text())
    assert result["actual_training_rows"] == result["actual_training_target_rows"] == len(engine.task.X)
    assert result["actual_validation_rows"] == 0
    assert result["isolation"]["network_isolated"] is True
    assert result["isolation"]["filesystem_isolated"] is True
    # The controlled recipes have no generated/history features. Reconstruct
    # their full-frame inputs through the real frame builder, then prove that
    # raw test rows yield the exact durable predictions from the actual worker.
    frames = engine._frames(member["candidate"], full=True)
    assert len(frames) == 2
    pd.testing.assert_frame_equal(frames[0], engine.task.X)
    pd.testing.assert_frame_equal(frames[1], engine.task.X_test)
    model = pickle.loads((path / "model.pkl").read_bytes())
    reloaded = pickle.loads(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))
    prediction = predict_bundle(reloaded, engine.task.X_test)
    with np.load(path / "predictions.npz", allow_pickle=False) as stored:
        np.testing.assert_allclose(prediction, stored["test_pred"], rtol=1e-7, atol=1e-7)
    final = apply_postprocess(prediction, state.get("postprocess", {"kind": "identity"}))
    with np.load(engine.directory / "final_test_predictions.npz", allow_pickle=False) as stored:
        np.testing.assert_allclose(final, stored["test_pred"], rtol=1e-7, atol=1e-7)
    csv = pd.read_csv(engine.task.output_path, dtype={"sample_key": str}, keep_default_na=False)
    assert list(csv.columns) == ["sample_key", "outcome"]
    assert csv.sample_key.tolist() == engine.task.test.sample_key.astype(str).tolist()
    assert csv.sample_key.tolist()[:3] == ["0009", "NA", "0012"]
    if engine.task.task_type == "classification":
        assert final.shape == (17, 3)
        np.testing.assert_allclose(final.sum(axis=1), 1., atol=1e-6)
        assert csv.outcome.tolist() == np.asarray(engine.task.classes)[final.argmax(axis=1)].tolist()
        # Exercise probability-column mapping too, on the very same real model.
        sample = engine.task.sample_submission[["sample_key"]].copy()
        for label in ("zebra", "amber", "middle"):
            sample[label] = 0.
        probability_task = replace(engine.task, sample_submission=sample, output_kind="class_probabilities")
        probability_path = engine.directory / "class_probability_mapping.csv"
        write_submission(probability_task, final, path=probability_path)
        mapped = pd.read_csv(probability_path, dtype={"sample_key": str}, keep_default_na=False)
        assert list(mapped.columns) == ["sample_key", "zebra", "amber", "middle"]
        for label in ("zebra", "amber", "middle"):
            np.testing.assert_allclose(mapped[label], final[:, list(engine.task.classes).index(label)], atol=1e-7)
    else:
        np.testing.assert_allclose(csv.outcome, final, rtol=1e-7, atol=1e-7)
    if family == "tabm":
        neural = refit["metadata"]["tabm"]
        epochs = primary["best_iteration"]
        assert neural["model"] == "TabM" and neural["neural_model_trained"] is True
        assert neural["full_refit"] is True and neural["validation_labels_used"] is False
        assert neural["stop_reason"] == "fixed_epochs_completed"
        assert neural["fixed_epochs_requested"] == neural["epochs_completed"] == refit["best_iteration"] == epochs
        request = json.loads((path / "request.json").read_text())
        assert request["candidate"]["params"]["max_epochs"] == epochs
    return {"passed": True, "family": family, "trial_id": member["trial_id"],
        "primary_best_iteration": primary.get("best_iteration"), "refit_best_iteration": refit.get("best_iteration"),
        "full_training_rows": len(engine.task.X), "validation_labels_used_for_refit": False,
        "row_count_evidence": "durable actual worker result.json plus refit evidence; transient input.pkl is intentionally deleted",
        "serialized_predictions_equal": True, "csv_order_and_original_class_mapping_verified": True,
        "csv_sha256": sha(engine.task.output_path), "model_sha256": sha(path / "model.pkl"),
        "run_directory": str(engine.directory), "submission_state": submission}


def child_case(package, output, kind, cpu):
    if cpu is not None:
        os.sched_setaffinity(0, {cpu})
    os.nice(19)
    sys.path.insert(0, str(package))
    network = deny_network_keep_local_asyncio()  # Before numpy, torch or Planner imports.
    from frankenml_engine import Engine
    from frankenml_search import sanitize
    from frankenml_sequential import SequentialSearch
    from frankenml_decisions import candidate_decision
    output.mkdir(exist_ok=False)
    input_hashes = prepare_task(output / "normal", kind)
    engine = Engine(output / "normal/task.md", time.monotonic())
    engine.sequential_search = SequentialSearch(engine)
    assert len(engine.confirmation_idx) > 0, "The normal phase must exercise sealed confirmation"
    baselines = [sanitize({"family": "linear", "params": {"alpha": a, "C": 1 / a,
        "max_iter": 1000}, "features": {}, "origin": "builtin", "parent_id": None,
        "hypothesis": "Predeclared tiny verifier baseline"}) for a in (.1, 1., 10.)]
    engine.graph.drafts = baselines
    engine.initial_recipe_keys = {engine.graph.semantic_fingerprint(r) for r in baselines}
    for _ in baselines:
        candidate = engine.sequential_search._next()
        assert candidate is not None and candidate["family"] == "linear"
        engine.sequential_search._fit(candidate, None)
        assert_real_primary(engine.records[-1], engine)
    assert len(engine.records) == len(engine.graph.records) == 3
    context = engine._admission_context()
    anchor = next(r for r in engine.records if r["trial_id"] == context["anchor_trial_id"])
    capture = []
    install_chat_fixture(engine.planner, anchor["trial_id"], capture)
    proposals = engine.planner.propose(engine.task.profile, engine.records, [anchor],
        60., {**context, "max_new_candidates": 1}, evidence_key="3:0")
    write(output / "controlled_chat.json", capture)
    assert len(capture) == len(proposals) == 1, engine.planner.planning_attempt_status()
    proposal = proposals[0]
    assert proposal["family"] == "tabm" and proposal["evidence_audit"]["passed"] is True
    assert proposal["evidence_audit"]["claims_checked"] > 0
    assert engine.graph.enqueue(proposals) == 1
    candidate = engine.sequential_search._next()
    assert candidate is not None and candidate["family"] == "tabm"
    assert engine.graph.semantic_fingerprint(candidate) == engine.graph.semantic_fingerprint(proposal)
    assert candidate["origin"] == "llm" and engine.graph.pending_count == 0
    engine.sequential_search._fit(candidate, None)
    primary = engine.records[-1]
    assert_real_primary(primary, engine)
    assert engine._research_action({"tool": "validate_recipe_pair", "trial_id": primary["trial_id"],
        "baseline_trial_id": anchor["trial_id"], "reason": "Controlled lifecycle own canonical admission"}, automatic=True)
    result = engine.research_results[-1]
    assert result["status"] == "ok", result
    expected = set(context["admission_split_hashes"])
    assert len(expected) >= 2
    for side in ("candidate", "baseline"):
        rows = result["evaluations"][side]
        assert len(rows) == len(expected) and {row["split_hash"] for row in rows} == expected
        assert all(row["status"] == "ok" for row in rows), rows
    assert result["actual_model_fits"] == 2 * len(expected)
    admission = candidate_decision(primary["candidate"], engine._cached_decision_state())
    engine.finalize()  # Unmodified normal quality selection, confirmation, refit and CSV.
    normal = verify_published(engine)
    normal.update(quality_selection_unmodified=True, tabm_admission=admission,
        tabm_primary_trial_id=primary["trial_id"], tabm_primary_score=primary["score"],
        anchor_trial_id=anchor["trial_id"], paired_research_id=result["trial_id"],
        paired_actual_model_fits=result["actual_model_fits"],
        selection_guard=engine.best_state.get("selection_guard"),
        confirmation_rows=len(engine.confirmation_idx),
        confirmation_consumed=bool(engine._supervised_confirmation_consumed))
    assert normal["confirmation_consumed"] is True and normal["selection_guard"]
    if normal["family"] == "tabm":
        assert admission["eligible_for_final_comparison"] is True
    write(output / "normal_quality_selection.json", normal)

    # Empty/malformed provider responses cannot manufacture a candidate or
    # overwrite an incumbent. This uses the same real parser after publication;
    # no adaptive fit or decision is performed after sealed labels are consumed.
    degraded = []
    for mode in ("empty", "malformed"):
        before = sha(engine.task.output_path)
        attempts = []
        install_chat_fixture(engine.planner, anchor["trial_id"], attempts, mode)
        values = engine.planner.propose(engine.task.profile, engine.records[:3], [anchor],
            30., {**context, "max_new_candidates": 1}, evidence_key="transport-contract-" + mode)
        assert values == [] and attempts, engine.planner.planning_attempt_status()
        assert sha(engine.task.output_path) == before
        degraded.append({"mode": mode, "accepted_candidates": 0, "existing_csv_unchanged": True,
                         "calls": len(attempts), "status": engine.planner.planning_attempt_status()})

    forced = None
    if normal["family"] != "tabm":
        prepare_task(output / "forced_branch", kind)
        branch = Engine(output / "forced_branch/task.md", time.monotonic())
        branch.sequential_search = SequentialSearch(branch)
        # Intentional and isolated test intervention; not a production decision
        # nor evidence of a quality win. Reuse the accepted execution recipe.
        branch._supervised_guard_enabled = False
        branch.sequential_search._fit(copy.deepcopy(candidate), None)
        assert_real_primary(branch.records[-1], branch)
        branch.finalize()
        forced = verify_published(branch, require_tabm=True)
        forced.update(scope="forced_learner_execution_branch_coverage_only",
            quality_claim=False, normal_selection=False,
            interventions=["execute the real parsed TabM recipe as the sole success in a new Engine",
                "set _supervised_guard_enabled=False in that separate Engine only"],
            source_proposal_trial_id=primary["trial_id"],
            parent_evidence_scope="reference_ids belong to normal phase; branch makes no admission/lineage claim")
        write(output / "forced_branch_coverage.json", forced)
    for relative, digest in input_hashes.items():
        assert sha(output / "normal" / relative) == digest
    summary = {"passed": True, "task": kind, "normal": normal, "forced_branch": forced,
        "network": network, "degraded_provider_contracts": degraded, "input_sha256": input_hashes,
        "real_tabm_refit_verified": normal["family"] == "tabm" or bool(forced),
        "fixture_scope": "controlled transport and tiny predeclared portfolio; no live-provider/tool-choice or quality benchmark claim",
        "threads": 1, "cpu_affinity": sorted(os.sched_getaffinity(0))}
    write(output / "verification.json", summary)


def clean_child_environment():
    env = {key: os.environ[key] for key in ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR") if key in os.environ}
    env.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", OPENAI_API_KEY="synthetic-fixture-no-credential",
        OPENAI_BASE_URL="https://fixture.invalid/v1", OPENAI_MODEL="controlled-tabm-fixture",
        FRANKEN_THREADS="1", FRANKEN_MEMORY_MB="3072", FRANKEN_SECONDS="600",
        FRANKEN_TRIAL_SECONDS="180", FRANKEN_ENSEMBLE="0", FRANKEN_MAX_MODELS="1",
        FRANKEN_LLM="1", FRANKEN_LLM_FEATURES="0", FRANKEN_SCREENING="0", FRANKEN_REFIT="1",
        FRANKEN_LLM_EXECUTION="sync", FRANKEN_LLM_LOOP="adaptive", FRANKEN_SEED="20261024")
    return env


def verify(archive, output, expected_sha=None, cpu=None, timeout=240.):
    archive, output = archive.resolve(), output.resolve()
    digest = sha(archive)
    if expected_sha is not None and digest != expected_sha:
        raise ValueError("Archive differs from the requested SHA256")
    if cpu is not None and cpu not in os.sched_getaffinity(0):
        raise ValueError("Requested CPU is unavailable")
    output.mkdir(parents=True, exist_ok=False)
    package = output / "package"
    report = {"schema_version": 1, "passed": False, "archive": str(archive),
        "archive_sha256": digest, "python": sys.executable, "verifier_sha256": sha(__file__),
        "live_provider_called": False, "external_dataset_or_test_targets_used": False,
        "scope": "exact-release offline lifecycle contracts, not a performance benchmark", "cases": []}
    try:
        sources = extract_flat_archive(archive, package)
        report["source_sha256"] = sources
        write(output / "verification.json", report)  # Freeze identities before any fit.
        for kind in ("regression", "classification"):
            command = [sys.executable, "-B", str(Path(__file__).resolve()), "--child", kind,
                "--package", str(package), "--output", str(output / kind)]
            if cpu is not None:
                command += ["--cpu", str(cpu)]
            started = time.monotonic()
            with (output / (kind + ".log")).open("w") as log:
                process = subprocess.Popen(command, env=clean_child_environment(), stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
                try:
                    code = process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    # Engine workers start separate sessions. Snapshot owned
                    # descendants before killing the coordinator so they cannot
                    # escape cleanup by reparenting.
                    import psutil
                    try:
                        children = psutil.Process(process.pid).children(recursive=True)
                    except psutil.Error:
                        children = []
                    for child in reversed(children):
                        try:
                            child.terminate()
                        except psutil.Error:
                            pass
                    process.terminate()
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    for child in children:
                        try:
                            if child.is_running():
                                child.kill()
                        except psutil.Error:
                            pass
                    raise RuntimeError(kind + " lifecycle exceeded its outer wall budget") from None
            if code:
                raise RuntimeError(f"{kind} lifecycle failed ({code}); inspect {output / (kind + '.log')}")
            case = json.loads((output / kind / "verification.json").read_text())
            assert case["passed"] is True and case["real_tabm_refit_verified"] is True
            report["cases"].append({**case, "wall_seconds": time.monotonic() - started})
        assert {name: sha(package / name) for name in sources} == sources
        assert sha(archive) == digest
        report.update(passed=True, archive_and_extracted_sources_unchanged=True)
    except BaseException as exc:
        report["error"] = type(exc).__name__ + ": " + str(exc)
        raise
    finally:
        write(output / "verification.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--output", type=Path, required=True, help="New artifact directory")
    parser.add_argument("--cpu", type=int, help="One available CPU chosen by the caller")
    parser.add_argument("--timeout", type=float, default=240., help="Outer seconds per task")
    parser.add_argument("--child", choices=("regression", "classification"), help=argparse.SUPPRESS)
    parser.add_argument("--package", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        if args.package is None:
            parser.error("Child mode requires --package")
        child_case(args.package.resolve(), args.output.resolve(), args.child, args.cpu)
    else:
        if args.archive is None:
            parser.error("--archive is required")
        if args.timeout <= 0:
            parser.error("--timeout must be positive")
        result = verify(args.archive, args.output, args.expected_sha256, args.cpu, args.timeout)
        print(json.dumps({"passed": result["passed"], "cases": len(result["cases"]), "output": str(args.output)}))


if __name__ == "__main__":
    main()
