#!/usr/bin/env python3
"""Bounded exact-archive synthetic training, refit and publication contracts.

No external task rows or held-out labels, provider calls, estimator mocks or
decision overrides. The sole Config seam fixes this verifier's small budget.
Individual builtin recipes deliberately cover learner branches; that is not a
claim of spontaneous LLM choice or comparative model quality.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
HELPERS = ROOT / "versions/v33_adaptive_evidence/scripts"
sys.path.insert(0, str(HELPERS))
import verify_tabm_lifecycle as shared
import verify_whole_blend_v33 as blend


def process_identity(pid):
    path = Path('/proc') / str(pid)
    try:
        stat = (path / 'stat').read_text().rsplit(')', 1)[1].split()
        return {'pid': pid, 'start_ticks': stat[19],
            'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            'namespace': str((path / 'ns/pid').readlink())}
    except (FileNotFoundError, ProcessLookupError):
        return None


def retired_proofs(paths):
    proofs = []
    current = process_identity(os.getpid())
    for path in paths:
        proof = json.loads(path.read_text())
        assert proof['all_registered_and_observed_owned_processes_retired'] is True
        assert not proof['remaining'] and proof['receipts_modified'] is False
        for identity in proof['processes']:
            assert identity['namespace'] == current['namespace'] and identity['boot_id'] == current['boot_id']
            assert process_identity(identity['pid']) != identity, identity
        proofs.append({'path': str(path.resolve()), 'sha256': shared.sha(path), 'series': proof['series']})
    assert {proof['series'] for proof in proofs} == {'v36', 'manual'}
    return proofs


def prepare_history(task):
    import numpy as np
    import pandas as pd
    hashes = shared.prepare_task(task, "regression")
    train = pd.read_csv(task / "data/train.csv", keep_default_na=False)
    test = pd.read_csv(task / "data/test.csv", keep_default_na=False)
    for frame, is_train in ((train, True), (test, False)):
        rows = np.arange(len(frame))
        frame["period"] = 2000 + rows // 100 if is_train else 2006
        frame["entity"] = rows % 20
        frame["site_kind"] = rows % 3
        if is_train:
            frame["outcome"] = .2 * (frame.period - 2000) + .1 * frame.entity + 2 * frame.x + .7 * frame.z
    train.to_csv(task / "data/train.csv", index=False)
    test.to_csv(task / "data/test.csv", index=False)
    dictionary = pd.read_csv(task / "data/data_dictionary.csv")
    dictionary = pd.concat([dictionary, pd.DataFrame([
        {"feature": "period", "role": "time", "dtype": "numeric"},
        {"feature": "entity", "role": "feature", "dtype": "numeric"},
        {"feature": "site_kind", "role": "feature", "dtype": "numeric"},
    ])], ignore_index=True)
    dictionary.to_csv(task / "data/data_dictionary.csv", index=False)
    return {name: shared.sha(task / name) for name in hashes}


def learner_case(output, name, kind, recipe):
    import numpy as np
    from frankenml_config import Config
    from frankenml_engine import Engine
    from frankenml_search import sanitize, fingerprint
    output.mkdir()
    inputs = (prepare_history(output / "task") if name == "history_residual" else
              shared.prepare_task(output / "task", kind))
    config = Config(seconds=240, threads=1, memory_mb=4096, llm=False,
        llm_features=False, screening=False, refit=True, ensemble=False,
        max_models=1, max_trials=2, trial_seconds=35, max_secondary_fits=8)
    with patch.object(Config, "from_env", return_value=config):
        engine = Engine(output / "task/task.md", time.monotonic())
    candidate = sanitize({**copy.deepcopy(recipe), "origin": "builtin",
        "hypothesis": "Predeclared synthetic learner execution contract; no quality claim"})
    shared.write(output / "recipe_locked_before_fit.json", candidate)
    started = time.monotonic()
    primary_id = "t000_" + fingerprint(candidate)[:8]
    primary, valid, test = engine.run_trial(candidate, primary_id, 35.)
    shared.assert_real_primary(primary, engine)
    if name == "history_residual":
        assert engine.split_info["kind"].startswith("temporal"), engine.split_info
        assert primary["metadata"]["temporal_history"]["enabled"] is True
        assert primary["metadata"]["residual_loss"] == "fair"
    objective = candidate.get("params", {}).get("objective")
    if objective:
        assert primary["metadata"]["training_objective"] == objective
        assert valid.shape[1] == 3
        np.testing.assert_allclose(valid.sum(axis=1), 1., atol=1e-7)
    engine.records.append(primary)
    engine.successes.append((primary, valid, test))
    engine.graph.observe(primary)
    engine.finalize()
    published = shared.verify_published(engine, require_tabm=candidate["family"] == "tabm")
    assert engine.planner.calls == 0
    for relative, digest in inputs.items():
        assert shared.sha(output / "task" / relative) == digest
    refit = engine.refitted_models[primary_id]
    if objective:
        assert refit["metadata"]["training_objective"] == objective
    return {"name": name, "task_type": kind, "passed": True,
        "candidate": candidate, "input_sha256": inputs,
        "primary": {key: primary.get(key) for key in ("score", "elapsed_seconds", "metadata",
            "actual_training_rows", "actual_validation_rows", "worker_started", "training_completed")},
        "refit": {key: refit.get(key) for key in ("elapsed_seconds", "metadata", "actual_training_rows",
            "actual_validation_rows", "worker_started", "training_completed", "refit_completion")},
        "publication": published, "provider_calls": 0, "wall_seconds": time.monotonic() - started}


def blend_case(root, kind):
    import numpy as np
    import pandas as pd
    from frankenml_config import Config
    from frankenml_engine import Engine
    from frankenml_search import sanitize, fingerprint
    from frankenml_decisions import candidate_decision
    from frankenml_ensemble_tools import resolve_automatic_blend
    from frankenml_evidence_memory import sha256
    config = Config(seconds=300, threads=1, memory_mb=4096, llm=False, llm_features=False,
        refit=True, ensemble=True, max_models=2, max_trials=8, trial_seconds=30, max_secondary_fits=40)
    root.mkdir()
    inputs = blend.prepare(root / "task")
    with patch.object(Config, "from_env", return_value=config):
        engine = Engine(root / "task/task.md", time.monotonic())
    assert len(engine.confirmation_idx) > 0
    for index, (column, alpha) in enumerate((("x", .01), ("z", .01), ("x", 50.))):
        candidate = sanitize({"family": "linear", "params": {"alpha": alpha},
            "features": {"selected_columns": [column]}, "origin": "builtin",
            "hypothesis": "Controlled synthetic component contract"})
        record, valid, test = engine.run_trial(candidate, f"t{index:03d}_" + fingerprint(candidate)[:8], 30.)
        assert record["status"] == "ok", record.get("error")
        assert record["worker_started"] and record["training_completed"]
        engine.records.append(record); engine.successes.append((record, valid, test)); engine.graph.observe(record)
    context = engine._admission_context()
    anchor = next(r for r in engine.records if r["trial_id"] == context["anchor_trial_id"])
    weak = max(engine.records[:2], key=lambda record: record["score"])
    assert weak["score"] > anchor["score"], (weak["score"], anchor["score"])
    engine.select()
    before = len(engine.records)
    if kind == "positive":
        planned = copy.deepcopy(engine._automatic_blend_plan())
        assert planned is not None
        assert engine._fit_automatic_blend()
        joint = engine.records[-1]
        assert joint["candidate"] == planned["candidate"]
    else:
        candidate = resolve_automatic_blend([anchor["trial_id"], weak["trial_id"]], [.001, .999], engine.records, "regression")
        shared.write(root / "negative_recipe_locked_before_fits.json", candidate)
        joint, valid, test = engine.run_trial(candidate, "t003_" + fingerprint(candidate)[:8], 30.)
        assert joint["status"] == "ok", joint.get("error")
        engine.records.append(joint); engine.successes.append((joint, valid, test)); engine.graph.observe(joint)
        assert engine._research_action({"tool": "validate_recipe_pair", "trial_id": joint["trial_id"],
            "baseline_trial_id": anchor["trial_id"], "reason": "Controlled negative joint-recipe test"}, automatic=True)
    assert len(engine.records) == before + 1
    assert joint["status"] == "ok" and joint["origin"] == "builtin"
    assert joint["metadata"]["fit_capacity_complete"] is True
    paired = [r for r in engine.research_results if r.get("tool") == "validate_recipe_pair"
        and r.get("action", {}).get("trial_id") == joint["trial_id"]]
    assert len(paired) == 1 and paired[0]["status"] == "ok", paired
    for side in ("baseline", "candidate"):
        for row in paired[0]["evaluations"][side]:
            assert row["status"] == "ok" and row["completion_evidence"]["complete"]
            source = json.loads((engine.directory / "research_fits" / row["fit_trial_id"] / "evidence.json").read_text())
            assert row["source_record_sha256"] == sha256(source)
            assert source["training_completed"] and source["worker_started"]
    state = engine._cached_decision_state()
    admission = candidate_decision(joint["candidate"], state)
    assert admission["eligible_for_final_comparison"] == (kind == "positive"), admission
    assert not candidate_decision(weak["candidate"], state)["eligible_for_final_comparison"]
    engine.finalize()
    selected = [m["trial_id"] for m in engine.best_state["members"]]
    assert selected == ([joint["trial_id"]] if kind == "positive" else [anchor["trial_id"]]), engine.best_state
    assert engine._supervised_confirmation_consumed
    refit_plan = json.loads((engine.directory / "refit_plan.json").read_text())
    assert refit_plan["status"] == "complete_selection_published", refit_plan
    refits = [r for r in engine.refit_records if r.get("status") == "ok"]
    assert len(refits) == 1 and refits[0]["actual_training_rows"] == len(engine.task.X)
    assert refits[0]["refit_completion"]["complete"]
    if kind == "positive":
        assert refits[0]["candidate"]["ensemble"] == joint["candidate"]["ensemble"]
    submission = pd.read_csv(engine.task.output_path, dtype={"sample_key": str})
    assert submission.sample_key.tolist() == engine.task.test.sample_key.astype(str).tolist()
    assert np.isfinite(submission.outcome.to_numpy()).all()
    assert engine.planner.calls == 0
    return {"case": kind, "passed": True, "input_sha256": inputs, "run_directory": str(engine.directory),
        "anchor": {"trial_id": anchor["trial_id"], "score": anchor["score"]},
        "weak_component": {"trial_id": weak["trial_id"], "score": weak["score"]},
        "joint": {"trial_id": joint["trial_id"], "score": joint["score"], "candidate": joint["candidate"]},
        "paired": paired[0], "admission": admission, "selected_ids": selected,
        "refit_plan": refit_plan, "submission_sha256": shared.sha(engine.task.output_path),
        "provider_calls": 0, "confirmation": engine.best_state["selection_guard"]["decision"]}



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=15)
    parser.add_argument("--retirement-proof", type=Path, action="append", required=True)
    args = parser.parse_args()
    retirement = retired_proofs(args.retirement_proof)
    if shared.sha(args.archive) != args.expected_sha256:
        raise ValueError("Exact archive SHA mismatch")
    output = args.output.resolve()
    output.mkdir(exist_ok=False)
    (output / "validator_source.py").write_bytes(Path(__file__).read_bytes())
    sources = shared.extract_flat_archive(args.archive, output / "package")
    sys.path.insert(0, str(output / "package"))
    os.sched_setaffinity(0, {args.cpu})
    os.nice(19)
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "1"
    os.environ["FRANKEN_LLM_TOOLKIT"] = "1"
    network = shared.deny_network_keep_local_asyncio()
    cases = [
        ("lightgbm_regression", "regression", {"family": "lightgbm", "params": {"n_estimators": 24, "num_leaves": 7}}),
        ("lightgbm_multiclass", "classification", {"family": "lightgbm", "params": {"n_estimators": 24, "num_leaves": 7, "objective": "multiclass"}}),
        ("lightgbm_ova", "classification", {"family": "lightgbm", "params": {"n_estimators": 24, "num_leaves": 7, "objective": "multiclassova"}}),
        ("catboost_classification", "classification", {"family": "catboost", "params": {"iterations": 20, "depth": 3}}),
        ("xgboost_regression", "regression", {"family": "xgboost", "params": {"n_estimators": 20, "max_depth": 3}}),
        ("history_residual", "regression", {"family": "lightgbm", "params": {"n_estimators": 24, "num_leaves": 7, "residual_loss": "fair"},
            "features": {"temporal_history": {"time_column": "period", "keys": [["entity", "site_kind"]], "smoothing": 5., "residual_baseline": "last_mean"}}}),
        ("tabm_regression", "regression", {"family": "tabm", "params": dict(shared.TABM_PARAMS)}),
        ("tabm_classification", "classification", {"family": "tabm", "params": dict(shared.TABM_PARAMS)}),
    ]
    report = {"passed": False, "archive": str(args.archive.resolve()), "archive_sha256": args.expected_sha256,
        "source_sha256": sources, "helper_sha256": shared.sha(__file__),
        "retirement_proofs": retirement, "validator_process": process_identity(os.getpid()),
        "dependency_helpers": {str(p.relative_to(ROOT)): shared.sha(p) for p in
            (HELPERS / "verify_tabm_lifecycle.py", HELPERS / "verify_whole_blend_v33.py")},
        "network": network, "cpu_affinity": sorted(os.sched_getaffinity(0)), "threads": 1,
        "live_provider_calls": 0, "external_task_rows_used": False, "external_test_targets_used": False,
        "scope": "Controlled synthetic real estimator/worker/full-data refit/publication contract only; not LLM choice or task quality",
        "cases": [], "failures": [], "predeclared_learner_cases": cases}
    shared.write(output / "verification.json", report)
    started = time.monotonic()
    try:
        for name, kind, recipe in cases:
            print("START " + name, flush=True)
            try:
                report["cases"].append(learner_case(output / name, name, kind, recipe))
            except Exception as error:
                report["failures"].append({"case": name, "error": repr(error), "traceback": traceback.format_exc()})
                shared.write(output / "verification.json", report)
                raise
            shared.write(output / "verification.json", report)
            print("PASS " + name, flush=True)
        for kind in ("positive", "negative"):
            print("START whole_blend_" + kind, flush=True)
            report["cases"].append(blend_case(output / ("whole_blend_" + kind), kind))
            shared.write(output / "verification.json", report)
            print("PASS whole_blend_" + kind, flush=True)
        report["passed"] = True
    finally:
        report["wall_seconds"] = time.monotonic() - started
        # Each unique evidence file is one real worker invocation; nested
        # ensembles may contain several estimators, so do not conflate counts.
        fits = []
        for path in sorted(output.glob("*/task/frankenml_runs/*/**/evidence.json")):
            record = json.loads(path.read_text())
            if record.get("training_completed") is True:
                fits.append({"path": str(path), "sha256": shared.sha(path),
                    "trial_id": record.get("trial_id"), "family": record.get("candidate", {}).get("family"),
                    "purpose": record.get("purpose"), "full_refit": record.get("purpose") == "full_refit", "elapsed_seconds": record.get("elapsed_seconds")})
        report["real_worker_fits"] = fits
        report["real_worker_fit_count"] = len(fits)
        shared.write(output / "verification.json", report)
    print(json.dumps({"passed": report["passed"], "cases": len(report["cases"]),
        "worker_fits": len(fits), "wall_seconds": report["wall_seconds"], "output": str(output)}))


if __name__ == "__main__":
    main()
