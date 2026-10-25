#!/usr/bin/env python3
"""Exact-ZIP real-fit whole-blend contract on two controlled synthetic cases.

No provider, external task or test targets. Positive uses the real automatic
weight proposal; negative supplies an explicitly bad fixed recipe as a test
input. No estimator, quality guard, split, outcome or final selection is mocked.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import verify_tabm_lifecycle as shared


def prepare(directory):
    import numpy as np
    import pandas as pd
    directory.mkdir(); (directory / "data").mkdir()
    rng = np.random.default_rng(731933)
    n, nt = 1200, 19
    values = rng.normal(size=(n + nt, 2))
    frame = pd.DataFrame(values, columns=["x", "z"])
    frame.insert(0, "sample_key", [f"row_{i:05d}" for i in range(n + nt)])
    train, test = frame.iloc[:n].copy(), frame.iloc[n:].copy()
    train["outcome"] = values[:n, 0] + .9 * values[:n, 1]
    train.to_csv(directory / "data/train.csv", index=False)
    test.to_csv(directory / "data/test.csv", index=False)
    test[["sample_key"]].assign(outcome=0.).to_csv(directory / "data/sample_submission.csv", index=False)
    pd.DataFrame([{"feature": col, "role": "id" if col == "sample_key" else
        "target" if col == "outcome" else "feature", "dtype": "category" if col == "sample_key" else "numeric"}
        for col in train]).to_csv(directory / "data/data_dictionary.csv", index=False)
    (directory / "task.md").write_text("# Synthetic whole-blend contract\nRegression. Primary metric: RMSE.\n"
        "Target: `outcome`. Identifier: `sample_key`.\nInput files:\n"
        "- `data/train.csv`\n- `data/test.csv`\n- `data/data_dictionary.csv`\n- `data/sample_submission.csv`\n"
        "Write `submission.csv` with columns sample_key,outcome in test row order. Test targets unavailable.\n")
    return {str(p.relative_to(directory)): shared.sha(p) for p in [directory / "task.md", *sorted((directory / "data").glob("*.csv"))]}


def check_case(root, kind):
    import numpy as np
    import pandas as pd
    from frankenml_config import Config
    from frankenml_engine import Engine
    from frankenml_search import sanitize
    from frankenml_decisions import candidate_decision
    from frankenml_ensemble_tools import resolve_automatic_blend
    from frankenml_evidence_memory import sha256
    config = Config(seconds=300, threads=1, memory_mb=4096, llm=False, llm_features=False,
        refit=True, ensemble=True, max_models=2, max_trials=8, trial_seconds=30, max_secondary_fits=40)
    root.mkdir()
    inputs = prepare(root / "task")
    with patch.object(Config, "from_env", return_value=config):
        engine = Engine(root / "task/task.md", time.monotonic())
    assert len(engine.confirmation_idx) > 0
    for index, (column, alpha) in enumerate((("x", .01), ("z", .01), ("x", 50.))):
        candidate = sanitize({"family": "linear", "params": {"alpha": alpha},
            "features": {"selected_columns": [column]}, "origin": "builtin",
            "hypothesis": "Controlled synthetic component contract"})
        record, valid, test = engine.run_trial(candidate, "source_" + str(index), 30.)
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
        joint, valid, test = engine.run_trial(candidate, "negative_joint", 30.)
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
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    if shared.sha(args.archive) != args.expected_sha256:
        raise ValueError("Exact archive SHA mismatch")
    output = args.output.resolve(); output.mkdir(exist_ok=False)
    package = output / "package"
    inventory = shared.extract_flat_archive(args.archive, package)
    sys.path.insert(0, str(package))
    cpu = args.cpu if args.cpu is not None else min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu}); os.nice(19)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["FRANKEN_LLM_TOOLKIT"] = "1"
    network = shared.deny_network_keep_local_asyncio()
    result = {"archive": str(args.archive.resolve()), "archive_sha256": args.expected_sha256,
        "helper_sha256": shared.sha(Path(__file__)), "source_inventory": inventory, "cpu": cpu,
        "network": network, "scope": "Controlled synthetic real-fit functional contract; no quality/live-LLM claim",
        "cases": [], "passed": False}
    started = time.monotonic()
    try:
        for kind in ("positive", "negative"):
            result["cases"].append(check_case(output / kind, kind))
        result["passed"] = True
    finally:
        result["wall_seconds"] = time.monotonic() - started
        shared.write(output / "verification.json", result)
    print(json.dumps({"passed": result["passed"], "cases": len(result["cases"]), "output": str(output)}))


if __name__ == "__main__":
    main()
