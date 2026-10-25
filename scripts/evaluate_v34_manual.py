"""Score the frozen manual studies only after both studies and all16 agent slots.

No training, retry, model selection or mutation of earlier evidence is allowed.
Manual inner partitions are the V30 partitions, not the new per-seed partitions;
only their external diagnostic rows are shared with the agent comparison.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import run_v34_comparison as comparison

ROOT = Path(__file__).resolve().parents[1]
MANUAL_PLAN = ROOT / "experiments/v34_source_research_20261024/study_plan.json"
MANUAL_SHA = "3cd1b1dc7df29702ea8a8b47c294928bae2ed53c73ec4fa4b0dd973b1fbefe68"


def verified_barrier(protocol):
    plan, old, base = comparison.verify(protocol, full_runtime=True)
    outcomes = comparison.completed(protocol, plan, old, base)
    comparison.require(comparison.sha(MANUAL_PLAN) == MANUAL_SHA, "Manual protocol changed")
    manual = comparison.read(MANUAL_PLAN)
    helper_path = MANUAL_PLAN.parent / "code/run_study.py"
    comparison.require(comparison.sha(helper_path) == manual["frozen_sha256"][str(helper_path)],
                       "Manual supervisor changed")
    spec = importlib.util.spec_from_file_location("_v34_manual_frozen_supervisor", helper_path)
    helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    receipts = helper.completed(MANUAL_PLAN)
    comparison.require(set(receipts) == set(comparison.CASES), "Both manual receipts required")
    comparison.require(all(manual["cases"][case] == plan["cases"][case] for case in comparison.CASES),
                       "External diagnostic contract differs")
    return plan, base, manual, receipts, outcomes


def evaluate(protocol, output):
    plan, base, manual, receipts, outcomes = verified_barrier(protocol)
    comparison.require(not output.exists(), "Manual final report already exists; no overwrite/retry")
    comparison.write_new(output.with_suffix(".started.json"), {
        "created_utc": comparison.utc(), "manual_protocol_sha256": MANUAL_SHA,
        "agent_protocol_sha256": comparison.sha(protocol), "all18_terminal_processes_retired": True,
        "agent_receipts": {k:v["receipt_sha256"] for k,v in outcomes.items()}, "manual_receipts": receipts})
    # Labels and prediction contents are first opened below this barrier.
    import math
    import numpy as np
    import pandas as pd
    rows = []
    for case in comparison.CASES:
        record = comparison.read(receipts[case]["receipt_path"])
        supervisor = comparison.read(Path(receipts[case]["receipt_path"]).with_name("supervisor.json"))
        meta = manual["cases"][case]
        metrics, error = {}, None
        if record.get("passed") is True and receipts[case].get("passed") is True:
            try:
                comparison.require(comparison.sha(record["prediction_path"]) == record["prediction_sha256"],
                                   "Manual submission changed")
                comparison.require(comparison.sha(meta["evaluator_path"]) == meta["evaluator_sha256"],
                                   "External evaluator changed")
                with np.load(meta["evaluator_path"], allow_pickle=False) as labels:
                    truth, ids = labels["y_true"], labels["row_ids"].astype(str)
                frame, test, _, columns = base.scoring.prediction_frame(record["prediction_path"], meta)
                comparison.require(np.array_equal(test[meta["metadata"]["id_columns"][0]].astype(str).to_numpy(), ids),
                                   "External row identity differs")
                train = pd.read_csv(Path(meta["path"]) / "data/train.csv")
                metrics = base.scoring.metric_values(meta["metadata"], truth, frame[columns].to_numpy(), train, test)
                comparison.require(all(math.isfinite(v) for v in metrics.values()), "Nonfinite external metric")
            except Exception as exc:
                error = base.safe_error(exc)
        rows.append({"case":case, "metrics":metrics, "error":error,
            "metrics_status":"manual_development_diagnostic" if metrics else "unavailable",
            "wall_seconds":supervisor.get("wall_seconds", record.get("wall_seconds")), "llm_calls":0,
            "cpu_seconds_lower_bound":supervisor.get("cpu_seconds_lower_bound"),
            "peak_rss_mb":supervisor.get("peak_rss_mb"),
            "controller_passed":record.get("passed") is True,
            "supervisor_passed":receipts[case].get("passed") is True,
            "terminal_passed":record.get("passed") is True and receipts[case].get("passed") is True,
            "terminal_error":record.get("error") or supervisor.get("failure"),
            "prediction_sha256":record.get("prediction_sha256"), "receipt":receipts[case]})
    result = {"manual_protocol_sha256": MANUAL_SHA, "agent_protocol_sha256":comparison.sha(protocol),
        "all18_terminal_before_external_read":True, "rows":rows, "llm_result":False,
        "same_external_diagnostic_rows":True, "same_internal_partitions_as_new_seeded_agents":False,
        "manual_internal_partitions":"exact frozen V30 fit/valid/confirmation arrays",
        "resource_caveat":"Manual ceiling7200s vs agent3600s; report actual wall/CPU separately, not equal-compute",
        "external_results_used_to_select_v34_code":False,
        "development_only":True, "independent_holdout_or_leaderboard_claimed":False}
    comparison.write_new(output, result)
    print(json.dumps({"report":str(output), "completed":True}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(); evaluate(args.protocol.resolve(), args.output.resolve())
