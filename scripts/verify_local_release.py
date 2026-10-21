#!/usr/bin/env python3
"""Verify completed public runs against an exact release and preserve evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    import numpy as np
    import pandas as pd
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "submissions/frankenml_solution_v8_flat.zip")
    parser.add_argument("--version", default="v8", help="Run-directory prefix, e.g. v9")
    parser.add_argument("--run-suffix", default="final")
    parser.add_argument("--output", type=Path, help="Directory for preserved verification evidence")
    args = parser.parse_args()
    archive = args.archive.resolve()
    destination = args.output or ROOT / "experiments" / f"local_{args.version}" / "public_final"
    destination.mkdir(exist_ok=True, parents=True)
    summary = {"archive": str(archive), "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
               "platform_score": None, "target_score_confirmed": False, "tasks": {}}
    for task, subdir, target in [("regression", "regression", "site_eui"),
                                 ("classification", "multiclass", "attack_cat")]:
        run = ROOT / "runs" / f"{args.version}_{task}_{args.run_suffix}"
        report = json.loads((run / "frankenml_report.json").read_text())
        runtime = json.loads((run / "frankenml_runtime.json").read_text())
        expected = pd.read_csv(ROOT / "official" / subdir / "participants/test.csv", dtype={"id": str})
        train = pd.read_csv(ROOT / "official" / subdir / "participants/train.csv")
        prediction = pd.read_csv(run / "submission.csv", dtype={"id": str})
        checks = {
            "exit_code_zero": runtime["exit_code"] == 0,
            "trained_submission_verified": runtime["submission_verified"],
            "full_refit_complete": report["submission_provenance"]["full_refit_complete"],
            "columns": list(prediction.columns) == ["id", target],
            "row_count": len(prediction) == len(expected),
            "ids_and_order": prediction.id.tolist() == expected.id.tolist(),
            "no_missing": not prediction.isna().any().any(),
            "memory_limit": runtime["peak_process_tree_rss_mb"] <= runtime["memory_limit_mb"],
            "wall_limit": runtime["wall_seconds"] <= runtime["budget_seconds"] + 2,
        }
        if task == "regression":
            checks["finite_predictions"] = bool(np.isfinite(prediction[target]).all())
        else:
            checks["known_classes"] = bool(prediction[target].isin(train[target].unique()).all())
        with zipfile.ZipFile(archive) as z:
            checks["exact_release_sources"] = all((run / n).read_bytes() == z.read(n) for n in z.namelist())
        source_run = Path(report["run_directory"])
        refits = json.loads((source_run / "refits.json").read_text())
        successful = [r for r in refits if r["status"] == "ok"]
        checks["refit_uses_all_training_rows"] = bool(successful) and all(
            r["actual_training_rows"] == len(train) for r in successful)
        task_out = destination / task
        task_out.mkdir(exist_ok=True)
        for filename in ["submission.csv", "frankenml_report.json", "frankenml_runtime.json", "launch.log"]:
            shutil.copy2(run / filename, task_out / filename)
        for filename in ["selection.json", "refits.json", "config.json", "events.jsonl", "split.npz"]:
            if (source_run / filename).is_file():
                shutil.copy2(source_run / filename, task_out / filename)
        result = {"checks": checks, "passed": all(checks.values()), "rows": len(prediction),
                  "metric": report["metric"], "internal_validation_score": report["selection"]["score"],
                  "trials_successful": report["trials_successful"], "trials_attempted": report["trials_attempted"],
                  "refits_successful": report["refits_successful"], "wall_seconds": runtime["wall_seconds"],
                  "peak_memory_mb": runtime["peak_process_tree_rss_mb"],
                  "llm_enabled": report["llm_enabled"], "llm_response_observed": report["llm_response_observed"]}
        summary["tasks"][task] = result
        (task_out / "checks.json").write_text(json.dumps(result, indent=2))
    summary["passed"] = all(t["passed"] for t in summary["tasks"].values())
    (destination / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
