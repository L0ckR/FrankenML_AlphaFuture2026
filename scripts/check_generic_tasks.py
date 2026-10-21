#!/usr/bin/env python3
"""Functional transfer checks on fixed synthetic tasks, never a quality guarantee.

No external data or network is used. Test labels live only in this evaluator's
memory until each agent exits, then are saved outside its task directory.
Seeds, generators and budgets are fixed before viewing any model predictions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261021


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def generate_cases():
    """Fixed, independent RNG streams; no release or prediction-dependent choices."""
    for index, name in enumerate(["iid_nonlinear", "binary_probability", "repeated_temporal"]):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, index]))
        binary = name == "binary_probability"
        if name == "repeated_temporal":
            entities, periods = 320, 6
            frame = pd.DataFrame({"cycle_index": np.repeat(np.arange(1, periods + 1), entities),
                                  "size_marker": np.tile(rng.uniform(10, 500, entities), periods),
                                  "group_code": np.tile(rng.choice(["g0", "g1", "g2"], entities), periods),
                                  "stimulus": rng.normal(size=entities * periods)})
            latent = np.tile(rng.normal(0, 4, entities), periods)
            y = (8 + .025 * frame.size_marker.to_numpy() + latent
                 + .6 * frame.cycle_index.to_numpy() + 1.5 * frame.stimulus.to_numpy()
                 + rng.normal(0, .5, len(frame)))
            n_train = entities * (periods - 1)
        else:
            n_train, n_test = 1800, 600
            z = rng.normal(size=(n_train + n_test, 4))
            group = rng.integers(0, 3, len(z))
            frame = pd.DataFrame(z, columns=["input_a", "input_b", "input_c", "input_d"])
            frame["group_code"] = np.asarray(["g0", "g1", "g2"])[group]
            signal = 2.5 * np.sin(z[:, 0]) + 1.4 * z[:, 1] * z[:, 2] + .8 * (group == 1)
            if binary:
                probability = 1 / (1 + np.exp(-signal))
                y = (rng.random(len(z)) < probability).astype(int)
            else:
                y = 4 + signal + .5 * z[:, 3] ** 2 + rng.normal(0, .35, len(z))
            # Missing features exercise imputation without altering hidden targets.
            frame.loc[rng.random(len(frame)) < .015, "input_d"] = np.nan
        frame.insert(0, "sample_key", [f"row_{i:06d}" for i in range(len(frame))])
        train, test = frame.iloc[:n_train].copy(), frame.iloc[n_train:].copy()
        train["outcome"] = y[:n_train]
        yield name, train, test, np.asarray(y[n_train:]), "roc_auc" if binary else "rmse"


def prepare(workspace, train, test, metric, release):
    workspace.mkdir(parents=True)
    data = workspace / "data"
    data.mkdir()
    train.to_csv(data / "train.csv", index=False)
    test.to_csv(data / "test.csv", index=False)
    sample = test[["sample_key"]].copy()
    sample["outcome"] = .5 if metric == "roc_auc" else 0.
    sample.to_csv(data / "sample_submission.csv", index=False)
    rows = []
    for col in train:
        role = "id" if col == "sample_key" else "target" if col == "outcome" else "feature"
        dtype = "category" if col == "group_code" or (col == "outcome" and metric == "roc_auc") else "numeric"
        description = "Synthetic input"
        if col == "cycle_index":
            role, description = "time", "Observation time index; later values are later measurements"
        rows.append({"feature": col, "role": role, "dtype": dtype, "description": description})
    pd.DataFrame(rows).to_csv(data / "data_dictionary.csv", index=False)
    contract = ("Binary classification. Predict the probability of outcome = 1. Positive class: 1."
                if metric == "roc_auc" else "Regression. Predict numeric outcome on its original scale.")
    temporal = ("Rows are repeated entity observations. cycle_index is observation time; "
                "the test contains the next observation period.\n" if "cycle_index" in train else "")
    (workspace / "task.md").write_text(
        f"# Synthetic functional transfer task\n\n{contract}\n{temporal}\n"
        f"Primary metric: {metric.upper()}.\nTarget: `outcome`. Identifier: `sample_key`.\n"
        "Input files, relative to this document:\n"
        "- `data/train.csv`\n- `data/test.csv`\n- `data/data_dictionary.csv`\n"
        "- `data/sample_submission.csv`\n\n"
        "Write `submission.csv` with exactly columns `sample_key,outcome`, matching test row order. "
        "Predictions must be finite. Test targets are unavailable.\n", encoding="utf-8")
    for filename, contents in release.items():
        (workspace / filename).write_bytes(contents)


def evaluate(workspace, train, test, truth, metric, release, returncode, elapsed):
    runtime_path, report_path = workspace / "frankenml_runtime.json", workspace / "frankenml_report.json"
    runtime = json.loads(runtime_path.read_text()) if runtime_path.exists() else {}
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    checks = {"exit_zero": returncode == 0,
              "source_hashes_match_archive": all((workspace / name).read_bytes() == value for name, value in release.items()),
              "test_has_no_target": "outcome" not in pd.read_csv(workspace / "data/test.csv", nrows=0),
              "full_refit_complete": runtime.get("submission_provenance", {}).get("full_refit_complete") is True,
              "submission_verified": runtime.get("submission_verified") is True,
              "llm_disabled": report.get("llm_enabled") is False}
    score = prior_score = None
    error = None
    try:
        pred = pd.read_csv(workspace / "submission.csv", dtype={"sample_key": str})
        checks["schema_and_row_order"] = (list(pred.columns) == ["sample_key", "outcome"]
                                           and pred.sample_key.tolist() == test.sample_key.tolist())
        values = pred.outcome.to_numpy(dtype=float)
        checks["finite"] = bool(np.isfinite(values).all())
        if metric == "roc_auc":
            checks["probabilities_in_unit_interval"] = bool(((values >= 0) & (values <= 1)).all())
            score = float(roc_auc_score(truth, values))
            prior_score = float(roc_auc_score(truth, np.full(len(truth), train.outcome.mean())))
            checks["beats_train_prior"] = score > prior_score
        else:
            score = float(np.sqrt(mean_squared_error(truth, values)))
            prior_score = float(np.sqrt(mean_squared_error(truth, np.full(len(truth), train.outcome.mean()))))
            checks["beats_train_prior"] = score < prior_score
    except Exception as exc:
        checks["prediction_read_and_score"] = False
        error = f"{type(exc).__name__}: {exc}"
    profile_path = Path(report.get("run_directory", workspace)) / "profile.json"
    profile = json.loads(profile_path.read_text()) if profile_path.is_file() else {}
    launch_log = workspace.parent / "launch.log"
    failure_messages = ([line for line in launch_log.read_text().splitlines()
                         if line.startswith(("ValueError:", "TypeError:", "RuntimeError:"))]
                        if returncode != 0 and launch_log.exists() else [])
    return {"metric": metric, "test_score": score, "train_prior_score": prior_score,
            "train_rows": len(train), "test_rows": len(test), "returncode": returncode,
            "wall_seconds": round(elapsed, 3), "checks": checks, "all_checks_pass": all(checks.values()),
            "error": error, "runtime_status": runtime.get("status"),
            "failure_messages": list(dict.fromkeys(failure_messages)),
            "trial_failures": [{"trial_id": item.get("trial_id"), "family": item.get("family"),
                                "error_tail": item.get("error", "").splitlines()[-1:]}
                               for item in runtime.get("training", {}).get("trial_failures", [])],
            "trials_attempted": report.get("trials_attempted"),
            "trials_successful": report.get("trials_successful"),
            "refits_successful": report.get("refits_successful"), "split": report.get("split"),
            "temporal_history_hypothesis": profile.get("temporal_history_hypothesis"),
            "affinity_cpus": runtime.get("affinity_cpus"),
            "submission_sha256": sha256(workspace / "submission.csv") if (workspace / "submission.csv").exists() else None,
            "input_sha256": {name: sha256(workspace / "data" / name)
                             for name in ["train.csv", "test.csv", "sample_submission.csv", "data_dictionary.csv"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "submissions/frankenml_solution_v10_flat.zip")
    parser.add_argument("--output", "--output-root", dest="output", type=Path,
                        default=ROOT / "experiments/local_v10/generic_tasks")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(args.archive) as archive:
        release = {}
        for member in archive.infolist():
            if member.is_dir() or Path(member.filename).name != member.filename:
                raise ValueError("A flat release archive is required")
            release[member.filename] = archive.read(member)
    summary = {"evaluation": "functional_transfer_on_synthetic_tasks",
               "interpretation": "Functional checks against simple train-prior baselines; not a real-world quality guarantee or Boosters score.",
               "generation_seed": SEED, "no_seed_or_parameter_selection": True,
               "test_labels_visible_to_agent": False,
               "test_label_storage": "Evaluator memory until agent exits; saved afterward outside task directory",
               "archive": str(args.archive.resolve()), "archive_sha256": sha256(args.archive),
               "evaluator_sha256": sha256(__file__),
               "release_file_sha256": {name: hashlib.sha256(value).hexdigest() for name, value in release.items()},
               "settings": {"seconds_per_task": 100, "max_trials": 8, "threads": 2, "llm": False}, "tasks": {}}
    env = {key: value for key, value in os.environ.items() if not key.startswith("FRANKEN_")}
    env.update(FRANKEN_LLM="0", FRANKEN_SECONDS="100", FRANKEN_MAX_TRIALS="8", FRANKEN_THREADS="2",
               FRANKEN_SEED="2026", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    for name, train, test, truth, metric in generate_cases():
        output = args.output / name
        workspace = output / "task"
        prepare(workspace, train, test, metric, release)
        print(f"Starting {name}", flush=True)
        start = time.monotonic()
        with (output / "launch.log").open("w") as log:
            process = subprocess.Popen(["taskset", "-c", "2,3", sys.executable, "solution.py", "task.md"],
                                       cwd=workspace, env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                returncode = process.wait(timeout=120)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                returncode = 124
        result = evaluate(workspace, train, test, truth, metric, release, returncode, time.monotonic() - start)
        np.save(output / "evaluator_test_labels.npy", truth)
        result["evaluator_test_labels_sha256"] = sha256(output / "evaluator_test_labels.npy")
        summary["tasks"][name] = result
        summary["all_checks_pass"] = all(value["all_checks_pass"] for value in summary["tasks"].values())
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps({"task": name, **result}), flush=True)
    return 0 if summary["all_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
