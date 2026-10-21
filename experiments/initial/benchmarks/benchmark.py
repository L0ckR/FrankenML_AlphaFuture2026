"""Nested evaluation using only the organizer's public TRAIN labels.

Stage 1 creates a development task whose hidden test is the outer holdout.
The real agent sees development train + outer features, never outer labels.
Choose/freeze an agent configuration from INTERNAL metrics before score_outer.
No official test labels or leaderboard feedback are used anywhere.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
INPUT_FILES = ("task.md", "train.csv", "test.csv", "data_dictionary.csv", "sample_submission.csv")
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from frankenml.data import load_task, make_split
from frankenml.metrics import score_predictions, metric_summary
from frankenml.journal import atomic_json


def source_hash():
    h = hashlib.sha256()
    for p in sorted([ROOT / "solution.py"] + list((ROOT / "frankenml").glob("*.py"))):
        h.update(p.name.encode()); h.update(p.read_bytes())
    return h.hexdigest()


def prepare():
    sealed = ROOT / "benchmarks" / "sealed"
    sealed.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": 2026, "source_sha256": source_hash(), "tasks": {}}
    for kind in ("regression", "classification"):
        task = load_task(ROOT / "data" / kind / "task.md")
        train_idx, holdout_idx, info = make_split(task, seed=2026)
        destination = ROOT / "benchmarks" / "work" / kind / "template"
        destination.mkdir(parents=True, exist_ok=True)
        train = task.train.iloc[train_idx].reset_index(drop=True)
        test = task.train.iloc[holdout_idx][task.test.columns].reset_index(drop=True)
        train.to_csv(destination / "train.csv", index=False)
        test.to_csv(destination / "test.csv", index=False)
        task.dictionary.to_csv(destination / "data_dictionary.csv", index=False)
        sample = pd.DataFrame({c: test[c].values for c in task.id_columns})
        sample[task.target] = task.classes[0] if task.task_type == "classification" else 0.
        sample = sample[list(task.sample_submission.columns)]
        sample.to_csv(destination / "sample_submission.csv", index=False)
        text = task.description
        for name in ("train.csv", "test.csv", "data_dictionary.csv", "sample_submission.csv"):
            text = re.sub(r"`[^`\n]*?" + re.escape(name) + r"`", "`" + name + "`", text)
        (destination / "task.md").write_text(text, encoding="utf-8")
        # This directory is never sent to a worker or included in the task folder.
        np.savez_compressed(sealed / f"{kind}_outer.npz", y=task.y[holdout_idx],
                            train_idx=train_idx, holdout_idx=holdout_idx)
        manifest["tasks"][kind] = {"development_rows": len(train), "outer_rows": len(test),
                                     "metric": task.metric, "classes": task.classes,
                                     "outer_split": info, "task_directory": str(destination)}
    atomic_json(ROOT / "benchmarks" / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def run(policy: str, seconds: int, max_trials: int, tag: str | None = None, refit: bool = True):
    tag = tag or policy
    results = []
    for kind in ("regression", "classification"):
        destination = ROOT / "benchmarks" / "work" / kind / tag
        if destination.exists():
            raise FileExistsError(f"Use a new experiment tag; refusing to mix artifacts: {destination}")
        destination.mkdir(parents=True, exist_ok=True)
        template = destination.parent / "template"
        for name in INPUT_FILES:
            shutil.copyfile(template / name, destination / name)
        env = os.environ.copy()
        env.update(FRANKEN_SECONDS=str(seconds), FRANKEN_MAX_TRIALS=str(max_trials),
                   FRANKEN_POLICY=policy, FRANKEN_THREADS="8", FRANKEN_LLM="0",
                   FRANKEN_MEMORY_MB="6500", FRANKEN_REFIT="1" if refit else "0")
        log = ROOT / "benchmarks" / f"{tag}_{kind}.log"
        before_hash = source_hash()
        with log.open("w") as out:
            completed = subprocess.run([str(ROOT / ".venv/bin/python"), str(ROOT / "solution.py"),
                                        str(destination / "task.md")], cwd=ROOT, env=env,
                                       stdout=out, stderr=subprocess.STDOUT, timeout=seconds + 45)
        row = {"task": kind, "tag": tag, "policy": policy, "budget_seconds": seconds,
               "max_trials": max_trials, "returncode": completed.returncode,
               "code_sha256": before_hash, "code_sha256_after": source_hash()}
        if row["code_sha256"] != row["code_sha256_after"]:
            raise RuntimeError("Source changed during an experiment; this is not a comparable formal run")
        report_path = destination / "frankenml_report.json"
        if report_path.exists():
            report = json.loads(report_path.read_text())
            row.update(internal_score=(report.get("selection") or {}).get("score"),
                       single_model_score=(report.get("selection") or {}).get("single_best_score"),
                       successful_trials=report["trials_successful"], attempts=report["trials_attempted"],
                       first_submission_seconds=report["first_submission_seconds"],
                       run_directory=report["run_directory"], validation=report["split"],
                       llm_available=report["llm_available"])
        runtime_path = destination / "frankenml_runtime.json"
        if runtime_path.exists():
            row["runtime"] = json.loads(runtime_path.read_text())
        results.append(row)
        atomic_json(ROOT / "benchmarks" / f"{tag}_summary.json", results)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    return results


def freeze(tags, selected):
    rows = []
    for tag in tags:
        rows.extend(json.loads((ROOT / "benchmarks" / f"{tag}_summary.json").read_text()))
    if selected not in tags:
        raise ValueError("Selected tag must have been evaluated")
    for row in rows:
        if row.get("runtime", {}).get("status") != "completed" or row.get("runtime", {}).get("returncode") != 0:
            raise RuntimeError("Cannot freeze an unsuccessful experiment")
        if row.get("code_sha256") != source_hash():
            raise RuntimeError("All compared experiments must use the same source")
    payload = {"selected_tag": selected, "tags": tags, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "source_sha256": source_hash(), "selection_evidence": rows,
               "basis": "Internal validation only. Outer labels have not been used for selecting this configuration."}
    atomic_json(ROOT / "benchmarks" / "freeze.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def score_outer():
    freeze_path = ROOT / "benchmarks" / "freeze.json"
    if not freeze_path.exists():
        raise RuntimeError("Freeze the configuration before revealing outer-holdout metrics")
    frozen = json.loads(freeze_path.read_text())
    results = []
    for tag in frozen["tags"]:
        for kind in ("regression", "classification"):
            directory = ROOT / "benchmarks" / "work" / kind / tag
            task = load_task(directory / "task.md")
            with np.load(ROOT / "benchmarks" / "sealed" / f"{kind}_outer.npz") as z:
                y = z["y"]
            report = json.loads((directory / "frankenml_report.json").read_text())
            run_dir = Path(report["run_directory"])
            pred_path = run_dir / "final_test_predictions.npz"
            source = "full_refit"
            if not pred_path.exists():
                pred_path = run_dir / "selected_predictions.npz"
                source = "validation_models"
            with np.load(pred_path, allow_pickle=False) as z:
                pred = z["test_pred"]
            row = {"tag": tag, "task": kind, "selected_before_reveal": tag == frozen["selected_tag"],
                   "metric": task.metric, "score": score_predictions(y, pred, task.metric),
                   "rows": len(y), "prediction_source": source,
                   "diagnostics": metric_summary(y, pred, task.task_type, task.metric, task.classes)}
            results.append(row)
    output = ROOT / "benchmarks" / "outer_results.json"
    atomic_json(output, results)
    # Diagnostic class supports may be NumPy scalars. Reuse the same checked
    # serialization as the evidence file instead of failing after saving it.
    print(output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "run", "freeze", "score_outer"])
    parser.add_argument("--policy", default="graph", choices=["portfolio", "greedy", "graph"])
    parser.add_argument("--seconds", type=int, default=600)
    parser.add_argument("--max-trials", type=int, default=12)
    parser.add_argument("--tag")
    parser.add_argument("--tags", nargs="*")
    parser.add_argument("--selected")
    parser.add_argument("--no-refit", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "run":
        run(args.policy, args.seconds, args.max_trials, args.tag, not args.no_refit)
    elif args.action == "freeze":
        freeze(args.tags, args.selected)
    else:
        score_outer()

