#!/usr/bin/env python3
"""Run a flat release against a fixed, external, train-only holdout.

The agent sees a reduced training CSV and unlabeled holdout as test.csv.
Holdout labels are loaded only by this evaluator, after the agent exits.
This is a development estimate, never a Boosters score.
An explicitly supplied outer split is marked diagnostic, not independent.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def fixed_outer_split(path, row_count):
    """Load exact externally frozen row indices without consulting targets."""
    import numpy as np
    path = Path(path).resolve()
    with np.load(path, allow_pickle=False) as saved:
        train, holdout = saved["train"], saved["holdout"]
    for name, rows in (("train", train), ("holdout", holdout)):
        if rows.ndim != 1 or rows.dtype.kind not in "iu" or not len(rows):
            raise ValueError(f"{name} must contain a nonempty one-dimensional integer index")
        if rows.min() < 0 or rows.max() >= row_count or len(np.unique(rows)) != len(rows):
            raise ValueError(f"{name} indices must be unique and within the source table")
    if len(np.intersect1d(train, holdout)) or len(train) + len(holdout) != row_count:
        raise ValueError("Fixed train and holdout must be disjoint and cover the full source table")
    metadata = {"kind": "fixed_external_npz", "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "train_rows": len(train), "holdout_rows": len(holdout),
                "diagnostic": True, "independent_holdout": False,
                "interpretation": "Diagnostic replay of a supplied fixed split; no claim of new independent validation"}
    sidecar = path.with_suffix(".json")
    if sidecar.exists():
        metadata["supplied_protocol"] = json.loads(sidecar.read_text())
        metadata["supplied_protocol_sha256"] = hashlib.sha256(sidecar.read_bytes()).hexdigest()
    return train, holdout, metadata


def evaluate(task, holdout, output, protocol, returncode, wall_seconds):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import f1_score, mean_squared_error
    workspace = output / "task"
    result = {**protocol, "returncode": returncode, "wall_seconds": wall_seconds}
    if returncode == 0:
        pred = pd.read_csv(workspace / "submission.csv", dtype={c: str for c in task.id_columns})
        expected = task.train.iloc[holdout]
        if list(pred.columns) != task.id_columns + [task.target] or len(pred) != len(expected):
            raise ValueError("Invalid submission shape/schema")
        for col in task.id_columns:
            if not np.array_equal(pred[col].astype(str).to_numpy(), expected[col].astype(str).to_numpy()):
                raise ValueError("Submission identifiers were reordered")
        if task.task_type == "regression":
            score = float(np.sqrt(mean_squared_error(expected[task.target], pred[task.target])))
        else:
            score = float(f1_score(expected[task.target], pred[task.target], average="macro"))
        result.update(metric=task.metric, outer_score=score, holdout_rows=len(holdout))
        result["runtime"] = json.loads((workspace / "frankenml_runtime.json").read_text())
        result["report"] = json.loads((workspace / "frankenml_report.json").read_text())
    (output / "result.json").write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps({key: result.get(key) for key in ["metric", "outer_score", "returncode", "wall_seconds"]}), flush=True)
    return returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["regression", "classification"])
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "experiments/local_v8/benchmarks")
    parser.add_argument("--seconds", type=int, default=900)
    parser.add_argument("--trials", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261021)
    parser.add_argument("--outer-split", type=Path,
                        help="Frozen NPZ containing train/holdout row indices; marks this run diagnostic, not independent")
    parser.add_argument("--evaluate-existing", action="store_true", help="Score an already completed run without rerunning training")
    args = parser.parse_args()
    import numpy as np
    import pandas as pd
    from sklearn.metrics import f1_score, mean_squared_error
    from frankenml_data import load_task, make_split

    task = load_task(ROOT / "official" / f"{args.task}_task.md")
    if args.outer_split is None:
        train, holdout, split = make_split(task, seed=args.seed)
    else:
        train, holdout, split = fixed_outer_split(args.outer_split, len(task.train))
    output = args.output_root / args.name / args.task
    if args.evaluate_existing:
        protocol = json.loads((output / "protocol.json").read_text())
        runtime = json.loads((output / "task/frankenml_runtime.json").read_text())
        split = np.load(output / "outer_split.npz")
        return evaluate(task, split["holdout"], output, protocol, runtime["exit_code"], runtime["wall_seconds"])
    output.mkdir(parents=True, exist_ok=False)
    workspace = output / "task"
    workspace.mkdir()
    subdir = "regression" if args.task == "regression" else "multiclass"
    data = workspace / subdir / "participants"
    data.mkdir(parents=True)
    task.train.iloc[train].to_csv(data / "train.csv", index=False)
    task.train.iloc[holdout].drop(columns=[task.target]).to_csv(data / "test.csv", index=False)
    sample = task.train.iloc[holdout][task.id_columns].copy()
    sample[task.target] = task.train[task.target].iloc[train[0]]
    sample.to_csv(data / "sample_submission.csv", index=False)
    shutil.copy2(ROOT / "official" / subdir / "participants/data_dictionary.csv", data)
    shutil.copy2(task.task_path, workspace / "task.md")
    archive = args.archive.resolve()
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            if member.is_dir() or Path(member.filename).name != member.filename:
                raise ValueError("Only flat release archives are supported")
            (workspace / member.filename).write_bytes(z.read(member))
    np.savez_compressed(output / "outer_split.npz", train=train, holdout=holdout)
    protocol = {
        "evaluation": "diagnostic_fixed_external_holdout" if args.outer_split else "external_train_only_holdout",
        "boosters_score": None,
        "llm": "disabled_no_organizer_credentials", "archive": str(archive),
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "source_train_sha256": hashlib.sha256((ROOT / "official" / subdir / "participants/train.csv").read_bytes()).hexdigest(),
        "split": split, "budget_seconds": args.seconds,
        "max_trials": args.trials, "threads": args.threads,
    }
    if args.outer_split:
        protocol.update(diagnostic=True, independent_holdout=False,
                        holdout_labels_visible_to_agent=False,
                        holdout_scoring="Evaluator only, after the agent process exits")
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2))
    env = os.environ.copy()
    env.update(FRANKEN_LLM="0", FRANKEN_SECONDS=str(args.seconds),
               FRANKEN_MAX_TRIALS=str(args.trials), FRANKEN_THREADS=str(args.threads))
    for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
        env[key] = str(args.threads)
    start = time.monotonic()
    with (output / "launch.log").open("w") as log:
        run = subprocess.run([sys.executable, "solution.py", "task.md"], cwd=workspace,
                             env=env, stdout=log, stderr=subprocess.STDOUT,
                             timeout=args.seconds + 45)
    return evaluate(task, holdout, output, protocol, run.returncode, time.monotonic() - start)


if __name__ == "__main__":
    raise SystemExit(main())
