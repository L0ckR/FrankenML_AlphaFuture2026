#!/usr/bin/env python3
"""Load prepared public task files and split training rows; never fit/score.

Run in a fresh process per source directory, including an extracted old ZIP.
Evaluator paths are never opened or deserialized here.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="*")
    parser.add_argument("--seeds", nargs="+", type=int, default=[20261026, 20261027])
    args = parser.parse_args()
    source = args.source_dir.resolve()
    sys.path.insert(0, str(source))
    import numpy as np
    from frankenml_data import load_task, make_split
    manifest = json.loads(args.manifest.read_text())
    rows = []
    for entry in manifest["cases"]:
        meta, case = entry["metadata"], Path(entry["case_directory"])
        if args.cases and meta["name"] not in args.cases:
            continue
        try:
            expected_hashes = {"task.md": meta["task_sha256"], **meta["case_sha256"]}
            if not all(sha(case / path) == expected for path, expected in expected_hashes.items()):
                raise ValueError("Prepared task input hash mismatch")
            task = load_task(case / "task.md")
            checks = {
                "task_type": task.task_type == meta["task_type"],
                "metric": task.metric == meta["metric"],
                "target": task.target == meta.get("target"),
                "n_features": len(task.X.columns) == meta["n_features"],
                "rows": len(task.X) == meta["train_rows"] and len(task.X_test) == meta["test_rows"],
                "class_vocabulary": task.task_type != "classification" or set(map(str, task.classes)) == set(meta["class_labels"]),
                "unlabeled": task.task_type not in {"clustering", "anomaly_detection"} or task.y is None,
                "text_detected": set(meta.get("text_columns", [])) <= set(task.task_metadata.get("text_columns", [])),
                "group_excluded": not meta.get("group_column") or meta["group_column"] not in task.X,
                "ids_excluded": all(c not in task.X for c in meta["id_columns"]),
                "cluster_count": task.task_type != "clustering" or task.task_metadata.get("n_clusters") == meta["n_clusters"],
            }
            splits = []
            for seed in args.seeds:
                train, valid, info = make_split(task, seed)
                overlap = int(len(np.intersect1d(task.groups[train], task.groups[valid]))) if task.groups is not None else None
                splits.append({"seed": seed, "kind": info["kind"], "split_hash": info["split_hash"],
                    "n_train": len(train), "n_valid": len(valid), "excluded_rows": info.get("excluded_rows"),
                    "group_overlap": overlap, "exact_feature_overlap": info.get("duplicate_overlap"),
                    "missing_train_classes": info.get("missing_train_classes"),
                    "missing_validation_classes": info.get("missing_validation_classes")})
                if overlap:
                    checks["inner_groups_disjoint"] = False
            checks.setdefault("inner_groups_disjoint", True)
            rows.append({"case": meta["name"], "passed": all(checks.values()), "checks": checks,
                "observed": {"task_type": task.task_type, "metric": task.metric, "target": task.target,
                    "n_features": len(task.X.columns), "classes": list(map(str, task.classes)),
                    "output_kind": task.output_kind, "text_columns": task.task_metadata.get("text_columns", []),
                    "group_column": task.task_metadata.get("group_column"), "id_columns": task.id_columns}, "splits": splits})
        except Exception as exc:
            rows.append({"case": meta["name"], "passed": False, "error_type": type(exc).__name__, "error": str(exc)[:1200]})
    expected_cases = set(args.cases) if args.cases else {e["metadata"]["name"] for e in manifest["cases"]}
    result = {"created_utc": datetime.now(timezone.utc).isoformat(), "manifest_sha256": sha(args.manifest),
        "source_directory": str(source), "source_sha256": {p.name: sha(p) for p in sorted(source.glob("frankenml_*.py"))},
        "script_sha256": sha(__file__), "seeds": args.seeds, "cases": rows,
        "models_or_api_called": False, "evaluator_arrays_read": False, "scores_computed": False,
        "passed": {r["case"] for r in rows} == expected_cases and all(r["passed"] for r in rows)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    print(json.dumps({"output": str(args.output), "passed": result["passed"], "cases": [{k: r[k] for k in ("case", "passed", "error") if k in r} for r in rows]}))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
