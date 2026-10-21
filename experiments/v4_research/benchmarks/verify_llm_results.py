"""Portable verification of the six frozen LLM comparison runs.

No agent imports, model fitting, generated-code execution, provider requests or
pickle loading occur here. The default verifier reads only archive-relative
reference/evidence files and recomputes RMSE/Macro-F1 directly with sklearn.
--prepare-reference is an explicit, separate operation for the working project
after the internal comparison has been committed. It is the only mode that reads
raw training/test CSV inputs or original execution-local outer-array paths.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time

LOCAL_ROOT = Path(__file__).resolve().parents[1]
TASKS = ("regression", "classification")
VARIANTS = ("offline", "legacy", "adaptive")
TOLERANCE = 1e-10
REFERENCE_PREFIX = "benchmarks/reference"


class VerificationError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise VerificationError(message)


def safe_name(value):
    require(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", value),
            "Invalid experiment tag or series")
    return value


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def load_json(path):
    def invalid_constant(value):
        raise VerificationError(f"Non-finite JSON constant: {value}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=invalid_constant)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix="." + path.name, dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class Archive:
    def __init__(self, root):
        self.root = Path(root).resolve()

    def path(self, relative):
        require(isinstance(relative, str) and relative and "\\" not in relative,
                "Expected a portable relative artifact path")
        path = Path(relative)
        require(not path.is_absolute() and ".." not in path.parts,
                "Absolute paths and parent traversal cannot locate archive artifacts")
        result = (self.root / path).resolve()
        require(result.is_relative_to(self.root), "Artifact resolves outside the archive")
        return result

    def relative(self, path):
        return Path(path).resolve().relative_to(self.root).as_posix()

    def json(self, relative):
        return load_json(self.path(relative))

    def hash(self, relative):
        return digest(self.path(relative))

    def array(self, relative):
        import numpy as np
        with np.load(self.path(relative), allow_pickle=False) as saved:
            return {key: saved[key] for key in saved.files}


def core_files(root):
    return sorted([root / "solution.py", *(root / "frankenml").glob("*.py")])


def core_hash(root):
    value = hashlib.sha256()
    paths = core_files(root)
    require(len(paths) > 1 and all(path.is_file() for path in paths), "Core Python sources are missing")
    for path in paths:
        value.update(path.name.encode())
        value.update(path.read_bytes())
    return value.hexdigest()


def indices(value, name):
    import numpy as np
    values = np.asarray(value)
    require(values.ndim == 1 and values.dtype.kind in "iu", f"{name} must be a vector of integer indices")
    values = values.astype(np.int64)
    require(len(np.unique(values)) == len(values) and (values >= 0).all(), f"{name} contains duplicate/negative indices")
    return values


def split_digest(train_idx, valid_idx):
    import numpy as np
    return hashlib.sha256(np.asarray(train_idx, dtype="<i8").tobytes() +
                          np.asarray(valid_idx, dtype="<i8").tobytes()).hexdigest()


def json_lines(path):
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise VerificationError(f"Malformed completed JSONL line {number}: {path.name}") from error
    return rows


def close(a, b):
    return (isinstance(a, (int, float)) and isinstance(b, (int, float))
            and math.isfinite(a) and math.isfinite(b) and abs(a - b) <= TOLERANCE)


def independent_score(y, prediction, metric, classes):
    """Use sklearn directly; never import the agent's scorer or postprocessor."""
    import numpy as np
    from sklearn.metrics import f1_score, mean_squared_error
    truth = np.asarray(y)
    pred = np.asarray(prediction, dtype=np.float64)
    require(truth.ndim == 1 and len(truth) > 0 and np.isfinite(truth).all(), "Invalid reference labels")
    require(pred.ndim in (1, 2) and pred.shape[0] == len(truth) and np.isfinite(pred).all(), "Prediction shape/finite gate failed")
    if metric == "rmse":
        require(not classes and (pred.ndim == 1 or pred.shape[1] == 1), "RMSE requires one prediction per row")
        return math.sqrt(float(mean_squared_error(truth.astype(np.float64), pred.reshape(-1))))
    require(metric == "macro_f1", "This public-task verifier supports exactly RMSE and Macro-F1")
    count = len(classes)
    require(count > 1 and np.equal(truth, np.floor(truth)).all() and (truth >= 0).all() and (truth < count).all(),
            "Reference class encoding is not aligned with every protocol class")
    if pred.ndim == 2:
        require(pred.shape[1] == count, "Probability columns differ from the protocol class order")
        require((pred >= -1e-8).all() and (pred <= 1 + 1e-8).all()
                and np.allclose(pred.sum(axis=1), 1., atol=1e-4, rtol=0), "Invalid class probabilities")
        labels = pred.argmax(axis=1)
    else:
        require(np.equal(pred, np.floor(pred)).all() and (pred >= 0).all() and (pred < count).all(),
                "One-dimensional class predictions must be aligned encoded labels")
        labels = pred.astype(np.int64)
    return float(f1_score(truth.astype(np.int64), labels, average="macro",
                          labels=list(range(count)), zero_division=0))


def metric_record(scope, task, tag, trial_id, y, pred, metric, classes, recorded):
    score = independent_score(y, pred, metric, classes)
    deltas = {name: score - value if isinstance(value, (int, float)) and math.isfinite(value) else None
              for name, value in recorded.items()}
    return {"scope": scope, "task": task, "tag": tag, "trial_id": trial_id,
            "metric": metric, "rows": len(y), "class_count": len(classes) if classes else None,
            "recomputed_score": score, "recorded_scores": recorded, "deltas": deltas,
            "maximum_absolute_delta": max(abs(value) for value in deltas.values()) if deltas and all(value is not None for value in deltas.values()) else None,
            "passed": bool(deltas) and all(value is not None and abs(value) <= TOLERANCE for value in deltas.values())}


def load_bundle(archive, series, tags=None, expected_source=None, require_development=True):
    series = safe_name(series)
    protocol_name = f"validation/protocol_{series}.json"
    inner_name = f"benchmarks/{series}_inner_comparison.json"
    protocol, inner = archive.json(protocol_name), archive.json(inner_name)
    require(protocol.get("series") == inner.get("series") == series, "Protocol/comparison series mismatch")
    source = core_hash(archive.root)
    require(expected_source is None or source == expected_source, "Core source differs from --expected-source-sha256")
    require(protocol["source_sha256"] == inner["source_sha256"] == source, "Protocol/inner/core source hashes differ")
    require(protocol.get("status") == "source_and_protocol_frozen", "Missing formal source/protocol freeze")
    require(archive.hash("benchmarks/llm_benchmark.py") == protocol["harness_sha256"], "Frozen comparison harness differs")
    require(archive.hash("docs/llm_protocol.md") == protocol["protocol_document_sha256"], "Frozen protocol document differs")
    snapshot_name = protocol.get("source_snapshot", "benchmarks/frozen_llm_source")
    snapshot = archive.path(snapshot_name)
    require(core_hash(snapshot) == source, "Frozen source snapshot differs from the current core")
    require({p.relative_to(snapshot).as_posix() for p in core_files(snapshot)}
            == {p.relative_to(archive.root).as_posix() for p in core_files(archive.root)},
            "Frozen source file inventory differs")
    require(digest(snapshot / "requirements.txt") == archive.hash("requirements.txt"),
            "Requirements differ from the frozen snapshot")
    require(protocol.get("independent_test") is False and inner.get("independent_test") is False,
            "Reused development data must not be presented as independent")
    require(inner.get("selection_stage") == "pre_outer_internal_selection" and inner.get("outer_arrays_loaded") is False,
            "The original internal selection stage is missing or relabelled")
    require(inner.get("official_score") is False, "The local internal proxy is not an official score")
    selected_tags = list(inner["tags"])
    require(len(selected_tags) == 3 and len(set(selected_tags)) == 3, "Exactly three primary tags are required")
    for tag in selected_tags:
        safe_name(tag)
    require(tags is None or set(tags) == set(selected_tags) and len(tags) == len(selected_tags), "--tags differ from the committed internal comparison")
    require(set(protocol["variants"]) == set(VARIANTS) and set(protocol["tasks"]) == set(TASKS), "Unexpected primary experimental design")
    rows, summaries = [], {}
    for tag in selected_tags:
        summary_name = f"benchmarks/{tag}_summary.json"
        payload = archive.json(summary_name)
        require(archive.hash(summary_name) == inner["summary_sha256"][tag], "Summary changed after the internal selection commit")
        require(payload.get("tag") == tag and payload.get("series") == series and payload.get("pilot") is False,
                "Pilot or inconsistent tag entered the primary comparison")
        require(payload["source_sha256"] == source and payload["harness_sha256"] == protocol["harness_sha256"],
                "Summary code/harness hash mismatch")
        require(payload["common_settings"] == protocol["common_settings"], "Primary resource/transport settings differ")
        enabled = payload["variant"] != "offline"
        require(payload.get("variant_settings") == {"llm_enabled": enabled,
                "loop": "adaptive" if payload["variant"] == "adaptive" else "legacy",
                "features_enabled": enabled}, "Primary variant settings differ")
        require(payload.get("independent_test") is False and payload.get("outer_arrays_loaded") is False,
                "Primary summary claims access to independent/outer labels")
        require(len(payload["runs"]) == 2 and {row["task"] for row in payload["runs"]} == set(TASKS),
                "Each primary variant must contain exactly two finished tasks")
        summaries[tag] = payload
        for row in payload["runs"]:
            require(row["tag"] == tag and row["variant"] == payload["variant"] and row["variant"] in VARIANTS,
                    "Run identity/variant mismatch")
            require(row.get("status") == "completed" and row.get("completion_passed") is True,
                    "A primary run did not complete its gates")
            require(bool(row.get("gates")) and all(value is True for value in row["gates"].values()),
                    "A committed primary completion gate failed")
            require(row["code_sha256"] == row["code_sha256_after"] == source, "Source changed during a primary run")
            expected_task = f"benchmarks/work/{row['task']}/{tag}"
            require(row["task_directory"] == expected_task, "Unexpected primary task directory")
            run = archive.path(row["run_directory"])
            parent = archive.path(expected_task + "/frankenml_runs")
            require(run.parent == parent, "Run directory is not the canonical task-local archive path")
            spec = protocol["reference"]["tasks"][row["task"]]
            require(row["input_sha256"] == spec["input_sha256"], "Task input hashes differ from the frozen template")
            require(row["split_hash"] == spec["expected_inner_split_hash"], "Primary inner split changed")
            rows.append(row)
    require(len(rows) == 6 and {payload["variant"] for payload in summaries.values()} == set(VARIANTS),
            "Missing or duplicated primary variant")
    development = None
    development_name = f"benchmarks/{series}_development_comparison.json"
    if require_development or archive.path(development_name).is_file():
        development = archive.json(development_name)
        require(development.get("series") == series and development["source_sha256"] == source
                and set(development["tags"]) == set(selected_tags),
                "Development comparison source/tags differ from the frozen primary runs")
        require(development.get("selection_stage") == "post_outer_development_selection"
                and development.get("evaluation_scope") == "reused_development_holdout"
                and development.get("independent_test") is False
                and development.get("independent_quality_estimate") is None
                and development.get("official_score") is False and development.get("outer_arrays_loaded") is True,
                "Outer results must be explicitly labelled post-outer development selection")
        require(development["pre_outer_selected_tag"] == inner["selected_tag"]
                and development["pre_outer_selected_variant"] == inner["selected_variant"]
                and development["pre_outer_comparison_sha256"] == archive.hash(inner_name),
                "The initial internal choice was not preserved unchanged")
    return {"protocol": protocol, "inner": inner, "development": development, "rows": rows,
            "summaries": summaries, "source_sha256": source, "tags": selected_tags,
            "protocol_name": protocol_name, "inner_name": inner_name, "development_name": development_name,
            "source_snapshot": snapshot_name}


def check_original_evidence_hashes(archive, rows):
    for row in rows:
        require(row.get("evidence_sha256"), "Run has no committed evidence hashes")
        for path, expected in row["evidence_sha256"].items():
            require(archive.hash(path) == expected, f"Original evidence hash mismatch: {path}")


def identifier_digest(rows, columns):
    value = hashlib.sha256()
    count = 0
    for row in rows:
        require(all(column in row and row[column] is not None for column in columns), "Missing identifier column/value")
        value.update((json.dumps([row[column] for column in columns], ensure_ascii=False, separators=(",", ":")) + "\n").encode())
        count += 1
    return value.hexdigest(), count


def preparation_inventory(archive, bundle):
    paths = set(core_files(archive.root))
    for name in ("requirements.txt", "benchmarks/llm_benchmark.py", "docs/llm_protocol.md",
                 bundle["protocol_name"], bundle["inner_name"]):
        path = archive.path(name)
        require(path.is_file(), f"Required research artifact is absent: {name}")
        paths.add(path)
    if archive.path(bundle["development_name"]).is_file():
        paths.add(archive.path(bundle["development_name"]))
    for tag in bundle["tags"]:
        paths.add(archive.path(f"benchmarks/{tag}_summary.json"))
    for row in bundle["rows"]:
        paths.update(archive.path(path) for path in row["evidence_sha256"])
        run = archive.path(row["run_directory"])
        paths.update(path for path in run.rglob("*") if path.is_file() and path.suffix in {".json", ".jsonl", ".npz", ".py", ".log", ".txt"})
        log = archive.path(f"benchmarks/{row['tag']}_{row['task']}.log")
        if log.is_file():
            paths.add(log)
    snapshot = archive.path(bundle["source_snapshot"])
    paths.update(core_files(snapshot))
    paths.add(snapshot / "requirements.txt")
    return [{"path": archive.relative(path), "sha256": digest(path), "bytes": path.stat().st_size}
            for path in sorted(paths)]


def prepare_reference(archive, series, tags=None, expected_source=None):
    """Materialize only evaluation labels/indices after the six-run commitment."""
    import numpy as np
    bundle = load_bundle(archive, series, tags, expected_source, require_development=False)
    check_original_evidence_hashes(archive, bundle["rows"])
    output = archive.path(REFERENCE_PREFIX)
    require(not output.exists(), "Reference evidence already exists; it cannot be silently replaced")
    archive.path("benchmarks").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".llm_reference_stage_", dir=archive.path("benchmarks")) as temporary:
        staging = Path(temporary)
        task_specs = {}
        for kind in TASKS:
            row = next(row for row in bundle["rows"] if row["task"] == kind and row["variant"] == "offline")
            spec = bundle["protocol"]["reference"]["tasks"][kind]
            task = archive.path(row["task_directory"])
            for filename, expected in spec["input_sha256"].items():
                require(digest(task / filename) == expected, "Offline raw inputs differ from the frozen template")
            split = archive.array(row["run_directory"] + "/split.npz")
            train_idx, valid_idx = indices(split["train_idx"], "train_idx"), indices(split["valid_idx"], "valid_idx")
            require(not np.intersect1d(train_idx, valid_idx).size, "Inner train/validation indices overlap")
            require(split_digest(train_idx, valid_idx) == spec["expected_inner_split_hash"], "Offline split bytes do not match the protocol")
            classes, target = spec["classes"], spec["target"]
            class_map = {str(value): index for index, value in enumerate(classes)}
            require(len(class_map) == len(classes), "Class labels are ambiguous after CSV string serialization")
            values = []
            with (task / "train.csv").open(newline="", encoding="utf-8-sig") as stream:
                records = csv.DictReader(stream)
                require(target in (records.fieldnames or []), "Target column is absent from the offline training CSV")
                for record in records:
                    require(target in record and record[target] is not None, "Missing training target")
                    if classes:
                        require(record[target] in class_map, "A raw class label is absent from the protocol encoding")
                        values.append(class_map[record[target]])
                    else:
                        values.append(float(record[target]))
            y = np.asarray(values, dtype=np.int64 if classes else np.float64)
            require(len(y) == spec["development_rows"] and np.isfinite(y).all(), "Offline target count/finite gate failed")
            require(max(train_idx.max(initial=-1), valid_idx.max(initial=-1)) < len(y), "Inner split index exceeds the raw training data")
            require(np.array_equal(np.sort(np.r_[train_idx, valid_idx]), np.arange(len(y))),
                    "Inner split does not partition the complete development training data")
            inner_file = staging / f"{kind}_inner.npz"
            np.savez_compressed(inner_file, y=y[valid_idx], valid_idx=valid_idx, train_idx=train_idx)
            # This execution-local path is used only during explicit preparation.
            original_outer = Path(spec["outer_array_path"])
            require(digest(original_outer) == spec["outer_array_sha256"], "Original revealed outer arrays changed")
            outer_file = staging / f"{kind}_outer.npz"
            shutil.copyfile(original_outer, outer_file)
            with np.load(outer_file, allow_pickle=False) as saved:
                outer_y = saved["y"]
                require(outer_y.ndim == 1 and len(outer_y) == spec["outer_rows"] and np.isfinite(outer_y).all(), "Invalid revealed outer reference")
            with (task / "sample_submission.csv").open(newline="", encoding="utf-8-sig") as stream:
                columns = next(csv.reader(stream))
            require(target in columns and len(set(columns)) == len(columns), "Invalid submission schema")
            id_columns = [column for column in columns if column != target]
            with (task / "test.csv").open(newline="", encoding="utf-8-sig") as stream:
                id_hash, count = identifier_digest(csv.DictReader(stream), id_columns)
            require(count == spec["outer_rows"], "Comparison feature row count differs")
            task_specs[kind] = {
                "metric": spec["metric"], "target": target, "classes": classes,
                "inner_rows": len(valid_idx), "outer_rows": len(outer_y),
                "inner_split_hash": spec["expected_inner_split_hash"],
                "raw_train_sha256": spec["input_sha256"]["train.csv"],
                "raw_test_sha256": spec["input_sha256"]["test.csv"],
                "submission_columns": columns, "identifier_columns": id_columns,
                "identifier_order_sha256": id_hash,
                "identifier_hash_encoding": "sha256 of newline-separated compact UTF-8 JSON lists of lexical identifiers",
                "inner_path": f"{REFERENCE_PREFIX}/{kind}_inner.npz",
                "outer_path": f"{REFERENCE_PREFIX}/{kind}_outer.npz",
            }
        files = [{"path": f"{REFERENCE_PREFIX}/{path.name}", "sha256": digest(path), "bytes": path.stat().st_size}
                 for path in sorted(staging.glob("*.npz"))]
        manifest = {
            "schema_version": 1, "created_utc": utc_now(), "series": series, "tags": bundle["tags"],
            "source_sha256": bundle["source_sha256"], "harness_sha256": bundle["protocol"]["harness_sha256"],
            "source_snapshot": bundle["source_snapshot"],
            "protocol_sha256": archive.hash(bundle["protocol_name"]),
            "inner_comparison_sha256": archive.hash(bundle["inner_name"]),
            "requirements_sha256": archive.hash("requirements.txt"),
            "core_python_file_count": len(core_files(archive.root)),
            "requirements_in_core_source_hash": False,
            "selection_stage_at_preparation": "after_committed_internal_comparison",
            "evaluation_scope": "reused_development_holdout", "independent_test": False,
            "original_outer_was_already_used_for_development_selection": True,
            "files": files, "tasks": task_specs, "artifact_files": preparation_inventory(archive, bundle),
            "raw_training_csv_included": False, "raw_test_csv_included": False,
        }
        atomic_json(staging / "manifest.json", manifest)
        require(not output.exists(), "Reference destination appeared during preparation")
        os.replace(staging, output)
    return {"status": "prepared", "manifest": f"{REFERENCE_PREFIX}/manifest.json",
            "reference_files": 4, "source_sha256": bundle["source_sha256"], "tags": bundle["tags"],
            "independent_test": False, "api_calls": 0, "training_runs": 0}


def verify_file_list(archive, files):
    paths = [item["path"] for item in files]
    require(len(set(paths)) == len(paths), "Duplicate paths in a hash manifest")
    for item in files:
        path = archive.path(item["path"])
        require(path.is_file() and path.stat().st_size == item["bytes"] and digest(path) == item["sha256"],
                f"File hash/size mismatch: {item['path']}")


def verify_reference(archive, bundle):
    import numpy as np
    manifest = archive.json(f"{REFERENCE_PREFIX}/manifest.json")
    require(manifest["source_sha256"] == bundle["source_sha256"]
            and manifest["harness_sha256"] == bundle["protocol"]["harness_sha256"]
            and manifest["protocol_sha256"] == archive.hash(bundle["protocol_name"])
            and manifest["inner_comparison_sha256"] == archive.hash(bundle["inner_name"]),
            "Reference manifest belongs to different code or commitments")
    require(manifest.get("series") == bundle["protocol"]["series"] and manifest.get("independent_test") is False
            and set(manifest["tags"]) == set(bundle["tags"])
            and manifest.get("source_snapshot") == bundle["source_snapshot"], "Reference data provenance is inconsistent")
    require(manifest["requirements_sha256"] == archive.hash("requirements.txt"), "Requirements changed after reference preparation")
    expected_paths = {f"{REFERENCE_PREFIX}/{kind}_{split}.npz" for kind in TASKS for split in ("inner", "outer")}
    require({item["path"] for item in manifest["files"]} == expected_paths, "Reference array layout is not canonical")
    verify_file_list(archive, manifest["files"])
    verify_file_list(archive, manifest["artifact_files"])
    result = {}
    for kind in TASKS:
        spec = manifest["tasks"][kind]
        original = bundle["protocol"]["reference"]["tasks"][kind]
        require(spec["classes"] == original["classes"] and spec["metric"] == original["metric"]
                and spec["target"] == original["target"], "Reference target/metric/class order changed")
        require(spec["inner_path"] == f"{REFERENCE_PREFIX}/{kind}_inner.npz" and spec["outer_path"] == f"{REFERENCE_PREFIX}/{kind}_outer.npz",
                "Reference paths must be the canonical archive paths")
        inner, outer = archive.array(spec["inner_path"]), archive.array(spec["outer_path"])
        require(archive.hash(spec["outer_path"]) == original["outer_array_sha256"],
                "Portable outer labels differ from the previously revealed frozen bytes")
        train_idx, valid_idx = indices(inner["train_idx"], "reference train_idx"), indices(inner["valid_idx"], "reference valid_idx")
        require(split_digest(train_idx, valid_idx) == spec["inner_split_hash"] == original["expected_inner_split_hash"], "Reference split hash differs")
        require(np.array_equal(np.sort(np.r_[train_idx, valid_idx]), np.arange(original["development_rows"])),
                "Reference split does not partition the frozen development data")
        require(len(inner["y"]) == len(valid_idx) == spec["inner_rows"] and len(outer["y"]) == spec["outer_rows"] == original["outer_rows"], "Reference target lengths differ")
        require(np.isfinite(inner["y"]).all() and np.isfinite(outer["y"]).all(), "Reference target contains non-finite values")
        if spec["classes"]:
            for values in (inner["y"], outer["y"]):
                require(np.equal(values, np.floor(values)).all() and (values >= 0).all() and (values < len(spec["classes"])).all(), "Reference encoded class is out of range")
            expected_counts = original["expected_inner_split"].get("class_distributions", {}).get("validation")
            if expected_counts is not None:
                require(np.bincount(inner["y"].astype(int), minlength=len(spec["classes"])).tolist() == expected_counts,
                        "Reference validation class supports differ from the frozen split")
        result[kind] = {"spec": spec, "inner": inner, "outer": outer}
    return manifest, result


def verify_submission(archive, row, reference, pred):
    import numpy as np
    spec = reference["spec"]
    path = row["task_directory"] + "/submission.csv"
    with archive.path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == spec["submission_columns"], "Submission column order changed")
        records = list(reader)
    order_hash, count = identifier_digest(records, spec["identifier_columns"])
    require(count == spec["outer_rows"] and order_hash == spec["identifier_order_sha256"],
            "Submission lexical identifiers/order do not match the original test features")
    values = [record[spec["target"]] for record in records]
    if spec["identifier_columns"]:
        require(len({tuple(record[column] for column in spec["identifier_columns"]) for record in records}) == count,
                "Submission identifiers are not unique")
    if spec["classes"]:
        prediction = np.asarray(pred)
        labels = prediction.argmax(axis=1) if prediction.ndim == 2 else prediction.astype(int)
        require(values == [str(spec["classes"][int(i)]) for i in labels], "CSV class labels differ from the scored prediction artifact")
    else:
        require(np.allclose(np.asarray(values, dtype=np.float64), np.asarray(pred).reshape(-1), atol=TOLERANCE, rtol=0),
                "CSV regression values differ from the scored prediction artifact")
    require(archive.hash(path) == row["submission_validation"]["sha256"], "Submission hash differs from runtime validation")
    return {"rows": count, "lexical_identifier_order_verified": True, "prediction_matches_submission": True}


def verify_run(archive, bundle, row, reference):
    import numpy as np
    run = row["run_directory"]
    report = archive.json(run + "/report.json")
    require(report == archive.json(row["task_directory"] + "/frankenml_report.json"), "Task-level and canonical run reports differ")
    runtime = archive.json(row["task_directory"] + "/frankenml_runtime.json")
    config, trials, selection = archive.json(run + "/config.json"), archive.json(run + "/trials.json"), archive.json(run + "/selection.json")
    require(runtime == row["runtime"], "Runtime record differs from committed summary")
    common = bundle["protocol"]["common_settings"]
    enabled = row["variant"] != "offline"
    loop = "adaptive" if row["variant"] == "adaptive" else "legacy"
    require(runtime.get("status") == "completed" and runtime.get("returncode") == 0 and row.get("returncode") == 0,
            "Supervisor/engine did not finish successfully")
    require(0 <= runtime["wall_seconds"] <= common["seconds"] + .5 and runtime["budget_seconds"] == common["seconds"], "Wall-clock budget failed")
    require(runtime["threads"] == common["threads"] == 8 and 0 < len(runtime["affinity_cpus"]) <= 8,
            "CPU limit/affinity record failed")
    require(runtime.get("memory_monitor_available") is True and runtime["memory_limit_mb"] == common["memory_limit_mb"]
            and 0 < runtime["peak_process_tree_rss_mb"] <= common["memory_limit_mb"], "Memory budget failed")
    expected_config = {"seconds": common["seconds"], "max_trials": common["max_trials"], "seed": common["seed"],
                       "threads": 8, "memory_mb": common["memory_limit_mb"], "policy": common["policy"],
                       "llm": enabled, "refit": common["refit"], "ensemble": common["ensemble"]}
    require(all(config.get(key) == value for key, value in expected_config.items()), "Actual run configuration differs from common settings")
    require(len(trials) == report["trials_attempted"] <= common["max_trials"], "Trial count/budget failed")
    require(report.get("llm_enabled") == enabled and report["metric"] == reference["spec"]["metric"], "LLM/metric mismatch")
    usage = report["llm_usage"]
    require(all(key in usage and usage[key] == value for key, value in row["llm_usage"].items()),
            "Committed safe LLM usage differs from the canonical report")
    require(usage["loop"] == loop and usage["features_enabled"] == enabled
            and usage["api_format"] == common["api_format"] and usage["thinking_mode"] == common["thinking_mode"]
            and usage["model_requested"] == common["model_requested"] and usage["proxy_enabled"] is True,
            "LLM mode/model/transport mismatch")
    require(usage["max_calls"] == common["max_calls"] and 0 <= usage["calls_attempted"] <= common["max_calls"]
            and usage["max_output_tokens"] == common["max_output_tokens"]
            and 0 <= usage["output_budget_charged"] <= common["max_output_tokens"], "LLM call/output-token budget failed")
    events = json_lines(archive.path(run + "/llm_events.jsonl"))
    requests = [event for event in events if event.get("event") == "request"]
    responses = [event for event in events if event.get("event") == "response"]
    parsed = [event for event in responses if event.get("status") == "ok"]
    require(len(requests) == usage["calls_attempted"], "Actual request events differ from calls_attempted")
    require(len(parsed) == usage["successful_calls"] and len(responses) == len(requests),
            "Completed LLM response events differ from the recorded attempts/parsed responses")
    if not enabled:
        require(not requests and not usage["successful_calls"], "Offline control contacted a provider")
    require([event.get("call") for event in requests] == list(range(1, len(requests) + 1))
            and [event.get("call") for event in responses] == list(range(1, len(responses) + 1)),
            "Request/response call identifiers are missing or duplicated")
    trained_llm = sum(trial.get("origin") == "llm" and trial.get("training_started") is True for trial in trials)
    treatment = not enabled or usage["successful_calls"] > 0 and trained_llm > 0
    require(row["llm_treatment_verified"] == treatment, "LLM treatment attribution differs from actual trial evidence")
    require(row["selection_eligible"] == treatment, "Completed run eligibility differs from observed LLM treatment")
    require(enabled or not any(trial.get("feature_executed") for trial in trials),
            "Offline control executed an LLM feature transformation")
    split = archive.array(run + "/split.npz")
    train_idx, valid_idx = indices(split["train_idx"], "run train_idx"), indices(split["valid_idx"], "run valid_idx")
    require(np.array_equal(train_idx, reference["inner"]["train_idx"]) and np.array_equal(valid_idx, reference["inner"]["valid_idx"]),
            "Run train/validation indices differ from portable reference")
    require(split_digest(train_idx, valid_idx) == row["split_hash"] == report["split_hash"], "Actual split bytes mismatch")
    metrics, successful_scores = [], {}
    seen = set()
    for trial in trials:
        trial_id = safe_name(trial["trial_id"])
        require(trial_id not in seen, "Duplicate trial IDs")
        seen.add(trial_id)
        trial_directory = run + "/trials/" + trial_id
        evidence = archive.json(trial_directory + "/evidence.json")
        require(evidence["status"] == trial["status"] and evidence["split_hash"] == row["split_hash"], "Trial evidence status/split mismatch")
        require(evidence.get("origin") == trial.get("origin") and evidence.get("training_started") == trial.get("training_started"),
                "Trial origin/training attribution differs")
        require(trial.get("origin") in {"builtin", "llm"}, "Trial has unknown origin attribution")
        if trial["status"] != "ok":
            continue
        require(trial.get("training_started") is True, "Successful trial lacks confirmed training evidence")
        prediction = archive.array(trial_directory + "/predictions.npz")["valid_pred"]
        metric = metric_record("trial_inner", row["task"], row["tag"], trial_id, reference["inner"]["y"], prediction,
                               report["metric"], reference["spec"]["classes"],
                               {"trials.json": trial.get("score"), "evidence.json": evidence.get("score")})
        metrics.append(metric)
        successful_scores[trial_id] = metric["recomputed_score"]
    require(successful_scores and len(successful_scores) == report["trials_successful"], "Successful trial count differs")
    selected = archive.array(run + "/selected_predictions.npz")
    require(np.array_equal(indices(selected["valid_idx"], "selected valid_idx"), valid_idx), "Selected prediction validation order changed")
    inner_rows = [entry for entry in bundle["inner"]["runs"] if entry["tag"] == row["tag"] and entry["task"] == row["task"]]
    require(len(inner_rows) == 1, "Missing/duplicate inner comparison row")
    metrics.append(metric_record("selected_inner", row["task"], row["tag"], None,
                                  reference["inner"]["y"], selected["valid_pred"], report["metric"], reference["spec"]["classes"],
                                  {"summary": row["internal_score"], "report": report["selection"]["score"],
                                   "selection.json": selection["score"], "inner_comparison": inner_rows[0]["internal_score"]}))
    best_single = min(successful_scores.values()) if report["metric"] == "rmse" else max(successful_scores.values())
    require(close(best_single, selection["single_best_score"]) and close(best_single, row["single_model_score"])
            and selection["single_best_trial"] in successful_scores
            and close(successful_scores[selection["single_best_trial"]], best_single), "Recorded best single is not the best successfully scored trial")
    final_name = run + "/final_test_predictions.npz"
    if not archive.path(final_name).is_file():
        final_name = run + "/selected_predictions.npz"
    require(row["prediction_artifact"] == final_name, "Summary references a noncanonical final prediction file")
    final_pred = archive.array(final_name)["test_pred"]
    outer_rows = [entry for entry in bundle["development"]["runs"] if entry["tag"] == row["tag"] and entry["task"] == row["task"]]
    require(len(outer_rows) == 1, "Missing/duplicate development comparison row")
    require(outer_rows[0]["development_rows"] == len(reference["outer"]["y"])
            and outer_rows[0].get("prediction_matches_submission") is True
            and outer_rows[0]["selection_eligible"] == row["selection_eligible"],
            "Development result row count/prediction/eligibility metadata differs")
    metrics.append(metric_record("outer", row["task"], row["tag"], None,
                                  reference["outer"]["y"], final_pred, report["metric"], reference["spec"]["classes"],
                                  {"development_comparison": outer_rows[0]["development_score"]}))
    submission = verify_submission(archive, row, reference, final_pred)
    return {"task": row["task"], "tag": row["tag"], "variant": row["variant"],
            "successful_trials_verified": len(successful_scores), "metrics": metrics,
            "request_events": len(requests), "calls_attempted": usage["calls_attempted"],
            "parsed_responses": len(parsed), "llm_treatment_verified": treatment,
            "feature_executed_trials": sum(t.get("feature_executed") is True for t in trials),
            "feature_applied_trials": sum(t.get("feature_applied") is True for t in trials),
            "runtime_wall_seconds": runtime["wall_seconds"], "submission": submission,
            "selection_eligible": row["selection_eligible"],
            "internal_score": metrics[-2]["recomputed_score"], "outer_score": metrics[-1]["recomputed_score"],
            "output_tokens_observed": usage.get("completion_tokens_observed", 0)}


def verify_choice(results, committed, score_key, tolerance):
    baseline = {row["task"]: row for row in results if row["variant"] == "offline"}
    require(set(baseline) == set(TASKS), "Both offline controls are required for selection verification")
    base_r, base_f = baseline["regression"][score_key], baseline["classification"][score_key]
    require(base_r > 0 and 0 <= base_f < 1, "Degenerate offline denominator in the signed local proxy")
    recalculated = []
    for variant in VARIANTS:
        rows = {row["task"]: row for row in results if row["variant"] == variant}
        require(set(rows) == set(TASKS), "A primary variant is missing a verified task")
        gains = {"regression": (base_r - rows["regression"][score_key]) / base_r,
                 "classification": (rows["classification"][score_key] - base_f) / (1 - base_f)}
        value = sum(gains.values()) / 2
        recorded = [entry for entry in committed["candidates"] if entry["variant"] == variant]
        require(len(recorded) == 1 and close(value, recorded[0]["local_proxy"])
                and all(close(gains[kind], recorded[0]["signed_gains"][kind]) for kind in TASKS),
                "Committed local proxy differs from independently recomputed metrics")
        require(recorded[0]["tag"] == rows["regression"]["tag"] == rows["classification"]["tag"]
                and recorded[0]["selection_eligible"] == all(row["selection_eligible"] for row in rows.values())
                and all(close(recorded[0]["scores"][kind], rows[kind][score_key]) for kind in TASKS)
                and close(recorded[0]["total_wall_seconds"], sum(row["runtime_wall_seconds"] for row in rows.values()))
                and recorded[0]["observed_output_tokens"] == sum(row["output_tokens_observed"] for row in rows.values()),
                "Committed selection identity/score/budget/eligibility metadata differs")
        recalculated.append({"variant": variant, "tag": rows["regression"]["tag"], "local_proxy": value,
                             "eligible": all(row["selection_eligible"] for row in rows.values()),
                             "wall": sum(row["runtime_wall_seconds"] for row in rows.values()),
                             "tokens": sum(row["output_tokens_observed"] for row in rows.values())})
    eligible = [row for row in recalculated if row["eligible"]]
    require(bool(eligible), "No verified eligible candidate exists")
    best = max(row["local_proxy"] for row in eligible)
    tied = [row for row in eligible if row["local_proxy"] >= best - tolerance]
    winner = min(tied, key=lambda row: (row["wall"], row["tokens"], row["variant"]))
    require(winner["tag"] == committed["selected_tag"] and winner["variant"] == committed["selected_variant"]
            and close(winner["local_proxy"], committed["selected_local_proxy"]), "Committed selection does not follow the frozen rule")
    return {"selected_tag": winner["tag"], "selected_variant": winner["variant"], "recomputed_local_proxy": winner["local_proxy"]}


def verify_payload(archive, source=None):
    path = archive.path("release_manifest.json")
    if not path.is_file():
        return {"payload_verified": False, "reason": "No release manifest is present in this working directory"}
    manifest = load_json(path)
    require(source is None or manifest.get("source_sha256") == source, "Archive manifest source hash differs")
    require(manifest.get("excluded_from_payload") == ["release_manifest.json"], "Unexpected archive payload exclusions")
    files = manifest["files"]
    verify_file_list(archive, files)
    described = {entry["path"] for entry in files}
    actual = {archive.relative(path) for path in archive.root.rglob("*") if path.is_file() and archive.relative(path) != "release_manifest.json"}
    require(actual == described, "Archive inventory differs from its release manifest")
    calculated = hashlib.sha256("".join(f"{entry['path']}\0{entry['sha256']}\n" for entry in sorted(files, key=lambda item: item["path"])).encode()).hexdigest()
    require(calculated == manifest["payload_sha256"], "Archive payload hash differs")
    return {"payload_verified": True, "payload_sha256": calculated, "files_verified": len(files)}


def verify(archive, series, tags=None, expected_source=None):
    started = time.monotonic()
    report = {"schema_version": 1, "created_utc": utc_now(), "status": "failed", "ok": False,
              "series": series, "source_sha256": None, "harness_sha256": None, "tags": [],
              "primary_runs_verified": 0, "formal_runs_verified": 0,
              "successful_trial_scores_verified": 0, "selected_inner_scores_verified": 0, "outer_scores_verified": 0,
              "tolerance": TOLERANCE, "metric_implementation": "sklearn.f1_score(all protocol labels, macro, zero_division=0); sqrt(sklearn.mean_squared_error)",
              "independent_test": False, "official_test_metric": None, "selection_stage": "post_outer_development_selection",
              "api_calls": 0, "training_runs": 0, "raw_csv_read": False,
              "payload_verified": False, "checks": {}, "errors": [], "warnings": [], "runs": []}
    try:
        bundle = load_bundle(archive, series, tags, expected_source)
        report.update(source_sha256=bundle["source_sha256"], harness_sha256=bundle["protocol"]["harness_sha256"],
                      tags=bundle["tags"], core_python_file_count=len(core_files(archive.root)), requirements_in_core_source_hash=False)
        report["checks"]["source_protocol_harness_frozen"] = True
        reference_manifest, references = verify_reference(archive, bundle)
        report["checks"]["reference_hashes_and_class_alignment"] = True
        check_original_evidence_hashes(archive, bundle["rows"])
        report["checks"]["original_evidence_hashes"] = True
        for row in bundle["rows"]:
            try:
                result = verify_run(archive, bundle, row, references[row["task"]])
                report["runs"].append(result)
                report["primary_runs_verified"] += 1
                for item in result["metrics"]:
                    if item["scope"] == "trial_inner":
                        report["successful_trial_scores_verified"] += int(item["passed"])
                    elif item["scope"] == "selected_inner":
                        report["selected_inner_scores_verified"] += int(item["passed"])
                    else:
                        report["outer_scores_verified"] += int(item["passed"])
                    if not item["passed"]:
                        report["errors"].append(f"Metric mismatch: {item['tag']}/{item['task']}/{item['scope']}/{item['trial_id']}; deltas={item['deltas']}")
            except Exception as error:
                report["errors"].append(f"{row['tag']}/{row['task']}: {type(error).__name__}: {error}")
        report["formal_runs_verified"] = report["primary_runs_verified"]
        report["checks"]["six_completed_runs_resources_splits_and_request_counts"] = report["primary_runs_verified"] == 6
        report["checks"]["all_successful_trial_metrics"] = bool(report["runs"]) and all(item["passed"] for run in report["runs"] for item in run["metrics"] if item["scope"] == "trial_inner")
        report["checks"]["six_selected_inner_metrics"] = report["selected_inner_scores_verified"] == 6
        report["checks"]["six_development_outer_metrics"] = report["outer_scores_verified"] == 6
        if report["primary_runs_verified"] == 6:
            tolerance = bundle["protocol"]["selection_rule"]["tie_tolerance"]
            report["inner_selection_verified"] = verify_choice(report["runs"], bundle["inner"], "internal_score", tolerance)
            report["development_selection_verified"] = verify_choice(report["runs"], bundle["development"], "outer_score", tolerance)
            report.update(pre_outer_selected_tag=bundle["inner"]["selected_tag"],
                          selected_tag=bundle["development"]["selected_tag"], selected_variant=bundle["development"]["selected_variant"])
            report["checks"]["both_selection_stages_preserved"] = True
        payload = verify_payload(archive, bundle["source_sha256"])
        report.update(payload)
        if payload["payload_verified"]:
            report["checks"]["archive_payload_hashes"] = True
        else:
            report["warnings"].append(payload["reason"])
        report["reference_manifest_sha256"] = archive.hash(f"{REFERENCE_PREFIX}/manifest.json")
    except Exception as error:
        report["errors"].append(f"{type(error).__name__}: {error}")
    report["ok"] = (not report["errors"] and report["primary_runs_verified"] == 6
                    and report["selected_inner_scores_verified"] == 6 and report["outer_scores_verified"] == 6
                    and bool(report["checks"]) and all(report["checks"].values()))
    report["status"] = "passed" if report["ok"] else "failed"
    report["wall_seconds"] = round(time.monotonic() - started, 3)
    return report


def _synthetic_archive(root, original_outer_directory):
    """Create tiny numerical evidence without importing or running an agent."""
    import numpy as np
    archive = Archive(root)
    root.mkdir(parents=True)
    for name, content in {"solution.py": "# Unexecuted synthetic source\n",
                          "frankenml/__init__.py": "# Unexecuted synthetic package\n",
                          "requirements.txt": "numpy\nscikit-learn\n",
                          "benchmarks/llm_benchmark.py": "# Unexecuted synthetic harness\n",
                          "docs/llm_protocol.md": "Synthetic protocol; reused development data.\n"}.items():
        path = archive.path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    snapshot_name = "benchmarks/frozen_llm_source_v2"
    for path in [*core_files(root), root / "requirements.txt"]:
        destination = archive.path(snapshot_name + "/" + path.relative_to(root).as_posix())
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
    original_outer_directory.mkdir()
    source, series = core_hash(root), "synthetic_v2"
    tags = ["synthetic_" + variant for variant in VARIANTS]
    common = {"seconds": 900, "max_trials": 18, "seed": 2026, "threads": 8,
              "memory_limit_mb": 6500, "policy": "portfolio", "refit": True, "ensemble": True,
              "max_calls": 8, "max_output_tokens": 18000, "model_requested": "synthetic-model",
              "api_format": "anthropic_messages", "thinking_mode": "disabled", "use_env_proxy": True}
    train_idx, valid_idx = np.arange(4, dtype=np.int64), np.arange(4, 8, dtype=np.int64)
    split_hash = split_digest(train_idx, valid_idx)
    labels = {"regression": np.asarray([1., 2., 3., 4.]), "classification": np.asarray([0, 0, 1, 1])}
    classes = {"regression": [], "classification": ["A", "B"]}
    identifier_values = ["0010", "0001", "0100", "0000"]
    control_f1, control_rmse = 11 / 15, math.sqrt(7.5)
    inner_scores = {"offline": {"regression": control_rmse, "classification": control_f1},
                    "legacy": {"regression": 1., "classification": control_f1},
                    "adaptive": {"regression": .5, "classification": 1.}}
    outer_scores = {"offline": {"regression": control_rmse, "classification": control_f1},
                    "legacy": {"regression": .2, "classification": 1.},
                    "adaptive": {"regression": 3., "classification": .5}}

    def predictions(kind, variant, outer=False):
        if kind == "regression":
            if variant == "offline":
                return np.zeros(4)
            shift = ({"legacy": .2, "adaptive": 3.} if outer else {"legacy": 1., "adaptive": .5})[variant]
            return labels[kind] + shift
        values = ([0, 0, 0, 1] if variant == "offline" or variant == "legacy" and not outer
                  else [0, 1, 0, 1] if outer and variant == "adaptive" else [0, 0, 1, 1])
        return np.eye(2)[values]

    def write_csv(path, fields, rows):
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            writer.writerows(rows)

    specifications, all_rows = {}, []
    for variant, tag in zip(VARIANTS, tags):
        enabled = variant != "offline"
        rows = []
        for kind in TASKS:
            task_name = f"benchmarks/work/{kind}/{tag}"
            task = archive.path(task_name)
            task.mkdir(parents=True)
            raw_y = np.tile(labels[kind], 2)
            raw_labels = [classes[kind][int(value)] for value in raw_y] if classes[kind] else raw_y.tolist()
            write_csv(task / "train.csv", ["id", "feature", "outcome"],
                      [[str(i), i, value] for i, value in enumerate(raw_labels)])
            write_csv(task / "test.csv", ["id", "feature"], [[value, i] for i, value in enumerate(identifier_values)])
            write_csv(task / "sample_submission.csv", ["id", "outcome"], [[value, "A" if classes[kind] else 0] for value in identifier_values])
            write_csv(task / "data_dictionary.csv", ["column", "role"], [["id", "identifier"], ["outcome", "target"]])
            (task / "task.md").write_text("Synthetic task.\n", encoding="utf-8")
            raw_hashes = {name: digest(task / name) for name in
                          ("train.csv", "test.csv", "sample_submission.csv", "data_dictionary.csv", "task.md")}
            if variant == "offline":
                original = original_outer_directory / f"{kind}.npz"
                np.savez_compressed(original, y=labels[kind])
                specifications[kind] = {"metric": "rmse" if kind == "regression" else "macro_f1",
                    "target": "outcome", "classes": classes[kind], "development_rows": 8, "outer_rows": 4,
                    "input_sha256": raw_hashes, "expected_inner_split_hash": split_hash,
                    "expected_inner_split": {"class_distributions": {"validation": [2, 2]} if classes[kind] else {}},
                    "outer_array_path": str(original), "outer_array_sha256": digest(original)}
            run_name = task_name + "/frankenml_runs/synthetic_run"
            run = archive.path(run_name)
            run.mkdir(parents=True)
            np.savez_compressed(run / "split.npz", train_idx=train_idx, valid_idx=valid_idx)
            usage = {"loop": "adaptive" if variant == "adaptive" else "legacy", "features_enabled": enabled,
                     "api_format": common["api_format"], "thinking_mode": common["thinking_mode"],
                     "model_requested": common["model_requested"], "proxy_enabled": True,
                     "max_calls": common["max_calls"], "calls_attempted": int(enabled),
                     "max_output_tokens": 18000, "output_budget_charged": 20 * int(enabled),
                     "successful_calls": int(enabled), "completion_tokens_observed": 20 * int(enabled)}
            events = [{"event": "configuration"}]
            if enabled:
                events += [{"event": "request", "call": 1}, {"event": "response", "call": 1, "status": "ok"}]
            (run / "llm_events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
            (run / "events.jsonl").write_text("", encoding="utf-8")
            trials = []
            for number, trial_variant in enumerate(["offline"] + ([variant] if enabled else [])):
                trial_id = f"t{number:03d}"
                trial_path = run / "trials" / trial_id
                trial_path.mkdir(parents=True)
                trial = {"trial_id": trial_id, "status": "ok", "split_hash": split_hash,
                         "origin": "builtin" if number == 0 else "llm", "training_started": True,
                         "training_completed": True, "feature_executed": False, "feature_applied": False,
                         "score": inner_scores[trial_variant][kind], "path": str(trial_path),
                         "candidate": {"family": "lightgbm", "params": {"synthetic_index": number}}}
                atomic_json(trial_path / "evidence.json", trial)
                atomic_json(trial_path / "candidate.json", trial["candidate"])
                np.savez_compressed(trial_path / "predictions.npz", valid_pred=predictions(kind, trial_variant),
                                    test_pred=predictions(kind, trial_variant, True))
                trials.append(trial)
            best_id = trials[-1]["trial_id"]
            selection = {"score": inner_scores[variant][kind], "single_best_score": inner_scores[variant][kind],
                         "single_best_trial": best_id, "members": [{"trial_id": best_id, "weight": 1.}]}
            config = {"seconds": 900, "max_trials": 18, "seed": 2026, "threads": 8,
                      "memory_mb": 6500, "policy": "portfolio", "llm": enabled, "refit": True, "ensemble": True}
            runtime = {"status": "completed", "returncode": 0, "wall_seconds": 10. + VARIANTS.index(variant),
                       "budget_seconds": 900, "threads": 8, "affinity_cpus": list(range(8)),
                       "memory_monitor_available": True, "memory_limit_mb": 6500, "peak_process_tree_rss_mb": 128.}
            report = {"run_directory": str(run), "metric": specifications[kind]["metric"], "llm_enabled": enabled,
                      "llm_usage": usage, "split_hash": split_hash, "trials_attempted": len(trials),
                      "trials_successful": len(trials), "selection": selection}
            for name, value in (("config.json", config), ("report.json", report), ("trials.json", trials),
                                ("selection.json", selection), ("refits.json", [])):
                atomic_json(run / name, value)
            atomic_json(task / "frankenml_report.json", report)
            atomic_json(task / "frankenml_runtime.json", runtime)
            pred = predictions(kind, variant, True)
            np.savez_compressed(run / "selected_predictions.npz", valid_pred=predictions(kind, variant),
                                test_pred=pred, valid_idx=valid_idx)
            output_values = [classes[kind][int(i)] for i in pred.argmax(axis=1)] if classes[kind] else pred.tolist()
            write_csv(task / "submission.csv", ["id", "outcome"], zip(identifier_values, output_values))
            evidence_paths = [*run.glob("*.json"), *run.glob("*.jsonl"), run / "split.npz",
                              run / "selected_predictions.npz", task / "frankenml_report.json",
                              task / "frankenml_runtime.json", task / "submission.csv"]
            rows.append({"task": kind, "tag": tag, "variant": variant, "status": "completed",
                         "completion_passed": True, "gates": {"synthetic_completion": True}, "returncode": 0,
                         "code_sha256": source, "code_sha256_after": source, "task_directory": task_name,
                         "run_directory": run_name, "input_sha256": raw_hashes, "split_hash": split_hash,
                         "runtime": runtime, "llm_usage": usage, "llm_treatment_verified": True,
                         "selection_eligible": True, "internal_score": selection["score"],
                         "single_model_score": selection["single_best_score"],
                         "prediction_artifact": run_name + "/selected_predictions.npz",
                         "submission_validation": {"sha256": digest(task / "submission.csv")},
                         "evidence_sha256": {archive.relative(path): digest(path) for path in evidence_paths}})
            all_rows.append(rows[-1])
        atomic_json(archive.path(f"benchmarks/{tag}_summary.json"), {"tag": tag, "variant": variant,
            "series": series, "pilot": False, "source_sha256": source,
            "harness_sha256": archive.hash("benchmarks/llm_benchmark.py"), "common_settings": common,
            "variant_settings": {"llm_enabled": enabled, "loop": usage["loop"], "features_enabled": enabled},
            "independent_test": False, "outer_arrays_loaded": False, "runs": rows})
    protocol = {"series": series, "status": "source_and_protocol_frozen", "source_sha256": source,
                "source_snapshot": snapshot_name, "harness_sha256": archive.hash("benchmarks/llm_benchmark.py"),
                "protocol_document_sha256": archive.hash("docs/llm_protocol.md"), "independent_test": False,
                "variants": list(VARIANTS), "tasks": list(TASKS), "common_settings": common,
                "selection_rule": {"tie_tolerance": .002}, "reference": {"tasks": specifications}}
    atomic_json(archive.path(f"validation/protocol_{series}.json"), protocol)

    def candidates(scores):
        answer = []
        for variant, tag in zip(VARIANTS, tags):
            gains = {"regression": (control_rmse - scores[variant]["regression"]) / control_rmse,
                     "classification": (scores[variant]["classification"] - control_f1) / (1 - control_f1)}
            answer.append({"variant": variant, "tag": tag, "scores": scores[variant], "signed_gains": gains,
                           "local_proxy": sum(gains.values()) / 2, "selection_eligible": True,
                           "total_wall_seconds": 2 * (10. + VARIANTS.index(variant)),
                           "observed_output_tokens": 40 * int(variant != "offline")})
        return answer

    inner_candidates = candidates(inner_scores)
    inner = {"series": series, "source_sha256": source, "tags": tags, "independent_test": False,
             "selection_stage": "pre_outer_internal_selection", "outer_arrays_loaded": False, "official_score": False,
             "selected_tag": tags[2], "selected_variant": "adaptive", "selected_local_proxy": inner_candidates[2]["local_proxy"],
             "candidates": inner_candidates, "runs": all_rows,
             "summary_sha256": {tag: archive.hash(f"benchmarks/{tag}_summary.json") for tag in tags}}
    inner_path = f"benchmarks/{series}_inner_comparison.json"
    atomic_json(archive.path(inner_path), inner)
    outer_candidates = candidates(outer_scores)
    outer = {"series": series, "source_sha256": source, "tags": tags, "independent_test": False,
             "selection_stage": "post_outer_development_selection", "evaluation_scope": "reused_development_holdout",
             "independent_quality_estimate": None, "official_score": False, "outer_arrays_loaded": True,
             "pre_outer_selected_tag": tags[2], "pre_outer_selected_variant": "adaptive",
             "pre_outer_comparison_sha256": archive.hash(inner_path), "selected_tag": tags[1], "selected_variant": "legacy",
             "selected_local_proxy": outer_candidates[1]["local_proxy"], "candidates": outer_candidates,
             "runs": [{**row, "development_score": outer_scores[row["variant"]][row["task"]],
                       "development_rows": 4, "prediction_matches_submission": True} for row in all_rows]}
    atomic_json(archive.path(f"benchmarks/{series}_development_comparison.json"), outer)
    return archive, series, tags, source


def self_test():
    """Only temporary four-row fixtures; never open this project's run outputs."""
    import numpy as np
    started, checks = time.monotonic(), {}

    def check(name, condition):
        require(condition, "Synthetic check failed: " + name)
        checks[name] = True

    def rejected(name, operation, fragment=None):
        try:
            operation()
        except VerificationError as error:
            check(name, fragment is None or fragment in str(error))
        else:
            raise VerificationError("Synthetic rejection was not enforced: " + name)

    check("rmse_known_arithmetic", close(independent_score([1, 2, 3, 4], [0, 0, 0, 0], "rmse", []), math.sqrt(7.5)))
    check("macro_f1_known_confusion", close(independent_score([0, 0, 1, 1], [0, 0, 0, 1], "macro_f1", ["A", "B"]), 11 / 15))
    check("absent_protocol_class_stays_in_macro_denominator", close(independent_score([0, 1], [0, 1], "macro_f1", ["A", "B", "C"]), 2 / 3))
    rejected("invalid_probability_rows_rejected", lambda: independent_score([0, 1], [[.2, .2], [.3, .3]], "macro_f1", ["A", "B"]))
    with tempfile.TemporaryDirectory(prefix="llm_verifier_synthetic_") as temporary:
        home = Path(temporary)
        working, series, tags, source = _synthetic_archive(home / "working", home / "original_outer")
        inner_path = working.path(f"benchmarks/{series}_inner_comparison.json")
        saved_inner = inner_path.read_bytes()
        inner_path.unlink()
        try:
            prepare_reference(working, series, tags, source)
        except FileNotFoundError:
            check("reference_requires_committed_inner_comparison", not working.path(REFERENCE_PREFIX).exists())
        else:
            raise VerificationError("Synthetic preparation accepted missing commitment")
        inner_path.write_bytes(saved_inner)
        rejected("reference_rejects_wrong_primary_tags", lambda: prepare_reference(working, series, ["wrong"], source), "--tags")
        prepared = prepare_reference(working, series, tags, source)
        check("references_prepared_only_after_commit", prepared["reference_files"] == 4)
        rejected("references_cannot_be_silently_replaced", lambda: prepare_reference(working, series, tags, source), "already exists")
        extracted_path = home / "extracted"
        working.root.rename(extracted_path)
        archive = Archive(extracted_path)
        shutil.rmtree(home / "original_outer")
        for path in archive.root.rglob("*.csv"):
            if path.name != "submission.csv":
                path.unlink()
        positive = verify(archive, series, tags, source)
        check("portable_six_run_archive_without_raw_csv_or_original_paths", positive["ok"])
        check("all_ten_successful_trials_and_twelve_final_scores_recomputed",
              positive["successful_trial_scores_verified"] == 10 and positive["selected_inner_scores_verified"] == 6
              and positive["outer_scores_verified"] == 6)
        check("changed_outer_winner_preserves_original_inner_choice", positive["pre_outer_selected_tag"] == tags[2]
              and positive["selected_tag"] == tags[1] and positive["independent_test"] is False)
        check("offline_zero_requests_and_live_actual_requests_verified", sum(row["request_events"] for row in positive["runs"]) == 4)
        rejected("archive_parent_traversal_rejected", lambda: archive.path("../outside"))
        rejected("archive_absolute_paths_rejected", lambda: archive.path(str(home / "outside")))
        rejected("wrong_source_rejected", lambda: load_bundle(archive, series, tags, "0" * 64), "--expected-source")
        protocol = archive.json(f"validation/protocol_{series}.json")
        harness_path = archive.path("benchmarks/llm_benchmark.py")
        original_harness = harness_path.read_bytes()
        harness_path.write_bytes(original_harness + b"# changed\n")
        rejected("changed_frozen_harness_rejected", lambda: load_bundle(archive, series, tags, source), "harness differs")
        harness_path.write_bytes(original_harness)
        outer_path = archive.path(f"benchmarks/{series}_development_comparison.json")
        original_comparison = outer_path.read_bytes()
        changed = load_json(outer_path)
        changed["independent_test"] = True
        atomic_json(outer_path, changed)
        rejected("post_outer_independence_relabelling_rejected", lambda: load_bundle(archive, series, tags, source), "post-outer")
        outer_path.write_bytes(original_comparison)
        bundle = load_bundle(archive, series, tags, source)
        _, references = verify_reference(archive, bundle)
        row = next(row for row in bundle["rows"] if row["variant"] == "legacy" and row["task"] == "regression")
        event_path = archive.path(row["run_directory"] + "/llm_events.jsonl")
        old_events = event_path.read_bytes()
        event_path.write_text(json.dumps({"event": "configuration"}) + "\n", encoding="utf-8")
        rejected("claimed_calls_without_request_events_rejected",
                 lambda: verify_run(archive, bundle, row, references["regression"]), "request events")
        event_path.write_bytes(old_events)
        trials_path = archive.path(row["run_directory"] + "/trials.json")
        old_trials = trials_path.read_bytes()
        trials = load_json(trials_path)
        trials[0]["score"] += .25
        atomic_json(trials_path, trials)
        result = verify_run(archive, bundle, row, references["regression"])
        check("independent_rescoring_detects_false_trial_score", any(not metric["passed"] for metric in result["metrics"]))
        trials_path.write_bytes(old_trials)
        csv_path = archive.path(row["task_directory"] + "/submission.csv")
        old_csv = csv_path.read_bytes()
        csv_path.write_bytes(old_csv.replace(b"0010", b"10"))
        rejected("lexical_identifier_change_rejected", lambda: verify_run(archive, bundle, row, references["regression"]), "lexical identifiers")
        csv_path.write_bytes(old_csv)
        pred_path = archive.path(row["run_directory"] + "/trials/t000/predictions.npz")
        original_pred = pred_path.read_bytes()
        pred_path.write_bytes(original_pred + b"changed")
        rejected("uncommitted_trial_prediction_bytes_rejected", lambda: verify_reference(archive, bundle), "File hash/size")
        pred_path.write_bytes(original_pred)
        files = [{"path": archive.relative(path), "sha256": digest(path), "bytes": path.stat().st_size}
                 for path in sorted(archive.root.rglob("*")) if path.is_file()]
        payload_hash = hashlib.sha256("".join(f"{item['path']}\0{item['sha256']}\n" for item in sorted(files, key=lambda item: item["path"])).encode()).hexdigest()
        atomic_json(archive.path("release_manifest.json"), {"source_sha256": source, "files": files,
                    "payload_sha256": payload_hash, "excluded_from_payload": ["release_manifest.json"]})
        final = verify(archive, series, tags, source)
        check("packaged_payload_and_all_evidence_verify", final["ok"] and final["payload_verified"])
        (archive.root / "unexpected.txt").write_text("unexpected", encoding="utf-8")
        rejected("unlisted_archive_file_rejected", lambda: verify_payload(archive, source), "inventory differs")
    return {"schema_version": 1, "status": "passed", "ok": True, "is_synthetic": True,
            "checks": checks, "checks_passed": len(checks), "api_calls": 0, "training_runs": 0,
            "real_reference_prepared": False, "real_outer_labels_read": False,
            "wall_seconds": round(time.monotonic() - started, 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_root", nargs="?", type=Path, default=LOCAL_ROOT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-reference", action="store_true")
    mode.add_argument("--self-test", action="store_true", help="Only tiny temporary synthetic fixtures; no real data, API or training")
    parser.add_argument("--series", default="llm_comparison_v2")
    parser.add_argument("--tags", nargs="+")
    parser.add_argument("--expected-source-sha256")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.self_test:
        result = self_test()
        if args.output:
            atomic_json(args.output, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    archive = Archive(args.archive_root)
    if args.prepare_reference:
        result = prepare_reference(archive, args.series, args.tags, args.expected_source_sha256)
        if args.output:
            atomic_json(args.output, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    output = args.output or archive.path("validation/llm_results_verification.json")
    if archive.path("release_manifest.json").is_file():
        require(not output.resolve().is_relative_to(archive.root),
                "Use --output outside the unpacked archive; overwriting an archived report would invalidate its payload")
    result = verify(archive, args.series, args.tags, args.expected_source_sha256)
    atomic_json(output, result)
    print(json.dumps({key: result.get(key) for key in
                      ("status", "ok", "source_sha256", "primary_runs_verified", "successful_trial_scores_verified",
                       "selected_inner_scores_verified", "outer_scores_verified", "selected_tag", "payload_verified", "errors", "wall_seconds")}, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (VerificationError, FileNotFoundError, FileExistsError) as error:
        print(f"verify_llm_results: {error}", file=sys.stderr)
        raise SystemExit(2)
