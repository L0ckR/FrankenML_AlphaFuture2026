"""Verify an extracted FrankenML research archive without training anything.

Default mode checks both source snapshots, freeze/release metadata, six compared
runs, two full-public runs, inner splits and ordinary payload files. Hashing and
decoding sealed/prediction NPZ files, and parsing outer_results.json, are deferred
until --score-outer. Default mode does parse full-public submission CSVs and the
release-selection JSON, which contains previously recorded aggregate scores; it
does not recompute them. The data_access report records these distinctions.
Only --score-outer completes the payload check and recomputes six outer metrics
and diagnostics. Write --output outside the archive to preserve its inventory.

Hashes establish consistency with the included freeze/manifest. Supply a trusted
--expected-source-sha256 for an independent source reference; an archive cannot
authenticate its own provenance merely by containing hashes.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import difflib
import hashlib
import importlib.util
import json
import math
import numbers
import os
from pathlib import Path, PurePosixPath
import re
import sys
import tempfile


KINDS = ("regression", "classification")
FINAL_TAGS = {"eval_portfolio", "eval_greedy", "eval_graph"}
BENCHMARK_SOURCE_DIRECTORY = "benchmarks/frozen_source"
CORE_CHECKS = ("source_hash", "frozen_selection", "runtime_success",
               "code_consistency", "split_consistency", "budget_consistency",
               "artifact_consistency", "release_provenance", "full_public_runtime")
HASH_RE = re.compile(r"[0-9a-f]{64}\Z")
TAG_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}\Z")
EXCLUDED_PAYLOAD = {"release_manifest.json", "benchmarks/evidence_verification.json"}
SENSITIVE_REPORTS = {"outer_results.json", "component_analysis.json",
                     "final_comparison.json"}


class VerificationError(ValueError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise VerificationError(f"Duplicate JSON key: {key}")
        value[key] = item
    return value


def _reject_constant(value):
    raise VerificationError(f"Non-finite JSON constant: {value}")


def _json(path: Path):
    if path.stat().st_size > 32 * 1024 * 1024:
        raise VerificationError(f"JSON exceeds 32 MiB: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_json_object,
                      parse_constant=_reject_constant)


def _payload_hash(files: list[dict]) -> str:
    text = "".join(f"{row['path']}\0{row['archive_sha256']}\n"
                   for row in sorted(files, key=lambda item: item["path"]))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sensitive(name: str) -> bool:
    path = PurePosixPath(name)
    return (name.startswith("benchmarks/sealed/") or name.startswith("final_public/")
            or path.name in SENSITIVE_REPORTS
            or (path.suffix == ".npz" and path.name != "split.npz"))


def _same(expected, observed, rtol=1e-10, atol=1e-10) -> bool:
    if isinstance(expected, dict) and isinstance(observed, dict):
        return expected.keys() == observed.keys() and all(
            _same(expected[k], observed[k], rtol, atol) for k in expected)
    if isinstance(expected, (list, tuple)) and isinstance(observed, (list, tuple)):
        return len(expected) == len(observed) and all(
            _same(a, b, rtol, atol) for a, b in zip(expected, observed))
    if isinstance(expected, bool) or isinstance(observed, bool):
        return isinstance(expected, bool) and isinstance(observed, bool) and expected == observed
    if isinstance(expected, numbers.Real) and isinstance(observed, numbers.Real):
        return math.isfinite(float(expected)) and math.isfinite(float(observed)) and math.isclose(
            float(expected), float(observed), rel_tol=rtol, abs_tol=atol)
    return expected == observed


def _integer(value, minimum=0) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _numpy():
    # Verification uses no training and does not need competing BLAS workers.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    import numpy as np
    return np


class Verifier:
    def __init__(self, archive: Path, score_outer=False, expected_source_sha256=None,
                 rtol=1e-10, atol=1e-10):
        self.root = Path(archive).resolve()
        self.score_requested = bool(score_outer)
        self.expected_source = expected_source_sha256
        self.rtol, self.atol = rtol, atol
        self.errors = []
        self.warnings = []
        self.checks = {name: None for name in (*CORE_CHECKS, "outer_metrics")}
        self.checked_files = 0
        self.deferred = []
        self.run_data = []
        self.data_access = {"inner_split_files_decoded": 0, "sealed_npz_bytes_hashed": False,
                            "prediction_npz_bytes_hashed": False, "sealed_target_files_decoded": 0,
                            "prediction_npz_files_decoded": 0, "outer_results_json_parsed": False,
                            "release_selection_json_parsed": False, "outer_scores_computed": 0,
                            "full_public_submission_csv_files_parsed": 0}
        self.result = {"schema_version": 1, "status": "failed", "ok": False,
                       "archive_layout": "original_relative_paths",
                       "source_sha256": None, "release_source_sha256": None,
                       "benchmark_source_sha256": None, "payload_sha256": None,
                       "payload_verified": False, "frozen_tags": [], "selected_tag": None,
                       "release_selected_tag": None, "release_selection_status": None,
                       "release_selection_stage": None, "runs_verified": 0,
                       "full_public_runs_verified": 0, "full_public_runs": [],
                       "outer_scoring_requested": self.score_requested,
                       "outer_scored": False, "checks": self.checks, "errors": self.errors,
                       "warnings": self.warnings, "runs": [], "outer_results_verified": [],
                       "data_access": self.data_access}

    def check(self, condition, group, message):
        if self.checks[group] is None:
            self.checks[group] = True
        if not condition:
            self.checks[group] = False
            self.errors.append({"check": group, "message": str(message)})
        return bool(condition)

    def path(self, relative: str, required=True) -> Path:
        if not isinstance(relative, str) or not relative or "\\" in relative:
            raise VerificationError("Expected an archive-relative POSIX path")
        parts = PurePosixPath(relative)
        if parts.is_absolute() or ".." in parts.parts:
            raise VerificationError(f"Unsafe archive path: {relative}")
        candidate = self.root.joinpath(*parts.parts)
        resolved = candidate.resolve(strict=required)
        if not resolved.is_relative_to(self.root):
            raise VerificationError(f"Path escapes archive: {relative}")
        if required and not resolved.is_file():
            raise VerificationError(f"Required file missing: {relative}")
        return resolved

    def read_json(self, relative: str):
        return _json(self.path(relative))

    def source_snapshot(self, prefix=""):
        directory = self.root / prefix
        core = [self.path(str(PurePosixPath(prefix) / "solution.py"))]
        package = directory / "frankenml"
        if not package.is_dir():
            raise VerificationError(f"Missing frankenml/ package under {prefix or 'archive root'}")
        core += [self.path(p.relative_to(self.root).as_posix()) for p in package.glob("*.py")]
        if len(core) < 2:
            raise VerificationError("No Python package sources found")
        digest = hashlib.sha256()
        # Exact algorithm in benchmark.source_hash(): sorted paths, basename,
        # then unmodified bytes. Benchmark/helper scripts are outside this hash.
        for path in sorted(core):
            digest.update(path.name.encode("utf-8"))
            digest.update(path.read_bytes())
        return digest.hexdigest(), {p.relative_to(directory).as_posix(): p for p in sorted(core)}

    def verify_test_gate(self, name, expected_hash, sources):
        gate = self.read_json(name)
        self.check(isinstance(gate, dict) and gate.get("source_sha256") == expected_hash,
                   "release_provenance", f"Saved test gate source differs: {name}")
        tests, files = gate.get("tests", {}), gate.get("files", {})
        self.check(isinstance(tests, dict) and _integer(tests.get("tests_run"), 1)
                   and tests.get("failures") == 0 and tests.get("errors") == 0,
                   "release_provenance", f"Saved test gate did not pass: {name}")
        if not isinstance(files, dict):
            raise VerificationError(f"Invalid source-file map in {name}")
        self.check(files.keys() == sources.keys(), "release_provenance",
                   f"Saved test gate does not cover the exact source set: {name}")
        for relative, source in sources.items():
            self.check(_sha256(source) == files.get(relative), "release_provenance",
                       f"Source differs from the saved test gate: {name}: {relative}")

    def verify_sources(self, frozen):
        release_hash, release_files = self.source_snapshot()
        benchmark_hash, benchmark_files = self.source_snapshot(BENCHMARK_SOURCE_DIRECTORY)
        self.result.update(source_sha256=release_hash, release_source_sha256=release_hash,
                           benchmark_source_sha256=benchmark_hash,
                           source_files=sorted(release_files),
                           benchmark_source_files=sorted(benchmark_files))
        self.check(benchmark_hash == frozen.get("source_sha256"), "source_hash",
                   "Frozen benchmark source SHA differs from freeze.json")
        if self.expected_source:
            self.check(release_hash == self.expected_source, "source_hash",
                       "Release source SHA differs from the externally supplied SHA")
        selection = self.read_json("benchmarks/release_selection.json")
        self.data_access["release_selection_json_parsed"] = True
        if not isinstance(selection, dict):
            raise VerificationError("Release selection must be a JSON object")
        self.release_selection = selection
        self.result.update(release_selected_tag=selection.get("selected_tag"),
                           release_selection_status="post_outer_selection",
                           release_selection_stage=selection.get("selection_stage"),
                           outer_is_independent_for_release=False)
        self.check(selection.get("source_sha256") == release_hash
                   and selection.get("benchmark_source_sha256") == benchmark_hash,
                   "source_hash", "Release selection references different source snapshots")
        self.check(selection.get("benchmark_source_directory") == BENCHMARK_SOURCE_DIRECTORY,
                   "release_provenance", "Release selection names another benchmark snapshot")
        self.check(selection.get("pre_outer_selected_tag") == frozen.get("selected_tag")
                   and selection.get("selected_tag") in frozen["tags"]
                   and selection.get("policy") == str(selection.get("selected_tag")).removeprefix("eval_"),
                   "release_provenance", "Pre-outer and release policy choices are inconsistent")
        self.check(selection.get("selection_stage") == "post_outer_development_selection"
                   and selection.get("outer_is_independent_for_final_selection") is False
                   and "independent_quality_estimate_for_final_release" in selection
                   and selection["independent_quality_estimate_for_final_release"] is None,
                   "release_provenance", "Post-outer selection dependence is not explicitly disclosed")
        self.check(release_files.keys() == benchmark_files.keys(), "release_provenance",
                   "Benchmark and release contain different production source-file sets")
        replacements = (
            (b'policy: str = "graph"', b'policy: str = "portfolio"'),
            (b'os.environ.get("FRANKEN_POLICY", "graph")',
             b'os.environ.get("FRANKEN_POLICY", "portfolio")'),
        )
        for relative, old_path in benchmark_files.items():
            if relative not in release_files:
                continue
            old, new = old_path.read_bytes(), release_files[relative].read_bytes()
            if relative == "frankenml/config.py":
                expected = old
                for before, after in replacements:
                    self.check(expected.count(before) == 1, "release_provenance",
                               "Unexpected frozen default-policy implementation")
                    expected = expected.replace(before, after)
                self.check(new == expected and selection.get("policy") == "portfolio",
                           "release_provenance", "Release diff exceeds the two declared default substitutions")
                patch = "".join(difflib.unified_diff(
                    old.decode("utf-8").splitlines(keepends=True), new.decode("utf-8").splitlines(keepends=True),
                    fromfile=f"{BENCHMARK_SOURCE_DIRECTORY}/{relative}", tofile=relative))
                self.check(selection.get("source_diff") == "benchmarks/release_default.patch"
                           and self.path("benchmarks/release_default.patch").read_text(encoding="utf-8") == patch,
                           "release_provenance", "Saved release patch differs from the actual source diff")
            else:
                self.check(old == new, "release_provenance", f"Undeclared production change: {relative}")
        self.verify_test_gate("validation/benchmark_gate.json", benchmark_hash, benchmark_files)
        self.verify_test_gate("validation/release_gate.json", release_hash, release_files)
        rule = self.read_json("benchmarks/selection_rule.json")
        self.check(isinstance(rule, dict) and rule.get("declared_before_outer_reveal") is True,
                   "frozen_selection", "Original selection rule lacks its pre-outer declaration")
        self.warnings.append("The release policy was selected after viewing outer results; those scores are descriptive, not an independent estimate for the final release.")

    def verify_manifest(self, frozen):
        manifest = self.read_json("release_manifest.json")
        if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), list):
            raise VerificationError("Invalid release_manifest.json")
        self.check(manifest.get("schema_version") == 1, "artifact_consistency", "Unsupported release manifest schema")
        self.check(manifest.get("source_sha256") == self.result["source_sha256"], "source_hash", "Release source SHA differs")
        for key in ("release_source_sha256", "benchmark_source_sha256"):
            self.check(manifest.get(key) == self.result[key], "source_hash", f"Release manifest {key} differs")
        self.check(manifest.get("frozen_tags") == frozen["tags"], "frozen_selection", "Release manifest frozen tags differ")
        self.check(manifest.get("selected_tag") == frozen["selected_tag"], "frozen_selection", "Manifest pre-outer selected tag differs")
        self.check(manifest.get("release_selected_tag") == self.result["release_selected_tag"]
                   and manifest.get("release_selection_status") == "post_outer_selection",
                   "release_provenance", "Manifest release choice/scope differs")
        self.check(manifest.get("stage") in {"preverify", "final"}, "artifact_consistency", "Unknown release stage")
        self.check(set(manifest.get("excluded_from_payload", [])) == EXCLUDED_PAYLOAD,
                   "artifact_consistency", "Unexpected payload exclusions")
        files, names = manifest["files"], set()
        for row in files:
            if not isinstance(row, dict) or not isinstance(row.get("path"), str):
                raise VerificationError("Malformed payload entry")
            name = row["path"]
            self.check(PurePosixPath(name).as_posix() == name, "artifact_consistency",
                       f"Noncanonical archive path: {name}")
            self.check(name not in names and name not in EXCLUDED_PAYLOAD,
                       "artifact_consistency", f"Duplicate/excluded payload entry: {name}")
            names.add(name)
            if not HASH_RE.fullmatch(str(row.get("archive_sha256", ""))):
                raise VerificationError(f"Invalid archived SHA256: {name}")
            self.check(bool(HASH_RE.fullmatch(str(row.get("source_sha256", "")))),
                       "artifact_consistency", f"Invalid original source SHA256: {name}")
            path = self.path(name)
            self.check(_integer(row.get("bytes")) and path.stat().st_size == row["bytes"],
                       "artifact_consistency", f"Payload byte count differs: {name}")
            if _sensitive(name):
                self.deferred.append(row)
            else:
                self.verify_payload_file(row)
        digest = _payload_hash(files)
        self.result["payload_sha256"] = digest
        self.check(digest == manifest.get("payload_sha256"), "artifact_consistency", "Payload index SHA256 differs")
        archived = {p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file()}
        self.check(archived - EXCLUDED_PAYLOAD == names, "artifact_consistency",
                   "Archive files do not exactly match the payload manifest: "
                   + str(sorted((archived - EXCLUDED_PAYLOAD) ^ names)[:20]))
        self.release_manifest = manifest
        self.payload_entries = {row["path"]: row for row in files}
        verification_sha = manifest.get("verification_report_sha256")
        if manifest.get("stage") == "final":
            self.check(bool(HASH_RE.fullmatch(str(verification_sha or ""))), "artifact_consistency",
                       "Final archive lacks verification_report_sha256")
            self.path("benchmarks/evidence_verification.json")
        if verification_sha:
            self.deferred_verification_sha = verification_sha
        else:
            self.deferred_verification_sha = None
        running_verifier = _sha256(Path(__file__).resolve())
        self.result["verifier_sha256"] = running_verifier
        self.check(_sha256(self.path("benchmarks/verify_evidence.py")) == running_verifier,
                   "artifact_consistency", "Running verifier differs from the archived verifier")

    def verify_payload_file(self, row):
        digest = _sha256(self.path(row["path"]))
        name = row["path"]
        if name.startswith("benchmarks/sealed/") and name.endswith(".npz"):
            self.data_access["sealed_npz_bytes_hashed"] = True
        elif name.endswith(".npz") and PurePosixPath(name).name != "split.npz":
            self.data_access["prediction_npz_bytes_hashed"] = True
        self.check(digest == row["archive_sha256"], "artifact_consistency",
                   f"Archived file SHA256 differs: {row['path']}")
        self.checked_files += 1

    def row_index(self, rows, group, expected_keys):
        if not isinstance(rows, list):
            raise VerificationError("Expected a JSON list of run records")
        indexed = {}
        for row in rows:
            if not isinstance(row, dict):
                raise VerificationError("Run record must be a JSON object")
            key = (row.get("tag"), row.get("task"))
            if not self.check(key in expected_keys and key not in indexed, group,
                              f"Unexpected/duplicate run record: {key}"):
                continue
            indexed[key] = row
        self.check(set(indexed) == set(expected_keys), group, "Run records do not cover the frozen tags and both tasks")
        return indexed

    def inner_split(self, directory, report, label):
        np = _numpy()
        with np.load(self.path(directory + "/split.npz"), allow_pickle=False) as split:
            train, valid = np.asarray(split["train_idx"]), np.asarray(split["valid_idx"])
        self.data_access["inner_split_files_decoded"] += 1
        if any(a.ndim != 1 or not np.issubdtype(a.dtype, np.integer) for a in (train, valid)):
            raise VerificationError(f"Invalid integer split arrays: {label}")
        train, valid = train.astype(np.int64), valid.astype(np.int64)
        split_hash = hashlib.sha256(train.tobytes() + valid.tobytes()).hexdigest()
        self.check(split_hash == report.get("split_hash"), "split_consistency", f"Recomputed split hash differs: {label}")
        self.check(len(valid) == report.get("validation_rows") and len(train) + len(valid) == report.get("training_rows"),
                   "split_consistency", f"Split sizes differ: {label}")
        combined = np.concatenate((train, valid))
        self.check(np.array_equal(np.sort(combined), np.arange(report["training_rows"], dtype=np.int64)),
                   "split_consistency", f"Inner split overlaps, omits, or repeats rows: {label}")
        return split_hash, valid

    def trial_artifacts(self, directory, trials, label):
        refits = self.read_json(directory + "/refits.json")
        if not isinstance(trials, list) or not isinstance(refits, list):
            raise VerificationError(f"Expected lists of trials/refits: {label}")
        control = None
        for records, folder in ((trials, "trials"), (refits, "refits")):
            prefix = PurePosixPath(directory).parts + (folder,)
            for trial in records:
                if not isinstance(trial, dict) or not isinstance(trial.get("path"), str):
                    raise VerificationError(f"Invalid trial record: {label}")
                parts = PurePosixPath(trial["path"]).parts
                if (len(parts) != len(prefix) + 1 or parts[:-1] != prefix
                        or not TAG_RE.fullmatch(parts[-1])):
                    raise VerificationError(f"Trial/refit directory escapes its run: {label}")
                trial_directory = "/".join(parts)
                for filename in ("candidate.json", "evidence.json"):
                    self.path(f"{trial_directory}/{filename}")
                if trial.get("status") == "ok":
                    self.path(trial_directory + "/predictions.npz")
        for trial in trials:
            candidate = trial.get("candidate", {})
            if (candidate.get("family") == "lightgbm" and candidate.get("changed_component") in {None, "draft"}
                    and not candidate.get("parent_id") and not candidate.get("feature_code")
                    and not candidate.get("features", {}).get("temporal_history")
                    and candidate.get("target_transform", "none") == "none"):
                control = trial
                break
        if not self.check(control is not None and control.get("status") == "ok", "artifact_consistency",
                          f"Successful initial LightGBM control is missing: {label}"):
            return
        original = str(PurePosixPath(control["path"]) / "predictions.npz")
        alias = directory + "/initial_control_predictions.npz"
        self.path(alias)
        original_entry, alias_entry = self.payload_entries.get(original), self.payload_entries.get(alias)
        self.check(original_entry is not None and alias_entry is not None
                   and original_entry["archive_sha256"] == alias_entry["archive_sha256"],
                   "artifact_consistency", f"Initial control alias differs from its trial payload: {label}")
        if any(refit.get("status") == "ok" for refit in refits):
            self.path(directory + "/final_test_predictions.npz")

    def verify_run(self, tag, kind, row, frozen_row, task_meta):
        label = f"{tag}/{kind}"
        task_relative = f"benchmarks/work/{kind}/{tag}"
        raw_directory = row.get("run_directory")
        if not isinstance(raw_directory, str):
            raise VerificationError(f"Missing run_directory for {label}")
        parts = PurePosixPath(raw_directory).parts
        prefix = ("benchmarks", "work", kind, tag, "frankenml_runs")
        if len(parts) != 6 or parts[:5] != prefix or not TAG_RE.fullmatch(parts[-1]):
            raise VerificationError(f"run_directory does not belong to {label}: {raw_directory}")
        directory = "/".join(parts)
        report = self.read_json(directory + "/report.json")
        task_report = self.read_json(task_relative + "/frankenml_report.json")
        runtime = self.read_json(task_relative + "/frankenml_runtime.json")
        config = self.read_json(directory + "/config.json")
        selection = self.read_json(directory + "/selection.json")
        trials = self.read_json(directory + "/trials.json")
        for name in ("profile.json", "events.jsonl", "selected_predictions.npz",
                     "initial_control_predictions.npz"):
            self.path(directory + "/" + name)
        self.check(_same(report, task_report, 0, 0), "artifact_consistency", f"Canonical/task reports differ: {label}")
        self.check(_same(runtime, row.get("runtime"), 0, 0), "artifact_consistency", f"Summary/runtime differ: {label}")
        self.check(_same(row, frozen_row, 0, 0), "frozen_selection", f"Summary differs from frozen evidence: {label}")
        self.check(_same(selection, report.get("selection"), 0, 0), "artifact_consistency", f"Selection/report differ: {label}")
        self.check(report.get("task_type") == kind and report.get("evaluation_kind") == "internal_validation_only",
                   "artifact_consistency", f"Unexpected task/evaluation kind: {label}")
        self.check(report.get("metric") == task_meta.get("metric"), "artifact_consistency", f"Task metric differs: {label}")
        self.check(report.get("training_rows") == task_meta.get("development_rows")
                   and report.get("test_rows") == task_meta.get("outer_rows"),
                   "artifact_consistency", f"Development/outer row counts differ: {label}")
        self.check(row.get("policy") == config.get("policy") == report.get("policy"),
                   "artifact_consistency", f"Policy differs across records: {label}")
        self.check(_same(row.get("internal_score"), selection.get("score"), self.rtol, self.atol),
                   "artifact_consistency", f"Internal selected score differs: {label}")
        self.check(isinstance(trials, list) and len(trials) == report.get("trials_attempted") == row.get("attempts"),
                   "artifact_consistency", f"Trial counts differ: {label}")
        successful = sum(isinstance(trial, dict) and trial.get("status") == "ok" for trial in trials)
        self.check(successful > 0 and successful == report.get("trials_successful") == row.get("successful_trials"),
                   "artifact_consistency", f"Successful trial counts differ: {label}")
        self.trial_artifacts(directory, trials, label)
        self.check(runtime.get("status") == "completed" and _integer(runtime.get("returncode"))
                   and runtime["returncode"] == 0 and _integer(row.get("returncode")) and row["returncode"] == 0,
                   "runtime_success", f"Run did not complete successfully: {label}")
        self.check(runtime.get("submission_exists") is True, "runtime_success", f"No timely submission recorded: {label}")
        for key in ("code_sha256", "code_sha256_after"):
            self.check(row.get(key) == self.result["benchmark_source_sha256"], "code_consistency", f"{key} differs: {label}")
        budget = row.get("budget_seconds")
        self.check(_integer(budget, 1) and budget == config.get("seconds")
                   == report.get("budget_seconds") == runtime.get("budget_seconds"),
                   "budget_consistency", f"Budget differs across records: {label}")
        self.check(row.get("max_trials") == config.get("max_trials") and _integer(config.get("max_trials"), 1),
                   "budget_consistency", f"max_trials differs: {label}")
        self.check(_integer(config.get("threads"), 1) and config["threads"] <= 8
                   and config["threads"] == report.get("threads") == runtime.get("threads"),
                   "budget_consistency", f"CPU thread cap differs/exceeds eight: {label}")
        wall = runtime.get("wall_seconds")
        self.check(isinstance(wall, numbers.Real) and math.isfinite(wall) and 0 <= wall <= budget + 1,
                   "runtime_success", f"Wall time exceeds budget or is invalid: {label}")
        peak, limit = runtime.get("peak_process_tree_rss_mb"), runtime.get("memory_limit_mb")
        self.check(isinstance(peak, numbers.Real) and math.isfinite(peak) and peak > 0
                   and runtime.get("memory_monitor_available") is True,
                   "runtime_success", f"RSS monitoring was unavailable: {label}")
        self.check(_integer(limit, 1) and limit == config.get("memory_mb") and limit <= 32768
                   and isinstance(peak, numbers.Real) and peak <= limit + 1,
                   "budget_consistency", f"Memory evidence/cap differs: {label}")
        split_hash, valid = self.inner_split(directory, report, label)
        self.check(_same(row.get("validation"), report.get("split"), 0, 0),
                   "split_consistency", f"Split metadata differs: {label}")
        self.run_data.append({"tag": tag, "task": kind, "directory": directory,
                              "report": report, "config": config, "valid_idx": valid})
        self.result["runs"].append({"tag": tag, "task": kind, "policy": row["policy"],
            "runtime_status": runtime.get("status"), "returncode": runtime.get("returncode"),
            "budget_seconds": budget, "wall_seconds": wall, "peak_process_tree_rss_mb": peak,
            "split_sha256": split_hash, "code_sha256": row.get("code_sha256")})

    def verify_full_public_run(self, row, full, tasks):
        kind = row["task"]
        label, task_directory = f"full-public/{kind}", f"data/{kind}"
        parts = PurePosixPath(row.get("run_directory", "")).parts
        if (len(parts) != 4 or parts[:3] != ("data", kind, "frankenml_runs")
                or not TAG_RE.fullmatch(parts[-1])):
            raise VerificationError(f"Full-public run_directory does not belong to its task: {kind}")
        directory = "/".join(parts)
        report = self.read_json(directory + "/report.json")
        task_report = self.read_json(task_directory + "/frankenml_report.json")
        runtime = self.read_json(task_directory + "/frankenml_runtime.json")
        config = self.read_json(directory + "/config.json")
        selection = self.read_json(directory + "/selection.json")
        trials = self.read_json(directory + "/trials.json")
        for filename in ("profile.json", "events.jsonl", "selected_predictions.npz"):
            self.path(directory + "/" + filename)
        self.check(_same(report, task_report, 0, 0) and _same(runtime, row.get("runtime"), 0, 0),
                   "artifact_consistency", f"Full-public duplicate report/runtime differs: {kind}")
        self.check(_same(selection, report.get("selection"), 0, 0)
                   and PurePosixPath(report.get("run_directory", "")).parts == parts,
                   "artifact_consistency", f"Full-public selection/run directory differs: {kind}")
        self.check(report.get("policy") == config.get("policy") == self.release_selection["policy"]
                   and report.get("task_type") == kind and report.get("metric") == tasks[kind]["metric"]
                   and report.get("evaluation_kind") == "internal_validation_only",
                   "release_provenance", f"Full-public policy/task/quality scope differs: {kind}")
        comparisons = ((row.get("internal_score"), selection.get("score")),
                       (row.get("internal_single_best_score"), selection.get("single_best_score")),
                       (row.get("internal_split"), report.get("split")),
                       (row.get("llm_usage"), report.get("llm_usage")),
                       (row.get("first_submission_seconds"), report.get("first_submission_seconds")))
        self.check(all(_same(a, b, self.rtol, self.atol) for a, b in comparisons),
                   "artifact_consistency", f"Full-public summary fields differ from the report: {kind}")
        self.check(isinstance(trials, list) and len(trials) == row.get("trials_attempted") == report.get("trials_attempted"),
                   "artifact_consistency", f"Full-public attempted trial counts differ: {kind}")
        successful = sum(isinstance(trial, dict) and trial.get("status") == "ok" for trial in trials)
        self.check(successful > 0 and successful == row.get("trials_successful") == report.get("trials_successful"),
                   "artifact_consistency", f"Full-public successful trial counts differ: {kind}")
        self.trial_artifacts(directory, trials, label)
        self.check(runtime.get("status") == "completed" and _integer(runtime.get("returncode"))
                   and runtime["returncode"] == 0 and runtime.get("submission_exists") is True,
                   "full_public_runtime", f"Full-public execution did not complete with a submission: {kind}")
        budget = full.get("seconds_per_task")
        self.check(_integer(budget, 1) and budget <= 10800 and budget == config.get("seconds")
                   == runtime.get("budget_seconds") == report.get("budget_seconds"),
                   "budget_consistency", f"Full-public task budget differs/exceeds three hours: {kind}")
        self.check(config.get("max_trials") == full.get("max_trials_per_task")
                   and _integer(config.get("max_trials"), 1) and len(trials) <= config["max_trials"],
                   "budget_consistency", f"Full-public trial limit differs: {kind}")
        self.check(_integer(full.get("threads"), 1) and full["threads"] <= 8
                   and full["threads"] == config.get("threads") == report.get("threads") == runtime.get("threads"),
                   "budget_consistency", f"Full-public CPU limit differs/exceeds eight: {kind}")
        affinity = runtime.get("affinity_cpus")
        self.check(isinstance(affinity, list) and 0 < len(affinity) <= full["threads"]
                   and len(set(affinity)) == len(affinity) and all(_integer(cpu) for cpu in affinity),
                   "full_public_runtime", f"Full-public CPU affinity evidence is missing/invalid: {kind}")
        wall, harness_wall = runtime.get("wall_seconds"), row.get("harness_wall_seconds")
        self.check(isinstance(wall, numbers.Real) and math.isfinite(wall) and 0 < wall <= budget + 1
                   and isinstance(harness_wall, numbers.Real) and math.isfinite(harness_wall)
                   and wall <= harness_wall + 0.01 and harness_wall <= 10800,
                   "full_public_runtime", f"Full-public wall time exceeds its recorded/case budget: {kind}")
        peak, limit = runtime.get("peak_process_tree_rss_mb"), runtime.get("memory_limit_mb")
        self.check(runtime.get("memory_monitor_available") is True and isinstance(peak, numbers.Real)
                   and math.isfinite(peak) and peak > 0,
                   "full_public_runtime", f"Full-public aggregated RSS was not measured: {kind}")
        self.check(_integer(limit, 1) and limit == full.get("memory_limit_mb") == config.get("memory_mb")
                   and limit <= 32768 and isinstance(peak, numbers.Real) and peak <= limit + 1,
                   "budget_consistency", f"Full-public memory evidence/cap differs: {kind}")
        self.check(_same(row.get("remaining_to_three_hours_seconds"), round(10800 - wall, 3), 0, 0.001),
                   "full_public_runtime", f"Full-public three-hour margin differs: {kind}")
        usage = report.get("llm_usage", {})
        self.check(config.get("llm") is False and report.get("llm_enabled") is False
                   and usage.get("calls_attempted") == 0 and usage.get("successful_calls") == 0,
                   "release_provenance", f"Offline full-public run records unexpected LLM execution: {kind}")
        split_hash, _ = self.inner_split(directory, report, label)
        validation = row.get("submission_validation", {})
        self.check(isinstance(validation, dict) and all(validation.get(key) is True
                   for key in ("valid", "exact_identifier_order", "all_values_valid")),
                   "full_public_runtime", f"Original full-public submission validation did not pass: {kind}")
        submission = self.path(task_directory + "/submission.csv")
        self.check(_sha256(submission) == validation.get("submission_sha256")
                   and submission.stat().st_size == validation.get("submission_bytes"),
                   "artifact_consistency", f"Full-public submission differs from its original validation: {kind}")
        self.check(validation.get("train_rows") == report.get("training_rows")
                   and validation.get("test_rows") == report.get("test_rows"),
                   "full_public_runtime", f"Full-public validated row counts differ: {kind}")
        rows = 0
        columns, target = validation.get("columns"), report.get("target")
        self.check(isinstance(columns, list) and target in columns and len(set(columns)) == len(columns)
                   and validation.get("identifier_columns") == [column for column in columns if column != target],
                   "artifact_consistency", f"Invalid saved full-public submission schema: {kind}")
        classes = {str(value) for value in tasks[kind].get("classes") or []}
        values_valid = True
        with submission.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            self.check(reader.fieldnames == columns, "full_public_runtime", f"Full-public CSV columns differ: {kind}")
            for prediction in reader:
                rows += 1
                value = prediction.get(target)
                values_valid = values_valid and None not in prediction and value is not None
                if kind == "classification":
                    values_valid = values_valid and value in classes
                else:
                    try:
                        values_valid = values_valid and math.isfinite(float(value))
                    except (TypeError, ValueError):
                        values_valid = False
        self.data_access["full_public_submission_csv_files_parsed"] += 1
        self.check(rows == validation.get("test_rows") and values_valid, "full_public_runtime",
                   f"Full-public CSV row count or prediction values are invalid: {kind}")
        self.result["full_public_runs"].append({"task": kind, "policy": report["policy"],
            "code_sha256": full["code_sha256"], "runtime_status": runtime["status"],
            "returncode": runtime["returncode"], "wall_seconds": wall,
            "harness_wall_seconds": harness_wall, "budget_seconds": budget,
            "remaining_to_three_hours_seconds": row["remaining_to_three_hours_seconds"],
            "peak_process_tree_rss_mb": peak, "split_sha256": split_hash,
            "submission_rows": rows, "submission_sha256": validation.get("submission_sha256"),
            "identifier_order_check": "Original-data validation bound to the unchanged submission SHA; raw test CSV is excluded.",
            "quality_scope": "Internal validation; actual public-test labels are unavailable."})

    def verify_full_public(self, frozen, tasks):
        full = self.read_json("benchmarks/full_public_results.json")
        if not isinstance(full, dict) or not isinstance(full.get("runs"), list):
            raise VerificationError("Full-public results must contain a runs list")
        self.check(full.get("code_sha256") == self.result["release_source_sha256"],
                   "code_consistency", "Full-public results reference a different release source")
        self.check(full.get("selected_tag") == self.result["release_selected_tag"]
                   and full.get("policy") == self.release_selection.get("policy")
                   and full.get("pre_outer_selected_tag") == frozen["selected_tag"]
                   and full.get("selection_basis") == self.release_selection.get("selection_stage")
                   and full.get("outer_is_independent_for_final_selection") is False
                   and full.get("llm_mode") == "offline",
                   "release_provenance", "Full-public selection/provenance/LLM scope differs")
        self.check(full.get("seconds_per_task") == 10620 and full.get("max_trials_per_task") == 36,
                   "budget_consistency", "Full-public evidence does not use the declared 10620-second/36-trial configuration")
        rows = full["runs"]
        self.check(len(rows) == 2 and {row.get("task") for row in rows} == set(KINDS),
                   "full_public_runtime", "Expected exactly two full-public task records")
        for row in rows:
            if not isinstance(row, dict) or row.get("task") not in KINDS:
                raise VerificationError("Invalid full-public task record")
            before = len(self.errors)
            try:
                self.verify_full_public_run(row, full, tasks)
            except (OSError, ValueError, TypeError, KeyError, ImportError, AttributeError, IndexError) as exc:
                self.check(False, "full_public_runtime", f"{row['task']}: {type(exc).__name__}: {exc}")
            if len(self.errors) == before:
                self.result["full_public_runs_verified"] += 1
        self.check(self.result["full_public_runs_verified"] == 2, "full_public_runtime",
                   "Expected two fully verified full-public runs")

    def metadata(self):
        frozen = self.read_json("benchmarks/freeze.json")
        if not isinstance(frozen, dict):
            raise VerificationError("Freeze must be a JSON object")
        tags = frozen.get("tags")
        if (not isinstance(tags, list) or len(tags) != 3
                or any(not isinstance(tag, str) or not TAG_RE.fullmatch(tag) for tag in tags)
                or set(tags) != FINAL_TAGS):
            raise VerificationError("This case requires exactly eval_portfolio, eval_greedy and eval_graph")
        self.check(frozen.get("selected_tag") in tags, "frozen_selection", "Selected tag is not frozen")
        self.result.update(frozen_tags=tags, selected_tag=frozen.get("selected_tag"))
        self.verify_sources(frozen)
        self.verify_manifest(frozen)
        manifest = self.read_json("benchmarks/manifest.json")
        tasks = manifest.get("tasks", {})
        if any(not isinstance(tasks.get(kind), dict) for kind in KINDS):
            raise VerificationError("Preparation manifest lacks both task descriptions")
        self.result["preparation_source_sha256"] = manifest.get("source_sha256")
        if manifest.get("source_sha256") != self.result["benchmark_source_sha256"]:
            self.warnings.append("Preparation used an earlier source SHA; compared runs are checked against the final freeze SHA.")
        expected = {(tag, kind) for tag in tags for kind in KINDS}
        frozen_rows = self.row_index(frozen.get("selection_evidence"), "frozen_selection", expected)
        for tag in tags:
            rows = self.row_index(self.read_json(f"benchmarks/{tag}_summary.json"), "frozen_selection",
                                  {(tag, kind) for kind in KINDS})
            for kind in KINDS:
                key = (tag, kind)
                if key not in rows or key not in frozen_rows:
                    continue
                before = len(self.errors)
                try:
                    self.verify_run(tag, kind, rows[key], frozen_rows[key], tasks[kind])
                except (OSError, ValueError, TypeError, KeyError, ImportError, AttributeError, IndexError) as exc:
                    self.check(False, "artifact_consistency", f"{tag}/{kind}: {type(exc).__name__}: {exc}")
                if len(self.errors) == before:
                    self.result["runs_verified"] += 1
        self.check(self.result["runs_verified"] == 6, "artifact_consistency", "Expected six fully verified runs")
        for kind in KINDS:
            rows = [row for row in self.result["runs"] if row["task"] == kind]
            self.check(len(rows) == 3 and len({row["split_sha256"] for row in rows}) == 1,
                       "split_consistency", f"Compared tags do not share the same {kind} inner split")
        self.check(len({row["budget_seconds"] for row in self.result["runs"]}) == 1,
                   "budget_consistency", "The six runs do not share one wall-clock budget")
        for setting in ("max_trials", "threads", "seed", "memory_mb"):
            self.check(len({row["config"].get(setting) for row in self.run_data}) == 1,
                       "budget_consistency", f"Compared configurations differ in {setting}")
        self.frozen, self.tasks = frozen, tasks
        self.verify_full_public(frozen, tasks)

    def outer(self):
        # This method is reached only after explicit CLI authorization and a
        # successful metadata/freeze check. No caller in default mode invokes it.
        for row in self.deferred:
            self.verify_payload_file(row)
        if self.deferred_verification_sha:
            self.check(_sha256(self.path("benchmarks/evidence_verification.json")) == self.deferred_verification_sha,
                       "artifact_consistency", "Archived verification report SHA differs")
        self.result["payload_verified"] = self.checks["artifact_consistency"] is True
        if self.errors:
            return
        np = _numpy()
        metric_path = self.path(BENCHMARK_SOURCE_DIRECTORY + "/frankenml/metrics.py")
        spec = importlib.util.spec_from_file_location("_verified_frankenml_metrics", metric_path)
        if spec is None or spec.loader is None:
            raise VerificationError("Cannot load the verified metric implementation")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        expected_keys = {(tag, kind) for tag in self.frozen["tags"] for kind in KINDS}
        expected = self.row_index(self.read_json("benchmarks/outer_results.json"), "outer_metrics", expected_keys)
        self.data_access["outer_results_json_parsed"] = True
        release_evidence = self.row_index(self.release_selection.get("evidence"), "release_provenance", expected_keys)
        sealed = {}
        for kind in KINDS:
            with np.load(self.path(f"benchmarks/sealed/{kind}_outer.npz"), allow_pickle=False) as archive:
                y = np.asarray(archive["y"])
                train_idx, holdout_idx = np.asarray(archive["train_idx"]), np.asarray(archive["holdout_idx"])
            self.data_access["sealed_target_files_decoded"] += 1
            self.check(y.ndim == 1 and len(y) == self.tasks[kind]["outer_rows"],
                       "outer_metrics", f"Sealed outer target row count differs: {kind}")
            self.check(len(train_idx) == self.tasks[kind]["development_rows"] and len(holdout_idx) == len(y),
                       "outer_metrics", f"Sealed outer split sizes differ: {kind}")
            joined = np.concatenate((train_idx, holdout_idx))
            self.check(joined.ndim == 1 and np.issubdtype(joined.dtype, np.integer)
                       and np.array_equal(np.sort(joined), np.arange(len(joined))),
                       "outer_metrics", f"Sealed outer split overlaps/omits rows: {kind}")
            sealed[kind] = y
        for run in self.run_data:
            tag, kind, directory = run["tag"], run["task"], run["directory"]
            key = (tag, kind)
            if key not in expected:
                continue
            filename, source = "final_test_predictions.npz", "full_refit"
            if not self.path(directory + "/" + filename, required=False).is_file():
                filename, source = "selected_predictions.npz", "validation_models"
            with np.load(self.path(directory + "/" + filename), allow_pickle=False) as archive:
                prediction = np.asarray(archive["test_pred"])
            self.data_access["prediction_npz_files_decoded"] += 1
            with np.load(self.path(directory + "/selected_predictions.npz"), allow_pickle=False) as archive:
                self.check(np.array_equal(archive["valid_idx"], run["valid_idx"]), "split_consistency",
                           f"Prediction/validation row alignment differs: {tag}/{kind}")
            self.data_access["prediction_npz_files_decoded"] += 1
            y, task = sealed[kind], self.tasks[kind]
            score = float(module.score_predictions(y, prediction, task["metric"]))
            self.data_access["outer_scores_computed"] += 1
            diagnostics = module.metric_summary(y, prediction, kind, task["metric"], task.get("classes"))
            recorded = expected[key]
            self.check(recorded.get("metric") == task["metric"] and recorded.get("rows") == len(y)
                       and recorded.get("prediction_source") == source
                       and recorded.get("selected_before_reveal") is (tag == self.frozen["selected_tag"]),
                       "outer_metrics", f"Outer result metadata differs: {tag}/{kind}")
            self.check(_same(recorded.get("score"), score, self.rtol, self.atol),
                       "outer_metrics", f"Outer score differs: {tag}/{kind}")
            self.check(_same(recorded.get("diagnostics"), diagnostics, self.rtol, self.atol),
                       "outer_metrics", f"Outer diagnostics differ: {tag}/{kind}")
            release_row = release_evidence.get(key, {})
            self.check(release_row.get("metric") == task["metric"] and release_row.get("rows") == len(y)
                       and _same(release_row.get("score"), score, self.rtol, self.atol),
                       "release_provenance", f"Post-outer selection evidence differs from rescoring: {tag}/{kind}")
            self.result["outer_results_verified"].append({"tag": tag, "task": kind, "metric": task["metric"],
                "rows": int(len(y)), "prediction_source": source, "recomputed_score": score,
                "recorded_score": recorded.get("score"), "absolute_difference": abs(score - float(recorded["score"]))})
        self.result["outer_scored"] = len(self.result["outer_results_verified"]) == 6
        self.check(self.result["outer_scored"], "outer_metrics", "Expected six recomputed outer results")

    def run(self):
        # Loading the archived metrics in opt-in mode must not add __pycache__
        # files to the extracted evidence tree or change its payload.
        sys.dont_write_bytecode = True
        try:
            self.metadata()
            if self.score_requested and not self.errors and all(self.checks[name] is True for name in CORE_CHECKS):
                self.outer()
        except (OSError, ValueError, TypeError, KeyError, ImportError, AttributeError, IndexError) as exc:
            group = "outer_metrics" if self.score_requested and hasattr(self, "frozen") else "artifact_consistency"
            self.check(False, group, f"{type(exc).__name__}: {exc}")
        self.result["checked_payload_files"] = self.checked_files
        self.result["deferred_payload_files"] = [] if self.result["payload_verified"] else [r["path"] for r in self.deferred]
        self.result["created_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        passed = (not self.errors and self.result["runs_verified"] == 6 and self.result["full_public_runs_verified"] == 2
                  and all(self.checks[name] is True for name in CORE_CHECKS)
                  and (not self.score_requested or (self.result["outer_scored"] and self.checks["outer_metrics"] is True)))
        self.result["ok"], self.result["status"] = passed, "passed" if passed else "failed"
        return self.result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("archive", type=Path, help="Directory containing the extracted frankenml_research.zip")
    parser.add_argument("--score-outer", action="store_true",
                        help="Explicitly open sealed targets/predictions and recompute the frozen outer results")
    parser.add_argument("--expected-source-sha256", help="Optional independently trusted final source SHA256")
    parser.add_argument("--output", type=Path, help="Write a JSON verification report, preferably outside the archive")
    parser.add_argument("--rtol", type=float, default=1e-10)
    parser.add_argument("--atol", type=float, default=1e-10)
    args = parser.parse_args(argv)
    if args.expected_source_sha256 and not HASH_RE.fullmatch(args.expected_source_sha256):
        parser.error("--expected-source-sha256 must contain 64 lowercase hexadecimal characters")
    if any(not math.isfinite(v) or v < 0 for v in (args.rtol, args.atol)):
        parser.error("Metric comparison tolerances must be finite and nonnegative")
    result = Verifier(args.archive, args.score_outer, args.expected_source_sha256, args.rtol, args.atol).run()
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        destination = args.output.resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=destination.parent,
                                         prefix=".verify_", suffix=".json", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text + "\n")
        os.replace(temporary, destination)
    print(text)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
