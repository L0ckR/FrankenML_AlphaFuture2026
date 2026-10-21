"""Run the selected experimental variant on complete public train/test inputs.

This script is separate from the frozen comparison harness. It never opens
sealed labels or computes an official test metric. Input files are copied from
data/{task} to an isolated full_public_work directory for each tag. Only an
explicit --key-file can authorize a credential for a live child agent; neither
the credential nor its path is recorded.

Example, after both comparison stages:
    python benchmarks/llm_full_public.py --variant adaptive --tag full_adaptive \
        --task both --seconds 10620 --max-trials 36 --key-file /tmp/credential_file

Read-only input/provenance inspection before the comparison finishes:
    python benchmarks/llm_full_public.py --inspect
"""
from __future__ import annotations

import argparse
import csv
from importlib import metadata
import json
from pathlib import Path
import shutil
import sys

import llm_benchmark as harness

ROOT = Path(__file__).resolve().parents[1]
FULL_SCOPE = "official_unlabelled_test_prediction_run"


def output_path(tag):
    return ROOT / "benchmarks" / f"{harness.name(tag)}_full_public_results.json"


def old_run_directory(reference, row):
    recorded = Path(row["run_directory"])
    candidates = [recorded, reference / "data" / row["task"] / "frankenml_runs" / recorded.name]
    for candidate in candidates:
        candidate = candidate.resolve()
        try:
            candidate.relative_to(reference)
        except ValueError:
            continue
        if (candidate / "report.json").is_file() and (candidate / "profile.json").is_file():
            return candidate
    raise FileNotFoundError("Cannot resolve the original full-public run report/profile inside the reference project")


def full_reference(reference_project):
    """Read original full-run metadata and hash inputs; do not load any labels."""
    reference = Path(reference_project).resolve()
    if reference == ROOT:
        raise ValueError("The original reference project must remain separate")
    previous_path = reference / "benchmarks" / "full_public_results.json"
    previous = harness.read_json(previous_path)
    by_kind = {row["task"]: row for row in previous["runs"]}
    if set(by_kind) != set(harness.TASKS) or len(previous["runs"]) != 2:
        raise ValueError("The original full-public record must contain exactly the two public tasks")
    specs = {}
    for kind in harness.TASKS:
        old = by_kind[kind]
        run_directory = old_run_directory(reference, old)
        report = harness.read_json(run_directory / "report.json")
        profile = harness.read_json(run_directory / "profile.json")
        if report.get("task_type") != kind or report.get("metric") != old.get("metric"):
            raise ValueError("Original full-public task metadata is inconsistent")
        classes = []
        if kind == "classification":
            class_counts = sorted(profile["target_summary"]["class_counts"], key=lambda item: item["class_index"])
            if [item["class_index"] for item in class_counts] != list(range(len(class_counts))):
                raise ValueError("Original class encoding does not have consecutive aligned indices")
            classes = [item["class_label"] for item in class_counts]
        original_inputs = reference / "data" / kind
        new_inputs = ROOT / "data" / kind
        expected_hashes = harness.input_hashes(original_inputs)
        if harness.input_hashes(new_inputs) != expected_hashes:
            raise RuntimeError("Experimental full-public inputs differ from the original official inputs")
        if report["training_rows"] != old["submission_validation"]["train_rows"] or report["test_rows"] != old["submission_validation"]["test_rows"]:
            raise ValueError("Original full-public report and CSV validation disagree about row counts")
        if report["split"] != old["internal_split"]:
            raise ValueError("Original full-public split reports disagree")
        specs[kind] = {
            "input_directory": str(new_inputs), "input_sha256": expected_hashes,
            "training_rows": report["training_rows"], "test_rows": report["test_rows"],
            # Compatibility field for the frozen generic CSV checker. No outer
            # labels or outer arrays are associated with this specification.
            "outer_rows": report["test_rows"],
            "target": report["target"], "metric": report["metric"], "classes": classes,
            "expected_inner_split_hash": report["split_hash"],
            "expected_inner_split": report["split"],
            "previous_full_report_sha256": harness.digest(run_directory / "report.json"),
            "previous_profile_sha256": harness.digest(run_directory / "profile.json"),
        }
    return {"previous_full_results_sha256": harness.digest(previous_path),
            "previous_release_source_sha256": previous["code_sha256"],
            "reference_project": str(reference), "tasks": specs}


def selection_provenance(series, variant):
    protocol_path = harness.protocol_path(series)
    comparison_path = harness.comparison_path(series, outer=True)
    protocol = harness.read_json(protocol_path)
    comparison = harness.read_json(comparison_path)
    if protocol.get("series") != series or comparison.get("series") != series:
        raise RuntimeError("Full-public selection belongs to a different experimental series")
    current_source = harness.source_hash()
    if current_source != protocol["source_sha256"] or current_source != comparison["source_sha256"]:
        raise RuntimeError("The full-public run must use the source selected by the frozen comparison")
    if harness.digest(Path(harness.__file__)) != protocol["harness_sha256"]:
        raise RuntimeError("The common comparison harness changed after source freeze")
    if harness.digest(ROOT / "docs" / "llm_protocol.md") != protocol["protocol_document_sha256"]:
        raise RuntimeError("The formal protocol document changed after its freeze")
    snapshot = harness.check_source_snapshot(protocol)
    actual_versions = {}
    for package, expected in protocol.get("package_versions", {}).items():
        try:
            actual_versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            actual_versions[package] = None
        if actual_versions[package] != expected:
            raise RuntimeError(f"Installed package version changed after the formal freeze: {package}")
    if sys.version.split()[0] != protocol.get("python"):
        raise RuntimeError("Python version changed after the formal freeze")
    if comparison.get("selection_stage") != "post_outer_development_selection" or comparison.get("independent_test") is not False:
        raise ValueError("The development-selection provenance is missing or incorrectly labelled")
    if comparison.get("selected_variant") != variant:
        raise ValueError("The requested variant is not the committed best-observed development selection")
    return {
        "series": series, "source_sha256": current_source,
        "source_snapshot": harness.relative(snapshot),
        "comparison_harness_sha256": protocol["harness_sha256"],
        "full_public_harness_sha256": harness.digest(Path(__file__)),
        "python": sys.version.split()[0], "package_versions": actual_versions,
        "protocol_sha256": harness.digest(protocol_path),
        "development_comparison_sha256": harness.digest(comparison_path),
        "development_comparison_path": harness.relative(comparison_path),
        "selected_tag": comparison["selected_tag"], "selected_variant": variant,
        "pre_outer_selected_tag": comparison["pre_outer_selected_tag"],
        "pre_outer_selected_variant": comparison["pre_outer_selected_variant"],
        "selection_stage": comparison["selection_stage"],
        "independent_test": False, "independent_quality_estimate": None,
    }


def check_prediction_csv(row, spec):
    """Check numerical evidence against the CSV, using no evaluation labels."""
    sys.path.insert(0, str(ROOT))
    import numpy as np
    from frankenml.metrics import validate_predictions

    prediction_path = harness.within_root(row["prediction_artifact"])
    with np.load(prediction_path, allow_pickle=False) as saved:
        pred = validate_predictions(saved["test_pred"], spec["test_rows"], row["task"], len(spec["classes"]))
    csv_path = harness.within_root(row["task_directory"]) / "submission.csv"
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        values = [item[spec["target"]] for item in csv.DictReader(stream)]
    if row["task"] == "classification":
        encoded = pred.argmax(axis=1) if pred.ndim == 2 else pred.astype(int)
        matches = values == [str(spec["classes"][int(index)]) for index in encoded]
    else:
        matches = bool(np.allclose(np.asarray(values, dtype=float), pred, rtol=1e-10, atol=1e-10))
    if not matches:
        raise RuntimeError("Final prediction artifact does not reproduce the official-test submission CSV")
    return {"prediction_matches_submission": True,
            "prediction_sha256": harness.digest(prediction_path),
            "submission_sha256": harness.digest(csv_path),
            "official_test_metric": None, "official_test_labels_loaded": False}


def run(args):
    if not args.variant or not args.tag:
        raise ValueError("A full-public run requires --variant and --tag")
    harness.name(args.tag)
    if args.variant == "offline" and args.key_file:
        raise ValueError("An offline full-public run does not accept a key file")
    provenance = selection_provenance(args.series, args.variant)
    reference = full_reference(args.reference_project)
    common = harness.settings(args)
    key = harness.credential(args.key_file) if args.variant != "offline" else None
    destination_summary = output_path(args.tag)
    payload = {
        "schema_version": 1, "created_utc": harness.utc_now(), "tag": args.tag,
        "variant": args.variant, "provenance": provenance, "common_settings": common,
        "variant_settings": harness.variant_settings(args.variant),
        "evaluation_scope": FULL_SCOPE, "independent_test": False,
        "official_test_metric": None, "official_test_labels_available": False,
        "official_test_labels_loaded": False, "sealed_or_outer_arrays_loaded": False,
        "quality_scope": "Internal validation on public training labels only; official test quality is unknown",
        "reference": {
            "previous_full_results_sha256": reference["previous_full_results_sha256"],
            "previous_release_source_sha256": reference["previous_release_source_sha256"],
            "tasks": {kind: {key: value for key, value in spec.items() if key not in {"outer_rows", "input_directory"}}
                      for kind, spec in reference["tasks"].items()},
        },
        "runs": [],
    }
    if destination_summary.exists():
        previous = harness.read_json(destination_summary)
        for field in ("tag", "variant", "provenance", "common_settings", "variant_settings", "reference"):
            if previous.get(field) != payload[field]:
                raise ValueError("This full-public tag already belongs to different settings, inputs or provenance")
        payload = previous
    chosen_tasks = harness.TASKS if args.task == "both" else (args.task,)
    with harness.runner_lock("full_" + args.tag):
        for kind in chosen_tasks:
            if any(row["task"] == kind for row in payload["runs"]):
                raise FileExistsError("This task already has a full-public measurement under the tag; choose a new tag")
            if selection_provenance(args.series, args.variant) != provenance:
                raise RuntimeError("Full-public provenance changed between task runs")
            spec = reference["tasks"][kind]
            directory = ROOT / "benchmarks" / "full_public_work" / kind / args.tag
            directory.mkdir(parents=True, exist_ok=False)
            for filename in harness.INPUT_FILES:
                shutil.copyfile(Path(spec["input_directory"]) / filename, directory / filename)
            copied = harness.input_hashes(directory)
            if copied != spec["input_sha256"]:
                raise RuntimeError("Copied full-public inputs differ from their committed reference bytes")
            before = harness.source_hash()
            row = {"task": kind, "tag": args.tag, "variant": args.variant,
                   "status": "running", "started_utc": harness.utc_now(),
                   "task_directory": harness.relative(directory), "code_sha256": before,
                   "input_sha256": copied, "official_test_metric": None,
                   "evaluation_scope": FULL_SCOPE, "independent_test": False}
            payload["runs"].append(row)
            harness.atomic_json(destination_summary, payload)

            def checkpoint(progress):
                row["checkpoint"] = progress
                harness.atomic_json(destination_summary, payload)

            try:
                launch = harness.execute(directory, common, args.variant, key,
                                         ROOT / "benchmarks" / f"{args.tag}_full_public_{kind}.log", checkpoint)
                row.update(harness.gather(directory, spec, common, args.variant, launch, before, copied, key))
                row.pop("selection_eligible", None)
                row.update(check_prediction_csv(row, spec))
                report = harness.read_json(directory / "frankenml_report.json")
                row["gates"].update(
                    full_training_row_count=report.get("training_rows") == spec["training_rows"],
                    full_test_row_count=report.get("test_rows") == spec["test_rows"],
                    prediction_matches_submission=row["prediction_matches_submission"],
                    selected_provenance_unchanged=selection_provenance(args.series, args.variant) == provenance,
                )
                row["completion_passed"] = all(row["gates"].values())
                row["status"] = "completed" if row["completion_passed"] else "failed_gates"
                row["full_public_harness_sha256_after"] = harness.digest(Path(__file__))
                row["training_rows"] = spec["training_rows"]
                row["test_rows"] = spec["test_rows"]
                row["official_test_metric"] = None
                row["independent_test"] = False
            except Exception as exc:
                message = str(exc)
                if key:
                    message = message.replace(key, "[REDACTED]")
                row.update(status="harness_error", error_type=type(exc).__name__, error=message[:2000],
                           code_sha256_after=harness.source_hash(), completion_passed=False,
                           official_test_metric=None, finished_utc=harness.utc_now())
                harness.atomic_json(destination_summary, payload)
                raise RuntimeError(f"Full-public run failed; inspect {harness.relative(destination_summary)}") from None
            payload["total_calls_attempted"] = sum(r.get("llm_usage", {}).get("calls_attempted", 0) for r in payload["runs"])
            payload["total_output_budget_charged"] = sum(r.get("llm_usage", {}).get("output_budget_charged", 0) for r in payload["runs"])
            payload["total_supervisor_wall_seconds"] = round(sum(r.get("runtime", {}).get("wall_seconds", 0) for r in payload["runs"]), 3)
            harness.atomic_json(destination_summary, payload)
            print(json.dumps({key: row.get(key) for key in
                              ("task", "tag", "variant", "status", "training_rows", "test_rows", "internal_score", "official_test_metric", "harness_wall_seconds", "llm_treatment_verified", "feature_code_treatment_observed")}, ensure_ascii=False), flush=True)
            if not row["completion_passed"]:
                return 2
    return 0


def inspect_inputs(args):
    reference = full_reference(args.reference_project)
    result = {"source_sha256": harness.source_hash(), "evaluation_scope": FULL_SCOPE,
              "independent_test": False, "official_test_metric": None,
              "api_calls": 0, "training_runs": 0, "sealed_or_outer_arrays_loaded": False,
              "tasks": {kind: {key: spec[key] for key in
                                ("training_rows", "test_rows", "target", "metric", "expected_inner_split_hash", "input_sha256")}
                        for kind, spec in reference["tasks"].items()}}
    print(json.dumps(result, ensure_ascii=False, indent=2))


def status(args):
    if not args.tag:
        raise ValueError("Status requires --tag")
    payload = harness.read_json(output_path(args.tag))
    result = []
    for row in payload["runs"]:
        brief = {key: row.get(key) for key in
                 ("task", "tag", "variant", "status", "test_rows", "internal_score", "official_test_metric", "harness_wall_seconds", "llm_treatment_verified")}
        if row["status"] == "running":
            brief["checkpoint"] = harness.live_checkpoint(harness.within_root(row["task_directory"]))
        else:
            brief["calls_attempted"] = row.get("llm_usage", {}).get("calls_attempted")
            brief["failed_gates"] = [gate for gate, passed in row.get("gates", {}).items() if not passed]
        result.append(brief)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inspect", action="store_true", help="Read full input/split provenance only; no API, fitting or outer loading")
    mode.add_argument("--status", action="store_true", help="Read the full-public checkpoint only")
    parser.add_argument("--variant", choices=harness.MAIN_VARIANTS)
    parser.add_argument("--tag")
    parser.add_argument("--task", choices=(*harness.TASKS, "both"), default="both")
    parser.add_argument("--series", default=harness.DEFAULT_SERIES)
    parser.add_argument("--seconds", type=int, default=10620)
    parser.add_argument("--max-trials", type=int, default=36)
    parser.add_argument("--max-calls", type=int, default=8)
    parser.add_argument("--max-output-tokens", type=int, default=18000)
    parser.add_argument("--key-file", help="Credential for the live child agent only; never stored or printed")
    parser.add_argument("--reference-project", type=Path, default=harness.REFERENCE_ROOT)
    args = parser.parse_args()
    harness.name(args.series)
    if not (30 <= args.seconds <= 10620 and 1 <= args.max_trials <= 100 and 0 <= args.max_calls <= 12 and 0 <= args.max_output_tokens <= 18000):
        raise ValueError("Invalid full-public resource bounds")
    if (args.inspect or args.status) and args.key_file:
        raise ValueError("A credential is accepted only for an explicit live run")
    if args.inspect:
        inspect_inputs(args)
    elif args.status:
        status(args)
    else:
        return run(args)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, FileNotFoundError, FileExistsError) as error:
        print(f"llm_full_public: {error}", file=sys.stderr)
        raise SystemExit(2)
