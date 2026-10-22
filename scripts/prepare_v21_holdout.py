#!/usr/bin/env python3
"""Prepare four preselected UCI cases without model fitting or outer scoring.

Only public source labels are parsed to write the supervised training target and
sealed evaluator arrays. Split construction accepts X only. Outer labels are
neither summarized nor reopened. This script refuses to overwrite a preparation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import shlex
import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

import prepare_v13_holdout as shared

ROOT = Path(__file__).resolve().parents[1]
OUTER_SEED = 20261028
ENGINE_SEEDS = (20261028, 20261029)
NAMES = ("glass", "vehicle", "auto_mpg", "servo")
HELPER_SHA = "f8c20337d7996b8af78f7b21715acdcf0182a521f42c3b8eece2e24a45ce5e76"
SOURCES = {
    "glass": (42, "glass+identification", "499c07a17115bf63100bb19cc1fdefad7f464bf5dc2b168930fa2071fd6b6e65", "10.24432/C5WW2P", "German, B. (1987). Glass Identification"),
    "vehicle": (149, "statlog+vehicle+silhouettes", "66ca807d5be5e3403cf035a579e85113880c3019d6cde825670deff05a4a71e0", "10.24432/C5HG6N", "Mowforth, P. and Shepherd, B. Statlog (Vehicle Silhouettes), Turing Institute, Glasgow"),
    "auto_mpg": (9, "auto+mpg", "5fc1507522b73b8050d3aa45df51eefe1b666ae5f428a5f1347b6483339f1003", "10.24432/C5859H", "Quinlan, R. (1993). Auto MPG"),
    "servo": (87, "servo", "02822bd9f00d8af7394163649e6398711da0a0b02170e380fd4d15b14e8a5659", "10.24432/C5Q30F", "Ulrich, K. (1986). Servo"),
}
ALIASES = {
    "glass": ["glass", "glass_identification"],
    "vehicle": ["vehicle", "vehicle_silhouettes", "statlog_vehicle_silhouettes"],
    "auto_mpg": ["auto_mpg", "autompg", "auto-mpg"],
    "servo": ["servo", "servomechanism"],
}


def dump_new(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(content, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def index_sha(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def source(base, name):
    number, slug, expected, doi, attribution = SOURCES[name]
    page = f"https://archive.ics.uci.edu/dataset/{number}/{slug}"
    url = f"https://archive.ics.uci.edu/static/public/{number}/{slug}.zip"
    path = shared.fetch(url, base / "raw" / f"{name}.zip", expected)
    metadata = shared.source_record(path, url, [page, f"https://doi.org/{doi}"],
        {"name": "CC BY 4.0", "url": "https://creativecommons.org/licenses/by/4.0/",
         "evidence_url": page, "attribution": attribution + ". UCI Machine Learning Repository."},
        provider="UCI Machine Learning Repository", uci_id=number, doi=doi,
        is_synthetic=(name == "servo"), synthetic_origin="Original public servo-system simulation" if name == "servo" else None)
    with zipfile.ZipFile(path) as archive:
        metadata["source_archive_members"] = [{"name": m.filename, "bytes": m.file_size} for m in archive.infolist()]
    return zipfile.ZipFile(path), metadata


def split_exact(X):
    """Whole exact-predictor groups; no labels, class stratification or retries."""
    groups = shared.feature_hash(X)
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=.25,
        random_state=OUTER_SEED).split(X, groups=groups))
    train, test = np.sort(train), np.sort(test)
    if np.intersect1d(groups[train], groups[test]).size:
        raise ValueError("Exact predictor group overlap; do not retry")
    _, sizes = np.unique(groups, return_counts=True)
    return train, test, groups, {
        "kind": "fixed_target_free_exact_predictor_group_holdout", "seed": OUTER_SEED,
        "requested_test_group_fraction": .25, "actual_test_row_fraction": len(test) / len(X),
        "group_definition": "Exact values of all original predictors, excluding source IDs and target",
        "source_rows": len(X), "unique_split_groups": len(sizes), "largest_group_rows": int(sizes.max()),
        "train_groups": int(len(np.unique(groups[train]))), "test_groups": int(len(np.unique(groups[test]))),
        "exact_feature_group_overlap": 0, "split_group_overlap": 0,
        "labels_used_for_split": False, "seed_retries": 0, "engine_seed_changes_outer": False,
        "purged_source_rows": 0, "train_source_indices_sha256": index_sha(train),
        "test_source_indices_sha256": index_sha(test),
    }


def split_temporal_names(X):
    """Nearest 25% complete future-year block, then purge shared earlier names.

    The boundary is chosen once from predictor years/counts only. A group that
    crosses it contributes its future rows to test and no earlier rows to train.
    Names are exact supplied strings: no target-aware grouping or typo repair.
    """
    times = X["model_year"].to_numpy(dtype=int)
    candidates = sorted(np.unique(times))[1:]
    if not candidates:
        raise ValueError("No chronological boundary")
    cutoff = min(candidates, key=lambda value: (abs(float(np.mean(times >= value)) - .25), int(value)))
    groups = pd.factorize(X["car_name"], sort=True)[0]
    test = np.flatnonzero(times >= cutoff)
    before = times < cutoff
    crosses = np.isin(groups, np.unique(groups[test]))
    train = np.flatnonzero(before & ~crosses)
    purged = np.flatnonzero(before & crosses)
    exact = shared.feature_hash(X)
    if not len(train) or not len(test) or times[train].max() >= times[test].min():
        raise ValueError("Invalid strict chronology; no alternative split")
    if np.intersect1d(groups[train], groups[test]).size or np.intersect1d(exact[train], exact[test]).size:
        raise ValueError("Cross-partition car-name or duplicate group")
    return train, test, groups, {
        "kind": "chronological_whole_year_holdout_with_prior_name_purge", "seed": None,
        "requested_test_row_fraction": .25, "actual_test_source_row_fraction": len(test) / len(X),
        "actual_test_retained_row_fraction": len(test) / (len(train) + len(test)),
        "boundary_rule": "Among observed year boundaries, minimize absolute distance to25%future source rows; tie chooses earlier boundary; purge prior rows of any future exact car_name",
        "time_column": "model_year", "cutoff_model_year": int(cutoff),
        "train_time_min": int(times[train].min()), "train_time_max": int(times[train].max()),
        "test_time_min": int(times[test].min()), "test_time_max": int(times[test].max()),
        "group_definition": "Exact supplied car_name; all exact predictor duplicates necessarily share this name",
        "source_rows": len(X), "unique_split_groups": int(len(np.unique(groups))),
        "train_groups": int(len(np.unique(groups[train]))), "test_groups": int(len(np.unique(groups[test]))),
        "purged_source_rows": len(purged), "purged_name_groups": int(len(np.unique(groups[purged]))),
        "purged_source_indices_sha256": index_sha(purged), "exact_feature_group_overlap": 0,
        "split_group_overlap": 0, "labels_used_for_split": False, "seed_retries": 0,
        "engine_seed_changes_outer": False, "train_source_indices_sha256": index_sha(train),
        "test_source_indices_sha256": index_sha(test),
    }


def save(base, name, X, y, train, test, groups, split, src, *, title, target,
         task_type, metric, descriptions, limitations, class_labels=(), texts=(), temporal=False):
    """Serialize directly; unlike a legacy helper, never inspect test class counts."""
    case = base / "cases" / name
    data = case / "data"
    data.mkdir(parents=True, exist_ok=False)
    evaluator = base / "evaluator"
    evaluator.mkdir(exist_ok=True)
    y = np.asarray(y)
    if y.dtype == object:
        y = y.astype(str)
    group_column = "car_name_group" if temporal else "validation_group"
    features = X.copy()
    features[group_column] = [f"component_{int(g):020d}" for g in groups]
    features.insert(0, "row_id", [f"{name}_{i:06d}" for i in range(len(X))])
    train_frame, test_frame = features.iloc[train].copy(), features.iloc[test].copy()
    train_frame[target] = y[train]
    class_support = None
    if task_type == "classification":
        class_support = {str(label): int((train_frame[target].astype(str) == str(label)).sum()) for label in class_labels}
        if set(train_frame[target].astype(str)) != set(map(str, class_labels)) or not all(class_support.values()):
            raise ValueError("Missing declared training class on the preselected split; retain failure, no retries")
    train_frame.to_csv(data / "train.csv", index=False)
    test_frame.to_csv(data / "test.csv", index=False)
    sample = test_frame[["row_id"]].copy()
    sample[target] = str(class_labels[0]) if class_labels else 0.0
    sample.to_csv(data / "sample_submission.csv", index=False)
    dictionary = [{"feature": "row_id", "role": "id", "dtype": "string", "description": "Stable output row identifier, never a predictor", "unit": ""}]
    for column in X:
        dtype, description, unit = descriptions[column]
        dictionary.append({"feature": column, "role": "time" if temporal and column == "model_year" else "feature",
            "dtype": dtype, "description": description, "unit": unit})
    dictionary += [
        {"feature": group_column, "role": "group", "dtype": "string", "description": "Non-predictive whole validation group; exclude from features and never cross train/validation partitions", "unit": ""},
        {"feature": target, "role": "target", "dtype": "category" if class_labels else "numeric", "description": "Original supplied training outcome; absent from test", "unit": "original source units"},
    ]
    pd.DataFrame(dictionary).to_csv(data / "data_dictionary.csv", index=False)
    task = (f"# {title}\n\nTask type: {task_type}. Target: `{target}`. Primary metric: "
        + ("Macro-F1 over original labels " + ", ".join(map(str, class_labels)) + ". Return one original class label per row. " if class_labels else "RMSE in original target units. Return finite original-scale values. ")
        + f"`{group_column}` is a non-predictive validation group. Exclude it and `row_id` from predictors and keep complete groups together. "
        + ("Test rows are later model years and unseen exact car names. Validate chronologically: train on strictly earlier model_year values, purge earlier rows of groups in the validation period. model_year is the supplied ordered two-digit year. car_name is supplied text available at inference; learn its representation from training only. " if temporal else "No common observation chronology is supplied. ")
        + "Fit all learned preprocessing only on the training partition.\n\nInput files:\n"
        "- `data/train.csv`\n- `data/test.csv`\n- `data/data_dictionary.csv`\n- `data/sample_submission.csv`\n\n"
        f"Write `submission.csv` with exactly columns `row_id,{target}` in test order, one output per input row. "
        "Template values are placeholders, not true answers.\n")
    (case / "task.md").write_text(task, encoding="utf-8")
    # Outer outcome bytes are written once, outside the agent inputs. No np.load.
    evaluator_path = evaluator / f"{name}.npz"
    np.savez_compressed(evaluator_path, y_true=y[test], row_ids=test_frame.row_id.to_numpy(dtype=str),
        train_indices=train, test_indices=test)
    metadata = {**src, "name": name, "title": title, "task_type": task_type, "metric": metric,
        "target": target, "output_column": target, "output_columns": ["row_id", target],
        "output_kind": "labels" if class_labels else "values", "id_columns": ["row_id"], "group_column": group_column,
        "time_column": "model_year" if temporal else None, "text_columns": list(texts), "data_dir": "data",
        "n_rows": len(train) + len(test), "original_source_rows": len(X), "train_rows": len(train), "test_rows": len(test),
        "n_features": X.shape[1], "split": {**split, "train_rows": len(train), "test_rows": len(test)},
        "class_labels": list(map(str, class_labels)) if class_labels else None,
        "training_class_counts": class_support, "outer_class_counts_inspected": False,
        "training_missing_predictor_cells": int(X.iloc[train].isna().sum().sum()),
        "source_accessed": "2026-10-22", "preparation_script_sha256": shared.sha(__file__), "generic_helper_sha256": HELPER_SHA,
        "source_column_descriptions": "Original UCI archive documentation; only parsing/naming and non-predictive groups added",
        "limitations": ["Public historical data can occur in LLM pretraining; local unused status does not imply pretraining novelty",
            "Small fixed holdout with sampling uncertainty; published scores use other splits/metrics", *limitations],
        "models_run_during_preparation": False, "scores_computed_during_preparation": False,
        "selection_based_on_agent_performance": False, "outer_labels_visible_to_agent": False,
        "evaluator_labels_outside_task": True, "evaluator_arrays_reopened": False,
        "split_fixed_before_agent_run": True, "frozen_before_any_model_run": True, "no_seed_or_parameter_selection": True,
        "planned_engine_seeds": list(ENGINE_SEEDS), "engine_seeds_resplit_outer": False,
        "evaluator_path": str(evaluator_path.resolve()), "evaluator_sha256": shared.sha(evaluator_path),
        "task_sha256": shared.sha(case / "task.md"),
        "case_sha256": {str(p.relative_to(case)): shared.sha(p) for p in sorted(data.glob("*.csv"))},
    }
    dump_new(case / "metadata.json", metadata)
    if target in test_frame or set(train_frame.row_id) & set(test_frame.row_id):
        raise ValueError("Serialization contract violated")
    return {"case_directory": str(case.resolve()), "metadata": metadata}


def glass(base):
    archive, src = source(base, "glass")
    columns = ["source_id", "RI", "Na", "Mg", "Al", "Si", "K", "Ca", "Ba", "Fe", "glass_type"]
    with archive:
        frame = pd.read_csv(io.BytesIO(archive.read("glass.data")), header=None, names=columns)
    if frame.shape != (214, 11) or frame.isna().any().any():
        raise ValueError("Glass source schema changed")
    y = frame.pop("glass_type").to_numpy(dtype=int)
    frame = frame.drop(columns="source_id")
    train, test, groups, split = split_exact(frame)
    descriptions = {c: ("numeric", "Original oxide component weight percentage", "weight percent") for c in frame}
    descriptions["RI"] = ("numeric", "Original refractive index measurement", "refractive index")
    return save(base, "glass", frame, y, train, test, groups, split, src, title="Glass type from measured chemical composition",
        target="glass_type", task_type="classification", metric="macro_f1", descriptions=descriptions,
        class_labels=(1, 2, 3, 5, 6, 7), limitations=["Source class4 has no observations and is not part of the declared output vocabulary",
        "Source row ID removed before grouping; exact duplicates kept together irrespective of target", "Small minority classes constrain inner CV support"])


def vehicle(base):
    archive, src = source(base, "vehicle")
    columns = ["compactness", "circularity", "distance_circularity", "radius_ratio", "principal_axis_aspect_ratio",
        "max_length_aspect_ratio", "scatter_ratio", "elongatedness", "principal_axis_rectangularity", "max_length_rectangularity",
        "scaled_variance_major", "scaled_variance_minor", "scaled_radius_of_gyration", "skewness_major", "skewness_minor",
        "kurtosis_minor", "kurtosis_major", "hollows_ratio", "vehicle_type"]
    with archive:
        members = sorted(n for n in archive.namelist() if n.startswith("xa") and n.endswith(".dat"))
        if members != [f"xa{letter}.dat" for letter in "abcdefghi"]:
            raise ValueError("Vehicle archive source member set changed")
        frame = pd.concat([pd.read_csv(io.BytesIO(archive.read(member)), sep=r"\s+", names=columns) for member in members], ignore_index=True)
    if frame.shape != (846, 19) or frame.isna().any().any():
        raise ValueError("Vehicle source schema changed")
    src["source_count_explanation"] = "UCIpage946original; suppliedvehicle.doc states100withheldbyStrathclyde and846distributed; only846archive rows used"
    y = frame.pop("vehicle_type").to_numpy(dtype=str)
    train, test, groups, split = split_exact(frame)
    descriptions = {c: ("numeric", "Original silhouette shape/moment descriptor; column order from vehicle.doc", "source descriptor units") for c in frame}
    return save(base, "vehicle", frame, y, train, test, groups, split, src, title="Vehicle silhouette type from measured geometry",
        target="vehicle_type", task_type="classification", metric="macro_f1", descriptions=descriptions,
        class_labels=("bus", "opel", "saab", "van"), limitations=["Only846released rows;100original withheld rows are not requested or reconstructed",
        "Views derive from four physical model vehicles; capture-angle/session keys are not supplied as row attributes",
        "Exact-feature disjointness does not establish independence across related object views or transfer to new real vehicles"])


def auto_mpg(base):
    archive, src = source(base, "auto_mpg")
    with archive:
        rows = [shlex.split(line) for line in archive.read("auto-mpg.data").decode("utf-8").splitlines() if line.strip()]
    if len(rows) != 398 or any(len(row) != 9 for row in rows):
        raise ValueError("Auto MPG source schema changed")
    columns = ["mpg", "cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year", "origin", "car_name"]
    frame = pd.DataFrame(rows, columns=columns)
    for column in columns[:-1]:
        frame[column] = pd.to_numeric(frame[column].replace("?", np.nan), errors="raise")
    for column in ("cylinders", "model_year", "origin"):
        frame[column] = frame[column].astype(int)
    if int(frame.horsepower.isna().sum()) != 6 or frame.drop(columns="horsepower").isna().any().any():
        raise ValueError("Auto MPG missing-value schema changed")
    y = frame.pop("mpg").to_numpy(float)
    train, test, groups, split = split_temporal_names(frame)
    descriptions = {c: ("numeric", "Original supplied vehicle measurement", "source units") for c in frame}
    descriptions.update({"car_name": ("text", "Original supplied car/model name; retain exact spelling and train vocabulary only on training rows", "text"),
        "model_year": ("numeric", "Ordered source two-digit model year; later years are the future prediction period", "two-digit year"),
        "origin": ("category", "Original origin category code1/2/3", "category"),
        "horsepower": ("numeric", "Original horsepower; source? remains missing and must be imputed using training only", "horsepower")})
    return save(base, "auto_mpg", frame, y, train, test, groups, split, src, title="Fuel economy for later model years and unseen exact names",
        target="mpg", task_type="regression", metric="rmse", descriptions=descriptions, texts=("car_name",), temporal=True,
        limitations=["Use only source398-row file with observed mpg; original406-row file is not concatenated",
        "Whole model-year blocks make25%approximate; prior rows sharing a future exact car name are purged without inspecting outcomes",
        "Exact car-name grouping does not unify spelling variants or ensure unseen manufacturer/model families",
        "car_name retained deliberately as public text predictor although UCIlabels itID; source order/ID is not a predictor"])


def servo(base):
    archive, src = source(base, "servo")
    with archive:
        frame = pd.read_csv(io.BytesIO(archive.read("servo.data")), names=["motor", "screw", "pgain", "vgain", "rise_time"])
    if frame.shape != (167, 5) or frame.isna().any().any():
        raise ValueError("Servo source schema changed")
    y = frame.pop("rise_time").to_numpy(float)
    train, test, groups, split = split_exact(frame)
    descriptions = {"motor": ("category", "Original motor choiceA–E", "category"), "screw": ("category", "Original screw choiceA–E", "category"),
        "pgain": ("numeric", "Original proportional-gain setting", "source setting"), "vgain": ("numeric", "Original velocity-gain setting", "source setting")}
    return save(base, "servo", frame, y, train, test, groups, split, src, title="Servo response from linkage and gain settings",
        target="rise_time", task_type="regression", metric="rmse", descriptions=descriptions,
        limitations=["Original target column namedclass is continuous and interpreted as regression; renamedrise_time without transforming values",
        "Public source is a historical simulation, not an independent physical deployment study", "Only167rows; testRMSE has substantial sampling uncertainty"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT / ".local_setup/v21_holdout")
    parser.add_argument("--manifest", type=Path, default=ROOT / "experiments/v21_holdout/data_manifest.json")
    args = parser.parse_args()
    base = args.output_root.resolve()
    if args.manifest.exists() or (base / "cases").exists() or (base / "preparation_started.json").exists():
        raise FileExistsError("Preparation exists; no overwrites or silent retries")
    if shared.sha(shared.__file__) != HELPER_SHA:
        raise ValueError("Pinned legacy download/hash helper changed")
    prior_path = ROOT / "experiments/v20_holdout/data_manifest.json"
    prior = json.loads(prior_path.read_text())
    excluded = sorted(set(prior["excluded_prior_cases"]) | {r["metadata"]["name"] for r in prior["cases"]})
    normalized = {str(name).lower().replace("-", "_") for name in excluded}
    if any(alias.lower().replace("-", "_") in normalized for aliases in ALIASES.values() for alias in aliases):
        raise ValueError("A preselected case overlaps a previously used case")
    base.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    dump_new(base / "preparation_started.json", {"utc": started, "script_sha256": shared.sha(__file__), "cases": list(NAMES),
        "selection_based_on_scores": False, "outer_seed": OUTER_SEED, "no_models_or_api": True})
    records = []
    try:
        for function in (glass, vehicle, auto_mpg, servo):
            record = function(base)
            records.append(record)
            m = record["metadata"]
            print(json.dumps({"case": m["name"], "train_rows": m["train_rows"], "test_rows": m["test_rows"],
                "n_features": m["n_features"], "training_class_counts": m["training_class_counts"],
                "purged_source_rows": m["split"]["purged_source_rows"]}), flush=True)
    except Exception as exc:
        dump_new(base / "preparation_failure.json", {"error_type": type(exc).__name__, "message": str(exc),
            "completed_cases": [r["metadata"]["name"] for r in records], "models_or_scores_computed": False})
        raise
    manifest = {"version": "v21_four_preselected_uci_sources_v1", "prepared_utc": started,
        "seed": OUTER_SEED, "planned_engine_seeds": list(ENGINE_SEEDS), "engine_seeds_resplit_outer": False,
        "preparation_script_sha256": shared.sha(__file__), "generic_helper_sha256": HELPER_SHA,
        "novelty": {"prior_manifest": str(prior_path.resolve()), "prior_manifest_sha256": shared.sha(prior_path),
            "case_aliases_checked": ALIASES, "candidate_uci_ids": {name: item[0] for name, item in SOURCES.items()},
            "case_id_overlap": [], "local_freshness_only": True},
        "excluded_prior_cases": excluded, "cases": records, "execution_protocol_frozen": False,
        "models_run_during_preparation": False, "scores_computed_during_preparation": False,
        "evaluator_arrays_reopened": False, "selection_based_on_agent_performance": False,
        "outer_labels_in_model_inputs": False, "outer_class_counts_inspected": False,
        "isolation": "Onlytask.md anddata/enteragentcopies; rawarchives,metadata,evaluatorarrays remainoutside",
        "redistribution": "Track source references, preparation code and aggregate metadata/hashes; rawandprepared tables staylocalandignored"}
    dump_new(args.manifest, manifest)
    dump_new(base / "sealed.json", {"manifest": str(args.manifest.resolve()), "manifest_sha256": shared.sha(args.manifest),
        "execution_frozen": False, "outer_policy": "No evaluator reads until every preregistered attempt completes and predictions are frozen"})
    print(json.dumps({"manifest": str(args.manifest.resolve()), "sha256": shared.sha(args.manifest),
        "prepared_cases": len(records), "models_or_scores_computed": False}), flush=True)


if __name__ == "__main__":
    main()
