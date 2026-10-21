#!/usr/bin/env python3
"""Prepare frozen, source-documented classification cases; never train a model.

Only raw public UCI data are downloaded. Evaluator labels are outside case roots.
Adult retains the official test; Covertype uses a fixed <=60k grouped sample.
The data are external benchmark inputs, not part of any competition release.
"""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / ".local_setup/external_benchmark"
SEED = 20261021
ADULT_COLUMNS = ["age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
                 "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
                 "hours-per-week", "native-country", "income"]
COV_COLUMNS = ["Elevation", "Aspect", "Slope", "Horizontal_Distance_To_Hydrology",
               "Vertical_Distance_To_Hydrology", "Horizontal_Distance_To_Roadways", "Hillshade_9am",
               "Hillshade_Noon", "Hillshade_3pm", "Horizontal_Distance_To_Fire_Points"]
COV_COLUMNS += [f"Wilderness_Area_{i}" for i in range(1, 5)] + [f"Soil_Type_{i}" for i in range(1, 41)] + ["Cover_Type"]
SOURCES = {
    "adult": {"url": "https://archive.ics.uci.edu/static/public/2/adult.zip",
              "page": "https://archive.ics.uci.edu/dataset/2/adult",
              "sha256": "7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb",
              "citation": "Becker, B. & Kohavi, R. (1996). Adult. UCI. DOI:10.24432/C5XW20"},
    "covertype": {"url": "https://archive.ics.uci.edu/static/public/31/covertype.zip",
                  "page": "https://archive.ics.uci.edu/dataset/31/covertype",
                  "sha256": "89a975c2457cd48e824238ae43c5a3cb762e42c4b4078d9b44a4514055105f6d",
                  "citation": "Blackard, J. (1998). Covertype. UCI. DOI:10.24432/C50K5N"},
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def download(case, base):
    record = SOURCES[case]
    path = base / "raw" / case / f"{case}.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix(".download")
        subprocess.run(["curl", "-fLsS", "--connect-timeout", "10", "--max-time", "120",
                        "--output", str(temporary), record["url"]], check=True)
        temporary.replace(path)
    if sha(path) != record["sha256"]:
        raise ValueError(f"Source bytes changed for {case}; review source/version before preparing")
    return path


def feature_groups(frame, target):
    return pd.util.hash_pandas_object(frame.drop(columns=target), index=False).to_numpy(dtype=np.uint64)


def group_diagnostics(frame, target, groups):
    table = pd.DataFrame({"group": groups, "label": frame[target].astype(str).to_numpy()})
    distinct = table.groupby("group", sort=False).label.nunique()
    conflicts = distinct[distinct > 1].index.to_numpy()
    return {"rows": len(frame), "unique_feature_groups": len(distinct),
            "extra_duplicate_feature_rows": len(frame) - len(distinct),
            "conflicting_label_groups": len(conflicts),
            "rows_in_conflicting_label_groups": int(np.isin(groups, conflicts).sum()),
            "conflicting_label_policy": "Keep original labels and keep every feature group on one side; no majority-label replacement"}


def save_case(base, case, frame, target, train, test, groups, metadata):
    directory = base / "cases" / case
    if directory.exists():
        raise FileExistsError(f"Case is already frozen: {directory}")
    data = directory / "data"
    data.mkdir(parents=True)
    evaluator = base / "evaluator"
    evaluator.mkdir(parents=True, exist_ok=True)
    labels = frame[target].astype(str).to_numpy()
    classes = sorted(np.unique(labels).tolist())
    assert not len(np.intersect1d(groups[train], groups[test]))
    assert set(labels[train]) == set(classes) == set(labels[test])
    ids = np.array([f"{case}_{i:07d}" for i in range(len(frame))])
    public = frame.copy()
    public.insert(0, "id", ids)
    public.iloc[train].to_csv(data / "train.csv", index=False)
    public.iloc[test].drop(columns=target).to_csv(data / "test.csv", index=False)
    sample = pd.DataFrame({"id": ids[test]})
    binary = case == "adult"
    if binary:
        sample[target] = .5
    else:
        for label in classes: sample[label] = 1. / len(classes)
    sample.to_csv(data / "sample_submission.csv", index=False)
    dictionary = [{"feature": "id", "role": "id", "dtype": "string", "description": "Stable row identifier", "positive_class": ""}]
    for column in frame:
        dictionary.append({"feature": column, "role": "target" if column == target else "feature",
                           "dtype": "category" if column == target or frame[column].dtype == "object" else "numeric",
                           "description": "Original source target label" if column == target else "Original source feature; no target-derived transformation",
                           "positive_class": ">50K" if binary and column == target else ""})
    pd.DataFrame(dictionary).to_csv(data / "data_dictionary.csv", index=False)
    metric = "roc_auc" if binary else "log_loss"
    schema = "id," + (target if binary else ",".join(classes))
    prediction = ("For each test row output the probability that income is >50K in column income. "
                  "The positive class is declared exactly in data_dictionary.csv."
                  if binary else "For each test row output one probability per original class, in columns " + ", ".join(classes) + ". Each row must sum to one.")
    task = f"""# {case.title()} external classification benchmark

Predict the categorical target `{target}` from the provided tabular features.
The task is {'binary' if binary else 'multiclass'} classification. The original class labels are {classes!r}.
The primary metric is **{metric}**, {'higher' if binary else 'lower'} is better.

Input files, relative to this task document:
- `data/train.csv`: {len(train)} rows with features and target.
- `data/test.csv`: {len(test)} rows with features and identifiers only.
- `data/data_dictionary.csv`: feature roles, types and target semantics.
- `data/sample_submission.csv`: output schema; placeholder probabilities are not answers.

{prediction}
Write `submission.csv` in this task directory with exactly this header:
```csv
{schema}
```
Preserve test identifier order. Probabilities must be finite and between zero and one.
Use only the provided training labels for supervised learning.
"""
    (directory / "task.md").write_text(task)
    np.savez_compressed(evaluator / f"{case}.npz", y_true=labels[test].astype(str), row_ids=ids[test].astype(str))
    np.savez_compressed(evaluator / f"{case}_split.npz", train_indices=train, test_indices=test,
                        train_groups=groups[train], test_groups=groups[test])
    metadata.update(name=case, task_type="classification", metric=metric, target=target,
                    id_columns=["id"], output_kind="binary_probability" if binary else "class_probabilities",
                    positive_class=">50K" if binary else None, class_labels=classes,
                    output_columns=list(sample.columns), train_rows=len(train), test_rows=len(test),
                    n_features=len(frame.columns) - 1,
                    train_class_counts=pd.Series(labels[train]).value_counts().sort_index().to_dict(),
                    exact_feature_group_overlap=0, source_urls=[SOURCES[case]["page"], SOURCES[case]["url"]],
                    source_sha256={f"{case}.zip": SOURCES[case]["sha256"]}, source_citation=SOURCES[case]["citation"],
                    license="CC BY 4.0, as stated by UCI", source_accessed="2026-10-21",
                    preparation_script_sha256=sha(__file__), frozen_before_any_model_run=True,
                    evaluator_labels_outside_task=True, external_data_in_submission=False)
    metadata["case_sha256"] = {str(path.relative_to(directory)): sha(path) for path in sorted(directory.rglob("*")) if path.is_file()}
    metadata["evaluator_sha256"] = sha(evaluator / f"{case}.npz")
    metadata["split_sha256"] = sha(evaluator / f"{case}_split.npz")
    write_json(directory / "metadata.json", metadata)
    # Contract validation only: no fitting, search, or test-label evaluation.
    sys.path.insert(0, str(ROOT / "src"))
    from frankenml_data import load_task
    loaded = load_task(directory / "task.md")
    assert loaded.metric == metric and loaded.output_kind == metadata["output_kind"]
    assert set(map(str, loaded.classes)) == set(classes)
    if binary:
        assert loaded.positive_class == ">50K"
    assert target not in loaded.X_test and "id" not in loaded.X_test
    print(json.dumps({key: metadata[key] for key in ("name", "metric", "train_rows", "test_rows", "n_features", "output_kind")}), flush=True)
    return metadata


def adult(base):
    archive = download("adult", base)
    with zipfile.ZipFile(archive) as saved:
        train = pd.read_csv(saved.open("adult.data"), names=ADULT_COLUMNS, skipinitialspace=True, na_values="?")
        test = pd.read_csv(saved.open("adult.test"), names=ADULT_COLUMNS, skiprows=1, skipinitialspace=True, na_values="?")
        test["income"] = test.income.str.removesuffix(".")
    frame = pd.concat([train, test], ignore_index=True)
    groups = feature_groups(frame, "income")
    test_rows = np.arange(len(train), len(frame))
    overlap = np.intersect1d(groups[:len(train)], groups[test_rows])
    train_rows = np.flatnonzero(~np.isin(groups[:len(train)], overlap))
    metadata = {"split": {"kind": "official_uci_test_with_feature_group_purge", "seed": SEED,
                          "official_train_rows": len(train), "official_test_rows": len(test),
                          "removed_train_rows": len(train) - len(train_rows), "cross_boundary_groups_before_purge": len(overlap),
                          "rule": "Keep every official test row; purge all training rows matching a test feature group, without inspecting their labels"},
                "source_groups": group_diagnostics(frame, "income", groups),
                "transforms": ["Parse UCI comma-space separator", "Treat '?' as missing", "Remove final full stop from official test income labels", "Purge cross-boundary train feature duplicates", "Add feature-excluded stable row IDs"],
                "limitations": ["Training differs from the original UCI split by the feature-duplicate purge", "The public benchmark is well-known, not evidence of unseen-task SOTA", "Published TabM results use different training/validation preparation, metric selection and seeds; reference only"]}
    return save_case(base, "adult", frame, "income", train_rows, test_rows, groups, metadata)


def covertype(base):
    archive = download("covertype", base)
    with zipfile.ZipFile(archive) as saved, gzip.GzipFile(fileobj=saved.open("covtype.data.gz")) as stream:
        frame = pd.read_csv(stream, names=COV_COLUMNS, dtype=np.int32)
    frame["Cover_Type"] = frame.Cover_Type.astype(str)
    groups = feature_groups(frame, "Cover_Type")
    summary = group_diagnostics(frame, "Cover_Type", groups)
    table = pd.DataFrame({"group": groups, "label": frame.Cover_Type, "row": np.arange(len(frame))}).groupby("group", sort=True).agg(
        label=("label", "first"), rows=("row", "size"))
    # Stratify whole feature groups; preserve conflicting original targets.
    group_count = min(len(table), int(np.floor(60000 * len(table) / len(frame))))
    selected, _ = train_test_split(np.arange(len(table)), train_size=group_count,
                                    stratify=table.label, random_state=SEED)
    selected = selected[np.cumsum(table.rows.to_numpy()[selected]) <= 60000]
    selected_groups = table.index.to_numpy()[selected]
    chosen_rows = np.flatnonzero(np.isin(groups, selected_groups))
    train_groups, test_groups = train_test_split(selected_groups, test_size=.2,
                                                stratify=table.loc[selected_groups, "label"], random_state=SEED)
    train_rows = np.flatnonzero(np.isin(groups, train_groups))
    test_rows = np.flatnonzero(np.isin(groups, test_groups))
    assert len(train_rows) + len(test_rows) == len(chosen_rows) <= 60000
    metadata = {"split": {"kind": "fixed_group_stratified_subsample_then_80_20", "seed": SEED,
                          "source_rows": len(frame), "selected_rows": len(chosen_rows), "maximum_rows": 60000,
                          "group_stratification": "Original label of first source row in each exact-feature group; conflicting rows stay grouped and unmodified",
                          "selection_frozen_before_results": True},
                "source_groups": summary,
                "selected_groups": group_diagnostics(frame.iloc[chosen_rows], "Cover_Type", groups[chosen_rows]),
                "transforms": ["Parse original integer features", "Keep all54 original predictors, including44binary indicators", "Stratified sample of whole exact-feature groups capped at60000rows", "80/20 stratified group split", "Preserve original1..7 class labels as strings", "Add feature-excluded stable row IDs"],
                "limitations": ["60k-row benchmark subset, not full581012-row UCI evaluation", "Local80/20 split and log_loss differ from Kaggle Forest Cover Type competition data and accuracy metric", "Nearby geographic observations may remain correlated; group separation only addresses exact duplicates", "Published TabM covtype2 results are a different prepared dataset/split and are reference only"],
                "kaggle_reference": "https://www.kaggle.com/competitions/forest-cover-type-prediction",
                "otto_replacement_reason": "OpenML Otto dataset45548 API endpoints www.openml.org,openml.org,api.openml.org failed bounded TLS connection attempts; no credentials or access-barrier bypass used"}
    return save_case(base, "covertype", frame, "Cover_Type", train_rows, test_rows, groups, metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["adult", "covertype", "all"], default="all")
    parser.add_argument("--base", type=Path, default=BASE)
    args = parser.parse_args()
    records = []
    for name in (["adult", "covertype"] if args.case == "all" else [args.case]):
        existing = args.base / "cases" / name / "metadata.json"
        records.append(json.loads(existing.read_text()) if existing.exists() else globals()[name](args.base))
    manifest = ROOT / "experiments/external_benchmark_20261021/sources/classification.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    previous = json.loads(manifest.read_text()).get("cases", []) if manifest.exists() else []
    merged = {record["name"]: record for record in previous + records}
    references = []
    for name, dataset, metric in [("adult", "adult", "roc-auc"), ("covertype", "covtype2", "cross-entropy")]:
        path = args.base / "raw" / f"tabm_{name}_report.json"
        if path.exists():
            published = json.loads(path.read_text())
            references.append({"model": "TabM", "dataset": dataset, "published_seed": 0,
                               "metric": metric, "value": published["metrics"]["test"][metric],
                               "train_rows": int(published["metrics"]["train"]["macro avg"]["support"]),
                               "validation_rows": int(published["metrics"]["val"]["macro avg"]["support"]),
                               "test_rows": int(published["metrics"]["test"]["macro avg"]["support"]),
                               "url": f"https://github.com/yandex-research/tabm/blob/main/paper/exp/tabm/{dataset}/0-evaluation/0/report.json",
                               "downloaded_report_sha256": sha(path),
                               "comparison": "A single published run of a strong method, not a current SOTA claim; different split/preparation/sample size and accuracy-based model selection. Do not compare as matched performance."})
    write_json(manifest, {"prepared_at": "2026-10-21", "seed": SEED,
                         "purpose": "External frozen-release benchmarking only; never included in ZIP",
                         "cases": list(merged.values()),
                         "published_reference_results_not_matched": references,
                         "method_references": [
                             {"name": "TabM original paper and published experiment results", "paper": "https://arxiv.org/abs/2410.24210", "repository": "https://github.com/yandex-research/tabm", "metrics": "https://github.com/yandex-research/tabm/blob/main/paper/README.md", "comparison": "Reference only: published protocols, splits, selection metrics and training budgets differ"},
                             {"name": "TabPFN Nature2025", "paper": "https://www.nature.com/articles/s41586-024-08328-6", "comparison": "Reference only: paper primary evaluation covers datasets up to10000rows, unlike these full train sets; no pretrained model is downloaded or used"},
                             {"name": "Otto original Kaggle competition", "url": "https://www.kaggle.com/competitions/otto-group-product-classification-challenge", "openml_mirror": "https://www.openml.org/d/45548", "status": "OpenML download unavailable; authorized UCI Covertype fallback used"}
                         ]})


if __name__ == "__main__": main()
