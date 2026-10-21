#!/usr/bin/env python3
"""Prepare frozen clustering, unsupervised anomaly, and ranking coverage cases.

No estimators are fitted. Evaluation labels are stored only outside case/task
directories. Dataset bytes, split choices, schemas, and licenses are recorded.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import subprocess
import zipfile

import numpy as np
import pandas as pd
from sklearn.datasets import load_svmlight_files
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = ROOT / ".local_setup/external_benchmark"
SEED = 20261021
ADBENCH_COMMIT = "3dac8221081e190f157d78e93bfa8867f90d0965"
LIGHTGBM_COMMIT = "c6ef24fa680ecd12e74d67282914c60528d3ece4"
ADBENCH_RAW = f"https://raw.githubusercontent.com/Minqi824/ADBench/{ADBENCH_COMMIT}"
LIGHTGBM_RAW = f"https://raw.githubusercontent.com/lightgbm-org/LightGBM/{LIGHTGBM_COMMIT}"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fetch(url, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix(path.suffix + ".download")
        try:
            subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                            "--connect-timeout", "15", "--max-time", "60", "--retry", "2",
                            "--output", str(temporary), url], check=True, timeout=195)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    if not path.stat().st_size:
        raise ValueError(f"Empty downloaded source: {path}")
    return path, {"url": url, "path": str(path.resolve()), "sha256": sha(path), "bytes": path.stat().st_size}


def feature_groups(frame):
    return pd.util.hash_pandas_object(frame, index=False).to_numpy(dtype=np.uint64)


def unsupervised_split(frame):
    groups = feature_groups(frame)
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=SEED)
                       .split(frame, groups=groups))
    assert not np.intersect1d(groups[train], groups[test]).size
    return np.sort(train), np.sort(test), {
        "kind": "feature_group_random_without_labels", "seed": SEED,
        "requested_test_group_fraction": .25, "labels_used_for_split": False,
        "group_definition": "Exact values of every predictor; hash_pandas_object(index=False)",
        "source_rows": len(frame), "unique_feature_groups": int(len(np.unique(groups))),
        "exact_feature_group_overlap": 0,
    }


def dictionary(frame, target=None, group=None):
    result = []
    for name in frame:
        role = "id" if name == "row_id" else "target" if name == target else "group" if name == group else "feature"
        dtype = "string" if name in {"row_id", group} else "numeric"
        description = ("Query group; never split one query between fitting and validation" if name == group
                       else "Stable row identifier, excluded from predictors" if name == "row_id"
                       else "Training relevance judgment, larger means more relevant" if name == target
                       else "Numeric observed input")
        result.append({"feature": name, "role": role, "dtype": dtype, "description": description})
    return pd.DataFrame(result)


def save_case(base, name, train, test, truth, metadata, statement, sources, **evaluator_fields):
    case = base / "cases" / name
    case.mkdir(parents=True, exist_ok=False)
    data = case / "data"
    data.mkdir()
    evaluator = base / "evaluator"
    evaluator.mkdir(parents=True, exist_ok=True)
    train.to_csv(data / "train.csv", index=False)
    test.to_csv(data / "test.csv", index=False)
    sample = test[["row_id"]].copy()
    sample[metadata["output_column"]] = 0
    sample.to_csv(data / "sample_submission.csv", index=False)
    dictionary(train, metadata["target"], metadata.get("group_column")).to_csv(data / "data_dictionary.csv", index=False)
    (case / "task.md").write_text(
        f"# {metadata['title']}\n\n{statement}\n\n"
        "Inputs relative to this document:\n"
        "- `data/train.csv`\n- `data/test.csv`\n- `data/data_dictionary.csv`\n"
        "- `data/sample_submission.csv`\n\n"
        f"Write `submission.csv` with exactly columns `row_id,{metadata['output_column']}`, "
        "preserving test row order and identifier values.\n", encoding="utf-8")
    # Numerical evaluation truth is never placed below cases/ or a run/task.
    np.savez_compressed(evaluator / f"{name}.npz", y_true=np.asarray(truth),
                        row_ids=test.row_id.to_numpy(dtype=str), **evaluator_fields)
    ignored = {"row_id", metadata["target"], metadata.get("group_column")}
    metadata.update(name=name, id_columns=["row_id"], class_labels=None, data_dir="data",
                    output_columns=["row_id", metadata["output_column"]],
                    train_rows=len(train), test_rows=len(test),
                    n_features=len([col for col in test if col not in ignored]),
                    source_files=sources, source_urls=[item["url"] for item in sources] + metadata["source_urls"],
                    preparation_script_sha256=sha(__file__), source_accessed="2026-10-21",
                    evaluator_labels_outside_task=True, external_data_in_submission=False,
                    frozen_before_any_model_run=True,
                    case_sha256={str(p.relative_to(case)): sha(p) for p in sorted(data.glob("*.csv"))},
                    task_sha256=sha(case / "task.md"), evaluator_sha256=sha(evaluator / f"{name}.npz"),
                    evaluator_path=str((evaluator / f"{name}.npz").resolve()))
    metadata["split"].update(train_rows=len(train), test_rows=len(test))
    (case / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"case_directory": str(case.resolve()), "metadata": metadata}


def wholesale(base):
    path, source = fetch("https://archive.ics.uci.edu/static/public/292/wholesale+customers.zip",
                         base / "raw/other/wholesale_customers.zip")
    with zipfile.ZipFile(path) as archive:
        names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(names) != 1:
            raise ValueError("Wholesale archive has an unexpected CSV layout")
        raw = archive.read(names[0])
    original = pd.read_csv(io.BytesIO(raw))
    names = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]
    frame = original[names].copy()
    assert frame.shape == (440, 6) and np.isfinite(frame.to_numpy()).all() and (frame.to_numpy() >= 0).all()
    train_idx, test_idx, split = unsupervised_split(frame)
    frame.insert(0, "row_id", [f"wholesale_{index:06d}" for index in range(len(frame))])
    metadata = {
        "title": "UCI Wholesale customer segmentation", "task_type": "clustering",
        "metric": "silhouette", "target": None, "output_kind": "cluster_labels", "output_column": "cluster",
        "n_clusters": 3, "evaluation_transform": "log1p_standardize_train", "split": split,
        "source_urls": ["https://archive.ics.uci.edu/dataset/292/wholesale+customers"],
        "source_citation": "Cardoso, M. (2013). Wholesale customers. UCI. https://doi.org/10.24432/C5030X",
        "license": {"name": "CC BY 4.0", "url": "https://creativecommons.org/licenses/by/4.0/",
                    "evidence_url": "https://archive.ics.uci.edu/dataset/292/wholesale+customers"},
        "transforms": ["Select six observed spending variables; exclude Channel and Region",
                       "Fixed feature-group-disjoint 75/25 split without labels; no clustering fit in preparation",
                       "Silhouette geometry is log1p(inputs), then z-scores with mean/std fitted on training rows only"],
        "metric_contract": {"distance": "euclidean", "higher_is_better": True,
                            "scope": "All heldout rows; silhouette of predicted clusters in fixed train-scaled feature geometry",
                            "cluster_labels": [0, 1, 2], "required_fitted_clusters": 3,
                            "undefined_if": "Heldout predictions have fewer than 2 or at least n_test distinct labels"},
        "limitations": ["k=3 and log1p scaling are declared benchmark choices, not a claim of natural ground-truth segments",
                        "The 110-row holdout is small; silhouette measures separation under the declared geometry",
                        "No target label exists; Channel and Region are excluded, not treated as pseudo-targets"],
    }
    return save_case(base, "wholesale", frame.iloc[train_idx], frame.iloc[test_idx], np.array([], dtype=float),
                     metadata,
                     "Task type: unsupervised clustering. There is no target column in either table.\n"
                     "Fit exactly 3 clusters from the six spending features in train.csv, then assign each test row "
                     "an integer cluster label in {0,1,2}. Cluster identifiers are arbitrary.\n"
                     "Primary metric: silhouette. Higher is better. The evaluator computes Euclidean silhouette "
                     "on test rows after log1p of each spending variable and standardization using only training "
                     "means and standard deviations. A heldout assignment with fewer than two distinct clusters is undefined.\n"
                     "Fit preprocessing and clustering on training rows only. This is inductive clustering, not classification.",
                     [source], train_indices=train_idx, test_indices=test_idx)


def annthyroid(base):
    path, source = fetch(ADBENCH_RAW + "/adbench/datasets/Classical/2_annthyroid.npz",
                         base / "raw/other/2_annthyroid.npz")
    _, license_source = fetch(ADBENCH_RAW + "/LICENSE", base / "raw/other/ADBench_LICENSE")
    with np.load(path, allow_pickle=False) as data:
        inputs, labels = data["X"], data["y"].reshape(-1)
    assert inputs.shape == (7200, 6) and len(labels) == len(inputs)
    assert set(np.unique(labels)) == {0, 1} and np.isfinite(inputs).all()
    frame = pd.DataFrame(inputs, columns=[f"feature_{index + 1}" for index in range(inputs.shape[1])])
    train_idx, test_idx, split = unsupervised_split(frame)
    frame.insert(0, "row_id", [f"annthyroid_{index:06d}" for index in range(len(frame))])
    metadata = {
        "title": "Annthyroid unsupervised anomaly detection", "task_type": "anomaly_detection",
        "metric": "roc_auc", "secondary_metrics": ["average_precision"], "target": None,
        "positive_class": 1, "output_kind": "anomaly_scores", "output_column": "anomaly_score", "split": split,
        "source_urls": ["https://github.com/Minqi824/ADBench", "https://arxiv.org/abs/2206.09426",
                        "https://odds.cs.stonybrook.edu/annthyroid-dataset/",
                        "https://archive.ics.uci.edu/dataset/102/thyroid+disease"],
        "source_citation": "Han, S., Hu, X., Huang, H., Jiang, M., Zhao, Y. (2022). ADBench: Anomaly Detection Benchmark. NeurIPS.",
        "source_commit": ADBENCH_COMMIT,
        "license": {"repository": "BSD-2-Clause", "repository_license_url": ADBENCH_RAW + "/LICENSE",
                    "upstream_uci": "Thyroid Disease landing page states CC BY 4.0",
                    "upstream_uci_url": "https://archive.ics.uci.edu/dataset/102/thyroid+disease",
                    "scope_note": "The ADBench NPZ has no separate per-file license declaration; repository and upstream statements recorded separately"},
        "transforms": ["Use ADBench's six numeric inputs without relabeling",
                       "Fixed feature-group-disjoint split without reading labels for partition selection",
                       "Remove every anomaly label from both agent input tables; retain training contamination"],
        "metric_contract": {"score_orientation": "Larger means more anomalous", "probability_required": False,
                            "primary": "ROC AUC against hidden binary anomaly labels",
                            "secondary": "Average precision (stepwise precision-recall integration), not trapezoidal PR AUC",
                            "heldout_labels_used_by_agent": False},
        "limitations": ["Unsupervised fitting includes contaminated training data; anomaly labels are not available for tuning",
                        "This evaluates algorithmic detection on a public medical benchmark, not clinical diagnostic performance",
                        "ODDS landing page was unavailable during source review; bytes are from the official ADBench repository"],
    }
    return save_case(base, "annthyroid", frame.iloc[train_idx], frame.iloc[test_idx], labels[test_idx].astype(np.int64),
                     metadata,
                     "Task type: unsupervised anomaly detection. Both train.csv and test.csv contain numeric "
                     "features and row identifiers, with no target labels. The training data can contain anomalies.\n"
                     "Fit an unsupervised detector on training rows only. Output one finite anomaly_score per test row; "
                     "larger values must indicate greater anomaly. Scores need not be probabilities.\n"
                     "Primary metric: ROC_AUC, computed only by the external evaluator against hidden labels "
                     "where 1 means anomaly. Secondary metric: average precision. Labels are unavailable for fitting "
                     "or tuning. Do not substitute a supervised classification task.",
                     [source, license_source], train_indices=train_idx, test_indices=test_idx)


def ranking(base):
    paths, sources = {}, []
    for filename in ("rank.train", "rank.train.query", "rank.test", "rank.test.query", "README.md"):
        path, source = fetch(LIGHTGBM_RAW + "/examples/lambdarank/" + filename,
                             base / "raw/other/lightgbm_rank" / filename)
        paths[filename] = path
        sources.append(source)
    _, license_source = fetch(LIGHTGBM_RAW + "/LICENSE", base / "raw/other/LightGBM_LICENSE")
    sources.append(license_source)
    x_train, y_train, x_test, y_test = load_svmlight_files([str(paths["rank.train"]), str(paths["rank.test"])])
    sizes_train = np.loadtxt(paths["rank.train.query"], dtype=np.int64, ndmin=1)
    sizes_test = np.loadtxt(paths["rank.test.query"], dtype=np.int64, ndmin=1)
    assert sizes_train.sum() == len(y_train) and sizes_test.sum() == len(y_test)
    assert (sizes_train > 0).all() and (sizes_test > 0).all()
    cols = [f"feature_{index + 1:03d}" for index in range(x_train.shape[1])]
    train = pd.DataFrame(x_train.toarray(), columns=cols)
    test = pd.DataFrame(x_test.toarray(), columns=cols)
    train_queries = np.repeat(np.arange(len(sizes_train)), sizes_train)
    test_queries = np.repeat(np.arange(len(sizes_test)), sizes_test)
    # Purge complete training queries on feature collisions; do not inspect
    # heldout relevance judgments or split one query to achieve a row budget.
    tr_hash, te_hash = feature_groups(train), feature_groups(test)
    overlapping = np.isin(tr_hash, te_hash)
    remove_queries = np.unique(train_queries[overlapping])
    keep = ~np.isin(train_queries, remove_queries)
    train.insert(0, "query_id", [f"train_q{query:05d}" for query in train_queries])
    test.insert(0, "query_id", [f"test_q{query:05d}" for query in test_queries])
    train.insert(0, "row_id", [f"rank_train_{index:06d}" for index in range(len(train))])
    test.insert(0, "row_id", [f"rank_test_{index:06d}" for index in range(len(test))])
    train["relevance"] = y_train.astype(np.int64)
    train = train.loc[keep].copy()
    assert not np.intersect1d(tr_hash[keep], te_hash).size
    metadata = {
        "title": "Official LightGBM LambdaRank example coverage", "task_type": "ranking", "metric": "ndcg_at_10",
        "target": "relevance", "output_kind": "ranking_scores", "output_column": "score", "group_column": "query_id",
        "split": {"kind": "official_repository_query_split_with_feature_overlap_purge", "seed": None,
                  "source_train_rows": len(y_train), "source_test_rows": len(y_test),
                  "source_train_queries": len(sizes_train), "source_test_queries": len(sizes_test),
                  "removed_training_queries": int(len(remove_queries)), "removed_training_rows": int((~keep).sum()),
                  "training_queries": int(train.query_id.nunique()), "test_queries": int(test.query_id.nunique()),
                  "exact_feature_group_overlap": 0, "labels_used_for_split": False,
                  "group_boundary_source": "Consecutive query lengths in original .query files"},
        "source_urls": ["https://github.com/lightgbm-org/LightGBM/tree/main/examples/lambdarank",
                        "https://lightgbm.readthedocs.io/en/latest/Parameters.html#query-data",
                        "https://lightgbm.readthedocs.io/en/latest/Parameters.html#label_gain"],
        "source_commit": LIGHTGBM_COMMIT,
        "source_citation": "LightGBM developers. Official LambdaRank example and query-group files.",
        "license": {"repository": "MIT", "url": LIGHTGBM_RAW + "/LICENSE",
                    "scope_note": "Repository license retained; original underlying corpus and separate data license are not named in the example README"},
        "real_world_origin_verified": False,
        "transforms": ["Parse original sparse SVMlight records; implicit zero features become explicit numeric zeros",
                       "Preserve original query group boundaries; prefix train/test query IDs to avoid local-number collisions",
                       "Purge whole training queries if any member's feature vector matches an external test feature vector",
                       "Remove heldout relevance labels from agent test.csv; fit queries retain original relevance judgments"],
        "metric_contract": {"higher_is_better": True, "cutoff": 10, "gain": "2**relevance - 1",
                            "discount": "1/log2(rank+1), rank starts at 1", "aggregation": "Unweighted mean across test queries",
                            "zero_ideal_dcg": "Assign 1.0, consistent with LightGBM",
                            "score_ties": "Average DCG over tied score permutations",
                            "scope": "Rank only within a query; do not compute global row-wise NDCG"},
        "limitations": ["Original real-world collection is not identified in the example README; treat as ranking coverage, not a verified real-world quality benchmark",
                        "Original query identifiers are absent; only supplied train/test group boundaries can be preserved, not cross-file identity independently verified",
                        "Small official example; no comparable published SOTA score is claimed",
                        "The official example uses rank.test as validation, but this evaluator withholds every rank.test relevance label from agent fitting and selection"],
    }
    return save_case(base, "ranking", train, test, y_test.astype(np.int64), metadata,
                     "Task type: learning to rank. Each query_id identifies a group of candidate documents. "
                     "Training relevance is an ordinal judgment; larger values mean more relevant. "
                     "Test relevance judgments are hidden. Keep complete queries together when making validation splits, "
                     "and exclude row_id and query_id from predictive features.\n"
                     "Output a finite score for each test document, with higher score ranked first within its query.\n"
                     "Primary metric: NDCG@10. Use gains 2**relevance - 1, logarithmic position discounts, "
                     "and the unweighted mean across test queries. Queries whose ideal DCG is zero receive 1.0; "
                     "ties use the average DCG over permutations. This is a ranking task, not row-wise classification.\n"
                     "These files are the official LightGBM ranking example; the original underlying corpus "
                     "is not identified in its README.",
                     sources, query_ids=test.query_id.to_numpy(dtype=str))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--cases", nargs="+", choices=["wholesale", "annthyroid", "ranking"],
                        default=["wholesale", "annthyroid", "ranking"])
    parser.add_argument("--report", type=Path,
                        default=ROOT / "experiments/external_benchmark_20261021/sources/other.json")
    args = parser.parse_args()
    functions = {"wholesale": wholesale, "annthyroid": annthyroid, "ranking": ranking}
    report = {"prepared_at_utc": datetime.now(timezone.utc).isoformat(), "seed": SEED,
              "training_performed": False, "scope": "External coverage; no submission source modification",
              "cases": {}}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    for name in args.cases:
        print(f"Preparing {name}", flush=True)
        report["cases"][name] = functions[name](args.base)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        meta = report["cases"][name]["metadata"]
        print(json.dumps({"name": name, "train_rows": meta["train_rows"], "test_rows": meta["test_rows"],
                          "metric": meta["metric"], "output_kind": meta["output_kind"]}), flush=True)


if __name__ == "__main__":
    main()
