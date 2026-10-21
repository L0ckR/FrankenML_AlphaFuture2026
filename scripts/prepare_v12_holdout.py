#!/usr/bin/env python3
"""Freeze eight new real-data tasks without fitting models or selecting by scores.

Run with .venv/bin/python. Concrete's XLS decoder is deliberately outside release
dependencies: uv pip install --python .venv/bin/python --target
.local_setup/localpythonlibs --no-deps xlrd==2.0.1

Data and evaluator labels remain ignored, outside the submission. Existing case
directories are never overwritten. Source hashes are pinned before model runs.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import string
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261021
DATE = "2026-10-21"
OLD_CASES = {"adult", "ames", "annthyroid", "bike", "clothing_text", "covertype", "ranking", "wholesale"}
AD_COMMIT = "3dac8221081e190f157d78e93bfa8867f90d0965"
SOURCES = {
    "abalone": (1, "abalone", "755a6a67c5b266961a3f149ea13be2cfb6e6c727e48cee3c83bc0b4526210ee4", "10.24432/C55C7W"),
    "concrete": (165, "concrete+compressive+strength", "dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7", "10.24432/C5PK67"),
    "bank": (222, "bank+marketing", "e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4", "10.24432/C5K306"),
    "letter": (59, "letter+recognition", "3b5f07a334697b6cace4fbae22940393a18fee596e73f68d97ce5973d52dc60f", "10.24432/C5ZP40"),
    "sms": (228, "sms+spam+collection", "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3", "10.24432/C5CC84"),
    "seeds": (236, "seeds", "5033bd71b24592fa70d9b3cc5be02332dc6d03d0b27e6655e6d553f39afab323", "10.24432/C5H30K"),
    "restaurant": (232, "restaurant+consumer+data", "dc61ec3779db8d3bd2cde8d65abf87dc07e9b22ae94f9b9ad6375d57f627e333", "10.24432/C5DP41"),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fetch(url, path, expected):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".partial")
        subprocess.run(["curl", "-L", "--fail", "--silent", "--show-error", "--connect-timeout", "10",
                        "--max-time", "40", "-o", str(temporary), url], check=True, timeout=45)
        if sha(temporary) != expected:
            raise ValueError(f"Source changed or corrupt download: {url}")
        temporary.replace(path)
    if sha(path) != expected:
        raise ValueError(f"Source bytes differ from frozen source: {path}")
    return path


def uci(base, name):
    number, slug, expected, doi = SOURCES[name]
    page = f"https://archive.ics.uci.edu/dataset/{number}/{slug}"
    url = f"https://archive.ics.uci.edu/static/public/{number}/{slug}.zip"
    path = fetch(url, base / "raw" / f"{name}.zip", expected)
    source = {"name": name, "provider": "UCI Machine Learning Repository", "doi": doi,
              "source_urls": [page, url, f"https://doi.org/{doi}"], "source_sha256": {path.name: sha(path)},
              "source_files": [{"url": url, "path": str(path.resolve()), "sha256": sha(path), "bytes": path.stat().st_size}],
              "license": {"name": "CC BY 4.0", "evidence_url": page,
                          "url": "https://creativecommons.org/licenses/by/4.0/"}}
    return zipfile.ZipFile(path), source


def feature_split(features):
    """Partition exact predictor groups using no target values; never retry seeds."""
    groups = pd.util.hash_pandas_object(features, index=False).to_numpy(dtype=np.uint64)
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED).split(features, groups=groups))
    assert not np.intersect1d(groups[train], groups[test]).size
    return np.sort(train), np.sort(test), {
        "kind": "exact_feature_group_random", "seed": SEED, "requested_test_group_fraction": .2,
        "labels_used_for_split": False, "seed_retries": 0,
        "group_definition": "Exact values of every predictor before row_id is added; pandas hash_pandas_object(index=False)",
        "source_rows": len(features), "unique_feature_groups": int(len(np.unique(groups))),
        "exact_feature_group_overlap": 0,
    }


def save(base, name, features, labels, train_idx, test_idx, metadata, source, statement, *, text_columns=()):
    if name in OLD_CASES:
        raise ValueError("Old benchmark case is prohibited")
    case = base / "cases" / name
    case.mkdir(parents=True, exist_ok=False)
    data = case / "data"
    data.mkdir()
    evaluator = base / "evaluator"
    evaluator.mkdir(exist_ok=True)
    features = features.copy()
    features.insert(0, "row_id", [f"{name}_{i:06d}" for i in range(len(features))])
    train = features.iloc[train_idx].copy()
    test = features.iloc[test_idx].copy()
    target = metadata.get("target")
    if target:
        train[target] = np.asarray(labels)[train_idx]
    train.to_csv(data / "train.csv", index=False)
    test.to_csv(data / "test.csv", index=False)
    sample = test[["row_id"]].copy()
    outputs = metadata.get("class_labels") if metadata["metric"] == "log_loss" else [metadata["output_column"]]
    for output in outputs:
        sample[str(output)] = 1 / len(outputs) if metadata["metric"] == "log_loss" else 0.
    sample.to_csv(data / "sample_submission.csv", index=False)
    dictionary = []
    group = metadata.get("group_column")
    for column in train:
        role = "id" if column == "row_id" else "target" if column == target else "query_group" if column == group else "feature"
        dtype = ("text" if column in text_columns else "string" if role in {"id", "query_group"}
                 else "category" if not pd.api.types.is_numeric_dtype(train[column]) else "numeric")
        description = ("Stable output identifier; excluded from predictors" if role == "id"
                       else "Query group identifier; exclude from predictors and keep each group in one validation split" if role == "query_group"
                       else "Raw message text; fit vocabulary and all supervised statistics on training rows only" if column in text_columns
                       else "Observed training label; absent from test inputs" if role == "target" else "Observed source predictor")
        dictionary.append({"feature": column, "role": role, "dtype": dtype, "description": description})
    pd.DataFrame(dictionary).to_csv(data / "data_dictionary.csv", index=False)
    columns = ",".join(["row_id"] + list(map(str, outputs)))
    (case / "task.md").write_text(
        f"# {metadata['title']}\n\n{statement}\n\n"
        "Input files relative to this document:\n- `data/train.csv`\n- `data/test.csv`\n"
        "- `data/data_dictionary.csv`\n- `data/sample_submission.csv`\n\n"
        f"Write `submission.csv` with exactly columns `{columns}` in test row order. "
        "Identifiers are not predictive features. All output values must be finite. "
        "Template values are placeholders, not true answers.\n", encoding="utf-8")
    # The model input tree never receives outer labels (or unsupervised fit labels).
    y = np.asarray(labels)
    if y.dtype == object:
        y = y.astype(str)
    np.savez_compressed(evaluator / f"{name}.npz", y_true=y[test_idx], row_ids=test.row_id.to_numpy(dtype=str),
                        train_indices=train_idx, test_indices=test_idx)
    metadata.update(source)
    metadata.update(name=name, id_columns=["row_id"], data_dir="data", output_columns=["row_id"] + list(map(str, outputs)),
                    train_rows=len(train), test_rows=len(test), n_rows=len(features),
                    n_features=len(features.columns) - 1 - int(group is not None), text_columns=list(text_columns),
                    source_accessed=DATE, preparation_script_sha256=sha(__file__),
                    outer_labels_visible_to_agent=False, evaluator_labels_outside_task=True,
                    frozen_before_any_model_run=True, split_fixed_before_agent_run=True,
                    no_seed_or_parameter_selection=True, models_run_during_preparation=False,
                    external_data_in_submission=False, comparable_published_score=None,
                    evaluator_path=str((evaluator / f"{name}.npz").resolve()),
                    evaluator_sha256=sha(evaluator / f"{name}.npz"),
                    task_sha256=sha(case / "task.md"),
                    case_sha256={str(p.relative_to(case)): sha(p) for p in sorted(data.glob("*.csv"))})
    metadata["split"].update(train_rows=len(train), test_rows=len(test))
    (case / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    # Structural assertions only: no model, prediction, metric or target-statistic analysis.
    assert target is None or target not in test
    assert train.row_id.is_unique and test.row_id.is_unique
    assert not set(train.row_id).intersection(test.row_id)
    assert not np.intersect1d(train_idx, test_idx).size
    assert len(train_idx) + len(test_idx) == len(features)
    if group:
        assert not set(train[group]).intersection(test[group])
    if metadata["task_type"] == "classification":
        assert set(y[test_idx]).issubset(set(y[train_idx])), "Frozen split lacks a test class in training; do not silently retry"
    return {"case_directory": str(case.resolve()), "metadata": metadata}


def supervised(base, name):
    archive, source = uci(base, name)
    text_columns = ()
    extra = []
    if name == "abalone":
        columns = ["sex", "length", "diameter", "height", "whole_weight", "shucked_weight", "viscera_weight", "shell_weight", "rings"]
        frame = pd.read_csv(io.BytesIO(archive.read("abalone.data")), header=None, names=columns)
        assert frame.shape == (4177, 9)
        title, target, task_type, metric = "Abalone ring-count regression", "rings", "regression", "rmse"
        transforms = ["Keep eight original inputs and original ring-count target; no target transform"]
        limitations = ["Local feature-group split differs from published splits and from the synthetic Kaggle Playground data/metric", "RMSE predicts observed rings, not a medical or biological age guarantee"]
    elif name == "concrete":
        sys.path.insert(0, str(ROOT / ".local_setup/localpythonlibs"))
        frame = pd.read_excel(io.BytesIO(archive.read("Concrete_Data.xls")), engine="xlrd")
        frame.columns = ["cement", "blast_furnace_slag", "fly_ash", "water", "superplasticizer", "coarse_aggregate", "fine_aggregate", "age_days", "strength_mpa"]
        assert frame.shape == (1030, 9)
        title, target, task_type, metric = "Concrete compressive strength regression", "strength_mpa", "regression", "rmse"
        transforms = ["Rename headers; retain eight original numeric inputs and compressive strength in MPa"]
        limitations = ["Small fixed holdout; exact duplicates grouped but related mixtures at different ages can occur on both sides", "Not a reproduction of the original paper evaluation"]
    elif name == "bank":
        inner = zipfile.ZipFile(io.BytesIO(archive.read("bank-additional.zip")))
        frame = pd.read_csv(io.BytesIO(inner.read("bank-additional/bank-additional-full.csv")), sep=";")
        assert frame.shape == (41188, 21)
        frame = frame.drop(columns="duration").rename(columns={"y": "subscribed"})
        frame["subscribed"] = frame.subscribed.map({"no": 0, "yes": 1})
        assert frame.subscribed.notna().all()
        title, target, task_type, metric = "Bank marketing response before call completion", "subscribed", "classification", "roc_auc"
        transforms = ["Use bank-additional-full.csv (41188 rows)", "Drop duration before split because call duration is unavailable before call completion", "Map no/yes to 0/1; preserve unknown category tokens and original remaining inputs"]
        limitations = ["Random feature-group holdout is not a future-period test", "Original client identity is absent; related repeat contacts may cross partitions", "Prediction is conditional on supplied campaign context; this is not a causal marketing-effect estimate"]
        extra = ["Positive class: 1. Output the probability of subscribed=1, between zero and one."]
    elif name == "letter":
        columns = ["letter", "x_box", "y_box", "width", "height", "on_pixels", "x_bar", "y_bar", "x2_bar", "y2_bar", "xy_bar", "x2y_bar", "xy2_bar", "x_edge", "x_edge_y", "y_edge", "y_edge_x"]
        frame = pd.read_csv(io.BytesIO(archive.read("letter-recognition.data")), header=None, names=columns)
        assert frame.shape == (20000, 17)
        title, target, task_type, metric = "Letter recognition from measured image attributes", "letter", "classification", "log_loss"
        transforms = ["Retain 16 original numeric image attributes and A-Z labels; no raw images or pretrained features added"]
        limitations = ["Source describes distorted glyphs from 20 fonts; this is an established image-derived tabular corpus, not naturally sampled handwriting", "Our exact-feature-group random split and log loss differ from the usual first16000/last4000 accuracy protocol"]
        extra = ["Multiclass classification with original labels A through Z. Output one probability for every class in alphabetical order; each row must sum to one."]
    elif name == "sms":
        # Split once on the first tab. The literal message, including quotes, stays intact.
        records = [line.split("\t", 1) for line in archive.read("SMSSpamCollection").decode("utf-8").splitlines() if line]
        assert len(records) == 5574 and all(len(record) == 2 for record in records)
        frame = pd.DataFrame(records, columns=["is_spam", "message"])
        frame["is_spam"] = frame.is_spam.map({"ham": 0, "spam": 1})
        assert frame.is_spam.notna().all()
        title, target, task_type, metric = "SMS spam classification from raw message text", "is_spam", "classification", "roc_auc"
        text_columns = ("message",)
        transforms = ["Parse each source record at its first tab; retain raw text unchanged", "Map ham/spam to 0/1", "Keep identical messages together regardless of label; no target-based duplicate resolution"]
        limitations = ["Exact-message grouping does not remove paraphrases, campaign templates or source-domain overlap", "Historical English SMS collection does not establish performance on current messaging spam"]
        extra = ["Positive class: 1. Output the probability of is_spam=1, between zero and one. The message column is free-form text."]
    else:
        raise ValueError(name)
    y = frame.pop(target).to_numpy()
    train, test, split = feature_split(frame)
    meta = {"title": title, "task_type": task_type, "metric": metric, "target": target,
            "output_column": target, "output_kind": "regression" if task_type == "regression" else "class_probabilities" if metric == "log_loss" else "positive_class_probability",
            "split": split, "transforms": transforms, "limitations": limitations}
    if metric == "roc_auc":
        meta.update(positive_class=1, class_labels=["0", "1"])
    if metric == "log_loss":
        meta["class_labels"] = list(string.ascii_uppercase)
    statement = f"Task type: {task_type}. Predict target `{target}` from the supplied inputs. Primary metric: {metric.upper()}. " + " ".join(extra)
    return save(base, name, frame, y, train, test, meta, source, statement, text_columns=text_columns)


def seeds(base):
    archive, source = uci(base, "seeds")
    frame = pd.read_csv(io.BytesIO(archive.read("seeds_dataset.txt")), sep=r"\s+", header=None,
                        names=["area", "perimeter", "compactness", "kernel_length", "kernel_width", "asymmetry", "groove_length", "variety"])
    assert frame.shape == (210, 8)
    y = frame.pop("variety").to_numpy()
    train, test, split = feature_split(frame)
    meta = {"title": "Wheat kernel geometry clustering", "task_type": "clustering", "metric": "silhouette",
            "target": None, "output_column": "cluster", "output_kind": "cluster_labels", "n_clusters": 3,
            "evaluation_transform": "standardize_train", "secondary_metrics": ["adjusted_rand_index"],
            "split": split, "transforms": ["Keep seven geometric measurements", "Remove variety labels from both training and test inputs", "Evaluation uses Euclidean distance after z-score scaling fitted only to training features"],
            "metric_contract": {"primary": "silhouette on all test assignments in train-standardized geometry", "required_fitted_clusters": 3, "label_range": [0, 1, 2], "auxiliary": "Adjusted Rand index against withheld varieties, never used for fitting/selection", "undefined_if": "Fewer than 2 or at least n_test distinct predicted clusters"},
            "limitations": ["Only42 heldout rows; silhouette is a geometric proxy, not agreement with biological varieties", "Three clusters are declared from the public study design, not estimated from hidden labels"]}
    statement = ("Task type: unsupervised clustering. There is no target column. Fit exactly 3 clusters on training rows only, "
                 "then assign each test row an integer cluster label in {0,1,2}. Primary metric: silhouette. "
                 "The evaluator uses Euclidean distance after standardization with training means and standard deviations; no logarithmic transform. "
                 "Fit all preprocessing on training rows only. Cluster identifiers are arbitrary. An assignment with fewer than two test clusters is undefined. "
                 "External variety labels are unavailable; they are used only for an auxiliary evaluator ARI after fitting.")
    return save(base, "seeds", frame, y, train, test, meta, source, statement)


def mammography(base):
    url = f"https://raw.githubusercontent.com/Minqi824/ADBench/{AD_COMMIT}/adbench/datasets/Classical/23_mammography.npz"
    path = fetch(url, base / "raw/mammography.npz", "a0308ac9712d78321073b1c2dc98dc37665c0f35c1cc33019416fe8f8d7de7ea")
    with np.load(path, allow_pickle=False) as raw:
        frame = pd.DataFrame(raw["X"], columns=[f"measurement_{i}" for i in range(raw["X"].shape[1])])
        y = raw["y"].reshape(-1)
    assert frame.shape == (11183, 6) and set(np.unique(y)).issubset({0, 1})
    train, test, split = feature_split(frame)
    source = {"source_urls": [url, "https://github.com/Minqi824/ADBench", "https://arxiv.org/abs/2206.09426", "https://odds.cs.stonybrook.edu/mammography-dataset/"],
              "source_sha256": {path.name: sha(path)}, "source_files": [{"url": url, "path": str(path.resolve()), "sha256": sha(path), "bytes": path.stat().st_size}],
              "source_commit": AD_COMMIT, "source_citation": "Han et al. ADBench: Anomaly Detection Benchmark. NeurIPS 2022.",
              "license": {"repository": "BSD-2-Clause", "repository_license_url": f"https://raw.githubusercontent.com/Minqi824/ADBench/{AD_COMMIT}/LICENSE",
                          "scope_note": "ADBench file has no separate per-dataset license; no new upstream license inferred. Raw data are local research-only and excluded from release."}}
    meta = {"title": "Mammography unsupervised anomaly benchmark", "task_type": "anomaly_detection", "metric": "roc_auc",
            "target": None, "output_column": "anomaly_score", "output_kind": "anomaly_scores", "positive_class": 1,
            "secondary_metrics": ["average_precision"], "split": split,
            "transforms": ["Use the official ADBench numeric matrix unchanged", "Remove all labels from agent training and test inputs; retain natural training contamination", "Split exact feature groups without labels"],
            "metric_contract": {"score_orientation": "Higher means more anomalous", "probability_required": False, "label_use": "External evaluator only after predictions are frozen"},
            "limitations": ["No label-based contamination estimate or threshold is provided to the model", "Public anomaly benchmark, not clinical validation", "ODDS source page unavailable during review; downloaded bytes are from the official ADBench repository"]}
    statement = ("Task type: unsupervised anomaly detection. Both tables contain only observed measurements and row identifiers; "
                 "training may contain anomalies. Fit an unsupervised detector using training features only. "
                 "Output finite anomaly_score values, with larger scores meaning greater anomaly. Probabilities are not required. "
                 "Primary metric: ROC_AUC against evaluator-only labels where 1 denotes anomaly. "
                 "Secondary metric: average precision. No anomaly labels or prevalence are available for fitting or tuning.")
    return save(base, "mammography", frame, y, train, test, meta, source, statement)


def restaurant(base):
    archive, source = uci(base, "restaurant")
    def read(name):
        return pd.read_csv(io.BytesIO(archive.read(name)), encoding="latin1", na_values=["?"])
    ratings, users, places = read("rating_final.csv"), read("userprofile.csv"), read("geoplaces2.csv")
    assert ratings.shape == (1161, 5) and users.userID.is_unique and places.placeID.is_unique
    # IDs and free-form identity/address fields are not model features. Keep
    # contextual traits; other ratings from the same interaction are unavailable.
    places = places.drop(columns=["the_geom_meter", "name", "address", "city", "state", "country", "fax", "zip", "url"])
    users = users.rename(columns={c: f"user_{c}" for c in users if c != "userID"})
    places = places.rename(columns={c: f"place_{c}" for c in places if c != "placeID"})
    frame = ratings[["userID", "placeID", "rating"]].merge(users, on="userID", how="left", validate="many_to_one").merge(places, on="placeID", how="left", validate="many_to_one")
    assert len(frame) == len(ratings)
    y = frame.pop("rating").to_numpy(dtype=int)
    frame = frame.drop(columns="placeID").rename(columns={"userID": "user_id"})
    # Distinct source user IDs sometimes have identical observed profiles.
    # Partition their whole profile groups together, without reading ratings.
    profile_hash = pd.util.hash_pandas_object(users.drop(columns="userID"), index=False).to_numpy(dtype=np.uint64)
    profile_by_user = dict(zip(users.userID, profile_hash))
    split_groups = frame.user_id.map(profile_by_user).to_numpy(dtype=np.uint64)
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED).split(frame, groups=split_groups))
    train, test = np.sort(train), np.sort(test)
    predictors = frame.drop(columns="user_id")
    groups = pd.util.hash_pandas_object(predictors, index=False).to_numpy(dtype=np.uint64)
    overlap = int(np.intersect1d(groups[train], groups[test]).size)
    assert overlap == 0, "Unexpected exact predictor overlap; do not silently alter the frozen split"
    split = {"kind": "query_user_profile_group_random", "seed": SEED, "requested_test_profile_group_fraction": .2,
             "labels_used_for_split": False, "seed_retries": 0, "source_rows": len(frame),
             "group_definition": "Whole users with identical observed user profiles are assigned together; all original ratings retained",
             "source_user_profile_groups": int(len(np.unique(profile_hash))),
             "source_queries": int(frame.user_id.nunique()), "train_queries": int(frame.iloc[train].user_id.nunique()),
             "test_queries": int(frame.iloc[test].user_id.nunique()), "query_overlap": 0, "exact_feature_group_overlap": overlap}
    meta = {"title": "Restaurant preference ranking for unseen users", "task_type": "ranking", "metric": "ndcg_at_10",
            "target": "relevance", "output_column": "score", "output_kind": "ranking_scores", "group_column": "user_id", "split": split,
            "transforms": ["Use original overall ratings 0/1/2 as relevance judgments", "Join original user and restaurant context by keys with many-to-one validation", "Discard food_rating and service_rating; exclude user/place IDs and address/identity strings from predictive features", "Keep complete users and identical user profiles together; test users have no training judgments", "Convert source '?' missing tokens to missing cells; no learned imputation during preparation"],
            "metric_contract": {"cutoff": 10, "gain": "2**relevance - 1", "discount": "1/log2(rank+1), rank starts at1", "aggregation": "Unweighted mean across all test users", "zero_ideal_dcg": "1.0", "singleton_query": "1.0", "score_ties": "Average DCG over tied permutations"},
            "limitations": ["Cold-user ranking among supplied observed candidate restaurants, not retrieval or full-catalog recall", "Small fixed query holdout with selection-biased observed ratings", "Restaurant items and their context can recur across users and partitions; user identity cannot", "No directly comparable published score for this split and feature subset"]}
    statement = ("Task type: learning to rank. Group column: `user_id`. Each user_id is one query and its rows are candidate restaurants. "
                 "Training target: `relevance`, an ordinal judgment 0, 1 or 2; larger means more preferred. Test users are unseen in training. "
                 "Keep complete queries together for validation and exclude user_id and row_id from predictive features. "
                 "Output one finite score per candidate; higher score ranks first within a user. Primary metric: NDCG@10. "
                 "Use gains 2**relevance-1, logarithmic discounts, unweighted mean across queries and average DCG for score ties. "
                 "Queries with zero ideal DCG or one candidate receive1.0. This evaluates supplied candidate rankings, not full-catalog retrieval.")
    return save(base, "restaurant", frame, y, train, test, meta, source, statement)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT / ".local_setup/v12_holdout")
    parser.add_argument("--manifest", type=Path, default=ROOT / "experiments/v12_research/heldout_manifest.json")
    args = parser.parse_args()
    base = args.output_root.resolve()
    existing = [name for name in ["abalone", "concrete", "bank", "letter", "sms", "seeds", "mammography", "restaurant"] if (base / "cases" / name).exists()]
    if existing or args.manifest.exists():
        raise FileExistsError(f"Refusing to overwrite a frozen holdout: existing cases={existing}, manifest={args.manifest.exists()}")
    records = [supervised(base, name) for name in ["abalone", "concrete", "bank", "letter", "sms"]]
    records.extend([seeds(base), mammography(base), restaurant(base)])
    manifest = {"version": "v12_new_heldout_v1", "prepared_date": DATE, "seed": SEED,
                "source_code_sha256": sha(__file__), "excluded_old_cases": sorted(OLD_CASES),
                "purpose": "First evaluation of a frozen release on eight new public tasks; no fitting during preparation",
                "models_run_during_preparation": False, "outer_labels_in_model_inputs": False,
                "selection_based_on_agent_performance": False, "protocol_changes_after_outer_scores_allowed": False,
                "isolation": "Logical filesystem separation; evaluator is not mounted/copied into agent task directories",
                "comparability": "Local frozen protocols; public paper/leaderboard/notebook scores are reference only",
                "cases": records}
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(args.manifest.resolve()), "manifest_sha256": sha(args.manifest),
                      "cases": [{"name": r["metadata"]["name"], "train_rows": r["metadata"]["train_rows"], "test_rows": r["metadata"]["test_rows"], "metric": r["metadata"]["metric"]} for r in records]}, indent=2))


if __name__ == "__main__":
    main()
