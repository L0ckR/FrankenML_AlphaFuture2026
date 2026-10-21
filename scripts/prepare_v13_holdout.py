#!/usr/bin/env python3
"""Freeze eight new real-source LLM evaluation cases without fitting anything.

The raw bytes, split rule, seed, subsamples and metric contracts are fixed before
model execution. No target values decide row selection, grouping or split seeds.
All downloaded data and evaluator labels stay outside the submitted agent ZIP.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261022
DATE = "2026-10-21"
EXCLUDED = {"adult", "ames", "annthyroid", "bike", "clothing_text", "covertype", "ranking", "wholesale",
            "abalone", "concrete", "bank", "letter", "sms", "seeds", "mammography", "restaurant"}
CASE_NAMES = ["airfoil", "energy", "spambase", "drybean", "sentiment", "optdigits_cluster", "shuttle_anomaly", "movielens_rank"]
AD_COMMIT = "3dac8221081e190f157d78e93bfa8867f90d0965"
SOURCES = {
    "airfoil": (291, "airfoil+self+noise", "5c7767ba53ad827d3f48ba1eb9434117f4892df8f10bc4c99e118a9e8a7ae07c", "10.24432/C5VW2C"),
    "energy": (242, "energy+efficiency", "499441eee27929a4b00417f58fd8c63c9cc14b8a71520cd0dd27fcb626738351", "10.24432/C51307"),
    "spambase": (94, "spambase", "813ac1df8effac70463c09c9c4b11e8803eefcab54771af66150852bcdcd1636", "10.24432/C53G6X"),
    "drybean": (602, "dry+bean+dataset", "0a64eff5be87f48c3dbbfc0a12a56c5d5b5167ef8e61cd45d69b3e7c7130c06f", "10.24432/C50S4B"),
    "sentiment": (331, "sentiment+labelled+sentences", "afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343", "10.24432/C57604"),
    "optdigits_cluster": (80, "optical+recognition+of+handwritten+digits", "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0", "10.24432/C50P49"),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fetch(url, path, expected):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".partial")
        subprocess.run(["curl", "-L", "--fail", "--silent", "--show-error", "--connect-timeout", "10", "--max-time", "45",
                        "-o", str(temporary), url], check=True, timeout=50)
        if sha(temporary) != expected:
            raise ValueError(f"Source changed or corrupt download: {url}")
        temporary.replace(path)
    if sha(path) != expected:
        raise ValueError(f"Frozen source checksum mismatch: {path}")
    return path


def source_record(path, url, pages, license_info, **extra):
    return {"source_urls": list(pages) + [url], "source_sha256": {path.name: sha(path)},
            "source_files": [{"url": url, "path": str(path.resolve()), "sha256": sha(path), "bytes": path.stat().st_size}],
            "license": license_info, **extra}


def uci(base, name):
    number, slug, expected, doi = SOURCES[name]
    page = f"https://archive.ics.uci.edu/dataset/{number}/{slug}"
    url = f"https://archive.ics.uci.edu/static/public/{number}/{slug}.zip"
    path = fetch(url, base / "raw" / f"{name}.zip", expected)
    source = source_record(path, url, [page, f"https://doi.org/{doi}"],
                           {"name": "CC BY 4.0", "evidence_url": page, "url": "https://creativecommons.org/licenses/by/4.0/"},
                           provider="UCI Machine Learning Repository", doi=doi)
    return zipfile.ZipFile(path), source


def feature_hash(features):
    return pd.util.hash_pandas_object(features, index=False).to_numpy(dtype=np.uint64)


def split_groups(features, groups=None, definition=None):
    groups = feature_hash(features) if groups is None else np.asarray(groups)
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED).split(features, groups=groups))
    train, test = np.sort(train), np.sort(test)
    hashes = feature_hash(features)
    overlap = int(np.intersect1d(hashes[train], hashes[test]).size)
    assert overlap == 0, "Unexpected predictor overlap; no seed retries permitted"
    assert not np.intersect1d(groups[train], groups[test]).size
    return train, test, {"kind": "predictor_group_random", "seed": SEED, "requested_test_group_fraction": .2,
                         "labels_used_for_split": False, "seed_retries": 0,
                         "group_definition": definition or "Exact values of all predictors before adding row_id; hash_pandas_object(index=False)",
                         "source_rows": len(features), "unique_split_groups": int(len(np.unique(groups))),
                         "exact_feature_group_overlap": overlap, "split_group_overlap": 0}


def save(base, name, features, labels, train_idx, test_idx, metadata, source, statement, *, text_columns=()):
    assert name not in EXCLUDED
    case = base / "cases" / name
    case.mkdir(parents=True, exist_ok=False)
    data = case / "data"
    data.mkdir()
    evaluator = base / "evaluator"
    evaluator.mkdir(exist_ok=True)
    features = features.copy()
    features.insert(0, "row_id", [f"{name}_{i:06d}" for i in range(len(features))])
    train, test = features.iloc[train_idx].copy(), features.iloc[test_idx].copy()
    target, group = metadata.get("target"), metadata.get("group_column")
    y = np.asarray(labels)
    if y.dtype == object:
        y = y.astype(str)
    if target:
        train[target] = y[train_idx]
    train.to_csv(data / "train.csv", index=False)
    test.to_csv(data / "test.csv", index=False)
    outputs = metadata["class_labels"] if metadata["metric"] == "log_loss" else [metadata["output_column"]]
    sample = test[["row_id"]].copy()
    for output in outputs:
        sample[str(output)] = 1 / len(outputs) if metadata["metric"] == "log_loss" else 0.
    sample.to_csv(data / "sample_submission.csv", index=False)
    dictionary = []
    for column in train:
        role = "id" if column == "row_id" else "target" if column == target else "query_group" if column == group else "feature"
        dtype = ("text" if column in text_columns else "string" if role in {"id", "query_group"}
                 else "category" if not pd.api.types.is_numeric_dtype(train[column]) else "numeric")
        description = ("Stable output row identifier, never a predictor" if role == "id"
                       else "Complete query grouping, never a predictor" if role == "query_group"
                       else "Raw review text; learn vocabulary using training rows only" if column in text_columns
                       else "Observed training label; absent from test" if role == "target"
                       else "Observed catalog item category available at prediction time; catalog items may recur across users" if column == "movie_catalog"
                       else "Observed source predictor")
        dictionary.append({"feature": column, "role": role, "dtype": dtype, "description": description})
    pd.DataFrame(dictionary).to_csv(data / "data_dictionary.csv", index=False)
    columns = ",".join(["row_id"] + list(map(str, outputs)))
    (case / "task.md").write_text(
        f"# {metadata['title']}\n\n{statement}\n\nInput files relative to this document:\n"
        "- `data/train.csv`\n- `data/test.csv`\n- `data/data_dictionary.csv`\n- `data/sample_submission.csv`\n\n"
        f"Write `submission.csv` with exactly columns `{columns}` in test row order. "
        "Row identifiers and query grouping keys are not predictors. All output values must be finite. "
        "Template values are placeholders, not true answers.\n", encoding="utf-8")
    np.savez_compressed(evaluator / f"{name}.npz", y_true=y[test_idx], row_ids=test.row_id.to_numpy(dtype=str),
                        train_indices=train_idx, test_indices=test_idx)
    metadata.update(source)
    metadata.update(name=name, id_columns=["row_id"], data_dir="data", output_columns=["row_id"] + list(map(str, outputs)),
                    train_rows=len(train), test_rows=len(test), n_rows=len(features), n_features=len(features.columns)-1-int(group is not None),
                    text_columns=list(text_columns), source_accessed=DATE, preparation_script_sha256=sha(__file__),
                    outer_labels_visible_to_agent=False, evaluator_labels_outside_task=True, frozen_before_any_model_run=True,
                    split_fixed_before_agent_run=True, no_seed_or_parameter_selection=True, models_run_during_preparation=False,
                    external_data_in_submission=False, comparable_published_score=None,
                    evaluator_path=str((evaluator / f"{name}.npz").resolve()), evaluator_sha256=sha(evaluator / f"{name}.npz"),
                    task_sha256=sha(case / "task.md"), case_sha256={str(p.relative_to(case)): sha(p) for p in sorted(data.glob("*.csv"))})
    metadata["split"].update(train_rows=len(train), test_rows=len(test))
    (case / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    assert target is None or target not in test
    assert train.row_id.is_unique and test.row_id.is_unique
    assert not set(train.row_id).intersection(test.row_id)
    assert not np.intersect1d(train_idx, test_idx).size
    assert len(train_idx)+len(test_idx) == len(features)
    if group:
        assert not set(train[group]).intersection(test[group])
    if metadata["task_type"] == "classification":
        assert set(y[test_idx]).issubset(set(y[train_idx])), "Test class absent from training; do not retry split"
    return {"case_directory": str(case.resolve()), "metadata": metadata}


def read_energy_xlsx(payload):
    """Read only supplied cell values; no Excel engine or formula execution."""
    archive = zipfile.ZipFile(io.BytesIO(payload))
    ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    strings = ["".join(node.itertext()) for node in ET.fromstring(archive.read("xl/sharedStrings.xml"))]
    rows = []
    for row in ET.fromstring(archive.read("xl/worksheets/sheet1.xml")).findall("x:sheetData/x:row", ns):
        cells = {}
        for cell in row.findall("x:c", ns):
            value = cell.find("x:v", ns)
            if value is None or value.text is None:
                continue
            key = re.sub(r"\d", "", cell.attrib["r"])
            if key not in list("ABCDEFGHIJ"):
                continue
            cells[key] = strings[int(value.text)] if cell.attrib.get("t") == "s" else float(value.text)
        if cells:
            rows.append([cells.get(key) for key in "ABCDEFGHIJ"])
    assert rows[0] == ["X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8", "Y1", "Y2"]
    frame = pd.DataFrame(rows[1:], columns=rows[0]).dropna(how="all")
    assert frame.shape == (768, 10) and not frame.isna().any().any()
    return frame


def supervised(base, name):
    archive, source = uci(base, name)
    text_columns, group_values, group_description = (), None, None
    if name == "airfoil":
        columns = ["frequency_hz", "attack_angle_deg", "chord_length_m", "free_stream_velocity", "suction_displacement_thickness", "sound_pressure_db"]
        frame = pd.read_csv(io.BytesIO(archive.read("airfoil_self_noise.dat")), sep=r"\s+", names=columns)
        assert frame.shape == (1503, 6)
        title, target, task_type, metric = "Airfoil sound-pressure regression", columns[-1], "regression", "rmse"
        transforms = ["Keep the original five numeric measurements and original sound pressure in dB"]
        limitations = ["Feature-group random holdout; measurements from related experimental conditions may occur in both partitions", "Local protocol is not a reproduction of a published error figure"]
    elif name == "energy":
        frame = read_energy_xlsx(archive.read("ENB2012_data.xlsx"))
        frame.columns = ["relative_compactness", "surface_area", "wall_area", "roof_area", "height", "orientation", "glazing_area", "glazing_distribution", "heating_load", "cooling_load"]
        frame = frame.drop(columns="cooling_load")
        title, target, task_type, metric = "Building heating-load regression", "heating_load", "regression", "rmse"
        transforms = ["Keep original eight inputs and heating load", "Exclude cooling load, the second outcome, from all predictors before splitting"]
        limitations = ["Original public study uses Ecotect simulation of 12 building shapes, not measured energy use", "Random configuration holdout permits related building geometries in both partitions; does not test unseen building families"]
    elif name == "spambase":
        names = [line.split(":", 1)[0] for line in archive.read("spambase.names").decode().splitlines() if ":" in line and line.rstrip().endswith("continuous.")]
        assert len(names) == 57
        frame = pd.read_csv(io.BytesIO(archive.read("spambase.data")), header=None, names=names+["is_spam"])
        assert frame.shape == (4601, 58)
        title, target, task_type, metric = "Email spam classification from measured attributes", "is_spam", "classification", "roc_auc"
        transforms = ["Use original 57 frequency/capitalization measurements; no original messages or external embeddings", "Keep exact predictor duplicates together regardless of target"]
        limitations = ["Historical source corpus contains personal/corpus-specific word features; performance need not transfer to current spam", "Raw text and sender identities are not provided"]
    elif name == "drybean":
        records, _ = arff.loadarff(io.StringIO(archive.read("DryBeanDataset/Dry_Bean_Dataset.arff").decode("utf-8")))
        frame = pd.DataFrame(records)
        frame["Class"] = frame.Class.str.decode("utf-8")
        assert frame.shape == (13611, 17)
        title, target, task_type, metric = "Dry-bean type classification from measured geometry", "Class", "classification", "log_loss"
        transforms = ["Use original 16 measured shape features and seven source cultivar labels", "Keep all exact feature duplicates in one outer partition"]
        limitations = ["Image-derived numeric descriptors, not raw images", "Random feature-group holdout is not a new harvest, imaging device or geographic domain"]
    elif name == "sentiment":
        records = []
        for domain, filename in [("amazon", "amazon_cells_labelled.txt"), ("imdb", "imdb_labelled.txt"), ("yelp", "yelp_labelled.txt")]:
            # splitlines() also splits literal Unicode separators inside two IMDb
            # reviews; the source record delimiter is specifically ASCII LF.
            lines = archive.read(f"sentiment labelled sentences/{filename}").decode("utf-8").split("\n")
            parsed = [line.rsplit("\t", 1) for line in lines if line]
            assert len(parsed) == 1000 and all(len(pair) == 2 for pair in parsed)
            records.extend({"review": review, "source_domain": domain, "positive_sentiment": int(label)} for review, label in parsed)
        frame = pd.DataFrame(records)
        assert frame.shape == (3000, 3)
        title, target, task_type, metric = "Review sentiment with text and source-domain context", "positive_sentiment", "classification", "roc_auc"
        text_columns = ("review",)
        # Group identical text even if it is duplicated under different domains.
        group_values = feature_hash(frame[["review"]])
        group_description = "Identical raw review text kept together across all source domains; labels never used"
        transforms = ["Parse literal review text at the final tab, preserve quotes and punctuation", "Add the original source-file domain as a categorical predictor", "Keep original 0/1 labels; no relabeling or target-derived sample selection"]
        limitations = ["Source selected clearly positive/negative sentences and contains no neutral class", "Domains recur across partitions; this is not domain transfer", "Exact text grouping does not remove all near duplicates or paraphrases"]
    else:
        raise ValueError(name)
    y = frame.pop(target).to_numpy()
    train, test, split = split_groups(frame, group_values, group_description)
    extra = ""
    meta = {"title": title, "task_type": task_type, "metric": metric, "target": target,
            "output_column": target, "output_kind": "regression" if task_type == "regression" else "class_probabilities" if metric == "log_loss" else "positive_class_probability",
            "split": split, "transforms": transforms, "limitations": limitations}
    if metric == "roc_auc":
        meta.update(positive_class=1, class_labels=["0", "1"])
        extra = "Positive class: 1. Output its probability between zero and one."
    elif metric == "log_loss":
        meta["class_labels"] = ["BARBUNYA", "BOMBAY", "CALI", "DERMASON", "HOROZ", "SEKER", "SIRA"]
        extra = "Output all seven class probabilities in sample column order; each row must sum to one."
    statement = f"Task type: {task_type}. Predict target `{target}` from the supplied inputs. Primary metric: {metric.upper()}. {extra}"
    return save(base, name, frame, y, train, test, meta, source, statement, text_columns=text_columns)


def optdigits_cluster(base):
    archive, source = uci(base, "optdigits_cluster")
    frame = pd.concat([pd.read_csv(io.BytesIO(archive.read(name)), header=None) for name in ["optdigits.tra", "optdigits.tes"]], ignore_index=True)
    assert frame.shape == (5620, 65)
    frame.columns = [f"block_{i:02d}" for i in range(64)] + ["digit"]
    y = frame.pop("digit").to_numpy()
    train, test, split = split_groups(frame)
    meta = {"title": "Handwritten digit descriptor clustering", "task_type": "clustering", "metric": "silhouette", "target": None,
            "output_column": "cluster", "output_kind": "cluster_labels", "n_clusters": 10, "evaluation_transform": "standardize_train",
            "secondary_metrics": ["adjusted_rand_index"], "split": split,
            "transforms": ["Concatenate the two public numeric files, retain their 64 original block-count descriptors", "Remove all digit labels from agent inputs", "Use train-fitted z-score Euclidean geometry for external silhouette"],
            "metric_contract": {"primary": "silhouette on all held-out assignments in train-standardized geometry", "required_fitted_clusters": 10, "label_range": list(range(10)), "auxiliary": "External adjusted Rand index is never used for fitting or selection", "undefined_if": "Fewer than 2 or at least n_test distinct predicted clusters"},
            "limitations": ["Public 10-digit study design supplies k, never hidden-label statistics", "Random feature-group split differs from the original writer-separated classification split", "Silhouette measures geometry; it need not reward semantic digit recovery"]}
    statement = ("Task type: unsupervised clustering. There is no target. Fit exactly 10 clusters on training rows only, then assign each test row an integer label from 0 through 9. "
                 "Primary metric: silhouette using Euclidean distance after z-score standardization fitted only to original training features; no logarithmic transform. "
                 "Cluster labels are arbitrary identifiers; fewer than two test clusters makes silhouette undefined. Digit class labels are unavailable to the agent and used only for auxiliary external ARI.")
    return save(base, "optdigits_cluster", frame, y, train, test, meta, source, statement)


def shuttle_anomaly(base):
    url = f"https://raw.githubusercontent.com/Minqi824/ADBench/{AD_COMMIT}/adbench/datasets/Classical/32_shuttle.npz"
    path = fetch(url, base / "raw/shuttle_anomaly.npz", "26900b0f6be45d9ddb7a402c9b2f956ceda42d23a8ca4cf4406b8bc1352823d1")
    with np.load(path, allow_pickle=False) as raw:
        frame = pd.DataFrame(raw["X"], columns=[f"measurement_{i}" for i in range(raw["X"].shape[1])])
        all_labels = raw["y"].reshape(-1)
    assert frame.shape == (49097, 9)
    hashes = feature_hash(frame)
    unique = np.unique(hashes)
    selected = np.random.default_rng(SEED).permutation(unique)[:10000]
    keep = np.flatnonzero(np.isin(hashes, selected))
    frame, y = frame.iloc[keep].reset_index(drop=True), all_labels[keep]
    train, test, split = split_groups(frame)
    source = source_record(path, url, ["https://github.com/Minqi824/ADBench", "https://arxiv.org/abs/2206.09426", "https://odds.cs.stonybrook.edu/shuttle-dataset/"],
                           {"repository": "BSD-2-Clause", "repository_license_url": f"https://raw.githubusercontent.com/Minqi824/ADBench/{AD_COMMIT}/LICENSE",
                            "scope_note": "No separate per-dataset license in ADBench; no upstream license inferred. Raw data stay local for research and are excluded from release."},
                           source_commit=AD_COMMIT, source_citation="Han et al. ADBench: Anomaly Detection Benchmark. NeurIPS 2022.")
    meta = {"title": "Shuttle telemetry unsupervised anomaly detection", "task_type": "anomaly_detection", "metric": "roc_auc", "target": None,
            "output_column": "anomaly_score", "output_kind": "anomaly_scores", "positive_class": 1, "secondary_metrics": ["average_precision"], "split": split,
            "subsample": {"kind": "fixed_10000_exact_feature_groups", "seed": SEED, "source_rows": 49097, "source_unique_feature_groups": len(unique), "selected_rows": len(frame), "labels_used": False, "source_indices_sha256": hashlib.sha256(keep.tobytes()).hexdigest()},
            "transforms": ["Use original ADBench nine-feature matrix", "Select 10000 exact-feature groups by seeded permutation, retain every row of selected groups", "Remove all anomaly labels from training and test inputs; retain source contamination"],
            "metric_contract": {"score_orientation": "Higher means more anomalous", "probability_required": False, "label_use": "External evaluator only after predictions freeze"},
            "limitations": ["Computationally bounded subset, not the complete published ADBench evaluation", "No contamination rate or anomaly labels available to the agent", "Row source chronology and operational identifiers are not provided"]}
    statement = ("Task type: unsupervised anomaly detection. There is no target column in either input table; training may contain anomalies. "
                 "Fit using training features only. Output finite anomaly_score values with higher meaning more anomalous; probabilities are not required. "
                 "Primary metric: ROC_AUC against evaluator-only labels where 1 means anomaly. No anomaly labels or prevalence are available for model tuning.")
    return save(base, "shuttle_anomaly", frame, y, train, test, meta, source, statement)


def movielens_rank(base):
    url = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
    path = fetch(url, base / "raw/movielens_rank.zip", "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229")
    archive = zipfile.ZipFile(path)
    def read(name, sep, columns):
        return pd.read_csv(io.BytesIO(archive.read(f"ml-100k/{name}")), sep=sep, names=columns, encoding="latin1")
    users = read("u.user", "|", ["user_id", "user_age", "user_gender", "user_occupation", "zip_code"]).drop(columns="zip_code")
    selected_users = sorted(users.user_id, key=lambda value: hashlib.sha256(f"{SEED}:{value}".encode()).hexdigest())[:300]
    users = users[users.user_id.isin(selected_users)].copy()
    genres = ["unknown", "action", "adventure", "animation", "children", "comedy", "crime", "documentary", "drama", "fantasy", "film_noir", "horror", "musical", "mystery", "romance", "sci_fi", "thriller", "war", "western"]
    items = read("u.item", "|", ["movie_id", "title", "release_date", "video_release_date", "url"]+[f"genre_{g}" for g in genres])
    items["release_year"] = pd.to_datetime(items.release_date, format="%d-%b-%Y", errors="coerce").dt.year
    items["movie_catalog"] = "movie_" + items.movie_id.astype(str)
    items = items.drop(columns=["title", "release_date", "video_release_date", "url"])
    ratings = read("u.data", "\t", ["user_id", "movie_id", "relevance", "timestamp"])
    assert ratings.shape == (100000, 4) and len(items) == 1682 and len(users) == 300
    frame = ratings[ratings.user_id.isin(selected_users)].drop(columns="timestamp").merge(users, on="user_id", how="left", validate="many_to_one").merge(items, on="movie_id", how="left", validate="many_to_one").drop(columns="movie_id")
    y = frame.pop("relevance").to_numpy(dtype=int)
    profiles = feature_hash(users.drop(columns="user_id"))
    group_lookup = dict(zip(users.user_id, profiles))
    profile_groups = frame.user_id.map(group_lookup).to_numpy(dtype=np.uint64)
    train, test, split = split_groups(frame.drop(columns="user_id"), profile_groups,
                                     "Complete users; selected users with identical observed age/gender/occupation profiles stay together")
    split.update(kind="query_user_profile_group_random", source_queries=300, train_queries=int(frame.iloc[train].user_id.nunique()),
                 test_queries=int(frame.iloc[test].user_id.nunique()), query_overlap=0)
    frame["user_id"] = "user_" + frame.user_id.astype(str)
    source = source_record(path, url, ["https://grouplens.org/datasets/movielens/100k/", "https://files.grouplens.org/datasets/movielens/ml-100k-README.txt", "https://doi.org/10.1145/2827872"],
                           {"name": "MovieLens research-use terms", "evidence_url": "https://files.grouplens.org/datasets/movielens/ml-100k-README.txt",
                            "conditions": ["Research use and citation", "No redistribution without separate permission", "No commercial or revenue-bearing use without permission", "No endorsement implied"],
                            "handling": "Local research benchmark only; raw data and derived tables excluded from commits and submission archives"},
                           source_citation="F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM TiiS 5(4), Article19.")
    meta = {"title": "Movie preference ranking for unseen user profiles", "task_type": "ranking", "metric": "ndcg_at_10", "target": "relevance",
            "output_column": "score", "output_kind": "ranking_scores", "group_column": "user_id", "split": split,
            "subsample": {"kind": "300_whole_users_by_salted_sha256", "seed": SEED, "labels_used": False, "source_users": 943, "selected_users": 300, "selected_user_ids_sha256": hashlib.sha256(json.dumps(selected_users).encode()).hexdigest()},
            "transforms": ["Choose300 complete users by ascending SHA256(seed:user_id), independent of ratings", "Join observed demographics and movie catalog/genres/release year", "Exclude raw user identity from predictors; exclude ZIP codes, titles, rating timestamp and URLs", "Retain movie catalog category as legitimate observed item context; items may recur across users", "Retain original integer ratings1..5 as relevance; no binarization or artificial relevance labels", "Hold users with identical observed profiles together across outer split"],
            "metric_contract": {"cutoff": 10, "gain": "2**relevance - 1", "discount": "1/log2(rank+1), rank starts at1", "aggregation": "Unweighted mean across test users", "zero_ideal_dcg": "1.0", "singleton_query": "1.0", "score_ties": "Average DCG over tied permutations"},
            "limitations": ["Cold-user ranking over supplied rated candidates, not full-catalog retrieval or a warm-user collaborative-filtering protocol", "Selection-biased historical observed ratings; no claims about causal recommendation quality", "Movie catalog items may recur across users and train/test; user identity and exact demographic profile groups cannot", "Local subsample and split differ from public MovieLens leaderboard/paper protocols"]}
    statement = ("Task type: learning to rank. Group column: `user_id`; each user defines one query over supplied candidate movies. "
                 "Training target: `relevance`, original ratings 1 through 5; larger means more preferred. Test users have unseen demographic profiles. "
                 "Keep complete users together for inner validation and exclude user_id and row_id from predictors. The movie_catalog column is an observed item category and is a valid predictor; catalog items can recur across users. "
                 "Output finite scores, higher ranking first within each query. Primary metric: NDCG@10 with gains 2**relevance-1, logarithmic discounts, unweighted query mean and averaged tie permutations. "
                 "This evaluates supplied candidate rankings, not full-catalog retrieval.")
    return save(base, "movielens_rank", frame, y, train, test, meta, source, statement)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT / ".local_setup/v13_holdout")
    parser.add_argument("--manifest", type=Path, default=ROOT / "experiments/v13_llm/data_manifest.json")
    args = parser.parse_args()
    base = args.output_root.resolve()
    existing = [name for name in CASE_NAMES if (base / "cases" / name).exists()]
    if existing or args.manifest.exists():
        raise FileExistsError(f"Refusing to overwrite frozen inputs: cases={existing}, manifest={args.manifest.exists()}")
    records = [supervised(base, name) for name in CASE_NAMES[:5]]
    records.extend([optdigits_cluster(base), shuttle_anomaly(base), movielens_rank(base)])
    manifest = {"version": "v13_new_heldout_v1", "prepared_date": DATE, "seed": SEED, "source_code_sha256": sha(__file__),
                "excluded_prior_cases": sorted(EXCLUDED), "purpose": "Fresh paired LLM-on/off evaluation; preparation never fits models or reads predictions",
                "models_run_during_preparation": False, "outer_labels_in_model_inputs": False, "selection_based_on_agent_performance": False,
                "protocol_changes_after_outer_scores_allowed": False, "isolation": "Only task.md and data/ are copied to agent tasks; evaluator labels are separate",
                "comparability": "Fixed local protocols, not published benchmark or leaderboard reproductions", "cases": records}
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(json.dumps({"manifest": str(args.manifest.resolve()), "manifest_sha256": sha(args.manifest),
                      "cases": [{"name": r["metadata"]["name"], "train_rows": r["metadata"]["train_rows"], "test_rows": r["metadata"]["test_rows"], "metric": r["metadata"]["metric"]} for r in records]}, indent=2))


if __name__ == "__main__":
    main()
