#!/usr/bin/env python3
"""Prepare seven fixed public transfer tasks without model fitting or scoring.

Only original source labels are parsed to serialize supervised training targets
and evaluator arrays. Evaluator arrays are never reopened. Sources and group
selection are fixed before preparation; no target-driven sampling/seed retry.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

import prepare_v13_holdout as shared
from prepare_v18_holdout import components

ROOT = Path(__file__).resolve().parents[1]
OUTER_SEED = 20261026
ENGINE_SEEDS = (20261026, 20261027)
NAMES = ("iranian_churn", "parkinsons_motor", "farm_ads_text", "yeast_cluster",
         "shill_bidding_anomaly", "sushi_preferences_rank", "power_plant")
HELPER_SHA = "f8c20337d7996b8af78f7b21715acdcf0182a521f42c3b8eece2e24a45ce5e76"
COMPONENT_SHA = "076549dd61d275a6104f79de2c3018949a036939c0b94f3d7c784059eab03d06"
SOURCES = {
    "iranian_churn": (563, "iranian+churn+dataset", "696c3a1812267980751f30d19193a1b430ac4ad76172bb089e664c96813ead66", "10.24432/C5JW3Z", "Iranian Churn (2020), UCI Machine Learning Repository"),
    "parkinsons_motor": (189, "parkinsons+telemonitoring", "2f82bb0ef96fa7d8d7edf4d97b89173e07c2cca7723440a64bc38918a83345df", "10.24432/C5ZS3N", "Athanasios Tsanas and Max Little (2009)"),
    "farm_ads_text": (218, "farm+ads", "be279ec71b033b40e49e6b87873f1a94acdb023badca478cc186a113570080d8", "10.24432/C5ZC8D", "Chris Mesterharm and Michael Pazzani (2011)"),
    "yeast_cluster": (110, "yeast", "8fe9a4490edfa67532f1dee7ec11f1804437ad43f9f8b7536e32d5be8bce0bb5", "10.24432/C5KG68", "Kenta Nakai (1991)"),
    "shill_bidding_anomaly": (562, "shill+bidding+dataset", "7502def8fd2293835db6adff516e7eed4636fa18cb29df3b8a44b02f42d9087c", "10.24432/C5Z611", "Shill Bidding Dataset (2020), UCI Machine Learning Repository"),
    "power_plant": (294, "combined+cycle+power+plant", "cc7b2a4977c0a44e8221c91d9a7e5746b3c68186cff7e5c61c70af6432b98c7a", "10.24432/C5002N", "Pinar Tufekci and Heysem Kaya (2014)"),
}
SUSHI_URL = "https://www.kamishima.net/asset/sushi3-2016.zip"
SUSHI_SHA = "4f8bbf3acd6f796cb3d0add6c73c394664982c57d3b48e75e92014e5278558a8"
USER_CAP = 1200


def index_hash(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def source(base, name):
    if name == "sushi_preferences_rank":
        path = shared.fetch(SUSHI_URL, base / "raw" / f"{name}.zip", SUSHI_SHA)
        record = shared.source_record(path, SUSHI_URL, ["https://www.kamishima.net/sushi/", "https://doi.org/10.1145/956750.956823"],
            {"name": "Author research-use terms; redistribution forbidden",
             "evidence_url": "https://www.kamishima.net/sushi/",
             "conditions": ["Research purposes only under supplied terms", "Do not redistribute without permission", "Acknowledge the author publication"],
             "handling": "Raw and prepared data remain local and ignored; never included in commits or release ZIPs"},
            provider="Toshihiro Kamishima", is_synthetic=False,
            source_citation="T. Kamishima. Nantonac Collaborative Filtering: Recommendation Based on Order Responses. KDD2003.")
    else:
        number, slug, expected, doi, attribution = SOURCES[name]
        page = f"https://archive.ics.uci.edu/dataset/{number}/{slug}"
        url = f"https://archive.ics.uci.edu/static/public/{number}/{slug}.zip"
        path = shared.fetch(url, base / "raw" / f"{name}.zip", expected)
        record = shared.source_record(path, url, [page, f"https://doi.org/{doi}"],
            {"name": "CC BY 4.0", "url": "https://creativecommons.org/licenses/by/4.0/", "evidence_url": page, "attribution": attribution},
            provider="UCI Machine Learning Repository", uci_id=number, doi=doi, is_synthetic=False)
    return zipfile.ZipFile(path), record


def split_features(X, groups=None, definition=None):
    """Target-free fixed group split; does not accept labels as an argument."""
    hashes = shared.feature_hash(X)
    groups = hashes if groups is None else np.asarray(groups)
    if len(groups) != len(X) or len(np.unique(groups)) < 2:
        raise ValueError("At least two aligned predictor/entity groups are required")
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=OUTER_SEED).split(X, groups=groups))
    train, test = np.sort(train), np.sort(test)
    overlap = int(np.intersect1d(hashes[train], hashes[test]).size)
    if overlap or np.intersect1d(groups[train], groups[test]).size:
        raise ValueError("Preregistered split crosses feature/entity groups; no seed retry")
    _, sizes = np.unique(groups, return_counts=True)
    return train, test, {
        "kind": "fixed_target_free_group_holdout", "seed": OUTER_SEED,
        "labels_used_for_split": False, "seed_retries": 0, "engine_seed_changes_outer": False,
        "requested_test_group_fraction": .2, "group_definition": definition or "Exact original predictor values",
        "source_rows": len(X), "unique_split_groups": len(sizes), "largest_component_rows": int(sizes.max()),
        "train_groups": int(len(np.unique(groups[train]))), "test_groups": int(len(np.unique(groups[test]))),
        "split_group_overlap": 0, "exact_feature_group_overlap": overlap,
        "train_indices_sha256": index_hash(train), "test_indices_sha256": index_hash(test),
    }


def save(base, name, X, y, train, test, meta, src, statement, descriptions=None, texts=()):
    """Use pinned legacy serialization, then replace only task documentation."""
    record = shared.save(base, name, X, y, train, test, meta, src, statement, text_columns=texts)
    case = Path(record["case_directory"])
    dictionary_path = case / "data/data_dictionary.csv"
    dictionary = pd.read_csv(dictionary_path, keep_default_na=False)
    dictionary["unit"] = ""
    for column, (role, dtype, description, unit) in (descriptions or {}).items():
        if not dictionary.feature.eq(column).any():
            raise ValueError(f"Description for nonexistent supplied column: {column}")
        dictionary.loc[dictionary.feature.eq(column), ["role", "dtype", "description", "unit"]] = [role, dtype, description, unit]
    dictionary.to_csv(dictionary_path, index=False)
    task = case / "task.md"
    if meta["task_type"] == "classification":
        task.write_text(task.read_text().replace("All output values must be finite.",
            "Every output label must belong to the declared original vocabulary."))
        sample_path = case / "data/sample_submission.csv"
        sample = pd.read_csv(sample_path, dtype={"row_id": str})
        sample[meta["output_column"]] = meta["class_labels"][0]
        sample.to_csv(sample_path, index=False)
    meta.update(source_accessed="2026-10-22", preparation_script_sha256=shared.sha(__file__),
        generic_helper_sha256=HELPER_SHA, component_helper_sha256=COMPONENT_SHA,
        task_sha256=shared.sha(task),
        case_sha256={str(p.relative_to(case)): shared.sha(p) for p in sorted((case / "data").glob("*.csv"))},
        outer_labels_reopened_during_preparation=False, audit_labels_previously_revealed=False,
        outer_split_seed=OUTER_SEED, planned_engine_seeds=list(ENGINE_SEEDS))
    (case / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return record


def basic_meta(title, task_type, metric, target, output, split):
    return {"title": title, "task_type": task_type, "metric": metric, "target": target,
        "output_column": output, "output_kind": "labels" if task_type == "classification" else "values",
        "split": split, "selection_based_on_agent_performance": False,
        "transforms": [], "limitations": ["Public source may have appeared in LLM pretraining; local freshness does not establish pretraining novelty",
        "One fixed outer partition with two engine seeds; source publication scores use different protocols and are not claimed comparable"]}


def exact_group_column(X, groups, column="validation_group"):
    X = X.copy()
    X[column] = [f"component_{int(g):020d}" for g in groups]
    description = ("group", "string", "Complete predictor/entity component for validation only; exclude from predictors and keep entire groups in one partition", "non-predictive group")
    return X, description


def check_classes(y, train, test, classes):
    declared = {str(c) for c in classes}
    if set(np.asarray(y).astype(str)) != declared or any(set(np.asarray(y)[idx].astype(str)) != declared for idx in (train, test)):
        raise ValueError("Declared classes missing in the fixed source/split; retain failure, do not retry seed")


def iranian(base):
    archive, src = source(base, "iranian_churn")
    with archive:
        frame = pd.read_csv(io.BytesIO(archive.read("Customer Churn.csv")))
    expected = ['Call  Failure', 'Complains', 'Subscription  Length', 'Charge  Amount', 'Seconds of Use',
        'Frequency of use', 'Frequency of SMS', 'Distinct Called Numbers', 'Age Group', 'Tariff Plan', 'Status', 'Age', 'Customer Value', 'Churn']
    if frame.shape != (3150, 14) or list(frame.columns) != expected or frame.isna().any().any():
        raise ValueError("Iranian Churn source schema changed")
    y = frame.pop("Churn").to_numpy(dtype=int)
    groups = shared.feature_hash(frame)
    train, test, split = split_features(frame, groups)
    check_classes(y, train, test, [0, 1])
    X, group_desc = exact_group_column(frame, groups)
    meta = basic_meta("Customer churn from prior telecom usage", "classification", "macro_f1", "Churn", "Churn", split)
    meta.update(class_labels=["0", "1"], group_column="validation_group")
    meta["transforms"] = ["Preserve all13 original predictors and original0/1 target", "Add only a non-predictive exact-feature group key"]
    meta["limitations"] += ["Source predictors summarize first9months and churn is observed atmonth12; random customer holdout is not a chronological deployment trial", "Anonymous source provides no additional customer identity or collection-time groups"]
    desc = {"validation_group": group_desc, "Churn": ("target", "category", "Original source class:0 retained customer,1 churn atmonth12; unavailable in test", "class")}
    categorical = {"Complains", "Tariff Plan", "Status"}
    for c in frame:
        desc[c] = ("feature", "category" if c in categorical else "numeric", "Original supplied customer measurement aggregated over the first9months", "source units")
    statement = ("Task type: binary classification. Target: `Churn`. Primary metric: Macro-F1 over original labels0 and1. "
        "Return one original class label per test row. All predictors summarize information available before the target observation. "
        "validation_group is a non-predictive duplicate group; exclude it from features and keep complete groups together in validation.")
    return save(base, "iranian_churn", X, y, train, test, meta, src, statement, desc)


def parkinsons(base):
    archive, src = source(base, "parkinsons_motor")
    with archive:
        frame = pd.read_csv(io.BytesIO(archive.read("parkinsons_updrs.data")))
    if frame.shape != (5875, 22) or frame["subject#"].nunique() != 42 or frame.isna().any().any():
        raise ValueError("Parkinsons source schema changed")
    subjects = frame.pop("subject#").to_numpy()
    y = frame.pop("motor_UPDRS").to_numpy(float)
    frame = frame.drop(columns="total_UPDRS")
    groups = components(subjects, shared.feature_hash(frame))
    train, test, split = split_features(frame, groups, "Transitive equality of original subject identity OR exact predictor values")
    if np.intersect1d(subjects[train], subjects[test]).size:
        raise ValueError("Subject leakage")
    split.update(source_subjects=42, train_subjects=int(len(np.unique(subjects[train]))), test_subjects=int(len(np.unique(subjects[test]))), subject_overlap=0)
    X, group_desc = exact_group_column(frame, groups, "subject_group")
    meta = basic_meta("Motor symptom score for unseen study participants", "regression", "rmse", "motor_UPDRS", "motor_UPDRS", split)
    meta.update(group_column="subject_group")
    meta["transforms"] = ["Preserve age,sex,subject-relative elapsed days and16 original voice descriptors", "Remove subject identity and cotarget total_UPDRS from predictors", "Add non-predictive subject/duplicate component"]
    meta["limitations"] += ["Only42 source subjects; outer tests new subjects, not future recordings of known subjects", "Source motor assessments are linearly interpolated clinical scores; this is not clinical validation"]
    desc = {"subject_group": group_desc, "motor_UPDRS": ("target", "numeric", "Original interpolated clinician motor score; other outcome total_UPDRS is excluded", "UPDRS points"),
        "test_time": ("feature", "numeric", "Elapsed days since this subject's recruitment; relative duration, not a shared calendar or chronological observation timestamp", "days"),
        "sex": ("feature", "category", "Original source demographic category0/1", "category"),
        "age": ("feature", "numeric", "Subject age at enrollment", "years")}
    for c in frame:
        desc.setdefault(c, ("feature", "numeric", "Original voice measurement available for the recording", "source units"))
    statement = ("Task type: regression. Predict target `motor_UPDRS` for unseen participants. Primary metric: RMSE in original UPDRS points. "
        "subject_group identifies complete participants/duplicate components for validation only: exclude it from predictors and hold entire groups out. "
        "test_time is a subject-relative elapsed duration; participants have independent enrollment dates, not a common calendar. "
        "The other outcome total_UPDRS is unavailable. All learned transformations must fit only on training participants.")
    return save(base, "parkinsons_motor", X, y, train, test, meta, src, statement, desc)


def parse_farm(payload):
    rows = [line.split(" ", 1) for line in payload.decode("utf-8").split("\n") if line]
    if not rows or any(len(row) != 2 or row[0] not in {"-1", "1"} or not row[1].strip() for row in rows):
        raise ValueError("Invalid original Farm Ads text/label records")
    return pd.DataFrame({"ad_text": [row[1] for row in rows]}), np.asarray([int(row[0]) for row in rows])


def farm(base):
    archive, src = source(base, "farm_ads_text")
    with archive:
        frame, y = parse_farm(archive.read("farm-ads"))
    if len(frame) != 4143:
        raise ValueError("Farm Ads source row count changed")
    groups = shared.feature_hash(frame)
    train, test, split = split_features(frame, groups, "Exact original supplied ad text; no outcomes")
    check_classes(y, train, test, [-1, 1])
    X, group_desc = exact_group_column(frame, groups, "text_group")
    meta = basic_meta("Farm ad owner acceptance from supplied text", "classification", "macro_f1", "accepted", "accepted", split)
    meta.update(class_labels=["-1", "1"], group_column="text_group")
    meta["transforms"] = ["Parse only first token as original target; preserve the remaining source text", "Do not supply globally vectorized farm-ads-vect or its vocabulary", "Add only a non-predictive exact-text group"]
    meta["limitations"] += ["Authors already stemmed text and removed stop words", "Source website identities are unavailable; exact-text groups do not prove site or near-duplicate independence"]
    desc = {"ad_text": ("feature", "text", "Original source text after author stemming/stop-word removal; creative tokens have ad- prefix and landing-page markup markers remain; fit vocabulary only on training text", "text"),
        "text_group": group_desc, "accepted": ("target", "category", "Original owner decision:1 accepted,-1 rejected", "class")}
    statement = ("Task type: binary classification. Predict `accepted` from text, original labels-1 and1. Primary metric: Macro-F1. "
        "ad_text includes source-preprocessed creative and landing-page words. Learn any vocabulary only on training rows. "
        "text_group is a non-predictive duplicate group; exclude it and keep each group within one validation partition.")
    return save(base, "farm_ads_text", X, y, train, test, meta, src, statement, desc, ("ad_text",))


def yeast(base):
    archive, src = source(base, "yeast_cluster")
    columns = ["protein_id", "mcg", "gvh", "alm", "mit", "erl", "pox", "vac", "nuc", "localization"]
    with archive:
        frame = pd.read_csv(io.BytesIO(archive.read("yeast.data")), sep=r"\s+", header=None, names=columns)
    if frame.shape != (1484, 10) or frame.isna().any().any():
        raise ValueError("Yeast source schema changed")
    y = frame.pop("localization").to_numpy(str)
    if set(y) != {"CYT", "NUC", "MIT", "ME3", "ME2", "ME1", "EXC", "VAC", "POX", "ERL"}:
        raise ValueError("Original source vocabulary changed")
    X = frame.drop(columns="protein_id")
    train, test, split = split_features(X)
    meta = basic_meta("Protein descriptor clustering without localization labels", "clustering", "silhouette", None, "cluster", split)
    meta.update(output_kind="cluster_labels", n_clusters=10, evaluation_transform="standardize_train", secondary_metrics=["adjusted_rand_index"],
        metric_contract={"primary": "Euclidean silhouette of all outer assignments in original training-standardized8-dimensional geometry", "required_fitted_clusters": 10,
            "label_range": list(range(10)), "auxiliary": "External ARI against sealed localization labels; never supplied for tuning", "undefined_if": "Fewer than2 or at least n_test predicted clusters"})
    meta["transforms"] = ["Keep original8 numeric descriptors", "Remove protein accession ID and every source localization label from both input tables"]
    meta["limitations"] += ["Geometric clusters need not match protein localization; auxiliary ARI cannot replace silhouette after outcomes", "Some source descriptors were constructed by biological prediction methods; no new descriptor is learned during preparation"]
    desc = {c: ("feature", "numeric", "Original numeric protein descriptor; no source class or accession ID supplied", "source units") for c in X}
    statement = ("Task type: unsupervised clustering. There is no target. Fit exactly10 clusters on training features only; "
        "assign each test row an integer0 through9. Primary metric: silhouette in Euclidean geometry after z-score standardization "
        "fitted only to the original training descriptors. Do not logarithmically transform the evaluation geometry. "
        "Cluster IDs are arbitrary. Original localization labels are unavailable and used only for an auxiliary external ARI.")
    # The explicit parser requires whitespace between integer and the noun.
    statement = statement.replace("exactly10", "exactly 10")
    return save(base, "yeast_cluster", X, y, train, test, meta, src, statement, desc)


def shill(base):
    archive, src = source(base, "shill_bidding_anomaly")
    with archive:
        frame = pd.read_csv(io.BytesIO(archive.read("Shill Bidding Dataset.csv")))
    expected = ["Record_ID", "Auction_ID", "Bidder_ID", "Bidder_Tendency", "Bidding_Ratio", "Successive_Outbidding",
        "Last_Bidding", "Auction_Bids", "Starting_Price_Average", "Early_Bidding", "Winning_Ratio", "Auction_Duration", "Class"]
    if frame.shape != (6321, 13) or list(frame.columns) != expected or frame.isna().any().any():
        raise ValueError("Shill Bidding source schema changed")
    X = frame.drop(columns=["Record_ID", "Auction_ID", "Bidder_ID", "Class"])
    groups = components(frame.Auction_ID.to_numpy(), shared.feature_hash(X))
    train, test, split = split_features(X, groups, "Transitive equality of original Auction_ID OR exact9-dimensional predictor values; bidder identity not grouped")
    split.update(auction_overlap=int(np.intersect1d(frame.Auction_ID.iloc[train], frame.Auction_ID.iloc[test]).size),
        bidder_overlap=int(np.intersect1d(frame.Bidder_ID.iloc[train], frame.Bidder_ID.iloc[test]).size),
        source_auctions=int(frame.Auction_ID.nunique()), source_bidders=int(frame.Bidder_ID.nunique()),
        auction_bidder_predictor_union_components=int(len(np.unique(components(frame.Auction_ID.to_numpy(), frame.Bidder_ID.to_numpy(), shared.feature_hash(X))))))
    if split["auction_overlap"]:
        raise ValueError("Outer auction leakage")
    y = frame.Class.to_numpy(dtype=int)
    check_classes(y, train, test, [0, 1])
    meta = basic_meta("Unsupervised unusual bidding detection on held-out auctions", "anomaly_detection", "roc_auc", None, "anomaly_score", split)
    meta.update(output_kind="anomaly_scores", positive_class=1, secondary_metrics=["average_precision"],
        metric_contract={"score_orientation": "Higher is more anomalous", "probability_required": False,
            "label_use": "Evaluator only after the all-attempts barrier", "reference_kind": "Clustering and semi-automatically assigned source labels"})
    meta["transforms"] = ["Keep original9 predictor measurements", "Remove all record,auction,bidder identifiers and Class from both task tables", "No balancing or source-contamination estimate supplied"]
    meta["limitations"] += ["Source class labels are clustering/semi-automatic proxies, not independently adjudicated fraud; score measures agreement with this reference",
        "Outer is auction-disjoint but permits bidder recurrence; auction-plus-bidder components connect the entire source", "Identifiers are preparation-only; label-free inner selection cannot claim auction-disjoint validation", "Supplied behavior measurements may describe completed auctions; not early fraud forecasting"]
    desc = {c: ("feature", "numeric", "Original source bidding behavior measurement, available for the supplied completed observation", "source units") for c in X}
    statement = ("Task type: unsupervised anomaly detection. Neither input contains a target; training may contain anomalies. "
        "Fit only training features and output finite anomaly_score values, higher meaning more unusual. Primary metric: ROC_AUC "
        "against evaluator-only source reference labels,1 anomaly. Scores need not be probabilities. No reference labels or prevalence "
        "are available for tuning. The external reference uses source clustering/semi-automatic annotations, not independently adjudicated fraud.")
    return save(base, "shill_bidding_anomaly", X, y, train, test, meta, src, statement, desc)


def parse_sushi_orders(payload, users, selected_ids):
    """Original B orders become relevance9..0; row order is item-ID order."""
    lines = payload.decode("ascii").splitlines()
    header = [int(v) for v in lines[0].split()]
    if header != [100, 1] or len(lines) != len(users) + 1:
        raise ValueError("Unexpected SUSHI B order header/row alignment")
    selected = set(map(int, selected_ids))
    rows = []
    for user, line in zip(users, lines[1:]):
        values = [int(v) for v in line.split()]
        if len(values) != 12 or values[:2] != [0, 10] or len(set(values[2:])) != 10 or not all(0 <= v < 100 for v in values[2:]):
            raise ValueError("SUSHI B requires10 distinct catalog items per query")
        if int(user) in selected:
            relevance = {item: 9 - rank for rank, item in enumerate(values[2:])}
            rows.extend({"source_user_id": int(user), "source_item_id": item, "relevance": relevance[item]} for item in sorted(relevance))
    frame = pd.DataFrame(rows)
    if len(frame) != 10 * len(selected) or frame.duplicated(["source_user_id", "source_item_id"]).any():
        raise ValueError("Selected SUSHI queries lost or repeated rows")
    return frame


def sushi(base):
    archive, src = source(base, "sushi_preferences_rank")
    user_columns = ["source_user_id", "gender", "age_band", "questionnaire_duration", "childhood_prefecture", "childhood_region", "childhood_east_west",
        "current_prefecture", "current_region", "current_east_west", "moved_prefecture"]
    item_columns = ["source_item_id", "item_name", "item_style", "item_major_group", "item_minor_group", "item_oiliness", "item_eating_frequency", "item_price", "item_shop_frequency"]
    with archive:
        users = pd.read_csv(io.BytesIO(archive.read("sushi3-2016/sushi3.udata")), sep="\t", header=None, names=user_columns)
        items = pd.read_csv(io.BytesIO(archive.read("sushi3-2016/sushi3.idata")), sep="\t", header=None, names=item_columns)
        if users.shape != (5000, 11) or items.shape != (100, 9) or not users.source_user_id.is_unique or not items.source_item_id.is_unique:
            raise ValueError("SUSHI source feature schema changed")
        # User selection uses only public respondent identifiers, not orders.
        selected_ids = sorted(users.source_user_id.astype(int), key=lambda uid: hashlib.sha256(f"{OUTER_SEED}:{uid}".encode()).hexdigest())[:USER_CAP]
        frame = parse_sushi_orders(archive.read("sushi3-2016/sushi3b.5000.10.order"), users.source_user_id.to_numpy(), selected_ids)
    users = users.drop(columns="questionnaire_duration")
    users = users[users.source_user_id.isin(selected_ids)].copy()
    # Profiles exclude query ID and post-response questionnaire duration.
    profiles = shared.feature_hash(users.drop(columns="source_user_id"))
    lookup = dict(zip(users.source_user_id.astype(int), profiles))
    frame = frame.merge(users, on="source_user_id", how="left", validate="many_to_one", sort=False).merge(items, on="source_item_id", how="left", validate="many_to_one", sort=False)
    frame = frame.sort_values(["source_user_id", "source_item_id"], kind="stable").reset_index(drop=True)
    query_ids = frame.source_user_id.to_numpy(int)
    group_values = frame.source_user_id.map(lookup).to_numpy(np.uint64)
    y = frame.pop("relevance").to_numpy(int)
    frame["item_catalog"] = "item_" + frame.source_item_id.astype(str)
    X = frame.drop(columns=["source_user_id", "source_item_id", "item_name"])
    category_columns = [c for c in user_columns if c not in {"source_user_id", "questionnaire_duration"}] + ["item_style", "item_major_group", "item_minor_group", "item_catalog"]
    for c in category_columns:
        X[c] = X[c].astype(str)
    train, test, split = split_features(X, group_values, "Complete respondents; exact observed demographic-profile duplicates kept together; original orders never used for grouping")
    if np.intersect1d(query_ids[train], query_ids[test]).size:
        raise ValueError("SUSHI query leakage")
    split.update(source_queries=5000, selected_queries=USER_CAP, query_overlap=0,
        train_queries=int(len(np.unique(query_ids[train]))), test_queries=int(len(np.unique(query_ids[test]))),
        selected_user_ids_sha256=index_hash(selected_ids), selection_rule="First1200 complete respondent IDs in ascending SHA256(20261026:user_id)",
        row_order="Source respondent ID, then catalog item ID, independent of preference position",
        rows_per_query=10)
    # The query key identifies each respondent, not demographic profile; users
    # sharing a profile were already kept together by the external grouping.
    X["query_id"] = [f"respondent_{uid:08d}" for uid in query_ids]
    meta = basic_meta("Sushi preference ranking for unseen respondents", "ranking", "ndcg_at_10", "relevance", "score", split)
    meta.update(output_kind="ranking_scores", group_column="query_id",
        metric_contract={"cutoff": 10, "gain": "2**relevance - 1", "discount": "1/log2(rank+1),rank starts at1", "aggregation": "Unweighted mean across test respondents", "score_ties": "Average DCG across tied permutations", "zero_ideal_dcg": "1.0", "singleton_query": "1.0"})
    meta["transforms"] = ["Select1200 complete respondents from5000 using IDs only", "Join original demographic and item-catalog descriptors; categorical codes retain categories",
        "Convert original B-list position to relevance9..0, with first item most preferred", "Sort input rows by respondent then catalog item, never preference order",
        "Remove questionnaire completion duration, raw respondent/item numeric IDs and redundant item name; retain non-predictive query_id and categorical item_catalog",
        "No popularity, preference aggregate or learned feature is computed during preparation"]
    meta["limitations"] += ["Cold-respondent ranking over supplied ten-item candidate sets, not full catalog retrieval", "Catalog items recur across respondents; source item attributes include author-supplied survey aggregates assumed available as fixed catalog information",
        "Internal ranking split holds query IDs, but cannot guarantee demographic-profile-disjointness beyond query IDs; outer split does hold identical profiles together", "Custom research-use license forbids redistribution; all raw/prepared data stay local"]
    desc = {c: ("feature", "category" if c in category_columns else "numeric", "Original observed source demographic or catalog descriptor, available for the supplied query/item", "source units") for c in X if c != "query_id"}
    desc.update(query_id=("query_group", "string", "Complete respondent query; never a predictor; keep whole query in one validation partition", "non-predictive query"),
        relevance=("target", "numeric", "Original strict preference order encoded9 most preferred through0 least preferred among the supplied ten candidates", "relevance"))
    statement = ("Task type: learning to rank. Group column: `query_id`, one respondent query with ten supplied candidate items. "
        "Training target: `relevance`, integer9 most preferred to0 least preferred. Exclude query_id and row_id from predictors "
        "and keep complete queries together for inner validation. item_catalog is an available categorical item descriptor; items may recur across respondents. "
        "Output finite scores, higher ranking first. Primary metric: NDCG@10, exponential gains2**relevance-1, logarithmic discounts, "
        "unweighted query mean and averaged ties. This is ranking supplied candidates for unseen respondents, not catalog retrieval.")
    return save(base, "sushi_preferences_rank", X, y, train, test, meta, src, statement, desc)


def read_first_power_sheet(payload):
    """Read cached scalar values from sheet1 only; no Excel dependency/code."""
    ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(io.BytesIO(payload)) as workbook:
        strings = []
        if "xl/sharedStrings.xml" in workbook.namelist():
            strings = ["".join(node.itertext()) for node in ET.fromstring(workbook.read("xl/sharedStrings.xml"))]
        xml = ET.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
        rows = []
        for row in xml.findall("x:sheetData/x:row", ns):
            values = {}
            for cell in row.findall("x:c", ns):
                key = re.sub(r"\d", "", cell.attrib["r"])
                if key not in "ABCDE":
                    continue
                if cell.find("x:f", ns) is not None:
                    raise ValueError("Unexpected workbook formula in source input")
                value = cell.find("x:v", ns)
                if cell.attrib.get("t") == "inlineStr":
                    value = cell.find("x:is", ns)
                    values[key] = "".join(value.itertext()) if value is not None else None
                elif value is not None and value.text is not None:
                    values[key] = strings[int(value.text)] if cell.attrib.get("t") == "s" else float(value.text)
            if values:
                rows.append([values.get(key) for key in "ABCDE"])
    if not rows or rows[0] != ["AT", "V", "AP", "RH", "PE"]:
        raise ValueError("Unexpected power-plant first worksheet header")
    return pd.DataFrame(rows[1:], columns=rows[0])


def power(base):
    archive, src = source(base, "power_plant")
    with archive:
        frame = read_first_power_sheet(archive.read("CCPP/Folds5x2_pp.xlsx"))
    if frame.shape != (9568, 5) or frame.isna().any().any():
        raise ValueError("Power-plant source schema changed")
    y = frame.pop("PE").to_numpy(float)
    groups = shared.feature_hash(frame)
    train, test, split = split_features(frame, groups)
    split.update(workbook_sheets_read=1, source_reshufflings_concatenated=False)
    X, group_desc = exact_group_column(frame, groups)
    meta = basic_meta("Electrical power from ambient operating conditions", "regression", "rmse", "PE", "PE", split)
    meta.update(group_column="validation_group")
    meta["transforms"] = ["Read only sheet1 of the original five-reshuffling workbook", "Keep four original predictors and unmodified net power output", "Add only non-predictive exact-feature groups"]
    meta["limitations"] += ["Full-load observations from one plant; no chronology/operating-episode identifiers supplied", "Random feature-group holdout is not temporal, new-plant or low-load transfer"]
    desc = {"validation_group": group_desc, "PE": ("target", "numeric", "Net hourly electrical power output at full load", "MW"),
        "AT": ("feature", "numeric", "Hourly mean ambient temperature", "C"),
        "V": ("feature", "numeric", "Hourly mean exhaust vacuum", "cmHg"),
        "AP": ("feature", "numeric", "Hourly mean ambient pressure", "mbar"),
        "RH": ("feature", "numeric", "Hourly mean relative humidity", "%")}
    statement = ("Task type: regression. Predict original `PE` net electrical power output in MW from supplied ambient operating conditions. "
        "Primary metric: RMSE in original MW. validation_group is a non-predictive exact-feature group; exclude it from predictors "
        "and keep complete groups within one validation partition. No observation chronology is supplied. Return finite original-scale predictions.")
    return save(base, "power_plant", X, y, train, test, meta, src, statement, desc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT / ".local_setup/v20_holdout")
    parser.add_argument("--manifest", type=Path, default=ROOT / "experiments/v20_holdout/data_manifest.json")
    args = parser.parse_args()
    base = args.output_root.resolve()
    novelty_path = ROOT / "experiments/v20_holdout/novelty_audit.json"
    selection_path = ROOT / "experiments/v20_holdout/source_selection.md"
    if args.manifest.exists() or (base / "cases").exists() or (base / "preparation_started.json").exists():
        raise FileExistsError("Preparation attempt already exists; do not overwrite or retry silently")
    if shared.sha(shared.__file__) != HELPER_SHA or shared.sha(ROOT / "scripts/prepare_v18_holdout.py") != COMPONENT_SHA:
        raise ValueError("Pinned immutable helper changed")
    novelty = json.loads(novelty_path.read_text())
    if set(NAMES) & set(novelty["historical_case_ids"]) or novelty["candidate_id_overlap"] or set(novelty["candidate_case_uci_ids"]) != set(NAMES):
        raise ValueError("Novelty/source selection audit failed")
    base.mkdir(parents=True, exist_ok=True)
    with (base / "preparation_started.json").open("x") as f:
        json.dump({"started_utc": datetime.now(timezone.utc).isoformat(), "script_sha256": shared.sha(__file__), "source_selection_sha256": shared.sha(selection_path)}, f, indent=2)
    shared.DATE = "2026-10-22"
    records = []
    try:
        for name, function in zip(NAMES, (iranian, parkinsons, farm, yeast, shill, sushi, power)):
            record = function(base)
            records.append(record)
            print(json.dumps({"case": name, "train_rows": record["metadata"]["train_rows"], "test_rows": record["metadata"]["test_rows"], "n_features": record["metadata"]["n_features"]}), flush=True)
    except Exception as exc:
        with (base / "preparation_failure.json").open("x") as f:
            json.dump({"error_type": type(exc).__name__, "message": str(exc), "completed_cases": [r["metadata"]["name"] for r in records], "no_model_or_score_computed": True}, f, indent=2)
        raise
    manifest = {"version": "v20_seven_new_real_sources_v1", "prepared_utc": datetime.now(timezone.utc).isoformat(),
        "seed": OUTER_SEED, "planned_engine_seeds": list(ENGINE_SEEDS), "engine_seeds_resplit_outer": False,
        "selection_document_sha256": shared.sha(selection_path), "novelty_audit_sha256": shared.sha(novelty_path),
        "preparation_script_sha256": shared.sha(__file__), "generic_helper_sha256": HELPER_SHA, "component_helper_sha256": COMPONENT_SHA,
        "excluded_prior_cases": novelty["historical_case_ids"], "cases": records,
        "models_run_during_preparation": False, "scores_computed_during_preparation": False,
        "selection_based_on_agent_performance": False, "outer_labels_in_model_inputs": False,
        "evaluator_arrays_reopened": False, "execution_protocol_frozen": False,
        "isolation": "Only case task.md and data/ enter agent task copies; metadata, raw archives and evaluator labels stay outside",
        "redistribution": "Track only code, source references, aggregate metadata and hashes; all raw/derived tables remain local and ignored, including restricted SUSHI data"}
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest.open("x") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    with (base / "sealed.json").open("x") as f:
        json.dump({"manifest": str(args.manifest.resolve()), "manifest_sha256": shared.sha(args.manifest),
            "prepared_utc": manifest["prepared_utc"], "outer_policy": "No evaluator reads before all32 preregistered attempts have completed and frozen", "execution_frozen": False}, f, indent=2)
    print(json.dumps({"manifest": str(args.manifest), "sha256": shared.sha(args.manifest), "prepared_cases": len(records), "models_or_scores_computed": False}), flush=True)


if __name__ == "__main__":
    main()
