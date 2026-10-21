#!/usr/bin/env python3
"""Prepare four preregistered new cases without fitting or inspecting scores.

Only source schema, predictor duplicates and fixed split contracts are inspected.
Raw data and evaluator arrays are local, ignored research artifacts.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd

import prepare_v13_holdout as shared

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261024
DATE = "2026-10-21"
HELPER_SHA256 = "f8c20337d7996b8af78f7b21715acdcf0182a521f42c3b8eece2e24a45ce5e76"
EXCLUDED = shared.EXCLUDED | set(shared.CASE_NAMES) | {"youtube_spam"}
NAMES = ["mq2008_rank", "cardio_anomaly", "wine_red", "druglib_text"]
RANK_COMMIT = "43f80d8dcf521252a30f9d2ee95069fadf83defc"
RANK_SHA = {
    "train": "9b98c14e9536f2a18c59670714c99defc63e74359c56cba219a61db248f27123",
    "vali": "a239850bc6fe960ad08c2b7b0d99db90fe976dd93a15358e98036591b4e7a2ac",
    "test": "c68c52feb1ecae7f17b64c8e2fda2098302681bbd4ea5fad8c73a1d32a1cf2b2",
}
RANK_PAGE = "https://www.microsoft.com/en-us/research/project/letor-learning-rank-information-retrieval/letor-4-0/"


def save(base, name, x, y, train, test, metadata, source, statement, texts=()):
    record = shared.save(base, name, x, y, train, test, metadata, source, statement, text_columns=texts)
    metadata["preparation_script_sha256"] = shared.sha(__file__)
    metadata["generic_helper_script_sha256"] = HELPER_SHA256
    Path(record["case_directory"], "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    return record


def ranking(base):
    frames, labels, files = [], [], []
    for part, expected_count in [("train", 9630), ("vali", 2707), ("test", 2874)]:
        url = f"https://raw.githubusercontent.com/guankaisi/learning-to-rank/{RANK_COMMIT}/MQ2008/Fold1/{part}.txt"
        path = shared.fetch(url, base / "raw" / f"mq2008_{part}.txt", RANK_SHA[part])
        rows, target = [], []
        for line in path.read_text().splitlines():
            fields = line.split("#", 1)[0].split()
            assert len(fields) == 48 and fields[1].startswith("qid:")
            values = {int(f.split(":")[0]): float(f.split(":")[1]) for f in fields[2:]}
            assert set(values) == set(range(1, 47))
            rows.append([fields[1].split(":")[1]] + [values[i] for i in range(1, 47)])
            target.append(int(fields[0]))
        assert len(rows) == expected_count
        frames.append(pd.DataFrame(rows, columns=["query_id"] + [f"feature_{i:02d}" for i in range(1, 47)]))
        labels.extend(target)
        files.append({"url": url, "path": str(path.resolve()), "sha256": shared.sha(path), "bytes": path.stat().st_size})
    x = pd.concat(frames, ignore_index=True)
    n = len(frames[0]) + len(frames[1])
    train, test = np.arange(n), np.arange(n, len(x))
    assert not set(x.iloc[train].query_id) & set(x.iloc[test].query_id)
    feature_hash = shared.feature_hash(x.drop(columns="query_id"))
    overlap = int(np.intersect1d(feature_hash[train], feature_hash[test]).size)
    split = {"kind": "official_fold1_query_holdout", "labels_used_for_split": False, "seed_retries": 0,
             "training_partition": "Fold1 train.txt plus vali.txt", "test_partition": "Fold1 test.txt",
             "split_group_overlap": 0, "train_queries": x.iloc[train].query_id.nunique(),
             "test_queries": x.iloc[test].query_id.nunique(), "exact_numeric_vector_overlap": overlap,
             "group_definition": "Original query identifier; repeated feature vectors from different queries are distinct query-document observations"}
    source = {"provider": "LETOR4 Microsoft Research, pinned third-party GitHub mirror", "source_urls": [RANK_PAGE],
              "source_files": files, "source_sha256": {Path(f["path"]).name: f["sha256"] for f in files},
              "mirror_commit": RANK_COMMIT, "byte_equivalence_to_original_verified": False,
              "license": {"name": "LETOR dataset online agreement; no data redistribution", "evidence_url": RANK_PAGE,
                          "agreement_url": "https://research.microsoft.com/en-us/um/beijing/projects/letor/LETOR-agreement.txt",
                          "note": "Official agreement URL redirects to Research home as accessed; mirror code license is not asserted to license data"}}
    meta = {"title": "Web search result ranking for held-out queries", "task_type": "ranking", "metric": "ndcg_at_10",
            "target": "relevance", "group_column": "query_id", "output_column": "score", "output_kind": "ranking_scores",
            "split": split, "transforms": ["Use original 46 QueryLevelNorm features and relevance labels",
                "Combine official Fold1 train and validation; preserve all official test queries",
                "Drop document comments and document identifiers; no hand-engineered predictors"],
            "limitations": ["One official fold only, not a five-fold LETOR reproduction",
                "Agent and reference generate their own training-only query split after original train and validation are combined",
                "Source query-normalized predictors use the supplied candidate set; this is not a raw-document retrieval task",
                "Public benchmark may have appeared in LLM pretraining; original official archive byte equivalence is not verified"]}
    statement = ("Task type: learning to rank. Target: `relevance`, original integer relevance levels. "
                 "Group: `query_id`; keep complete queries together in validation and exclude this identifier from predictors. "
                 "The original 46 features are already query-normalized. Output finite scores, higher first within each query. "
                 "Primary metric: NDCG@10 with gains 2**relevance-1, log2(rank+1) discounts, unweighted mean over queries, "
                 "averaged tie permutations, and NDCG=1 for zero-ideal-gain or singleton queries.")
    return save(base, "mq2008_rank", x, np.asarray(labels), train, test, meta, source, statement)


def anomaly(base):
    url = f"https://raw.githubusercontent.com/Minqi824/ADBench/{shared.AD_COMMIT}/adbench/datasets/Classical/6_cardio.npz"
    path = shared.fetch(url, base / "raw/cardio.npz", "bc5009bde6930b4d298b594f31b34485a9a17210cff0e8fb00a8c3068b885a2d")
    with np.load(path, allow_pickle=False) as archive:
        values, labels = archive["X"], archive["y"]
    assert values.shape == (1831, 21) and labels.shape == (1831,)
    x = pd.DataFrame(values, columns=[f"measurement_{i:02d}" for i in range(1, 22)])
    train, test, split = shared.split_groups(x)
    source = shared.source_record(path, url,
        ["https://github.com/Minqi824/ADBench", "https://arxiv.org/abs/2206.09426", "https://odds.cs.stonybrook.edu/cardio-dataset/"],
        {"name": "ADBench code BSD-2-Clause; upstream data separate; no data redistribution",
         "evidence_url": "https://github.com/Minqi824/ADBench/blob/main/LICENSE"},
        provider="ADBench/ODDS Cardio", mirror_commit=shared.AD_COMMIT)
    meta = {"title": "Unsupervised anomaly detection in cardiotocography measurements", "task_type": "anomaly_detection",
            "metric": "roc_auc", "target": None, "output_column": "anomaly_score", "output_kind": "anomaly_scores",
            "positive_class": 1, "secondary_metrics": ["average_precision"], "split": split,
            "transforms": ["Keep all original observations and 21 numeric features without target-derived resampling",
                "Group identical predictor vectors across the split", "Remove all labels from both input tables"],
            "limitations": ["Historical benchmark labels are evaluator-only; no label-based model selection is possible",
                "Patient identifiers and chronology are unavailable; no claim of prospective clinical validity",
                "Training contamination is retained and not disclosed as a tuning target",
                "Public data may have appeared in LLM pretraining"]}
    statement = ("Task type: unsupervised anomaly detection. There is no target column in either input table. "
                 "Training may contain anomalies; fit all statistics using supplied training features only. "
                 "Output finite `anomaly_score` values, with larger values meaning more anomalous. "
                 "ROC_AUC is computed only by the evaluator against hidden labels where 1 means anomaly. "
                 "No labels or known contamination rate are available to estimate or optimize AUC during development.")
    return save(base, "cardio_anomaly", x, labels, train, test, meta, source, statement)


def wine(base):
    page = "https://archive.ics.uci.edu/dataset/186/wine+quality"
    url = "https://archive.ics.uci.edu/static/public/186/wine+quality.zip"
    path = shared.fetch(url, base / "raw/wine.zip", "3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4")
    with zipfile.ZipFile(path) as archive:
        frame = pd.read_csv(io.BytesIO(archive.read("winequality-red.csv")), sep=";")
    assert frame.shape == (1599, 12)
    labels = frame.pop("quality").to_numpy(float)
    frame.columns = [c.replace(" ", "_") for c in frame]
    train, test, split = shared.split_groups(frame)
    source = shared.source_record(path, url, [page, "https://doi.org/10.24432/C56S3T"],
        {"name": "CC BY 4.0", "evidence_url": page}, provider="UCI Machine Learning Repository", doi="10.24432/C56S3T")
    meta = {"title": "Wine sensory-quality regression from physicochemical measurements", "task_type": "regression",
            "metric": "rmse", "target": "quality", "output_column": "quality", "output_kind": "values", "split": split,
            "transforms": ["Use red-wine source only, as preregistered before any model fit",
                "Preserve all original 11 numeric predictors and original ordinal quality as a regression target",
                "Group exact predictor duplicates across the fixed split; normalize column spaces only"],
            "limitations": ["Small historical sample; one fixed holdout is not a significance claim",
                "Ordinal labels are evaluated with preregistered RMSE, not Kaggle quadratic weighted kappa",
                "No winery, batch or chronology identifiers are available", "Public data may have appeared in LLM pretraining"]}
    return save(base, "wine_red", frame, labels, train, test, meta, source,
        "Task type: regression. Predict original sensory `quality` from the numeric physicochemical predictors. Primary metric: RMSE. Output finite predictions on the original quality scale.")


def druglib(base):
    page = "https://archive.ics.uci.edu/dataset/461/drug+review+dataset+druglib+com"
    url = "https://archive.ics.uci.edu/static/public/461/drug+review+dataset+druglib+com.zip"
    path = shared.fetch(url, base / "raw/druglib.zip", "3500936fb8473414b731c89d8c4395ab2dd65e2a99e9d79ee998328408a7ddcc")
    with zipfile.ZipFile(path) as archive:
        train, test = [pd.read_csv(io.BytesIO(archive.read(name)), sep="\t", keep_default_na=False)
                       for name in ("drugLibTrain_raw.tsv", "drugLibTest_raw.tsv")]
    assert len(train) == 3107 and len(test) == 1036
    texts = ["benefitsReview", "sideEffectsReview", "commentsReview"]
    features = ["urlDrugName", "condition"] + texts
    # This equivalence is used only for duplicate grouping, never as a predictor.
    def text_groups(frame):
        clean = frame[texts].apply(lambda column: column.map(lambda text: re.sub(r"\s+", " ", str(text)).strip().casefold()))
        return shared.feature_hash(clean)
    groups_a, groups_b = text_groups(train), text_groups(test)
    keep = ~np.isin(groups_a, groups_b)
    removed = int((~keep).sum())
    train = train.loc[keep].copy()
    combined = pd.concat([train, test], ignore_index=True)
    x = combined[features].copy()
    labels = (pd.to_numeric(combined.rating).to_numpy() >= 7).astype(int)
    n = len(train)
    a, b = np.arange(n), np.arange(n, len(combined))
    assert not np.intersect1d(text_groups(train), text_groups(test)).size
    split = {"kind": "official_holdout_with_training_text_deduplication", "labels_used_for_split": False,
             "seed_retries": 0, "original_train_rows": 3107, "original_test_rows": 1036,
             "removed_training_text_duplicates_of_test": removed, "exact_normalized_text_group_overlap": 0,
             "group_definition": "Tuple of all three whitespace-normalized casefolded review fields",
             "test_partition": "All original drugLibTest_raw.tsv rows, original order"}
    source = shared.source_record(path, url, [page, "https://doi.org/10.24432/C55G6J"],
        {"name": "UCI CC BY 4.0 displayed; historical research-only/no-redistribution notes also retained",
         "evidence_url": page, "usage": "Local research only; raw or derived dataset not redistributed"},
        provider="UCI Machine Learning Repository", doi="10.24432/C55G6J")
    meta = {"title": "Patient-review satisfaction classification with mixed text and categories", "task_type": "classification",
            "metric": "roc_auc", "target": "high_satisfaction", "output_column": "high_satisfaction",
            "output_kind": "positive_class_probability", "positive_class": 1, "class_labels": ["0", "1"], "split": split,
            "transforms": ["Target is preregistered rating >= 7; retain every test review regardless of rating",
                "Predictors are the original three review fields, drug name and condition",
                "Drop rating, effectiveness and sideEffects categorical ratings, and review ID from predictors",
                "Remove only training reviews with exactly matching normalized three-field text tuples in official test",
                "No sentiment dictionaries, keywords, lengths, targets or other hand-engineered predictors"],
            "limitations": ["Binary threshold differs from original rating regression and some published sentiment conventions",
                "Duplicate grouping is exact normalized text, not paraphrase or patient grouping",
                "Drug identities may recur across partitions; this does not test unseen-drug transfer",
                "Historical self-reported satisfaction is not a treatment-effect or clinical recommendation target",
                "Public data may have appeared in LLM pretraining"]}
    statement = ("Task type: binary classification. Predict `high_satisfaction`: 1 if the reviewer's original overall rating is at least 7/10, otherwise 0. "
                 "Predictors are raw benefitsReview, sideEffectsReview and commentsReview text, plus urlDrugName and condition categories. "
                 "Primary metric: ROC_AUC. Output the probability of class 1. Fit vocabularies and any transformations using training rows only.")
    return save(base, "druglib_text", x, labels, a, b, meta, source, statement, texts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT / ".local_setup/v15_holdout")
    parser.add_argument("--manifest", type=Path, default=ROOT / "experiments/v15_holdout/data_manifest.json")
    args = parser.parse_args()
    if shared.sha(shared.__file__) != HELPER_SHA256:
        raise ValueError("Frozen generic preparation helpers changed")
    assert not set(NAMES) & EXCLUDED
    if args.manifest.exists() or any((args.output_root / "cases" / name).exists() for name in NAMES):
        raise FileExistsError("Refusing to overwrite any prepared case or manifest")
    shared.SEED, shared.DATE = SEED, DATE
    records = [fn(args.output_root.resolve()) for fn in [ranking, anomaly, wine, druglib]]
    manifest = {"version": "v15_four_new_holdouts_v1", "prepared_date": DATE, "seed": SEED,
                "source_code_sha256": shared.sha(__file__), "generic_helper_sha256": HELPER_SHA256,
                "excluded_prior_cases": sorted(EXCLUDED), "cases": records,
                "models_run_during_preparation": False, "selection_based_on_agent_performance": False,
                "outer_labels_in_model_inputs": False, "protocol_changes_after_outer_scores_allowed": False,
                "isolation": "Only task.md and data/ supplied to agent; evaluator labels are separate",
                "redistribution": "Only preparation code and metadata are committed; data remain local and ignored",
                "comparability": "Same local split across agents and references, never compare published leaderboard numbers"}
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"manifest": str(args.manifest.resolve()), "sha256": shared.sha(args.manifest),
        "cases": [{"name": r["metadata"]["name"], "train": r["metadata"]["train_rows"], "test": r["metadata"]["test_rows"],
                   "metric": r["metadata"]["metric"]} for r in records]}, indent=2))


if __name__ == "__main__":
    main()
