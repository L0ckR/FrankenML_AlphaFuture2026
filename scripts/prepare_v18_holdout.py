#!/usr/bin/env python3
"""Freeze four new real-source tasks without fitting models or computing scores.

Selection and resource caps were declared in source_selection.md before download.
Only original supplied predictors are exposed; group keys are never predictors.
Raw sources and evaluator-only labels remain under ignored .local_setup/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd

import prepare_v13_holdout as shared

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261025
DATE = "2026-10-21"
HELPER_SHA = "f8c20337d7996b8af78f7b21715acdcf0182a521f42c3b8eece2e24a45ce5e76"
EXCLUDED = shared.EXCLUDED | set(shared.CASE_NAMES) | {
    "youtube_spam", "mq2008_rank", "cardio_anomaly", "wine_red", "druglib_text",
    "synthetic_panel", "steel_faults", "original_regression", "original_classification_shift",
}
NAMES = ["superconductivity", "online_shoppers", "news_title_text", "pendigits_cluster"]
SOURCES = {
    "superconductivity": (464, "superconductivty+data", "87f4490d73390ff94ee01dbf0d7d32abc80b22f2c803d471765cfc46a9f6371e", "10.24432/C53P47"),
    "online_shoppers": (468, "online+shoppers+purchasing+intention+dataset", "2972e6184d3ad7beaaa831d9fc2b059dc3ee29df69d1ec593c466a5cd8485d14", "10.24432/C5F88Q"),
    "news_title_text": (359, "news+aggregator", "1f5f08691f0ce576cb0b5cfdbcb8c55e0ec14dda8f3e07933da72c500338845a", "10.24432/C5F61C"),
    "pendigits_cluster": (81, "pen+based+recognition+of+handwritten+digits", "1e02bea023613c2b11c9492f6f34caf975420455934f3527d270cee9a1f03b64", "10.24432/C5MG6K"),
}


def source(base, name):
    number, slug, expected, doi = SOURCES[name]
    page = f"https://archive.ics.uci.edu/dataset/{number}/{slug}"
    url = f"https://archive.ics.uci.edu/static/public/{number}/{slug}.zip"
    path = shared.fetch(url, base / "raw" / f"{name}.zip", expected)
    record = shared.source_record(path, url, [page, f"https://doi.org/{doi}"],
        {"name": "CC BY 4.0", "evidence_url": page, "url": "https://creativecommons.org/licenses/by/4.0/"},
        provider="UCI Machine Learning Repository", doi=doi, is_synthetic=False)
    return zipfile.ZipFile(path), record


def components(*keys):
    """Transitive union of supplied identifier/feature equalities, without labels."""
    n = len(keys[0])
    assert all(len(key) == n for key in keys)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return int(i)

    for key in keys:
        first = {}
        for i, value in enumerate(key):
            if value not in first:
                first[value] = i
            else:
                a, b = find(i), find(first[value])
                parent[max(a, b)] = min(a, b)
    return np.asarray([find(i) for i in range(n)])


def save(base, name, x, y, train, test, meta, src, statement, texts=(), descriptions=None):
    assert name not in EXCLUDED
    record = shared.save(base, name, x, y, train, test, meta, src, statement, text_columns=texts)
    case = Path(record["case_directory"])
    dictionary = case / "data/data_dictionary.csv"
    frame = pd.read_csv(dictionary, keep_default_na=False)
    if meta.get("group_column"):
        mask = frame.feature.eq(meta["group_column"])
        frame.loc[mask, ["role", "dtype", "description"]] = [
            "group", "string", "Complete duplicate/entity component for validation grouping; never a predictor"]
    for column, (dtype, description) in (descriptions or {}).items():
        frame.loc[frame.feature.eq(column), ["dtype", "description"]] = [dtype, description]
    frame.to_csv(dictionary, index=False)
    meta.update(preparation_script_sha256=shared.sha(__file__), generic_helper_sha256=HELPER_SHA,
                case_sha256={str(p.relative_to(case)): shared.sha(p) for p in sorted((case / "data").glob("*.csv"))})
    (case / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    return record


def superconductivity(base):
    archive, src = source(base, "superconductivity")
    frame = pd.read_csv(io.BytesIO(archive.read("train.csv")))
    materials = pd.read_csv(io.BytesIO(archive.read("unique_m.csv")))
    assert frame.shape == (21263, 82) and materials.shape == (21263, 88)
    y = frame.pop("critical_temp").to_numpy(float)
    assert np.array_equal(y, materials.critical_temp.to_numpy(float))
    formula = materials.material.astype(str).to_numpy()
    groups = components(shared.feature_hash(frame), formula)
    train, test, split = shared.split_groups(frame, groups,
        "Connected components joining equal original material formulas OR exact 81 predictor vectors; labels excluded")
    assert not np.intersect1d(formula[train], formula[test]).size
    frame["material_group"] = [f"material_{i:06d}" for i in groups]
    meta = {"title": "Superconducting critical-temperature regression", "task_type": "regression", "metric": "rmse",
            "target": "critical_temp", "output_column": "critical_temp", "output_kind": "values",
            "group_column": "material_group", "split": split,
            "transforms": ["Keep all original 81 numeric predictors and the original critical temperature",
                "Use unique_m.csv material formula only to build split groups; exclude its elemental columns and target from predictors",
                "Expose a non-predictive connected-component group key for group-aware inner validation"],
            "limitations": ["Material formulas can describe multiple measurements; grouped holdout is stricter than a random row split",
                "Exact formula/vector grouping does not identify all related composition families or near duplicates",
                "Original supplied features are author-extracted material descriptors; no new descriptors are engineered here",
                "Historical public data may have appeared in LLM pretraining; published random-split scores are not comparable"]}
    return save(base, "superconductivity", frame, y, train, test, meta, src,
        "Task type: regression. Predict original critical_temp (critical temperature in kelvin) from the 81 supplied numeric material descriptors. "
        "Primary metric: RMSE on the original scale. material_group is a non-predictive material/duplicate group: "
        "keep complete groups together in validation and exclude this column from all model features. Return finite original-scale values.")


def shoppers(base):
    archive, src = source(base, "online_shoppers")
    frame = pd.read_csv(io.BytesIO(archive.read("online_shoppers_intention.csv")))
    assert frame.shape == (12330, 18) and frame.Revenue.dtype == bool
    y = frame.pop("Revenue").astype(int).to_numpy()
    train, test, split = shared.split_groups(frame)
    meta = {"title": "Online-session purchasing intention", "task_type": "classification", "metric": "roc_auc",
            "target": "Revenue", "output_column": "Revenue", "output_kind": "positive_class_probability",
            "positive_class": 1, "class_labels": ["0", "1"], "split": split,
            "transforms": ["Keep all 17 original predictors", "Represent original Revenue=False/True as 0/1 without relabeling",
                "Keep exact predictor duplicate groups within one partition; no balancing or sampling by label"],
            "limitations": ["One historical site's sessions; no cross-site or prospective deployment claim",
                "Only month is supplied, not complete chronology; this is a fixed group-random diagnostic",
                "Retain author-supplied PageValues and analytics metrics; their availability at a different deployment cutoff is not established",
                "Public data may have appeared in LLM pretraining"]}
    descriptions = {column: ("category", "Original session category/code; categorical rather than an ordered numeric measurement")
                    for column in ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType", "Weekend"]}
    return save(base, "online_shoppers", frame, y, train, test, meta, src,
        "Task type: binary classification. Predict Revenue=1 for a session that ends with a purchase, otherwise 0. "
        "Primary metric: ROC_AUC. Output the probability of class 1. Use only the supplied original session predictors; "
        "learn all transformations from training rows. Keep exact predictor duplicates together when validating.", descriptions=descriptions)


def news(base):
    archive, src = source(base, "news_title_text")
    src["license"]["archive_readme_note"] = (
        "The original readme labels the reference corpus public domain and notes source-content restrictions. "
        "It describes URLs rather than full articles; the supplied TITLE field is retained here. "
        "The current UCI landing page displays CC BY 4.0. No raw or derived data are redistributed.")
    src["archive_readme_sha256"] = hashlib.sha256(archive.read("readme.txt")).hexdigest()
    names = ["ID", "TITLE", "URL", "PUBLISHER", "CATEGORY", "STORY", "HOSTNAME", "TIMESTAMP"]
    frame = pd.read_csv(io.BytesIO(archive.read("newsCorpora.csv")), sep="\t", header=None, names=names,
                        quoting=csv.QUOTE_NONE, keep_default_na=False)
    assert frame.shape == (422937, 8)
    normalized = frame.TITLE.map(lambda text: re.sub(r"\s+", " ", str(text)).strip().casefold())
    groups = components(frame.STORY.to_numpy(), normalized.to_numpy())
    unique = np.unique(groups)
    chosen = np.random.default_rng(SEED).permutation(unique)[:400]
    keep = np.flatnonzero(np.isin(groups, chosen))
    # Labels first enter the prepared case after the predictor-only subset is fixed.
    subset = frame.iloc[keep].reset_index(drop=True)
    x = subset[["TITLE", "PUBLISHER", "HOSTNAME"]].copy()
    group_values = groups[keep]
    train, test, split = shared.split_groups(x, group_values,
        "Connected components of equal original STORY IDs OR whitespace-normalized/casefolded TITLE strings")
    assert not set(subset.iloc[train].STORY) & set(subset.iloc[test].STORY)
    assert not set(normalized.iloc[keep[train]]) & set(normalized.iloc[keep[test]])
    x["story_group"] = [f"story_{i:06d}" for i in group_values]
    y = subset.CATEGORY.to_numpy(str)
    assert set(y) == {"b", "e", "m", "t"}
    meta = {"title": "News topic from raw title and publisher context", "task_type": "classification", "metric": "macro_f1",
            "target": "CATEGORY", "output_column": "CATEGORY", "output_kind": "labels", "class_labels": ["b", "e", "m", "t"],
            "group_column": "story_group", "split": split,
            "subsample": {"kind": "fixed_400_story_duplicate_components", "seed": SEED, "source_rows": len(frame),
                "source_unique_groups": len(unique), "selected_groups": len(chosen), "selected_rows": len(keep), "labels_used": False,
                "source_indices_sha256": hashlib.sha256(keep.astype("<i8").tobytes()).hexdigest()},
            "transforms": ["Preserve original TITLE text, PUBLISHER and HOSTNAME without feature engineering",
                "Normalize title whitespace/case only for duplicate grouping, never as a provided model feature",
                "Select 400 connected components with one fixed seeded permutation; retain every row in those components",
                "Drop ID, URL, TIMESTAMP and raw STORY from predictors; expose only a non-predictive story_group key",
                "Preserve original category labels b,e,m,t and source class proportions"],
            "limitations": ["Fixed resource-bounded subset; not the complete 422937-row published benchmark",
                "Publisher identities can recur across the split; this tests new stories, not new publishers",
                "Exact normalized-title equality does not remove every paraphrase; same source story IDs are grouped",
                "Historical public news may have appeared in LLM pretraining; source-derived category labels are not new human annotations"]}
    descriptions = {"TITLE": ("text", "Original unmodified news headline; fit vocabulary using training rows only"),
                    "PUBLISHER": ("category", "Original publisher name; may be missing and may recur across stories"),
                    "HOSTNAME": ("category", "Original source website hostname; may recur across stories")}
    return save(base, "news_title_text", x, y, train, test, meta, src,
        "Task type: multiclass classification. Predict original CATEGORY: b=business, e=entertainment, m=health, t=science and technology. "
        "Inputs include raw TITLE text and PUBLISHER/HOSTNAME categories. Primary metric: Macro-F1 across the four original classes. "
        "Return exactly one class code per row. story_group is a non-predictive story/duplicate component: keep it together in validation "
        "and exclude the key from predictors. Fit vocabularies and every transformation on training rows only.", ("TITLE",), descriptions)


def pendigits(base):
    archive, src = source(base, "pendigits_cluster")
    columns = [f"{axis}_{i}" for i in range(1, 9) for axis in ["x", "y"]] + ["digit"]
    frames = [pd.read_csv(io.BytesIO(archive.read(name)), header=None, names=columns)
              for name in ["pendigits.tra", "pendigits.tes"]]
    assert frames[0].shape == (7494, 17) and frames[1].shape == (3498, 17)
    hashes = [shared.feature_hash(frame.drop(columns="digit")) for frame in frames]
    keep = ~np.isin(hashes[0], hashes[1])
    removed = int((~keep).sum())
    frame = pd.concat([frames[0].loc[keep], frames[1]], ignore_index=True)
    y = frame.pop("digit").to_numpy(int)
    n = int(keep.sum())
    train, test = np.arange(n), np.arange(n, len(frame))
    assert not np.intersect1d(shared.feature_hash(frame.iloc[train]), shared.feature_hash(frame.iloc[test])).size
    meta = {"title": "Unsupervised clustering of pen trajectories", "task_type": "clustering", "metric": "adjusted_rand",
            "target": None, "output_column": "cluster", "output_kind": "cluster_labels", "n_clusters": 10,
            "split": {"kind": "official_writer_independent_holdout_with_training_deduplication", "labels_used_for_split": False,
                "seed_retries": 0, "original_train_rows": 7494, "original_test_rows": 3498,
                "removed_training_predictor_duplicates_of_test": removed, "exact_feature_group_overlap": 0,
                "group_definition": "Official 30-writer training versus 14-writer test, plus exact predictor overlap removal",
                "test_partition": "All original pendigits.tes rows, original order"},
            "transforms": ["Retain the original 16 author-normalized pen coordinates; name their eight x/y positions",
                "Preserve official test rows; remove only exact predictor-vector copies from training",
                "Remove original digit labels from both agent input tables; evaluator stores only held-out labels"],
            "metric_contract": {"primary": "adjusted_rand_score(evaluator_digit_labels, predicted_cluster_ids)",
                "required_fitted_clusters": 10, "label_range": list(range(10)),
                "label_use": "No labels available to training, inner selection or LLM; k=10 is the public task design",
                "internal_selection": "Training-only unsupervised criterion; cannot compute semantic ARI without hidden labels"},
            "limitations": ["Digit classes need not form one Euclidean cluster each; unsupervised internal criteria can disagree with ARI",
                "Public ten-digit task design supplies k, not hidden target statistics",
                "Original writer identifiers are absent from the numeric files, so inner writer-disjoint validation cannot be reconstructed",
                "Distinct pen-coordinate corpus from previous optical-digit descriptors, but not a new application domain",
                "Historical public data may have appeared in LLM pretraining"]}
    return save(base, "pendigits_cluster", frame, y, train, test, meta, src,
        "Task type: unsupervised clustering. There is no target in either input table. Fit exactly 10 clusters on training features only, "
        "then assign each test row an integer cluster identifier from 0 through 9. The 16 predictors are eight supplied (x,y) pen positions. "
        "Primary external metric: adjusted Rand index (ARI) against evaluator-only digit labels; cluster IDs are arbitrary. "
        "Digit labels are unavailable for training or model selection. Use a training-only unsupervised criterion for internal decisions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT / ".local_setup/v18_holdout")
    parser.add_argument("--manifest", type=Path, default=ROOT / "experiments/v18_holdout/data_manifest.json")
    args = parser.parse_args()
    assert shared.sha(shared.__file__) == HELPER_SHA, "Frozen shared preparation helper changed"
    assert not set(NAMES) & EXCLUDED
    if args.manifest.exists() or any((args.output_root / "cases" / name).exists() for name in NAMES):
        raise FileExistsError("Refusing to overwrite frozen cases or manifest")
    shared.SEED, shared.DATE = SEED, DATE
    records = [fn(args.output_root.resolve()) for fn in [superconductivity, shoppers, news, pendigits]]
    manifest = {"version": "v18_four_new_real_cases_v1", "prepared_date": DATE, "seed": SEED,
        "source_code_sha256": shared.sha(__file__), "generic_helper_sha256": HELPER_SHA,
        "selection_document_sha256": shared.sha(ROOT / "experiments/v18_holdout/source_selection.md"),
        "excluded_prior_cases": sorted(EXCLUDED), "cases": records, "models_run_during_preparation": False,
        "selection_based_on_agent_performance": False, "outer_labels_in_model_inputs": False,
        "protocol_changes_after_outer_scores_allowed": False,
        "isolation": "Only task.md and data/ enter model task copies; metadata and evaluator labels remain separate",
        "redistribution": "Preparation code and metadata only; raw and prepared data remain local and ignored",
        "comparability": "Paired local runs share frozen inputs; published scores with other splits/metrics are not comparable"}
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"manifest": str(args.manifest), "sha256": shared.sha(args.manifest), "cases": [
        {k: r["metadata"][k] for k in ["name", "train_rows", "test_rows", "n_features", "metric"]} for r in records]}, indent=2))


if __name__ == "__main__":
    main()
