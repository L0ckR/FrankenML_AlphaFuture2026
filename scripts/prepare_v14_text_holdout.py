#!/usr/bin/env python3
"""Prepare one new mixed-text verification case after the v13 validator failure.

No model fitting, feature engineering, score inspection, or split retries.
Only original text and observed video-source context are predictors.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

import prepare_v13_holdout as shared


ROOT = Path(__file__).resolve().parents[1]
SEED = 20261023
DATE = "2026-10-21"
NAME = "youtube_spam"
PAGE = "https://archive.ics.uci.edu/dataset/380/youtube+spam+collection"
URL = "https://archive.ics.uci.edu/static/public/380/youtube+spam+collection.zip"
DOI = "10.24432/C58885"
RAW_SHA256 = "bd6182891adb3cfc8334b82c062176dfbebc563bf0ba07e31c2645f916865a0a"
HELPER_SHA256 = "f8c20337d7996b8af78f7b21715acdcf0182a521f42c3b8eece2e24a45ce5e76"
FILES = [
    ("Youtube01-Psy.csv", "Psy", 350),
    ("Youtube02-KatyPerry.csv", "KatyPerry", 350),
    ("Youtube03-LMFAO.csv", "LMFAO", 438),
    ("Youtube04-Eminem.csv", "Eminem", 448),
    ("Youtube05-Shakira.csv", "Shakira", 370),
]
EXCLUDED = shared.EXCLUDED | set(shared.CASE_NAMES)


def prepare(base: Path):
    helper = Path(shared.__file__).resolve()
    if shared.sha(helper) != HELPER_SHA256:
        raise ValueError("The frozen generic v13 preparation helpers changed")
    # These module settings affect only this preparation process. No v13 file
    # or existing dataset is modified; its generic split/save logic is reused.
    shared.SEED, shared.DATE = SEED, DATE
    path = shared.fetch(URL, base / "raw" / f"{NAME}.zip", RAW_SHA256)
    parts = []
    with zipfile.ZipFile(path) as archive:
        for filename, video, count in FILES:
            frame = pd.read_csv(io.BytesIO(archive.read(filename)), keep_default_na=False)
            assert frame.columns.tolist() == ["COMMENT_ID", "AUTHOR", "DATE", "CONTENT", "CLASS"]
            assert len(frame) == count
            frame = frame[["CONTENT", "CLASS"]].copy()
            frame.insert(1, "video_source", video)
            parts.append(frame)
    combined = pd.concat(parts, ignore_index=True)
    assert len(combined) == 1956 and combined.CONTENT.map(type).eq(str).all()
    assert combined.CONTENT.str.len().gt(0).all()
    labels = combined.pop("CLASS").to_numpy(dtype=np.int64)
    assert set(np.unique(labels)) == {0, 1}
    features = combined.rename(columns={"CONTENT": "content"})
    groups = shared.feature_hash(features[["content"]])
    train, test, split = shared.split_groups(
        features, groups,
        "Identical raw comment content stays together across all video sources; labels never used",
    )
    assert not set(features.iloc[train].content) & set(features.iloc[test].content)
    split["exact_text_overlap"] = 0
    source = shared.source_record(
        path, URL, [PAGE, f"https://doi.org/{DOI}"],
        {"name": "CC BY 4.0", "evidence_url": PAGE,
         "url": "https://creativecommons.org/licenses/by/4.0/"},
        provider="UCI Machine Learning Repository", doi=DOI,
        source_citation="Alberto, T. & Lochter, J. (2015). YouTube Spam Collection. UCI Machine Learning Repository.",
    )
    metadata = {
        "title": "Comment spam classification with text and video-source context",
        "task_type": "classification", "metric": "roc_auc", "target": "is_spam",
        "output_column": "is_spam", "output_kind": "positive_class_probability",
        "positive_class": 1, "class_labels": ["0", "1"], "split": split,
        "source_video_rows": {video: count for _, video, count in FILES},
        "transforms": [
            "Retain all 1956 source comments and original binary labels without relabeling",
            "Preserve literal comment content and add its original source-video category",
            "Drop comment identifiers, author identifiers and dates before feature grouping",
            "Keep exact raw comment duplicates on one side across videos",
            "Do not add keyword, URL, length, polarity or other hand-engineered predictors",
        ],
        "limitations": [
            "Historical comments from five popular videos; not a prospective modern-spam evaluation",
            "Video sources recur across partitions; this does not test unseen-video transfer",
            "Exact text grouping does not remove all paraphrases or near duplicates",
            "Authors are not predictors or grouping keys; different comments by one author may span partitions",
            "Public data may have appeared in LLM pretraining; freshness is relative to prior local tasks",
        ],
    }
    statement = (
        "Task type: classification. Predict target `is_spam` from the original comment `content` "
        "and the observed categorical `video_source`. Positive class: 1 (spam). "
        "Primary metric: ROC_AUC. Output the probability of class 1 between zero and one. "
        "Learn any text vocabulary or feature transformations using training rows only."
    )
    record = shared.save(base, NAME, features, labels, train, test, metadata, source,
                         statement, text_columns=("content",))
    # save() records its own module as the writer; explicitly record both the
    # new orchestrating script and the unchanged helper dependency.
    metadata["preparation_script_sha256"] = shared.sha(__file__)
    metadata["generic_helper_script_sha256"] = HELPER_SHA256
    case = Path(record["case_directory"])
    (case / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT / ".local_setup/v14_text_holdout")
    parser.add_argument("--manifest", type=Path, default=ROOT / "experiments/v14_text/manifest.json")
    args = parser.parse_args()
    base = args.output_root.resolve()
    if (base / "cases" / NAME).exists() or args.manifest.exists():
        raise FileExistsError("Refusing to overwrite an existing frozen case or manifest")
    assert NAME not in EXCLUDED
    record = prepare(base)
    manifest = {
        "version": "v14_new_text_holdout_v1", "prepared_date": DATE, "seed": SEED,
        "source_code_sha256": shared.sha(__file__), "generic_helper_script_sha256": HELPER_SHA256,
        "excluded_prior_cases": sorted(EXCLUDED),
        "purpose": "New paired text verification after a general v13 generated-code validator failure; original v13 results remain frozen",
        "models_run_during_preparation": False, "outer_labels_in_model_inputs": False,
        "selection_based_on_agent_performance": False,
        "protocol_changes_after_outer_scores_allowed": False,
        "isolation": "Only task.md and data/ are supplied to the agent; evaluator labels remain separate",
        "comparability": "Fixed local text-group split, not a published benchmark reproduction",
        "cases": [record],
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(args.manifest.resolve()), "manifest_sha256": shared.sha(args.manifest),
                      "case": NAME, "train_rows": record["metadata"]["train_rows"],
                      "test_rows": record["metadata"]["test_rows"], "metric": "roc_auc"}, indent=2))


if __name__ == "__main__":
    main()
