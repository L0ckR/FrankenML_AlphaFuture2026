#!/usr/bin/env python3
"""Prepare two preselected unused tasks; no estimator or provider execution.

Raw sources were downloaded from their authors before this script executes.
Outer labels are written once outside every agent case, never reopened here.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import unicodedata
import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


ROOT = Path(__file__).resolve().parents[1]
SEED = 20261028
NAMES = ("trec_question_text", "protein_rmsd")
CLASSES = ["ABBR", "DESC", "ENTY", "HUM", "LOC", "NUM"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def index_hash(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def question_group(value):
    normalized = " ".join(unicodedata.normalize("NFC", value).casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def parse_questions(payload):
    rows = []
    for line in payload.decode("latin1").splitlines():
        if not line:
            continue
        fine_label, text = line.split(" ", 1)
        coarse = fine_label.split(":", 1)[0]
        if coarse not in CLASSES or not text.strip():
            raise ValueError("Unexpected author question classification schema")
        rows.append((text, coarse))
    return pd.DataFrame(rows, columns=["question", "question_type"])


def question_partition(train_questions, test_questions):
    """Official test wins on predictor-only duplicate conflicts, never labels."""
    train_groups = np.asarray([question_group(v) for v in train_questions])
    test_groups = np.asarray([question_group(v) for v in test_questions])
    keep = np.flatnonzero(~np.isin(train_groups, np.unique(test_groups)))
    return keep, train_groups, test_groups


def exact_numeric_groups(frame):
    values = np.asarray(frame, dtype="<f8").copy()
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Expected finite numeric source predictors")
    values[values == 0] = 0.  # numeric -0 and +0 denote the same predictor value
    return np.asarray([hashlib.sha256(row.tobytes()).hexdigest() for row in values])


def group_partition(groups):
    groups = np.asarray(groups)
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
                       .split(np.empty((len(groups), 0)), groups=groups))
    if set(groups[train]) & set(groups[test]):
        raise AssertionError("Outer groups overlap")
    return np.sort(train), np.sort(test)


def save_case(base, evaluator_root, name, X, y, train, test, metadata, descriptions):
    case = base / "cases" / name
    case.mkdir(parents=True, exist_ok=False)
    data = case / "data"
    data.mkdir()
    row_ids = np.asarray([f"{name}_{i:06d}" for i in range(len(X))])
    target = metadata["target"]
    train_frame = X.iloc[train].reset_index(drop=True).copy()
    test_frame = X.iloc[test].reset_index(drop=True).copy()
    train_frame.insert(0, "row_id", row_ids[train])
    test_frame.insert(0, "row_id", row_ids[test])
    train_frame[target] = np.asarray(y)[train]
    train_frame.to_csv(data / "train.csv", index=False)
    test_frame.to_csv(data / "test.csv", index=False)
    placeholder = metadata.get("class_labels", [0.])[0]
    pd.DataFrame({"row_id": row_ids[test], target: placeholder}).to_csv(data / "sample_submission.csv", index=False)
    dictionary = [{"feature": "row_id", "role": "id", "dtype": "string", "description": "Non-predictive source-row identity; preserve test order"}]
    for column in X:
        dtype, role, description = descriptions[column]
        dictionary.append({"feature": column, "role": role, "dtype": dtype, "description": description})
    dictionary.append({"feature": target, "role": "target", "dtype": "category" if metadata["task_type"] == "classification" else "numeric", "description": "Training target only; not available for test rows"})
    pd.DataFrame(dictionary).to_csv(data / "data_dictionary.csv", index=False)
    statement = (f"Task type: {metadata['task_type']}. Target: `{target}`. Primary metric: {metadata['metric']}.\n"
        f"{metadata['statement']}\nThe `{metadata['group_column']}` column defines non-predictive validation groups. "
        "Keep whole groups together in validation; exclude that column and row_id from all predictors. "
        "Learn preprocessing only from the training portion of each split.\n"
        "Files: data/train.csv (training targets), data/test.csv (targets absent), "
        "data/data_dictionary.csv, data/sample_submission.csv.\n"
        f"Write submission.csv with exactly columns row_id,{target}, in the supplied test/template row order.\n")
    (case / "task.md").write_text(statement, encoding="utf-8")
    public = {k: metadata.get(k) for k in ("name", "task_type", "metric", "target", "output_column", "output_kind", "class_labels", "group_column", "text_columns")}
    public.update(id_columns=["row_id"], output_columns=["row_id", target], train_rows=len(train),
                  test_rows=len(test), n_features=len(X.columns)-1, data_dir="data", time_column=None)
    write_new(case / "metadata.json", public)
    evaluator_root.mkdir(parents=True, exist_ok=True)
    evaluator = evaluator_root / f"{name}.npz"
    with evaluator.open("xb") as stream:
        np.savez_compressed(stream, y_true=np.asarray(y)[test], row_ids=row_ids[test],
                            train_indices=np.asarray(train, dtype=np.int64), test_indices=np.asarray(test, dtype=np.int64))
    metadata.update(public, evaluator_path=str(evaluator.resolve()), evaluator_sha256=sha(evaluator),
        task_sha256=sha(case / "task.md"), case_sha256={str(p.relative_to(case)): sha(p) for p in sorted(data.glob("*.csv"))},
        preparation_script_sha256=sha(__file__), diagnostic=False, fresh_holdout=True,
        independent_holdout=False, audit_labels_previously_revealed=False,
        evaluation_scope="preselected_locally_unused_fixed_public_source_holdout",
        outer_labels_reopened_after_sealing=False, models_run_during_preparation=False)
    metadata["split"].update(train_indices_sha256=index_hash(train), test_indices_sha256=index_hash(test),
        train_row_ids_sha256=hashlib.sha256("\n".join(row_ids[train]).encode()).hexdigest(),
        test_row_ids_sha256=hashlib.sha256("\n".join(row_ids[test]).encode()).hexdigest())
    return {"case_directory": str(case.resolve()), "metadata": metadata,
        "input_sha256": {str(p.relative_to(case)):sha(p) for p in sorted(case.rglob("*")) if p.is_file()},
        "evaluator_path": str(evaluator.resolve()), "evaluator_sha256": sha(evaluator)}


def trec(base, evaluator_root):
    train_source, test_source = base / "raw/trec_train.label", base / "raw/trec_test.label"
    original_train, original_test = parse_questions(train_source.read_bytes()), parse_questions(test_source.read_bytes())
    if len(original_train) != 5452 or len(original_test) != 500:
        raise ValueError("Unexpected TREC source size; stop without split retries")
    keep, train_groups, test_groups = question_partition(original_train.question, original_test.question)
    retained = original_train.iloc[keep].copy()
    frame = pd.concat([retained, original_test], ignore_index=True)
    y = frame.pop("question_type").to_numpy(dtype=str)
    frame["question_group"] = np.concatenate([train_groups[keep], test_groups])
    train, test = np.arange(len(retained)), np.arange(len(retained), len(frame))
    metadata = {"name": NAMES[0], "title": "TREC coarse question-type classification from raw question text",
        "task_type": "classification", "metric": "macro_f1", "target": "question_type",
        "output_column": "question_type", "output_kind": "class_labels", "class_labels": CLASSES,
        "group_column": "question_group", "text_columns": ["question"],
        "statement": "Classify the raw question into one of ABBR, DESC, ENTY, HUM, LOC, NUM. Output the original string class label. question is free-form text; no fine-grained question labels or semantic dictionaries are supplied.",
        "source": {"provider": "Xin Li and Dan Roth, author experimental data", "page": "https://cogcomp.seas.upenn.edu/Data/QA/QC/", "train_url": "https://cogcomp.seas.upenn.edu/Data/QA/QC/train_5500.label", "test_url": "https://cogcomp.seas.upenn.edu/Data/QA/QC/TREC_10.label", "citation": "Li and Roth, Learning Question Classifiers, COLING2002", "license_note": "Author page makes experimental data public; no separate permissive redistribution license asserted. Raw/derived data retained locally for research.", "source_sha256": {train_source.name:sha(train_source), test_source.name:sha(test_source)}},
        "split": {"kind": "author_train_test_with_predictor_only_duplicate_purge", "seed": SEED,
            "seed_retries": 0, "labels_used_for_split": False, "source_train_rows":len(original_train),
            "source_test_rows":len(original_test), "training_rows_purged_for_test_question_overlap":len(original_train)-len(keep),
            "retained_source_train_positions_sha256":index_hash(keep), "outer_question_group_overlap":0},
        "transforms": ["Decode author text as Latin1; split each line at its first space and retain raw question text", "Use author coarse label before colon as target; never expose the fine label", "Group questions by NFC, casefold and collapsed whitespace; predictor text remains unchanged", "Preserve the official test partition and its order; drop overlapping normalized-question groups only from training"],
        "limitations": ["Previously unused in this local study, not claimed absent from LLM pretraining", "Public historical benchmark and only500 test questions; one fixed split does not establish broad generalization", "Question duplicate grouping does not eliminate paraphrases or latent topic dependence", "Only a text predictor is supplied; this is not a mixed numeric/text benchmark"]}
    return save_case(base,evaluator_root,NAMES[0],frame,y,train,test,metadata,
        {"question":("text","feature","Original question text, unchanged"), "question_group":("string","group","Normalized-question duplicate identity for validation only")})


def protein(base, evaluator_root):
    source = base / "raw/protein.zip"
    with zipfile.ZipFile(source) as archive:
        frame = pd.read_csv(io.BytesIO(archive.read("CASP.csv")))
    if frame.shape != (45730,10) or list(frame.columns) != ["RMSD", *[f"F{i}" for i in range(1,10)]]:
        raise ValueError("Unexpected CASP source schema; stop without adapting task")
    X = frame.drop(columns="RMSD")
    groups = exact_numeric_groups(X)
    train, test = group_partition(groups)  # no labels participate in assignment
    y = frame.RMSD.to_numpy(dtype=float)
    if not np.isfinite(y).all():raise ValueError("Non-finite target in original source")
    X = X.copy();X["duplicate_group"] = groups
    descriptions = dict(zip([f"F{i}" for i in range(1,10)], ["Total surface area", "Non-polar exposed area", "Fractional area of exposed non-polar residue", "Fractional area of exposed non-polar part of residue", "Molecular-mass-weighted exposed area", "Average deviation from standard exposed area of residue", "Euclidean distance", "Secondary-structure penalty", "Spatial distribution constraints (N,K value)"]))
    metadata = {"name":NAMES[1],"title":"Protein-decoy RMSD from original physicochemical descriptors",
        "task_type":"regression","metric":"rmse","target":"RMSD","output_column":"RMSD","output_kind":"values",
        "group_column":"duplicate_group","text_columns":[],
        "statement":"Predict original-scale RMSD from the nine original numeric descriptors F1 through F9. Return finite numeric predictions. No source protein identity or experimentally known structure is supplied as a predictor.",
        "source":{"provider":"UCI Machine Learning Repository","uci_id":265,"page":"https://archive.ics.uci.edu/dataset/265/physicochemical+properties+of+protein+tertiary+structure","url":"https://archive.ics.uci.edu/static/public/265/physicochemical+properties+of+protein+tertiary+structure.zip","doi":"10.24432/C5QW3H","citation":"Rana, Prashant (2013). Physicochemical Properties of Protein Tertiary Structure.","license":"CC BY4.0","source_sha256":{source.name:sha(source)}},
        "split":{"kind":"fixed_group_random_80_20_exact_predictor_vectors","seed":SEED,"seed_retries":0,
            "labels_used_for_split":False,"source_rows":len(frame),"unique_exact_feature_groups":len(np.unique(groups)),
            "outer_exact_feature_group_overlap":0,"source_protein_identifiers_available":False},
        "transforms":["Keep all45730 source rows, all nine original numeric descriptors and original RMSD target", "Group exact parsed numeric predictor vectors without target values; normalize signed numeric zero only for group identity", "One seeded GroupShuffleSplit assignment, no stratification by outcome, no seed retries"],
        "limitations":["Source protein/CASP target IDs are absent. This is row/duplicate-group diagnostic generalization, not unseen-protein or independent-decoy generalization", "Related protein decoys may span train/test despite exact-feature disjointness", "Public historical data may appear in LLM pretraining", "No published-score comparison or task-specific feature engineering is used"]}
    d={name:("numeric","feature",description) for name,description in descriptions.items()}
    d["duplicate_group"]=("string","group","Exact original predictor-vector identity; non-predictive validation grouping")
    return save_case(base,evaluator_root,NAMES[1],X,y,train,test,metadata,d)


def prepare(base, evaluator_root):
    base,evaluator_root=Path(base).resolve(),Path(evaluator_root).resolve()
    if (base/"data_manifest.json").exists() or (base/"cases").exists():
        raise FileExistsError("Preparation is one-shot; preserve any previous attempt")
    selection=json.loads((base/"source_selection.json").read_text())
    if selection["new_cases"] != list(NAMES):raise ValueError("Preselected cases mismatch")
    downloaded=json.loads((base/"download_receipt.json").read_text())["sources"]
    if {row["name"] for row in downloaded} != set(selection["source_urls"]):
        raise ValueError("Downloaded source set differs from preregistered selection")
    for row in downloaded:
        if row["url"] != selection["source_urls"][row["name"]] or sha(row["path"]) != row["sha256"]:
            raise ValueError("Downloaded source identity changed before preparation")
    write_new(base/"preparation_started.json",{"created_utc":datetime.now(timezone.utc).isoformat(),"script_sha256":sha(__file__),"source_selection_sha256":sha(base/"source_selection.json"),"models_fitted":0,"provider_calls":0})
    cases={}
    for build in (trec,protein):
        row=build(base,evaluator_root);cases[row["metadata"]["name"]]=row
    manifest={"schema_version":1,"seed":SEED,"cases":cases,"preparation_script_sha256":sha(__file__),
        "source_selection_sha256":sha(base/"source_selection.json"),"created_utc":datetime.now(timezone.utc).isoformat(),
        "models_fitted":0,"provider_calls":0,"outer_labels_written_once":True,"outer_labels_reopened_after_sealing":False,
        "novelty_scope":"Absent from prior local manifests/preparation scripts; public sources are not claimed novel to pretrained models",
        "new_cases":list(NAMES),"quality_metrics_computed":False}
    write_new(base/"data_manifest.json",manifest)
    return manifest


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=ROOT/"experiments/v25_subset_20261022/data")
    parser.add_argument("--evaluator-root",type=Path,default=ROOT/".local_setup/v25_subset/evaluator")
    args=parser.parse_args();result=prepare(args.base,args.evaluator_root)
    print(json.dumps({"cases":list(result["cases"]),"models_fitted":0,"provider_calls":0}))
