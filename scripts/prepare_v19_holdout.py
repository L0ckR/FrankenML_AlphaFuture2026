#!/usr/bin/env python3
"""Prepare two preregistered real-source tasks, never fit or score a model.

Run once; evaluator labels are written outside task cases and sealed. Uses the
unchanged v13 serialization helper and original supplied predictors. Selection,
grouping and split rules are target-independent, with no seed retries.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

import prepare_v13_holdout as shared
from prepare_v18_holdout import components

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261025
NAMES = ("appliances_energy", "pricerunner_text")
SOURCES = {
    "appliances_energy": (374, "appliances+energy+prediction", "2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a", "10.24432/C5VC8G", "Luis Candanedo (2017)"),
    "pricerunner_text": (837, "product+classification+and+clustering", "31a79e8b25ef223759c75f6ebd3319a9a519a2aefa55802e3f90187c937c0dbe", "10.24432/C5M91Z", "Leonidas Akritidis (2020)"),
}


def index_hash(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def source(base, name):
    number, slug, expected, doi, attribution = SOURCES[name]
    page = f"https://archive.ics.uci.edu/dataset/{number}/{slug}"
    url = f"https://archive.ics.uci.edu/static/public/{number}/{slug}.zip"
    path = shared.fetch(url, base / "raw" / f"{name}.zip", expected)
    record = shared.source_record(path, url, [page, f"https://doi.org/{doi}"],
        {"name": "CC BY 4.0", "evidence_url": page, "url": "https://creativecommons.org/licenses/by/4.0/",
         "attribution": attribution}, provider="UCI Machine Learning Repository", uci_id=number,
        doi=doi, is_synthetic=False)
    return zipfile.ZipFile(path), record


def save(base, name, X, y, train, test, meta, source_meta, statement, descriptions, texts=()):
    # No new helper behavior is silently inherited: pin the shared serializer.
    record = shared.save(base, name, X, y, train, test, meta, source_meta, statement, text_columns=texts)
    case = Path(record["case_directory"])
    dictionary_path = case / "data/data_dictionary.csv"
    dictionary = pd.read_csv(dictionary_path, keep_default_na=False)
    dictionary["unit"] = ""
    for column, (role, dtype, description, unit) in descriptions.items():
        dictionary.loc[dictionary.feature.eq(column), ["role", "dtype", "description", "unit"]] = [role, dtype, description, unit]
    dictionary.to_csv(dictionary_path, index=False)
    task = case / "task.md"
    if meta["task_type"] == "classification":
        task.write_text(task.read_text().replace("All output values must be finite.",
            "Every output label must belong to the declared class vocabulary."))
        sample_path = case / "data/sample_submission.csv"
        sample = pd.read_csv(sample_path, dtype={"row_id": str})
        sample[meta["target"]] = meta["class_labels"][0]
        sample.to_csv(sample_path, index=False)
    meta.update(source_accessed="2026-10-22", preparation_script_sha256=shared.sha(__file__),
                generic_helper_sha256=shared.sha(shared.__file__),
                component_helper_sha256=shared.sha(ROOT / "scripts/prepare_v18_holdout.py"),
                task_sha256=shared.sha(task),
                case_sha256={str(p.relative_to(case)): shared.sha(p) for p in sorted((case / "data").glob("*.csv"))})
    meta["split"].update(train_indices_sha256=index_hash(train), test_indices_sha256=index_hash(test))
    (case / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    return record


def appliances(base):
    archive, src = source(base, "appliances_energy")
    frame = pd.read_csv(io.BytesIO(archive.read("energydata_complete.csv")))
    if frame.shape != (19735, 29):
        raise ValueError("Unexpected Appliances source shape; stop, do not adapt after outcomes")
    original = np.arange(len(frame))
    times = pd.to_datetime(frame.date, errors="raise", utc=True)
    if times.isna().any(): raise ValueError("Missing timestamps")
    unique = np.sort(times.unique())
    cutoff = unique[int(np.floor(.8 * len(unique)))]
    embargo_start = cutoff - pd.Timedelta(hours=24)
    train_mask = (times < embargo_start).to_numpy()
    test_mask = (times >= cutoff).to_numpy()
    keep = train_mask | test_mask
    # Embargo rows are removed before serialization so helper indices exhaust
    # the supplied case; raw-source position hashes preserve the correspondence.
    order = np.flatnonzero(keep)[np.argsort(times[keep].to_numpy(), kind="stable")]
    selected = frame.iloc[order].reset_index(drop=True)
    selected_times = pd.to_datetime(selected.date, utc=True)
    train = np.flatnonzero((selected_times < embargo_start).to_numpy())
    test = np.flatnonzero((selected_times >= cutoff).to_numpy())
    y = selected.pop("Appliances").to_numpy(float)
    hashes = shared.feature_hash(selected)
    assert not np.intersect1d(hashes[train], hashes[test]).size
    assert selected_times.iloc[train].max() < selected_times.iloc[test].min() - pd.Timedelta(hours=24)
    meta = {"title": "Appliance energy from contemporaneous sensors at later observation times",
        "task_type": "regression", "metric": "rmse", "target": "Appliances",
        "output_column": "Appliances", "output_kind": "values", "time_column": "date",
        "split": {"kind": "chronological_last_twenty_percent_unique_timestamps_with_embargo", "seed": SEED,
            "labels_used_for_split": False, "seed_retries": 0, "time_column": "date", "embargo_hours": 24,
            "source_rows": len(frame), "source_unique_timestamps": len(unique),
            "outer_start_utc": str(cutoff), "embargo_start_utc": str(embargo_start),
            "excluded_embargo_rows": int((~keep).sum()), "exact_feature_group_overlap": 0,
            "raw_selected_positions_sha256": index_hash(original[order]),
            "raw_train_positions_sha256": index_hash(order[train]), "raw_test_positions_sha256": index_hash(order[test])},
        "transforms": ["Preserve all 28 original predictors and original Appliances target in Wh",
            "Remove only the preregistered 24-hour outer embargo; sort remaining rows by original timestamp",
            "No calendar, target history or other engineered feature columns are supplied"],
        "limitations": ["Only one house and about 4.5 months; later-time conditional prediction, not unseen-house transfer",
            "Contemporaneous climate and lights measurements are assumed available; not forecasting unknown future covariates",
            "Outer day embargo does not prove temporal independence; internal validation policy remains auditable",
            "Author-supplied random variables rv1/rv2 retained; no selection based on outcome",
            "Published random-split errors are not comparable to this chronological holdout",
            "Public historical data may have appeared in LLM pretraining"]}
    descriptions = {"date": ("time", "datetime", "Observation timestamp; later records are prediction targets. Validate chronologically and separate nearby observations.", "UTC-parsed source timestamp"),
        "Appliances": ("target", "numeric", "Appliance energy use measured during the observation interval; unavailable for prediction rows", "Wh"),
        "lights": ("feature", "numeric", "Contemporaneously measured lighting energy, supplied as an available predictor", "Wh")}
    for c in selected.columns:
        if c in descriptions: continue
        if c.startswith("RH"):
            unit, desc = "%", "Original contemporaneous relative humidity measurement"
        elif c.startswith("T"):
            unit, desc = "C", "Original contemporaneous temperature measurement"
        elif c == "Press_mm_hg":
            unit, desc = "mm Hg", "Original contemporaneous airport atmospheric pressure"
        elif c == "Windspeed":
            unit, desc = "m/s", "Original contemporaneous wind speed"
        elif c == "Visibility":
            unit, desc = "km", "Original contemporaneous visibility"
        else:
            unit, desc = "dimensionless", "Author-supplied random predictor; preserve as supplied"
        descriptions[c] = ("feature", "numeric", desc, unit)
    statement = ("Task type: regression. Predict original Appliances energy in Wh for later observation timestamps, "
        "conditional on the supplied contemporaneous sensor/weather/light readings. Primary metric: RMSE on original Wh. "
        "date is the chronological observation time; use later training periods for validation with a 24-hour gap where possible. "
        "No targets from validation, the same observation or future observations are available as features. "
        "Return finite original-scale predictions; all supplied original predictor fields are available at prediction time.")
    return save(base, "appliances_energy", selected, y, train, test, meta, src, statement, descriptions)


def pricerunner(base):
    archive, src = source(base, "pricerunner_text")
    frame = pd.read_csv(io.BytesIO(archive.read("pricerunner_aggregate.csv")))
    frame.columns = frame.columns.str.strip()
    expected = ["Product ID", "Product Title", "Merchant ID", "Cluster ID", "Cluster Label", "Category ID", "Category Label"]
    if frame.shape != (35311, 7) or list(frame.columns) != expected or frame.isna().any().any():
        raise ValueError("Unexpected PriceRunner source schema; stop without adapting the protocol")
    # Selection and split happen before accessing category labels.
    entity = frame["Cluster ID"].astype(str).to_numpy()
    title = frame["Product Title"].astype(str).to_numpy()
    groups = components(entity, title)
    unique, counts = np.unique(groups, return_counts=True)
    sizes = dict(zip(unique.tolist(), counts.tolist()))
    ordered = sorted(unique.tolist(), key=lambda g: hashlib.sha256(f"{SEED}|{int(g)}".encode()).hexdigest())
    retained, rows = [], 0
    for group in ordered:
        if rows + sizes[group] <= 12000:
            retained.append(group); rows += sizes[group]
    positions = np.flatnonzero(np.isin(groups, retained))
    part = frame.iloc[positions].reset_index(drop=True)
    selected_groups = groups[positions]
    X = pd.DataFrame({"product_title": part["Product Title"].astype(str),
                      "merchant_id": part["Merchant ID"].astype(str)})
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED).split(X, groups=selected_groups))
    train, test = np.sort(train), np.sort(test)
    assert not np.intersect1d(selected_groups[train], selected_groups[test]).size
    assert not np.intersect1d(X.product_title.iloc[train], X.product_title.iloc[test]).size
    assert not np.intersect1d(shared.feature_hash(X.iloc[train]), shared.feature_hash(X.iloc[test])).size
    # Mapping comes from the original dataset, not relabeling or metric tuning.
    pairs = frame[["Category ID", "Category Label"]].drop_duplicates()
    if len(pairs) != 10 or not pairs["Category ID"].is_unique or not pairs["Category Label"].is_unique:
        raise ValueError("Expected ten one-to-one original category IDs/labels")
    mapping = {str(row["Category ID"]): str(row["Category Label"]) for _, row in pairs.sort_values("Category ID").iterrows()}
    classes = sorted(mapping.values())
    y = part["Category Label"].astype(str).to_numpy()
    if set(y[train]) != set(classes) or set(y[test]) != set(classes):
        raise ValueError("Preregistered split lacks a class; retain failure, never retry seed")
    X["product_group"] = [f"product_component_{int(g):06d}" for g in selected_groups]
    meta = {"title": "Product category from offer title and merchant for unseen products",
        "task_type": "classification", "metric": "macro_f1", "target": "category", "output_column": "category",
        "output_kind": "labels", "group_column": "product_group", "class_labels": classes,
        "source_category_id_to_label": mapping,
        "split": {"kind": "target_free_product_component_random", "seed": SEED, "labels_used_for_split": False,
            "seed_retries": 0, "requested_test_group_fraction": .2, "source_rows": len(frame),
            "source_components": len(unique), "selected_components": len(retained), "selected_rows": len(positions),
            "row_cap": 12000, "cap_rule": "SHA256(seed|component-root-position) order; greedily retain complete components if cumulative rows <=12000",
            "group_definition": "Transitive equality of original Cluster ID OR exact supplied Product Title; no category outcomes",
            "selected_raw_positions_sha256": index_hash(positions), "selected_component_order_sha256": index_hash(retained),
            "split_group_overlap": 0, "exact_title_overlap": 0, "exact_feature_group_overlap": 0},
        "transforms": ["Keep original Product Title and Merchant ID as the only predictors; rename columns",
            "Target is original Category Label, with explicit original ID-to-label mapping",
            "Remove Product ID, Category ID and Cluster Label from predictors; Cluster ID used only for non-predictive split groups",
            "Keep complete product/title duplicate components in resource selection and both outer/inner splits",
            "No vocabulary, regex feature, title length or other hand-engineered input supplied"],
        "limitations": ["A fixed <=12000-row component subset of the full35311-offer corpus, not a full-source benchmark",
            "Original titles were already case-folded and punctuation-stripped by the source authors",
            "Unseen-product split permits merchant recurrence; it is not unseen-merchant transfer",
            "Grouping exact titles/products does not remove every related model family or paraphrase",
            "Original component/root IDs are preparation-only, not features; source entity annotations are used for leakage prevention",
            "Public data may have appeared in LLM pretraining; one group split is not a SOTA reproduction"]}
    descriptions = {
        "product_title": ("feature", "text", "Original product offer title, already case-folded/punctuation-stripped by the source; fit any vocabulary on training rows only", "text"),
        "merchant_id": ("feature", "category", "Original merchant category identifier, not an ordered measurement; merchants may recur", "category code"),
        "product_group": ("group", "string", "Complete product/exact-title component for validation only; exclude from predictors and keep whole groups together", "non-predictive group"),
        "category": ("target", "category", "Original Category Label; the Category ID counterpart is excluded from predictors", "original class label")}
    statement = ("Task type: multiclass classification. Predict the original category label from product_title text and merchant_id category. "
        "Primary metric: Macro-F1 over these ten original labels: " + ", ".join(classes) + ". "
        "Return one exact class label per row. product_group is a non-predictive product/duplicate component: "
        "exclude it from model features and keep each complete group within one validation partition. "
        "All text vocabularies and other learned transformations must use training rows only.")
    return save(base, "pricerunner_text", X, y, train, test, meta, src, statement, descriptions, ("product_title",))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=ROOT / ".local_setup/v19_holdout")
    parser.add_argument("--manifest", type=Path, default=ROOT / "experiments/v19_holdout/data_manifest.json")
    args = parser.parse_args(); base = args.output_root.resolve()
    if args.manifest.exists() or (base / "sealed.json").exists() or (base / "cases").exists():
        raise FileExistsError("Preparation is immutable: use the frozen inputs, do not overwrite or retry")
    novelty_path = ROOT / "experiments/v19_holdout/novelty_audit.json"
    selection_path = ROOT / "experiments/v19_holdout/source_selection.md"
    novelty = json.loads(novelty_path.read_text())
    if set(NAMES) & set(novelty["historical_case_ids"]) or novelty["candidate_id_overlap"]:
        raise ValueError("Novelty audit failed")
    records = [appliances(base), pricerunner(base)]
    manifest = {"version": "v19_two_real_transfer_cases_v1", "prepared_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED, "selection_document_sha256": shared.sha(selection_path), "novelty_audit_sha256": shared.sha(novelty_path),
        "preparation_script_sha256": shared.sha(__file__), "generic_helper_sha256": shared.sha(shared.__file__),
        "component_helper_sha256": shared.sha(ROOT / "scripts/prepare_v18_holdout.py"),
        "excluded_prior_cases": novelty["historical_case_ids"], "cases": records,
        "models_run_during_preparation": False, "scores_computed_during_preparation": False,
        "selection_based_on_agent_performance": False, "outer_labels_in_model_inputs": False,
        "isolation": "Only case directories go to agents; raw archives/evaluator labels remain outside and are never accessed by reference executor",
        "redistribution": "Only provenance, recipes and aggregate protocol metadata tracked; raw/derived tables stay ignored",
        "comparability": "Future tools-on/off and fixed references must share these exact rows; no published SOTA score is claimed"}
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    (base / "sealed.json").write_text(json.dumps({"manifest": str(args.manifest.resolve()),
        "manifest_sha256": shared.sha(args.manifest), "prepared_utc": manifest["prepared_utc"],
        "outer_policy": "No evaluator reads until the complete preregistered comparison barrier; no model outcomes computed"}, indent=2) + "\n")
    print(json.dumps({"manifest": str(args.manifest), "sha256": shared.sha(args.manifest),
        "cases": [{"name": r["metadata"]["name"], "train_rows": r["metadata"]["train_rows"],
                   "test_rows": r["metadata"]["test_rows"]} for r in records]}, indent=2))


if __name__ == "__main__":
    main()
