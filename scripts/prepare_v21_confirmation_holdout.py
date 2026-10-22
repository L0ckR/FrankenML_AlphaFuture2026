#!/usr/bin/env python3
"""Prepare four preselected larger UCI cases, without fitting or outer scoring.

The fixed split uses predictors only. Labels are parsed for train serialization
and written once to an evaluator directory outside every agent task. No sealed
array is loaded. A preparation cannot be overwritten or silently retried.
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

import prepare_v13_holdout as shared
import prepare_v21_holdout as serialization

ROOT = Path(__file__).resolve().parents[1]
OUTER_SEED = 20261028
ENGINE_SEEDS = (20261028, 20261029)
HELPER_SHA = "f8c20337d7996b8af78f7b21715acdcf0182a521f42c3b8eece2e24a45ce5e76"
SERIALIZATION_SHA = "9fcd4e5a9b3e7874dd40f2ab4b0667edeaf30f2246acff107098fc4c615419db"
PRIOR_MANIFEST_SHA = "6fdbd68e359b853217267a194218b79eb963f837bed5521b820208bf4fa9b94a"
SOURCES = {
    "banknote_authentication": (267, "banknote+authentication", "1e2acd9a2085fadf3d8145c12d3d22af853320d52294a6590c2eaf75fdc05227", "10.24432/C55P57", "Lohweg, V. (2012). Banknote Authentication"),
    "waveform_v1": (107, "waveform+database+generator+version+1", "c4a923f66c4e060c9da63a5394b4d65fa2383b078bd3b435437037550b3080d4", "10.24432/C5CS3C", "Breiman, L. and Stone, C. (1984). Waveform Database Generator (Version 1)"),
    "grid_stability": (471, "electrical+grid+stability+simulated+data", "32eeb20cf1877127aade7c9a76a6ab6f2ff1fdd05270bc591d549f26c7402cad", "10.24432/C5PG66", "Arzamasov, V. (2018). Electrical Grid Stability Simulated Data"),
    "naval_compressor": (316, "condition+based+maintenance+of+naval+propulsion+plants", "91a3815da80b5ab7e2d5b82ac82f1c2cbf89182c7a65bcdf240db1e014423cb9", "10.24432/C5K31K", "Coraddu, A., Oneto, L., Ghio, A., Savio, S., Anguita, D., and Figari, M. (2014). Condition Based Maintenance of Naval Propulsion Plants"),
}
ALIASES = {
    "banknote_authentication": ["banknote_authentication", "banknote", "banknotes"],
    "waveform_v1": ["waveform_v1", "waveform", "waveform_database_generator_version_1", "waveform_5000", "waveform_21"],
    "grid_stability": ["grid_stability", "electrical_grid_stability", "electrical_grid_stability_simulated_data", "electrical_grid"],
    "naval_compressor": ["naval_compressor", "naval", "naval_propulsion", "naval_propulsion_plants", "condition_based_maintenance_of_naval_propulsion_plants"],
}


def source(base: Path, name: str):
    number, slug, digest, doi, citation = SOURCES[name]
    page = f"https://archive.ics.uci.edu/dataset/{number}/{slug}"
    url = f"https://archive.ics.uci.edu/static/public/{number}/{slug}.zip"
    path = shared.fetch(url, base / "raw" / f"{name}.zip", digest)
    license_info = {"name": "CC BY 4.0 (current UCI dataset page)",
        "url": "https://creativecommons.org/licenses/by/4.0/", "evidence_url": page,
        "attribution": citation + ". UCI Machine Learning Repository."}
    if name == "naval_compressor":
        license_info.update({"archive_license_conflict": True,
            "archive_statement": "Any commercial use is prohibited.",
            "archive_evidence_member": "UCI CBM Dataset/README.txt",
            "archive_required_publication": "Coraddu et al. (2014), Machine Learning Approaches for Improving Condition-Based Maintenance of Naval Propulsion Plants",
            "archive_required_publication_doi": "10.1177/1475090214540874",
            "handling": "Local research only; retain both notices. This preparation does not establish permission for commercial use or redistribution."})
    metadata = shared.source_record(path, url, [page, f"https://doi.org/{doi}"], license_info,
        provider="UCI Machine Learning Repository", uci_id=number, doi=doi,
        is_synthetic=name != "banknote_authentication",
        synthetic_origin={"waveform_v1": "Original archived noisy wave generator output; not regenerated",
            "grid_stability": "Original simulated four-node electrical grid",
            "naval_compressor": "Original numerical steady-state vessel propulsion simulator"}.get(name))
    archive = zipfile.ZipFile(path)
    metadata["source_archive_members"] = [{"name": m.filename, "bytes": m.file_size}
        for m in archive.infolist()]
    return archive, metadata


def save(base, name, X, y, src, *, title, target, descriptions, class_labels=(), excluded_outcomes=(), limitations=()):
    train, test, groups, split = serialization.split_exact(X)
    if split["seed"] != OUTER_SEED:
        raise ValueError("Serialization helper seed drift")
    record = serialization.save(base, name, X, y, train, test, groups, split, src,
        title=title, target=target, task_type="classification" if class_labels else "regression",
        metric="macro_f1" if class_labels else "rmse", descriptions=descriptions,
        class_labels=class_labels, limitations=[
            "Grouped random holdout measures interpolation within this public source; it does not establish transport to new devices, regimes, entities, or time periods",
            "Only exact predictor duplicates define groups; unobserved acquisition or simulator dependencies can remain", *limitations])
    metadata = record["metadata"]
    metadata.update({"preparation_script_sha256": shared.sha(__file__),
        "serialization_helper_sha256": SERIALIZATION_SHA,
        "serialization_helper": "scripts/prepare_v21_holdout.py::split_exact/save",
        "excluded_source_outcome_columns": list(excluded_outcomes),
        "sibling_outcomes_used_as_features_or_groups": False,
        "exact_feature_hash_definition": "pandas.util.hash_pandas_object of all retained predictor columns, index=False; whole matching uint64 hashes grouped conservatively"})
    # This newly generated metadata is finalized here before the manifest is
    # sealed. No preexisting preparation is loaded, changed, or overwritten.
    path = Path(record["case_directory"]) / "metadata.json"
    path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return record


def banknote_authentication(base):
    archive, src = source(base, "banknote_authentication")
    names = ["wavelet_variance", "wavelet_skewness", "wavelet_curtosis", "image_entropy", "class"]
    with archive:
        frame = pd.read_csv(io.BytesIO(archive.read("data_banknote_authentication.txt")), header=None, names=names)
    if frame.shape != (1372, 5) or frame.isna().any().any():
        raise ValueError("Banknote source schema changed")
    y = frame.pop("class").to_numpy(dtype=int)
    descriptions = {c: ("numeric", d, "original source scale") for c, d in zip(frame, [
        "Variance of Wavelet Transformed image", "Skewness of Wavelet Transformed image",
        "Curtosis of Wavelet Transformed image (original source spelling)", "Entropy of image"])}
    return save(base, "banknote_authentication", frame, y, src,
        title="Banknote class from image wavelet descriptors", target="class", descriptions=descriptions,
        class_labels=(0, 1), limitations=["Four released numeric image descriptors only; no images or learned image extractor are supplied",
            "Original numeric class identifiers retained; no inferred authentic/forged label semantics"])


def waveform_v1(base):
    archive, src = source(base, "waveform_v1")
    with archive:
        compressed = archive.read("waveform.data.Z")
        src["documentation_member_sha256"] = {"waveform.names": hashlib.sha256(archive.read("waveform.names")).hexdigest()}
    # Decode the original Unix-compress member only; never execute source code.
    result = subprocess.run(["gzip", "-cd"], input=compressed, capture_output=True, check=True, timeout=15)
    if len(result.stdout) > 2_000_000:
        raise ValueError("Unexpected decoded waveform size")
    names = [f"wave_{i:02d}" for i in range(1, 22)] + ["wave_class"]
    frame = pd.read_csv(io.BytesIO(result.stdout), header=None, names=names)
    if frame.shape != (5000, 22) or frame.isna().any().any():
        raise ValueError("Waveform source schema changed")
    y = frame.pop("wave_class").to_numpy(dtype=int)
    src.update({"used_archive_member": "waveform.data.Z", "decoded_member_sha256": hashlib.sha256(result.stdout).hexdigest(),
        "unused_variant": "waveform-+noise.data.Z (40 predictors); not loaded", "source_generator_executed": False})
    descriptions = {c: ("numeric", f"Original noisy waveform sample at position {i}", "source amplitude") for i, c in enumerate(frame, 1)}
    return save(base, "waveform_v1", frame, y, src, title="Three waveform classes from 21 noisy signal samples",
        target="wave_class", descriptions=descriptions, class_labels=(0, 1, 2),
        limitations=["Historical synthetic classification problem with noise in every predictor; not a natural sensor deployment",
            "Uses exactly the archived 5000-row 21-feature sample, not the additional-noise 40-feature variant"])


def grid_stability(base):
    archive, src = source(base, "grid_stability")
    with archive:
        frame = pd.read_csv(io.BytesIO(archive.read("Data_for_UCI_named.csv")))
    predictors = [f"{prefix}{i}" for prefix in ("tau", "p", "g") for i in range(1, 5)]
    if frame.shape != (10000, 14) or list(frame) != predictors + ["stab", "stabf"] or frame[predictors].isna().any().any():
        raise ValueError("Grid source schema changed")
    y = frame["stab"].to_numpy(dtype=float)
    X = frame[predictors].copy()
    descriptions = {c: ("numeric", {"tau": "Reaction time of participant", "p": "Produced or consumed nominal power",
        "g": "Participant price elasticity coefficient"}[c.rstrip("1234")] + " " + c[-1],
        "seconds" if c.startswith("tau") else "original source scale") for c in X}
    return save(base, "grid_stability", X, y, src, title="Continuous stability of a simulated electrical grid",
        target="stab", descriptions=descriptions, excluded_outcomes=("stabf",),
        limitations=["stab is the original continuous maximal real root; categorical sign-derived stabf is excluded entirely",
            "Original 12 predictors retained, including redundant p1 determined by p2, p3, p4; no target-derived feature",
            "Four-node simulation; nearby parameter settings can remain in different partitions despite exact-duplicate grouping"])


def naval_compressor(base):
    archive, src = source(base, "naval_compressor")
    predictors = ["lp", "v", "GTT", "GTn", "GGn", "Ts", "Tp", "T48", "T1", "T2", "P48", "P1", "P2", "Pexh", "TIC", "mf"]
    with archive:
        frame = pd.read_csv(io.BytesIO(archive.read("UCI CBM Dataset/data.txt")), sep=r"\s+", header=None,
            names=predictors + ["compressor_decay", "turbine_decay"])
        src["documentation_member_sha256"] = {m: hashlib.sha256(archive.read(m)).hexdigest()
            for m in ("UCI CBM Dataset/Features.txt", "UCI CBM Dataset/README.txt")}
    if frame.shape != (11934, 18) or frame[predictors].isna().any().any():
        raise ValueError("Naval source schema changed")
    y = frame["compressor_decay"].to_numpy(dtype=float)
    X = frame[predictors].copy()
    descriptions = {c: ("numeric", d, unit) for c, d, unit in zip(predictors,
        ["Lever position", "Ship speed", "Gas turbine shaft torque", "Gas turbine rate of revolutions",
         "Gas generator rate of revolutions", "Starboard propeller torque", "Port propeller torque",
         "High-pressure turbine exit temperature", "Compressor inlet air temperature", "Compressor outlet air temperature",
         "High-pressure turbine exit pressure", "Compressor inlet air pressure", "Compressor outlet air pressure",
         "Gas turbine exhaust gas pressure", "Turbine injection control", "Fuel flow"],
        ["source setting", "knots", "kN m", "rpm", "rpm", "kN (as documented)", "kN (as documented)",
         "degrees C", "degrees C", "degrees C", "bar", "bar", "bar", "bar", "percent", "kg/s"])}
    return save(base, "naval_compressor", X, y, src, title="Compressor decay from simulated propulsion measurements",
        target="compressor_decay", descriptions=descriptions, excluded_outcomes=("turbine_decay",),
        limitations=["Second outcome turbine_decay excluded from features, group construction and all task inputs",
            "Original uniformly sampled steady-state simulator grid; this is interpolation within one simulator, not future-vessel or unseen-degradation-regime validation",
            "Grouping on decay-state targets would use privileged outcome information and is not performed",
            "Source README has an unrelated Human Activity Recognition heading; Features.txt and 18-column schema identify the actual naval data",
            "Current UCI CC BY 4.0 conflicts with archive commercial-use prohibition; local research only, both notices retained"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT / ".local_setup/v21_confirmation_holdout")
    parser.add_argument("--manifest", type=Path, default=ROOT / "experiments/v21_confirmation_holdout/data_manifest.json")
    args = parser.parse_args()
    base = args.output_root.resolve()
    if args.manifest.exists() or (base / "cases").exists() or (base / "preparation_started.json").exists():
        raise FileExistsError("Preparation exists; no overwrites or silent retries")
    if shared.sha(shared.__file__) != HELPER_SHA or shared.sha(serialization.__file__) != SERIALIZATION_SHA:
        raise ValueError("Pinned helper changed")
    prior_path = ROOT / "experiments/v21_holdout/data_manifest.json"
    if shared.sha(prior_path) != PRIOR_MANIFEST_SHA:
        raise ValueError("Prior novelty ledger changed")
    prior = json.loads(prior_path.read_text())
    excluded = sorted(set(prior["excluded_prior_cases"]) | {r["metadata"]["name"] for r in prior["cases"]})
    normalized = {str(name).lower().replace("-", "_") for name in excluded}
    if any(alias.lower().replace("-", "_") in normalized for aliases in ALIASES.values() for alias in aliases):
        raise ValueError("Preselected case overlaps local prior sources")
    base.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    serialization.dump_new(base / "preparation_started.json", {"utc": started,
        "script_sha256": shared.sha(__file__), "cases": list(SOURCES), "outer_seed": OUTER_SEED,
        "selection_based_on_scores": False, "no_models_or_api": True})
    records = []
    try:
        for function in (banknote_authentication, waveform_v1, grid_stability, naval_compressor):
            record = function(base)
            records.append(record)
            m = record["metadata"]
            print(json.dumps({"case": m["name"], "train_rows": m["train_rows"], "test_rows": m["test_rows"],
                "n_features": m["n_features"], "training_class_counts": m["training_class_counts"],
                "exact_feature_groups": m["split"]["unique_split_groups"]}), flush=True)
    except Exception as exc:
        serialization.dump_new(base / "preparation_failure.json", {"error_type": type(exc).__name__, "message": str(exc),
            "completed_cases": [r["metadata"]["name"] for r in records], "models_or_scores_computed": False})
        raise
    manifest = {"version": "v21_four_additional_confirmation_uci_sources_v1", "prepared_utc": started,
        "seed": OUTER_SEED, "planned_engine_seeds": list(ENGINE_SEEDS), "engine_seeds_resplit_outer": False,
        "preparation_script_sha256": shared.sha(__file__), "generic_helper_sha256": HELPER_SHA,
        "serialization_helper_sha256": SERIALIZATION_SHA,
        "novelty": {"prior_manifest": str(prior_path.resolve()), "prior_manifest_sha256": shared.sha(prior_path),
            "case_aliases_checked": ALIASES, "candidate_uci_ids": {name: item[0] for name, item in SOURCES.items()},
            "case_id_overlap": [], "local_freshness_only": True,
            "rejected_before_download_as_previously_used": ["airfoil", "concrete"],
            "purpose": "Add sufficient source-row support without changing confirmation thresholds or replacing the first four V21 cases"},
        "excluded_prior_cases": excluded, "cases": records, "execution_protocol_frozen": False,
        "models_run_during_preparation": False, "scores_computed_during_preparation": False,
        "evaluator_arrays_reopened": False, "selection_based_on_agent_performance": False,
        "outer_labels_in_model_inputs": False, "outer_class_counts_inspected": False,
        "limitations": ["Three of four additional tasks are public simulations; they do not establish broad real-world superiority",
            "Fixed exact-X-group interpolation holdout; hidden simulator/acquisition dependencies can remain",
            "Naval archive license conflicts with current UCI page; retain both notices and local research-only handling",
            "Eligibility for independent confirmation is established separately by constructor preflight, not by row-count promises"],
        "isolation": "Only task.md and data/ enter agent copies; source archives, metadata and evaluator arrays remain outside",
        "redistribution": "Only code and aggregate references/hashes tracked; raw and prepared data remain local and ignored"}
    serialization.dump_new(args.manifest, manifest)
    serialization.dump_new(base / "sealed.json", {"manifest": str(args.manifest.resolve()),
        "manifest_sha256": shared.sha(args.manifest), "execution_frozen": False,
        "outer_policy": "No evaluator reads until every preregistered attempt completes and predictions are frozen"})
    print(json.dumps({"manifest": str(args.manifest.resolve()), "sha256": shared.sha(args.manifest),
        "prepared_cases": len(records), "models_or_scores_computed": False}), flush=True)


if __name__ == "__main__":
    main()
