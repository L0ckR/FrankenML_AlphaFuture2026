#!/usr/bin/env python3
"""Prepare frozen real-data regression cases without running or tuning models.

Data stay in ignored .local_setup, outside the submission. Outer targets are
written only to evaluator/*.npz. No Kaggle authentication or terms acceptance.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import warnings
import zipfile

import numpy as np
import pandas as pd
from scipy.io import arff

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261021
OPENML = "https://www.openml.org/api/v1/json/data/42165"
AMES_ARFF = "https://openml.org/data/v1/download/21754539/house_prices.arff"
AMES_JSE = "https://jse.amstat.org/v19n3/decock/AmesHousing.txt"
AMES_RDA = "https://raw.githubusercontent.com/topepo/AmesHousing/master/data/ames_raw.rda"
AMES_RDA_SHA256 = "ca0a3c2e6d35f9bef9ebcb1c5926154853f9ff68843d83eb53ab57255367247c"
BIKE_ZIP = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fetch(url, destination):
    """Public anonymous GET, bounded transport time, no cookies or credentials."""
    if destination.is_file() and destination.stat().st_size:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    subprocess.run(["curl", "-L", "--fail", "--silent", "--show-error", "--connect-timeout", "10",
                    "--max-time", "40", "-o", str(partial), url], check=True, timeout=45)
    if not partial.stat().st_size:
        raise ValueError("Empty source download")
    partial.replace(destination)
    return destination


def source_record(name):
    common = {"reviewed_date": "2026-10-21", "benchmark_only": True,
              "included_in_submission": False, "kaggle_rules_accepted": False,
              "comparable_published_score": None,
              "comparison_note": "No verified published result uses this exact frozen outer split; external solutions are reference only."}
    if name == "ames":
        return {**common, "dataset": "Ames Housing / Kaggle House Prices",
                "openml_data_id": 42165, "openml_name": "house_prices", "openml_version": 1,
                "source_urls": [OPENML, AMES_ARFF, "https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques",
                                "https://jse.amstat.org/v19n3/decock.pdf"],
                "license": {"openml_field": "NA", "status": "Not specified by the OpenML mirror; no permissive license inferred",
                            "local_use": "Anonymous public download for the requested local benchmark; raw data are not redistributed in the release"},
                "dataset_paper": {"authors": "Dean De Cock", "year": 2011,
                                  "title": "Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project",
                                  "doi": "10.1080/10691898.2011.11889627", "url": "https://jse.amstat.org/v19n3/decock.pdf"},
                "competition_metric": "RMSE between natural logarithms of predicted and observed positive sale prices",
                "references": [{"title": "Stacked Regressions: Top 4% on LeaderBoard", "author": "Serigne",
                                "url": "https://www.kaggle.com/code/serigne/stacked-regressions-top-4-on-leaderboard",
                                "type": "Author competition notebook", "use": "reference_only",
                                "numeric_score": None, "verified_sota": False,
                                "limitation": "Notebook title is a historical author claim; Kaggle test and validation protocol differ from this benchmark."}],
                "metadata_warning": "OpenML creator field is inconsistent with the original dataset paper; cite De Cock for original provenance."}
    return {**common, "dataset": "UCI Bike Sharing hourly", "uci_id": 275,
            "source_urls": ["https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset", BIKE_ZIP,
                            "https://www.kaggle.com/c/bike-sharing-demand/data/"],
            "license": {"name": "Creative Commons Attribution 4.0 International", "spdx": "CC-BY-4.0",
                        "url": "https://creativecommons.org/licenses/by/4.0/"},
            "citation": "Fanaee-T, H. (2013). Bike Sharing [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894",
            "competition_metric": "RMSLE: sqrt(mean((ln(1+prediction)-ln(1+count))**2))",
            "kaggle_relationship": "Same Capital Bikeshare city/system and 2011-2012 hourly-demand problem; UCI files and category/normalization conventions are retained, not asserted byte-identical to Kaggle.",
            "kaggle_split": "First 19 days of every month are training; days 20 through month-end are test.",
            "uci_landing_page_rows": 17389,
            "references": [{"title": "Forecasting Bike Sharing Demand", "author": "Damien RJ / EFAVDB", "year": 2015,
                            "url": "https://www.efavdb.com/bike-share-forecasting", "type": "Author solution report with code",
                            "methods": ["gradient-boosted trees", "log-count targets", "calendar features", "separate casual/registered models"],
                            "use": "reference_only", "numeric_score": None, "verified_sota": False,
                            "limitation": "Author uses Kaggle monthly split and extra component targets; our chronological holdout and available targets differ."}]}


def write_case(root, name, frame, target, train_idx, test_idx, metadata, dictionary):
    case = root / "cases" / name
    case.mkdir(parents=True, exist_ok=False)
    data = case / "data"
    data.mkdir()
    evaluator = root / "evaluator"
    evaluator.mkdir(exist_ok=True)
    test = frame.iloc[test_idx].drop(columns=[target])
    frame.iloc[train_idx].to_csv(data / "train.csv", index=False)
    test.to_csv(data / "test.csv", index=False)
    sample = test[["row_id"]].copy()
    sample[target] = 0.
    sample.to_csv(data / "sample_submission.csv", index=False)
    pd.DataFrame(dictionary).to_csv(data / "data_dictionary.csv", index=False)
    np.savez_compressed(evaluator / f"{name}.npz", y_true=frame.iloc[test_idx][target].to_numpy(dtype=float),
                        row_ids=test.row_id.to_numpy(dtype=str), train_indices=train_idx, test_indices=test_idx)
    note = ("The target log_sale_price is ALREADY the natural logarithm of the original positive sale price. "
            "Predict this logarithm directly; output is on the supplied target scale."
            if name == "ames" else
            "Predict the nonnegative total number of rentals cnt at each timestamp. "
            "Observed weather for the prediction hour is supplied. "
            "This evaluates demand estimation conditional on supplied weather, not weather forecasting. "
            "The test is one later chronological block. No observed rental counts from that block are available.")
    (case / "task.md").write_text(
        f"# {metadata['title']}\n\nRegression. {note}\n\n"
        f"Primary metric: {metadata['metric'].upper()}.\nTarget: `{target}`. Identifier: `row_id`.\n"
        "Paths relative to this document:\n- `data/train.csv`\n- `data/test.csv`\n"
        "- `data/data_dictionary.csv`\n- `data/sample_submission.csv`\n\n"
        f"Write `submission.csv` with exactly columns `row_id,{target}` in test row order. "
        "Predictions must be finite. Template zeros are placeholders, not true labels.\n", encoding="utf-8")
    metadata.update(name=name, task_type="regression", target=target, id_columns=["row_id"], output_kind="regression",
                    data_dir="data", n_rows=len(frame), n_train=len(train_idx), n_test=len(test_idx),
                    n_features=len(frame.columns) - 2, data_sha256={p.name: digest(p) for p in data.glob("*.csv")},
                    task_sha256=digest(case / "task.md"), evaluator_sha256=digest(evaluator / f"{name}.npz"),
                    evaluator_path=str((evaluator / f"{name}.npz").resolve()),
                    outer_labels_visible_to_agent=False, split_fixed_before_agent_run=True,
                    no_seed_or_parameter_selection=True)
    (case / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def prepare_bike(root):
    raw = fetch(BIKE_ZIP, root / "raw" / "bike_uci_275.zip")
    with zipfile.ZipFile(raw) as archive:
        raw_hour = archive.read("hour.csv")
        original = pd.read_csv(io.BytesIO(raw_hour))
    assert len(original) == 17379 and (original.casual + original.registered == original.cnt).all()
    frame = original.drop(columns=["casual", "registered"]).copy()
    timestamps = pd.to_datetime(frame.pop("dteday"), format="%Y-%m-%d") + pd.to_timedelta(frame.hr, unit="h")
    assert timestamps.is_unique
    frame.insert(1, "observation_time", timestamps.dt.strftime("%Y-%m-%d %H:%M:%S"))
    frame.rename(columns={"instant": "row_id"}, inplace=True)
    frame["row_id"] = frame["row_id"].astype(str)
    frame = frame.sort_values("observation_time", kind="stable").reset_index(drop=True)
    cut = int(np.floor(.8 * len(frame)))
    train_idx, test_idx = np.arange(cut), np.arange(cut, len(frame))
    assert frame.iloc[train_idx].observation_time.max() < frame.iloc[test_idx].observation_time.min()
    categories = {"season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit"}
    dictionary = []
    descriptions = {"row_id": "Original UCI instant record index; not a predictive feature",
                    "observation_time": "Observation time formed from source dteday plus hr; chronological hourly observations",
                    "cnt": "Total rental count; component rental counts are excluded from inputs",
                    "temp": "Normalized measured air temperature", "atemp": "Normalized measured apparent temperature",
                    "hum": "Normalized measured humidity", "windspeed": "Normalized measured wind speed"}
    for col in frame:
        dictionary.append({"feature": col, "role": "id" if col == "row_id" else "target" if col == "cnt" else "time" if col == "observation_time" else "feature",
                           "dtype": "category" if col in categories else "datetime" if col == "observation_time" else "numeric",
                           "description": descriptions.get(col, "Calendar or observed weather category; original UCI coding")})
    source = source_record("bike")
    source.update(download_url=BIKE_ZIP, downloaded_sha256=digest(raw), actual_hour_csv_rows=len(original),
                  actual_hour_csv_columns=len(original.columns), hour_csv_sha256=hashlib.sha256(raw_hour).hexdigest(),
                  size_note="The landing page lists 17389, but the downloaded hour.csv has 17379 observations.")
    metadata = {"title": "UCI hourly bike demand — chronological external holdout", "metric": "rmsle",
                "split": {"kind": "chronological_last_20_percent", "seed": SEED, "seed_used": False,
                          "cut_position": cut, "train_time_max": frame.iloc[cut - 1].observation_time,
                          "test_time_min": frame.iloc[cut].observation_time, "test_time_max": frame.iloc[-1].observation_time,
                          "ordering": "Ascending dteday+hr, stable; all original observed hours retained; no grid imputation"},
                "source_urls": source["source_urls"], "source_sha256": {raw.name: digest(raw)},
                "transforms": ["Drop casual and registered from all model inputs (their sum equals cnt)",
                               "Replace dteday with observation_time=dteday+hr; retain original calendar/weather features",
                               "Rename instant to row_id and use only as output identifier; target cnt unchanged"],
                "limitations": ["Different split from Kaggle; leaderboard scores are not directly comparable",
                                "Future measured weather is supplied; this is not a strict ex-ante weather-forecasting benchmark",
                                "One fixed time block does not measure all seasonal or geographic transfer"]}
    return source, write_case(root, "bike", frame, "cnt", train_idx, test_idx, metadata, dictionary)


def prepare_ames(root, source_choice):
    raw_dir = root / "raw"
    if source_choice == "openml":
        raw = fetch(AMES_ARFF, raw_dir / "ames_42165.arff")
        values, _ = arff.loadarff(raw)
        frame = pd.DataFrame(values)
        for col in frame.select_dtypes(include="object"):
            frame[col] = frame[col].map(lambda x: x.decode("utf-8") if isinstance(x, bytes) else x).replace("?", np.nan)
        assert frame.shape == (1460, 81)
        frame.rename(columns={"Id": "row_id"}, inplace=True)
        source_url, source_label = AMES_ARFF, "OpenML 42165, 1460-row Kaggle training subset"
        frame["row_id"] = frame["row_id"].astype(int).astype(str)
        category_code = "MSSubClass"
    else:
        if source_choice == "author_rda":
            # Optional decoding-only libraries; never add them to the release.
            # uv pip install --python .venv/bin/python --target
            # .local_setup/localpythonlibs --no-deps rdata==0.11.2 xarray==2024.3.0
            sys.path.insert(0, str(ROOT / ".local_setup/localpythonlibs"))
            import rdata
            raw = fetch(AMES_RDA, raw_dir / "ames_raw.rda")
            if digest(raw) != AMES_RDA_SHA256:
                raise ValueError("The author-package raw file changed; do not silently replace the frozen data")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                frame = rdata.conversion.convert(rdata.parser.parse_file(raw))["ames_raw"].copy()
            source_url = AMES_RDA
            source_label = "Original 2930-row Ames raw data distributed by Max Kuhn's AmesHousing R package; not the Kaggle training subset"
        else:
            raw = fetch(AMES_JSE, raw_dir / "AmesHousing.txt")
            frame = pd.read_csv(raw, sep="\t", keep_default_na=False, na_values=[""])
            source_url, source_label = AMES_JSE, "Original JSE Ames Housing, 2930 rows (not the Kaggle training subset)"
        assert frame.shape == (2930, 82)
        frame.drop(columns=["PID"], inplace=True)
        frame.rename(columns={"Order": "row_id"}, inplace=True)
        frame["row_id"] = frame["row_id"].astype(str)
        for col in frame.select_dtypes(include=["object", "string"]):
            frame[col] = frame[col].str.strip()
        category_code = "MS SubClass"
    raw_target = pd.to_numeric(frame.pop("SalePrice"), errors="raise").to_numpy(dtype=float)
    assert np.isfinite(raw_target).all() and (raw_target > 0).all()
    frame["log_sale_price"] = np.log(raw_target)
    # Membership is fixed by RNG and row count alone, never by target values.
    permutation = np.random.default_rng(SEED).permutation(len(frame))
    test_idx = np.sort(permutation[:int(np.ceil(.2 * len(frame)))])
    train_idx = np.sort(permutation[int(np.ceil(.2 * len(frame))):])
    dictionary = []
    for col in frame:
        dtype = "category" if col == category_code or not pd.api.types.is_numeric_dtype(frame[col]) else "numeric"
        dictionary.append({"feature": col, "role": "id" if col == "row_id" else "target" if col == "log_sale_price" else "feature",
                           "dtype": "numeric" if col == "log_sale_price" else dtype,
                           "description": "Natural logarithm of original positive sale price; already transformed target"
                           if col == "log_sale_price" else "Property attribute in the Ames source; source documentation defines categories and units"})
    source = source_record("ames")
    source.update(download_url=source_url, downloaded_sha256=digest(raw), downloaded_variant=source_label,
                  actual_rows=len(frame), raw_columns=81 if source_choice == "openml" else 82)
    if source_choice != "openml":
        source["source_urls"].append(AMES_JSE)
        source["license"] = {"status": "No separate machine-readable dataset license established; publicly distributed educational dataset by its author",
                             "note": "The PDF copyright statement covers article text; do not infer a CC license for the data."}
        source["openml_reference_only"] = True
    if source_choice == "author_rda":
        source["source_urls"].extend(["https://github.com/topepo/AmesHousing", AMES_RDA,
                                      "https://raw.githubusercontent.com/topepo/AmesHousing/master/DESCRIPTION"])
        source["license"] = {"package_declared_license": "GPL-2", "package_author": "Max Kuhn",
                             "license_source": "https://raw.githubusercontent.com/topepo/AmesHousing/master/DESCRIPTION",
                             "note": "The raw dataset is distributed within this package; the original De Cock article is a separate publication."}
        source["alternate_source_reason"] = "Anonymous OpenML and JSE downloads timed out in this environment; no authentication or access control was bypassed."
        source["decoder"] = {"rdata": "0.11.2", "xarray": "2024.3.0", "install_scope": ".local_setup/localpythonlibs only"}
    metadata = {"title": "Ames house sale prices — frozen random external holdout", "metric": "rmse",
                "split": {"kind": "random_20_percent", "seed": SEED, "rng": "numpy.default_rng PCG64",
                          "membership": "First ceil(0.2*n) positions of the permutation are test; CSVs retain source row order"},
                "source_urls": source["source_urls"], "source_sha256": {raw.name: digest(raw)},
                "source_variant": source_label,
                "transforms": ["log_sale_price=natural_log(SalePrice), applied independently per row; original SalePrice removed",
                               "RMSE on log_sale_price equals competition RMSE between natural log prices",
                               "Source row index used only as row_id; no outlier removal, target-based selection or feature fitting before split"],
                "limitations": ["Custom holdout of publicly labeled data, not Kaggle's hidden competition test",
                                "Published leaderboard or cross-validation numbers do not use this exact split",
                                "One fixed small holdout has substantial sampling uncertainty"]}
    if source_choice != "openml":
        metadata["transforms"].append("Remove source PID parcel identifier")
        metadata["limitations"].append("Full 2930-row original dataset differs from the 1460-row Kaggle training subset")
    return source, write_case(root, "ames", frame, "log_sale_price", train_idx, test_idx, metadata, dictionary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / ".local_setup/external_benchmark")
    parser.add_argument("--cases", nargs="+", choices=["ames", "bike"], default=["ames", "bike"])
    parser.add_argument("--ames-source", choices=["openml", "jse", "author_rda"], default="openml")
    parser.add_argument("--report", type=Path, default=ROOT / "experiments/external_benchmark_20261021/sources/regression.json")
    args = parser.parse_args()
    report = json.loads(args.report.read_text()) if args.report.exists() else {"evaluation": "Frozen external regression benchmark preparation", "seed": SEED, "cases": {}}
    for name in args.cases:
        source, metadata = prepare_bike(args.root) if name == "bike" else prepare_ames(args.root, args.ames_source)
        report["cases"][name] = {"source": source, "case_directory": str((args.root / "cases" / name).resolve()),
                                "metadata": metadata}
        report["preparation_script_sha256"] = digest(__file__)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({"case": name, "rows": metadata["n_rows"], "train": metadata["n_train"], "test": metadata["n_test"], "metric": metadata["metric"]}), flush=True)


if __name__ == "__main__":
    main()
