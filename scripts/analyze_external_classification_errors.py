#!/usr/bin/env python3
"""Post-fit aggregate diagnostics of frozen predictions; no model fitting or selection.

The evaluator targets stay outside task directories. This script reads them only
after completed result artifacts exist, and never writes individual targets,
predictions, row identifiers, or review text to tracked diagnostics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def completed_result(path, require_success=True):
    result = read_json(path)
    if "returncode" not in result or require_success and not result.get("passed"):
        raise ValueError(f"A completed, successful result is required: {path}")
    return result


def load_case(base, name):
    case = base / "cases" / name
    meta = read_json(case / "metadata.json")
    ids = meta["id_columns"]
    dtype = {c: str for c in ids}
    train = pd.read_csv(case / "data/train.csv", dtype=dtype)
    test = pd.read_csv(case / "data/test.csv", dtype=dtype)
    with np.load(base / "evaluator" / f"{name}.npz", allow_pickle=False) as stored:
        truth, row_ids = stored["y_true"], stored["row_ids"].astype(str)
    if not np.array_equal(test[ids[0]].to_numpy(), row_ids):
        raise ValueError(f"Evaluator row identifiers do not match: {name}")
    if meta.get("target") in test:
        raise ValueError(f"Outer target was included in test features: {name}")
    return meta, train, test, truth


def load_predictions(path, meta, test):
    ids = meta["id_columns"]
    pred = pd.read_csv(path, dtype={c: str for c in ids})
    if len(pred) != len(test) or not pred[ids].equals(test[ids]):
        raise ValueError(f"Prediction row identifiers/order do not match: {path}")
    outputs = [str(c) for c in meta["class_labels"]] if meta["metric"] == "log_loss" else [meta["target"]]
    if pred.columns.tolist() != ids + outputs:
        raise ValueError(f"Prediction schema does not match: {path}")
    values = pred[outputs].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError(f"Invalid probabilities: {path}")
    if len(outputs) > 1 and not np.allclose(values.sum(axis=1), 1., atol=1e-5):
        raise ValueError(f"Multiclass probabilities do not sum to one: {path}")
    return values if len(outputs) > 1 else values[:, 0]


def binary_summary(y, probabilities):
    y = np.asarray(y, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    binary = p >= .5
    tn, fp, fn, tp = confusion_matrix(y, binary, labels=[0, 1]).ravel()
    two_classes = len(np.unique(y)) == 2
    return {
        "rows": int(len(y)), "positive_rows": int(y.sum()),
        "positive_fraction": float(y.mean()) if len(y) else None,
        "roc_auc": float(roc_auc_score(y, p)) if two_classes else None,
        "average_precision": float(average_precision_score(y, p)) if two_classes else None,
        "auc_undefined_reason": None if two_classes else "The slice does not contain both labels",
        "confusion_at_fixed_threshold_0_5": {"true_negative": int(tn), "false_positive": int(fp),
                                             "false_negative": int(fn), "true_positive": int(tp)},
        "true_positive_rate": float(tp / (tp + fn)) if tp + fn else None,
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
    }


def require_metric_match(actual, recorded, metric):
    if not np.isclose(actual[metric], recorded[metric], atol=1e-12, rtol=1e-10):
        raise ValueError(f"Recomputed {metric} does not match the completed result")


def classification_case(base, bench, name):
    agent_result = completed_result(bench / "results" / name / "result.json")
    reference_result = completed_result(bench / "references" / name / "result.json")
    meta, train, test, truth = load_case(base, name)
    paths = {"agent": bench / "results" / name / "submission.csv"}
    if name == "clothing_text":
        paths.update({method: bench / "references" / name / f"submission_{method}.csv"
                      for method in ("tfidf_tabular", "tabular_only")})
    else:
        paths["fixed_catboost"] = bench / "references" / name / "submission.csv"
    predictions = {method: load_predictions(path, meta, test) for method, path in paths.items()}
    record = {
        "task": meta["task_type"], "metric": meta["metric"], "training_rows": len(train), "test_rows": len(test),
        "case_metadata_sha256": digest(base / "cases" / name / "metadata.json"),
        "evaluator_sha256": digest(base / "evaluator" / f"{name}.npz"),
        "prediction_sha256": {method: digest(path) for method, path in paths.items()},
        "agent_result_sha256": digest(bench / "results" / name / "result.json"),
        "reference_result_sha256": digest(bench / "references" / name / "result.json"),
        "original_primary_results_reproduced": True,
    }
    if meta["metric"] == "log_loss":
        classes = np.array([str(c) for c in meta["class_labels"]])
        index = {label: i for i, label in enumerate(classes)}
        encoded = np.array([index[str(label)] for label in truth])
        record["class_labels_in_probability_column_order"] = classes.tolist()
        record["diagnostic_definition"] = "Per-class negative log probability of the true class; recall uses maximum probability with first-column tie breaking"
        record["overall"], record["by_true_class"] = {}, {}
        for method, prediction in predictions.items():
            clipped = np.clip(prediction, np.finfo(float).eps, 1. - np.finfo(float).eps)
            clipped /= clipped.sum(axis=1, keepdims=True)
            losses = -np.log(clipped[np.arange(len(encoded)), encoded])
            chosen = np.argmax(prediction, axis=1)
            record["overall"][method] = {"log_loss": float(losses.mean()), "accuracy": float((chosen == encoded).mean())}
            record["by_true_class"][method] = {
                label: {"rows": int((encoded == i).sum()), "log_loss": float(losses[encoded == i].mean()),
                        "recall": float((chosen[encoded == i] == i).mean()),
                        "mean_true_class_probability": float(prediction[encoded == i, i].mean())}
                for i, label in enumerate(classes)
            }
        require_metric_match(record["overall"]["agent"], agent_result["outer_metrics"], "log_loss")
        require_metric_match(record["overall"]["fixed_catboost"], reference_result["outer_metrics"], "log_loss")
        return record
    y = (np.asarray(truth).astype(str) == str(meta["positive_class"])).astype(int)
    record["positive_class"] = str(meta["positive_class"])
    record["confusion_threshold"] = .5
    record["confusion_threshold_selection"] = "Fixed conventional threshold; no outer threshold optimization"
    record["overall"] = {method: binary_summary(y, p) for method, p in predictions.items()}
    require_metric_match(record["overall"]["agent"], agent_result["outer_metrics"], "roc_auc")
    if name == "adult":
        require_metric_match(record["overall"]["fixed_catboost"], reference_result["outer_metrics"], "roc_auc")
        sex = test["sex"].fillna("<missing>").astype(str)
        record["by_recorded_sex"] = {
            value: {method: binary_summary(y[mask], p[mask]) for method, p in predictions.items()}
            for value in sorted(sex.unique()) for mask in [(sex == value).to_numpy()]
        }
        record["subgroup_interpretation"] = "Descriptive associations on this holdout; subgroup prevalence and composition differ. No causal attribution or fairness certification; no significance test or tuned decision threshold."
    elif name == "clothing_text":
        for method in ("tfidf_tabular", "tabular_only"):
            require_metric_match(record["overall"][method], reference_result["comparison_metrics"][method], "roc_auc")
        normalize = lambda values: values.fillna("").astype(str).str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
        train_body, test_body = normalize(train.review_text), normalize(test.review_text)
        train_length, test_length = train_body.str.len().to_numpy(), test_body.str.len().to_numpy()
        cuts = np.unique(np.quantile(train_length, [.25, .5, .75], method="linear"))
        train_bucket, test_bucket = np.searchsorted(cuts, train_length, side="left"), np.searchsorted(cuts, test_length, side="left")
        record["body_length_buckets"] = {
            "definition": "Character count of lowercase, whitespace-collapsed, stripped review body; quartile cuts fitted only on outer training features",
            "training_quantile_levels": [.25, .5, .75], "training_cutpoints": cuts.tolist(), "intervals": [],
        }
        for i in range(len(cuts) + 1):
            mask = test_bucket == i
            record["body_length_buckets"]["intervals"].append({
                "lower_exclusive": None if i == 0 else float(cuts[i - 1]),
                "upper_inclusive": None if i == len(cuts) else float(cuts[i]),
                "training_rows": int((train_bucket == i).sum()), "test_rows": int(mask.sum()),
                "metrics": {method: binary_summary(y[mask], p[mask]) for method, p in predictions.items()},
            })
        record["unseen_whole_text"] = {}
        for column in meta["text_columns"]:
            a, b = train[column].fillna("").astype(str), test[column].fillna("").astype(str)
            unseen = ~b.isin(set(a))
            record["unseen_whole_text"][column] = {
                "definition": "Exact full-string membership; missing values mapped to empty string",
                "unseen_test_rows": int(unseen.sum()), "test_rows": len(test), "unseen_fraction": float(unseen.mean()),
            }
        record["unseen_whole_text"]["normalized_review_body"] = {
            "definition": "Same normalization as split grouping (lowercase, collapsed whitespace, stripped)",
            "unseen_test_rows": int((~test_body.isin(set(train_body))).sum()),
            "unseen_fraction": float((~test_body.isin(set(train_body))).mean()),
        }
        record["text_interpretation"] = "All normalized bodies are unseen by split design. Exact whole-string novelty does not imply unseen words; these aggregates do not establish the cause of any performance difference."
    return record


def integrity_case(base, bench, name):
    # Completion, rather than success, is required for unsupported-task diagnostics.
    result_path = bench / "results" / name / "result.json"
    result = completed_result(result_path, require_success=False)
    meta, train, test, truth = load_case(base, name)
    case, task = base / "cases" / name, bench / "runs" / name / "task"
    protocol = read_json(bench / "results" / name / "protocol.json")
    input_hashes = {str(p.relative_to(case)): digest(p) for p in sorted(case.rglob("*")) if p.is_file()}
    copied_paths = [p for p in sorted(case.rglob("*")) if p.is_file() and (p.parent.name == "data" or p.name == "task.md")]
    copied_hashes = {str(p.relative_to(case)): digest(task / p.relative_to(case)) for p in copied_paths}
    columns = [c for c in test if c not in meta["id_columns"] and c != meta.get("group_column")]
    # Hash after concat so numeric dtype promotion is identical on both sides.
    full = pd.concat([train[columns], test[columns]], ignore_index=True)
    hashes = pd.util.hash_pandas_object(full, index=False).to_numpy(dtype=np.uint64)
    overlap = np.intersect1d(hashes[:len(train)], hashes[len(train):])
    train_overlap, test_overlap = np.isin(hashes[:len(train)], overlap), np.isin(hashes[len(train):], overlap)
    ids = meta["id_columns"]
    record = {
        "result_passed": result["passed"], "returncode": result["returncode"], "train_rows": len(train), "test_rows": len(test),
        "actual_case_input_sha256": input_hashes, "actual_agent_task_input_sha256": copied_hashes,
        "case_inputs_match_original_run_protocol": input_hashes == protocol["input_sha256"],
        "copied_task_inputs_unchanged": all(value == input_hashes[key] for key, value in copied_hashes.items()),
        "evaluator_sha256": digest(base / "evaluator" / f"{name}.npz"),
        "evaluator_ids_match_test_row_order": True,
        "test_row_id_sequence_sha256": hashlib.sha256(json.dumps(test[ids[0]].tolist(), separators=(",", ":")).encode()).hexdigest(),
        "test_target_absent": meta.get("target") not in test,
        "evaluator_target_rows": len(truth), "exact_feature_group_overlap": len(overlap),
        "overlapping_train_rows": int(train_overlap.sum()), "overlapping_test_rows": int(test_overlap.sum()),
        "duplicate_comparison_excludes": ids + ([meta["group_column"]] if meta.get("group_column") else []),
        "same_process_or_os_user_could_access_evaluator_path": True,
        "hidden_label_isolation": "Evaluator targets reside outside copied task directory and are loaded by runner after agent exit; logical separation, not an OS access-control boundary",
    }
    if name == "clothing_text":
        normalize = lambda x: x.fillna("").str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
        record["normalized_review_body_overlap_rows"] = int(normalize(test.review_text).isin(set(normalize(train.review_text))).sum())
        record["rating_and_feedback_excluded"] = not any(c.lower().replace("_", " ") in {"rating", "positive feedback count"} for c in train)
    if name == "ranking":
        record["query_identifiers_overlap"] = len(set(train[meta["group_column"]]) & set(test[meta["group_column"]]))
        with np.load(base / "evaluator" / f"{name}.npz", allow_pickle=False) as labels:
            record["evaluator_query_ids_match_test_row_order"] = np.array_equal(labels["query_ids"].astype(str), test[meta["group_column"]].astype(str))
        record["zero_ideal_ndcg_convention"] = "1.0, predeclared in case contract; average tied-score permutations"
    if name == "ames":
        record["limitation"] = "Frozen random row split has two cross-boundary exact-feature groups. Keep primary result unchanged; this is not a feature-group-disjoint holdout. Future split should group duplicate features."
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / ".local_setup/external_benchmark")
    parser.add_argument("--benchmark", type=Path, default=ROOT / "experiments/external_benchmark_20261021")
    args = parser.parse_args()
    base, bench = args.base.resolve(), args.benchmark.resolve()
    common = {"script_sha256": digest(__file__), "analysis_timing": "After all model fits and frozen prediction artifacts",
              "no_training": True, "no_model_or_threshold_selection": True, "contains_only_aggregates_and_hashes": True,
              "interpretation": "Post-hoc descriptive diagnostics on the same heldout rows; not new independent confirmation or evidence of causality"}
    cases = {name: classification_case(base, bench, name) for name in ("adult", "covertype", "clothing_text")}
    save(bench / "diagnostics/classification.json", {**common, "cases": cases})
    all_names = sorted(p.name for p in (base / "cases").iterdir() if (p / "metadata.json").is_file())
    integrity = {name: integrity_case(base, bench, name) for name in all_names}
    # Convert numpy scalar booleans, but reject missing/invalid numeric metrics above.
    integrity = json.loads(json.dumps(integrity, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)))
    save(bench / "diagnostics/integrity.json", {**common, "cases": integrity,
         "source_review": {"no_observed_test_label_leakage": True,
                           "scope": "Static preparation/runner review plus byte, schema, row-order and duplicate checks; not an OS-level access audit",
                           "all_case_inputs_match_original_run_protocol": all(c["case_inputs_match_original_run_protocol"] for c in integrity.values()),
                           "all_copied_task_inputs_unchanged": all(c["copied_task_inputs_unchanged"] for c in integrity.values()),
                           "feature_group_disjoint_cases": [n for n, c in integrity.items() if not c["exact_feature_group_overlap"]],
                           "non_disjoint_cases": [n for n, c in integrity.items() if c["exact_feature_group_overlap"]]}})
    print(json.dumps({name: {method: value[cases[name]["metric"]] for method, value in cases[name]["overall"].items()}
                      for name in cases}, indent=2))


if __name__ == "__main__":
    main()
