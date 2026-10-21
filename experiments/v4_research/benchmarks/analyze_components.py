"""Extract INTERNAL component comparisons from completed run JSON artifacts.

No model fitting, production imports, dataset reads, prediction reads, sealed
labels, or outer-result reads. The optional recommendation is a LOCAL SELECTION
PROXY, never the organizer's public score.

Example:
    .venv/bin/python benchmarks/analyze_components.py \
        --tags eval_portfolio eval_greedy eval_graph \
        --output docs/internal_components.json
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile


TASKS = ("regression", "classification")
METRICS = {"regression": "rmse", "classification": "macro_f1"}
FORMULA = "0.5 * (max(0, 1-RMSE/RMSE_control) + max(0, (MacroF1-F1_control)/(1-F1_control)))"
METADATA_KEYS = {
    "hypothesis", "parent_id", "reference_ids", "changed_component",
    "feature_request", "feature_code_rejected", "id",
}
ALLOWED_JSON = {"trials.json", "selection.json", "refits.json", "config.json",
                "report.json", "selection_rule.json"}


def number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number; got {value!r}")
    return float(value)


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-10)


def improvement(before, after, metric):
    return before - after if metric == "rmse" else after - before


def signature(candidate, *, remove_history=False):
    """Compare executed recipes, excluding explanatory graph metadata."""
    recipe = {key: copy.deepcopy(value) for key, value in candidate.items()
              if key not in METADATA_KEYS}
    recipe.setdefault("params", {})
    recipe.setdefault("features", {})
    recipe.setdefault("class_weight_power", 0.0)
    recipe.setdefault("target_transform", "none")
    if not recipe.get("feature_code"):
        recipe.pop("feature_code", None)
    if remove_history:
        recipe["features"].pop("temporal_history", None)
    return json.dumps(recipe, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def recipe_hash(candidate, *, remove_history=False):
    return hashlib.sha256(signature(candidate, remove_history=remove_history).encode()).hexdigest()[:20]


def initial_control(trials, family):
    for trial in trials:
        candidate = trial.get("candidate", {})
        if (candidate.get("family") == family
                and candidate.get("changed_component") in {None, "draft"}
                and not candidate.get("parent_id")
                and not candidate.get("feature_code")
                and not candidate.get("features", {}).get("temporal_history")
                and candidate.get("target_transform", "none") == "none"):
            return trial
    return None


def trial_view(trial):
    if trial is None:
        return None
    candidate = trial.get("candidate", {})
    return {
        "trial_id": trial.get("trial_id"), "status": trial.get("status"),
        "family": candidate.get("family"), "score": trial.get("score"),
        "elapsed_seconds": trial.get("elapsed_seconds"),
        "best_iteration": trial.get("best_iteration"),
        "stored_fingerprint": trial.get("fingerprint"),
        "recipe_hash": recipe_hash(candidate), "params": candidate.get("params", {}),
        "features": candidate.get("features", {}),
        "class_weight_power": candidate.get("class_weight_power", 0.0),
        "target_transform": candidate.get("target_transform", "none"),
        "split_hash": trial.get("split_hash"),
        "cooperative_deadline_reached": trial.get("metadata", {}).get("cooperative_deadline_reached"),
    }


class ArtifactReader:
    def __init__(self, benchmark_dir):
        self.root = Path(benchmark_dir).resolve()
        self.sources = {}

    def read(self, path):
        path = Path(path).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"Input is outside the benchmark directory: {path}")
        relative = path.relative_to(self.root)
        if "sealed" in relative.parts or path.name == "outer_results.json":
            raise ValueError("Sealed labels and outer results are forbidden inputs")
        if path.name not in ALLOWED_JSON and not re.fullmatch(r"[A-Za-z0-9_-]+_summary\.json", path.name):
            raise ValueError(f"Unsupported input artifact: {relative}")
        raw = path.read_bytes()
        result = json.loads(raw)
        self.sources[str(relative)] = hashlib.sha256(raw).hexdigest()
        return result

    def run_directory(self, row, tag):
        # Stored absolute paths survive relocation via the same task/tag/run ID.
        recorded = Path(row.get("run_directory", ""))
        candidates = [recorded if recorded.is_absolute() else self.root.parent / recorded]
        candidates.append(self.root / "work" / row["task"] / tag / "frankenml_runs" / recorded.name)
        for path in candidates:
            resolved = path.resolve()
            if (resolved.is_relative_to(self.root / "work" / row["task"] / tag)
                    and resolved.is_dir() and (resolved / "report.json").is_file()):
                return resolved
        raise ValueError(f"Cannot resolve the completed run directory for {tag}/{row['task']}")


def temporal_ablations(trials, metric):
    if metric != "rmse":
        return {"status": "not_applicable", "families": {}}
    families = {}
    for family in ("lightgbm", "catboost"):
        control = initial_control(trials, family)
        histories = [trial for trial in trials
                     if trial.get("candidate", {}).get("family") == family
                     and trial.get("candidate", {}).get("features", {}).get("temporal_history")]
        pairs = []
        for history in histories:
            if control is None or signature(history["candidate"], remove_history=True) != signature(control["candidate"]):
                continue
            evaluated = control.get("status") == history.get("status") == "ok"
            gain = reduction = None
            if evaluated:
                baseline = number(control.get("score"), "temporal control score")
                score = number(history.get("score"), "temporal-history score")
                gain = improvement(baseline, score, metric)
                reduction = gain / baseline if baseline > 0 else None
            pairs.append({
                "control": trial_view(control), "with_temporal_history": trial_view(history),
                "comparison_status": "observed_internal_contrast" if evaluated else "candidate_failed",
                "only_recipe_difference": "features.temporal_history",
                "same_split": control.get("split_hash") == history.get("split_hash"),
                "metric_improvement": gain, "relative_rmse_reduction": reduction,
            })
        families[family] = {
            "control": trial_view(control),
            "status": "matched" if pairs else "no_exact_matched_history_trial",
            "pairs": pairs,
            "unmatched_history_trials": [h.get("trial_id") for h in histories
                                          if not any(p["with_temporal_history"]["trial_id"] == h.get("trial_id") for p in pairs)],
        }
    return {"status": "internal_only", "families": families,
            "interpretation": "Exact recipe match after removing temporal_history; seed/split are fixed within the run. Early stopping may select different iteration counts. This is an observed internal comparison, not an independent causal estimate."}


def selection_stages(selection, trials, metric):
    successful = [trial for trial in trials if trial.get("status") == "ok"]
    if not successful:
        raise ValueError("A completed analyzed run must contain a successful trial")
    for trial in successful:
        number(trial.get("score"), f"score of {trial.get('trial_id')}")
    best = min(successful, key=lambda trial: trial["score"]) if metric == "rmse" else max(successful, key=lambda trial: trial["score"])
    single = number(selection.get("single_best_score"), "single_best_score")
    if not close(single, best["score"]):
        raise ValueError("selection.single_best_score disagrees with successful trials")
    final = number(selection.get("score"), "selection.score")
    post = selection.get("postprocess") or {"kind": "identity"}
    applied = post.get("kind", "identity") != "identity"
    reconstructed = False
    if applied:
        if not post.get("accepted"):
            raise ValueError("Non-identity postprocessing lacks an acceptance record")
        utility_gain = number(post.get("validation_gain"), "applied postprocessing.validation_gain")
        # validation_gain is a gain in utility, so its sign depends on the metric.
        convex = final + utility_gain if metric == "rmse" else final - utility_gain
        reconstructed = True
    else:
        utility_gain = 0.0
        convex = final
    members = selection.get("members", [])
    if not members:
        raise ValueError("Selection has no ensemble members")
    known_ids = {trial["trial_id"] for trial in successful}
    if any(member.get("trial_id") not in known_ids for member in members):
        raise ValueError("Selection references a missing or unsuccessful trial")
    weights = [number(member.get("weight"), "ensemble weight") for member in members]
    if any(weight < 0 for weight in weights) or not close(sum(weights), 1.0):
        raise ValueError("Selection weights must be nonnegative and sum to one")
    return {
        "best_single": trial_view(best),
        "best_single_score": single,
        "convex_ensemble_score": convex,
        "convex_score_source": "reconstructed_from_final_score_and_applied_validation_gain" if reconstructed else "final_score_with_identity_postprocessing",
        "convex_improvement_over_best_single": improvement(single, convex, metric),
        "postprocessed_score": final, "postprocess_applied": applied,
        "postprocess_improvement": utility_gain,
        "postprocess_record": post,
        "selected_member_count": len(members),
        "members": [{"trial_id": member["trial_id"], "weight": member["weight"],
                     "family": member.get("candidate", {}).get("family"),
                     "best_iteration": member.get("best_iteration")} for member in members],
        "interpretation": "All three scores use the same repeatedly consulted INTERNAL validation. A rejected proposal's validation_gain is not subtracted from the ensemble score. Full-refit quality is not measured here.",
    }


def refit_summary(refits, selection, config, report, runtime, artifact_present):
    members = selection.get("members", [])
    weights = {member["trial_id"]: number(member["weight"], "member weight") for member in members}
    records = []
    applied = set()
    for record in refits:
        trial_id = str(record.get("trial_id", ""))
        original = trial_id.removeprefix("refit_")
        matched = original in weights and trial_id.startswith("refit_")
        success = record.get("status") == "ok"
        if matched and success:
            applied.add(original)
        records.append({"refit_id": trial_id, "original_trial_id": original if matched else None,
                        "status": record.get("status"), "elapsed_seconds": number(record.get("elapsed_seconds"), "refit seconds"),
                        "best_iteration": record.get("best_iteration"),
                        "selected_weight": weights.get(original) if matched else None})
    total = sum(record["elapsed_seconds"] for record in records)
    successful_seconds = sum(record["elapsed_seconds"] for record in records if record["status"] == "ok")
    wall = number(runtime.get("wall_seconds"), "total measured wall time")
    covered_weight = sum(weights[trial_id] for trial_id in applied)
    inner_rows = report.get("split", {}).get("n_train")
    full_rows = report.get("training_rows")
    return {
        "enabled": bool(config.get("refit")), "refits_artifact_present": artifact_present,
        "selected_member_count": len(members), "attempted_count": len(records),
        "successful_worker_count": sum(record["status"] == "ok" for record in records),
        "successful_selected_member_count": len(applied),
        "reused_validation_member_count": len(members) - len(applied),
        "successful_refit_weight": covered_weight,
        "all_selected_members_refitted": len(applied) == len(members),
        "total_refit_elapsed_seconds": total, "successful_refit_elapsed_seconds": successful_seconds,
        "refit_fraction_of_run_wall_time": total / wall if wall > 0 else None,
        "inner_training_rows": inner_rows, "full_training_rows": full_rows,
        "additional_training_rows": full_rows - inner_rows if isinstance(full_rows, int) and isinstance(inner_rows, int) else None,
        "records": records, "quality_delta": None,
        "interpretation": "Refit evidence measures completed work and elapsed time, including worker startup/serialization. No held-out labels remain for an independent full-refit quality estimate; no quality benefit is inferred from count, coverage, or time.",
    }


def load_runs(reader, tags):
    results = []
    for tag in tags:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
            raise ValueError(f"Invalid experiment tag: {tag!r}")
        rows = reader.read(reader.root / f"{tag}_summary.json")
        if not isinstance(rows, list) or len(rows) != len(TASKS) or {row.get("task") for row in rows} != set(TASKS):
            raise ValueError(f"{tag} does not contain both completed task summaries")
        for task in TASKS:
            row = next(row for row in rows if row["task"] == task)
            runtime = row.get("runtime", {})
            if row.get("returncode") != 0 or runtime.get("status") != "completed" or runtime.get("returncode") != 0:
                raise ValueError(f"{tag}/{task} is not a successfully completed run")
            directory = reader.run_directory(row, tag)
            report = reader.read(directory / "report.json")
            config = reader.read(directory / "config.json")
            trials = reader.read(directory / "trials.json")
            selection = reader.read(directory / "selection.json")
            refit_file = directory / "refits.json"
            refits = reader.read(refit_file) if refit_file.is_file() else []
            if report.get("metric") != METRICS[task]:
                raise ValueError(f"Unsupported public analysis metric: {report.get('metric')!r}")
            if report.get("evaluation_kind") != "internal_validation_only":
                raise ValueError("Run report is not marked as internal validation")
            if report.get("policy") != row.get("policy") or config.get("policy") != row.get("policy"):
                raise ValueError("Policy disagrees between summary, report and configuration")
            if not close(number(selection.get("score"), "selection score"), number(row.get("internal_score"), "summary internal score")):
                raise ValueError(f"{tag}/{task}: selection and summary scores disagree")
            validation = report.get("split", {})
            if validation.get("split_hash") != row.get("validation", {}).get("split_hash"):
                raise ValueError(f"{tag}/{task}: inner split hashes disagree")
            trial_hashes = {trial.get("split_hash") for trial in trials}
            if len(trial_hashes) != 1 or None in trial_hashes:
                raise ValueError(f"{tag}/{task}: trials do not use one recorded validation split")
            control = initial_control(trials, "lightgbm")
            stages = selection_stages(selection, trials, METRICS[task])
            results.append({
                "tag": tag, "task": task, "policy": row["policy"], "metric": METRICS[task],
                "metric_direction": "minimize" if task == "regression" else "maximize",
                "run_directory": str(directory.relative_to(reader.root)),
                "source_sha256": row.get("code_sha256"), "source_sha256_after": row.get("code_sha256_after"),
                "config": config, "runtime": runtime,
                "validation": {key: validation.get(key) for key in ("kind", "seed", "split_hash", "n_train", "n_valid", "duplicate_overlap")},
                "trial_split_hash": next(iter(trial_hashes)),
                "trials_attempted": len(trials), "trials_successful": sum(trial.get("status") == "ok" for trial in trials),
                "total_trial_elapsed_seconds": sum(number(trial.get("elapsed_seconds"), "trial seconds") for trial in trials),
                "first_lightgbm_control": trial_view(control),
                "first_lightgbm_signature": signature(control["candidate"]) if control else None,
                "temporal_history": temporal_ablations(trials, METRICS[task]),
                "selection_stages": stages,
                "refit": refit_summary(refits, selection, config, report, runtime, refit_file.is_file()),
            })
    return results


def common_controls(runs, tags):
    output = {}
    for task in TASKS:
        parts = [next(run for run in runs if run["tag"] == tag and run["task"] == task) for tag in tags]
        controls = [run["first_lightgbm_control"] for run in parts]
        problems = []
        if any(control is None or control.get("status") != "ok" for control in controls):
            problems.append("A first initial LightGBM control is missing or failed; a later model is not substituted.")
        signatures = {run["first_lightgbm_signature"] for run in parts}
        if len(signatures) != 1 or None in signatures:
            problems.append("First LightGBM executed recipes differ across tags.")
        scores = [number(control["score"], "first control score") for control in controls if control and control.get("status") == "ok"]
        if scores and any(not close(score, scores[0]) for score in scores):
            problems.append("First control scores differ; one common denominator is not established.")
        output[task] = {
            "status": "shared" if not problems else "unavailable", "problems": problems,
            "score": scores[0] if scores and not problems else None,
            "recipe_hash": controls[0].get("recipe_hash") if controls and controls[0] and not problems else None,
            "by_tag": {tag: control for tag, control in zip(tags, controls)},
            "interpretation": "First initial LightGBM with the same executed recipe and matching INTERNAL score; not the organizer baseline.",
        }
    return output


def local_proxy(reader, runs, tags, controls):
    path = reader.root / "selection_rule.json"
    answer = {"label": "LOCAL SELECTION PROXY — NOT OFFICIAL SCORE", "official_score": None,
              "scale": "0 to 1", "recommended_tag": None, "rows": []}
    if not path.is_file():
        return {**answer, "status": "no_selection_rule", "reason": "No recommendation is made without a recorded selection rule."}
    rule = reader.read(path)
    answer["recorded_rule"] = rule
    problems = []
    if re.sub(r"\s+", "", str(rule.get("formula", ""))) != re.sub(r"\s+", "", FORMULA):
        return {**answer, "status": "unsupported_selection_rule", "reason": "The formula is not the explicitly supported local proxy; arbitrary expressions are never evaluated."}
    if not rule.get("declared_before_outer_reveal"):
        problems.append("The rule is not recorded as declared before outer reveal.")
    tie = re.search(r"(?:<=|≤)\s*([0-9]*\.?[0-9]+)", str(rule.get("tie_rule", "")))
    if not tie or "wall time" not in str(rule.get("tie_rule", "")).lower():
        return {**answer, "status": "unsupported_tie_rule", "reason": "Expected a numeric tolerance and total measured wall time tie-break."}
    tolerance = float(tie.group(1))
    source_hashes = {run["source_sha256"] for run in runs}
    if len(source_hashes) != 1 or None in source_hashes:
        problems.append("Compared runs do not share one production code hash.")
    for run in runs:
        if run["source_sha256_after"] != run["source_sha256"]:
            problems.append(f"{run['tag']}/{run['task']}: source hash changed or lacks after-run evidence.")
        for key, rule_key in (("seconds", "per_task_budget_seconds"), ("max_trials", "max_trials"), ("seed", "seed")):
            if rule_key in rule and run["config"].get(key) != rule[rule_key]:
                problems.append(f"{run['tag']}/{run['task']}: {key} differs from the declared rule.")
    resource_keys = ("seconds", "threads", "memory_mb", "seed", "max_trials", "llm", "refit", "ensemble", "trial_seconds", "max_models")
    for key in resource_keys:
        if len({json.dumps(run["config"].get(key), sort_keys=True) for run in runs}) != 1:
            problems.append(f"Compared runs use different {key} settings.")
    for task in TASKS:
        parts = [run for run in runs if run["task"] == task]
        splits = {(run["validation"]["split_hash"], run["trial_split_hash"]) for run in parts}
        if len(splits) != 1 or any(None in pair for pair in splits):
            problems.append(f"{task}: compared runs use different inner splits.")
        if controls[task]["status"] != "shared":
            problems.extend(f"{task}: {problem}" for problem in controls[task]["problems"])
    policy_by_tag = {}
    for tag in tags:
        policies = {run["policy"] for run in runs if run["tag"] == tag}
        if len(policies) != 1:
            problems.append(f"{tag}: one common policy was not used for both tasks.")
        else:
            policy_by_tag[tag] = next(iter(policies))
    expected = set(rule.get("policies", []))
    if expected and set(policy_by_tag.values()) != expected:
        problems.append("Supplied completed tags do not cover exactly the predeclared policy set.")
    r_control, f_control = controls["regression"]["score"], controls["classification"]["score"]
    answer.update(formula=FORMULA, tie_tolerance=tolerance,
                  denominators={"rmse_control": r_control, "macro_f1_control": f_control})
    if r_control is None or f_control is None or r_control <= 0 or not 0 <= f_control < 1:
        problems.append("The common control does not provide valid proxy denominators.")
    else:
        for tag in tags:
            pair = {run["task"]: run for run in runs if run["tag"] == tag}
            rmse = pair["regression"]["selection_stages"]["postprocessed_score"]
            f1 = pair["classification"]["selection_stages"]["postprocessed_score"]
            reg_gain = max(0.0, 1.0 - rmse / r_control)
            cls_gain = max(0.0, (f1 - f_control) / (1.0 - f_control))
            answer["rows"].append({"tag": tag, "policy": policy_by_tag.get(tag),
                                   "internal_rmse": rmse, "internal_macro_f1": f1,
                                   "relative_rmse_reduction_clipped": reg_gain,
                                   "remaining_error_normalized_f1_gain_clipped": cls_gain,
                                   "local_selection_proxy": .5 * (reg_gain + cls_gain),
                                   "total_measured_wall_seconds": sum(number(run["runtime"].get("wall_seconds"), "run wall time") for run in pair.values())})
    answer["rows"].sort(key=lambda row: (-row["local_selection_proxy"], row["total_measured_wall_seconds"], row["tag"]))
    if problems:
        answer.update(status="recommendation_blocked", problems=list(dict.fromkeys(problems)))
    else:
        maximum = answer["rows"][0]["local_selection_proxy"]
        tied = [row for row in answer["rows"] if maximum - row["local_selection_proxy"] <= tolerance + 1e-12]
        chosen = min(tied, key=lambda row: (row["total_measured_wall_seconds"], row["tag"]))
        answer.update(status="recommended_from_internal_metrics_only", recommended_tag=chosen["tag"],
                      recommended_policy=chosen["policy"], candidates_within_tie_tolerance=[row["tag"] for row in tied],
                      tie_rule_applied=len(tied) > 1,
                      recommendation_basis="Highest recorded local proxy; within tolerance of the maximum choose lower measured total wall time. The outer result is neither read nor used.")
    return answer


def analyze(benchmark_dir, tags):
    if not tags or len(tags) != len(set(tags)):
        raise ValueError("Provide at least one unique completed experiment tag")
    reader = ArtifactReader(benchmark_dir)
    runs = load_runs(reader, tags)
    controls = common_controls(runs, tags)
    proxy = local_proxy(reader, runs, tags, controls)
    stage_rows, temporal_rows, refit_rows = [], [], []
    for run in runs:
        stage = run["selection_stages"]
        stage_rows.append({"tag": run["tag"], "task": run["task"], "metric": run["metric"],
                           "first_lightgbm": (run["first_lightgbm_control"] or {}).get("score"),
                           "best_single": stage["best_single_score"], "convex_ensemble": stage["convex_ensemble_score"],
                           "after_postprocess": stage["postprocessed_score"],
                           "convex_improvement": stage["convex_improvement_over_best_single"],
                           "postprocess_improvement": stage["postprocess_improvement"],
                           "postprocess_applied": stage["postprocess_applied"], "selected_members": stage["selected_member_count"]})
        for family, ablation in run["temporal_history"].get("families", {}).items():
            for pair in ablation["pairs"]:
                temporal_rows.append({"tag": run["tag"], "task": run["task"], "family": family,
                                      "control_trial": pair["control"]["trial_id"], "history_trial": pair["with_temporal_history"]["trial_id"],
                                      "control_rmse": pair["control"]["score"], "history_rmse": pair["with_temporal_history"]["score"],
                                      "rmse_improvement": pair["metric_improvement"], "relative_rmse_reduction": pair["relative_rmse_reduction"],
                                      "status": pair["comparison_status"]})
        refit_rows.append({"tag": run["tag"], "task": run["task"], **{key: run["refit"][key] for key in (
            "selected_member_count", "attempted_count", "successful_selected_member_count", "successful_refit_weight",
            "total_refit_elapsed_seconds", "refit_fraction_of_run_wall_time", "additional_training_rows", "quality_delta")}})
        run.pop("first_lightgbm_signature", None)
    return {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "analysis_kind": "internal_component_comparisons", "label": "INTERNAL ONLY — NOT OFFICIAL SCORE",
        "tags": tags, "official_score": None,
        "data_access": {"json_artifacts_only": True, "training_performed": False,
                        "prediction_arrays_read": False, "dataset_rows_read": False,
                        "sealed_labels_read": False, "outer_results_read": False},
        "common_first_lightgbm_controls": controls,
        "tables": {"selection_stages": stage_rows, "matched_temporal_history": temporal_rows,
                   "refit_work": refit_rows, "local_selection_proxy": proxy["rows"]},
        "local_selection": proxy, "runs": runs,
        "limitations": [
            "These are observed contrasts from existing INTERNAL trials, not fresh controlled experiments or independent generalization estimates.",
            "A missing exact temporal-history pair is reported as untested, never replaced by a differently tuned model or another run's outcome.",
            "Different early-stopping iterations or a deadline can mediate a feature contrast; the recorded iteration and deadline fields remain visible.",
            "Convex scores before applied postprocessing are reconstructed from recorded utility gains; predictions and labels are not rescored.",
            "Refit count/time/weight coverage does not measure a refit quality gain.",
            "Organizer baseline metrics are unavailable. The local proxy is not an official public or private score.",
        ],
        "source_artifacts_sha256": reader.sources,
    }


def save_report(path, report, benchmark_dir):
    path = Path(path).resolve()
    if path.suffix != ".json" or path.name in ALLOWED_JSON or path.name.endswith("_summary.json") or path.name == "outer_results.json" or "sealed" in path.parts:
        raise ValueError("Output must be a new analysis JSON path, not a run artifact or sealed/outer file")
    source_paths = {(Path(benchmark_dir) / relative).resolve() for relative in report["source_artifacts_sha256"]}
    if path in source_paths:
        raise ValueError("Refusing to overwrite a source artifact")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".component_analysis_", suffix=".json", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump(report, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tags", nargs="+", required=True, help="Completed experiments, each containing both public tasks")
    parser.add_argument("--benchmark-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, help="Default: <benchmark-dir>/internal_component_analysis.json")
    args = parser.parse_args()
    try:
        report = analyze(args.benchmark_dir, args.tags)
        output = save_report(args.output or args.benchmark_dir / "internal_component_analysis.json", report, args.benchmark_dir)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps({"output": str(output), "label": report["label"],
                      "runs_analyzed": len(report["runs"]), "local_selection_status": report["local_selection"]["status"],
                      "recommended_tag": report["local_selection"]["recommended_tag"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
