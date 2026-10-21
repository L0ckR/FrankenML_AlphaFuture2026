"""Audit executed LLM proposals using saved INTERNAL JSON evidence only.

Usage:
    python benchmarks/llm_components.py RUN_OR_WORK_DIR --output analysis.json

Without --output, JSON goes to stdout and the short summary goes to stderr.
This program imports no production modules, trains nothing, and reads neither
datasets, predictions, provider logs, credentials, nor outer-result files.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile


MINIMIZE = {"rmse", "mae", "rmsle", "log_loss"}
MAXIMIZE = {"r2", "macro_f1", "weighted_f1", "f1", "accuracy", "balanced_accuracy", "roc_auc", "pr_auc"}
ALLOWED_FILES = {"trials.json", "report.json", "frankenml_report.json", "config.json", "selection.json", "refits.json", "request.json"}
ORIGINS = ("llm", "builtin", "unknown")
MISSING = {"__artifact_value_missing__": True}


def finite(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


class Reader:
    def __init__(self, root):
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise ValueError("Укажите каталог run или work")
        self.sources = {}

    def read(self, path, optional=False):
        path = Path(path).resolve()
        if not path.is_relative_to(self.root) or "sealed" in path.relative_to(self.root).parts:
            raise ValueError("JSON-артефакт находится вне указанного каталога")
        if path.name not in ALLOWED_FILES:
            raise ValueError(f"Неподдерживаемый входной артефакт: {path.name}")
        if not path.exists() and optional:
            return None
        if path.stat().st_size > 128 * 1024 * 1024:
            raise ValueError(f"Слишком большой JSON-артефакт: {path.name}")
        raw = path.read_bytes()
        value = json.loads(raw, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"Nonfinite JSON: {value}")))
        self.sources[str(path.relative_to(self.root))] = hashlib.sha256(raw).hexdigest()
        return value

    def locate_run(self):
        if (self.root / "trials.json").is_file():
            return self.root, None
        report = self.read(self.root / "frankenml_report.json", optional=True)
        if isinstance(report, dict) and report.get("run_directory"):
            # Use only the recorded basename inside the supplied work directory;
            # never follow a stored absolute path into a different experiment.
            name = Path(str(report["run_directory"])).name
            path = (self.root / "frankenml_runs" / name).resolve()
            if path.is_relative_to(self.root) and (path / "trials.json").is_file():
                return path, report
        choices = sorted(path.parent for path in (self.root / "frankenml_runs").glob("*/trials.json"))
        if len(choices) != 1:
            raise ValueError("Не найден однозначный run: укажите каталог с trials.json")
        return choices[0].resolve(), report


def origin(record, offline):
    values = {value for value in (record.get("origin"), record.get("candidate", {}).get("origin")) if value in {"llm", "builtin"}}
    if len(values) == 1:
        return values.pop(), "explicit_origin"
    if len(values) > 1:
        return "unknown", "conflicting_origin_fields"
    return ("builtin", "legacy_llm_disabled") if offline else ("unknown", "origin_not_recorded")


def code_hash(record):
    code = record.get("candidate", {}).get("feature_code")
    actual = hashlib.sha256(code.encode("utf-8")).hexdigest() if isinstance(code, str) and code else None
    stored = record.get("feature_code_sha256")
    if stored and actual and stored != actual:
        return None, "feature_code_hash_mismatch"
    return actual or stored, None


def recipe(candidate, program_hash):
    # These are executable candidate fields. Prose, origin and lineage are not
    # training settings. A feature request contributes only via executed code.
    result = {
        "family": candidate.get("family"), "params": candidate.get("params", {}),
        "features": candidate.get("features", {}),
        "target_transform": candidate.get("target_transform", "none"),
        "class_weight_power": candidate.get("class_weight_power", 0.0),
        "max_class_weight": candidate.get("max_class_weight", 100),
        "feature_code_sha256": program_hash,
    }
    if not isinstance(result["params"], dict) or not isinstance(result["features"], dict):
        raise ValueError("Сохранённый params/features должен быть объектом JSON")
    return result


def changed_components(left, right):
    changes = []
    for key in sorted(set(left) | set(right)):
        a, b = left.get(key, MISSING), right.get(key, MISSING)
        if key in {"params", "features"}:
            # One hyperparameter or one named feature block is one component.
            # A generated program is compared as a whole, never per formula.
            for name in sorted(set(a) | set(b)):
                if canonical(a.get(name, MISSING)) != canonical(b.get(name, MISSING)):
                    changes.append(f"{key}.{name}")
        elif canonical(a) != canonical(b):
            changes.append(key)
    return changes


def trial_record(record, request, config, report, offline):
    candidate = record.get("candidate") or {}
    request = request or {}
    source, origin_evidence = origin(record, offline)
    program_hash, hash_error = code_hash(record)
    trained = record.get("training_completed") is True
    training_evidence = "explicit_training_completed"
    if "training_completed" not in record:
        trained = record.get("status") == "ok"
        training_evidence = "legacy_successful_trial" if trained else "not_confirmed"
    successful = trained and record.get("status") == "ok" and finite(record.get("score"))
    requested = bool(record.get("feature_requested", candidate.get("feature_request") or candidate.get("feature_code") or candidate.get("feature_code_rejected")))
    applied = record.get("feature_applied") is True and hash_error is None
    saved_recipe = recipe(candidate, program_hash)
    worker_recipe = recipe(request.get("candidate") or candidate, program_hash)
    candidate_consistent = saved_recipe == worker_recipe
    contexts = {
        "seed": request.get("seed", config.get("seed")),
        "split_hash": record.get("split_hash", report.get("split_hash")),
        "task_type": request.get("task_type", report.get("task_type")),
        "metric": request.get("metric", report.get("metric")),
        "n_classes": request.get("n_classes"),
        "threads": request.get("threads", config.get("threads", report.get("threads"))),
        "max_seconds": request.get("max_seconds"),
    }
    generated_ready = not program_hash or (applied and trained)
    view = {
        "trial_id": record["trial_id"], "parent_id": candidate.get("parent_id"),
        "origin": source, "origin_evidence": origin_evidence, "status": record.get("status"),
        "training_confirmed": trained, "training_evidence": training_evidence,
        "worker_started": record.get("worker_started"), "successful_scored_trial": successful,
        "score": record.get("score") if finite(record.get("score")) else None,
        "family": candidate.get("family"), "elapsed_seconds": record.get("elapsed_seconds"),
        "best_iteration": record.get("best_iteration"), "feature_requested": requested,
        "feature_source_present": bool(program_hash), "feature_code_sha256": program_hash,
        "feature_execution_attempted": record.get("feature_execution_attempted") is True,
        "feature_executed": record.get("feature_executed") is True,
        "feature_applied": applied, "feature_cached": record.get("feature_cached") is True,
        "feature_applied_to_trained_model": applied and trained,
        "feature_application_unverified": bool(program_hash) and "feature_applied" not in record,
        "feature_evidence_error": hash_error,
        "configured_recipe_sha256": digest(worker_recipe),
        "candidate_matches_worker_request": candidate_consistent,
        "request_artifact_present": bool(request), "execution_context": contexts,
        "cooperative_deadline_reached": (record.get("metadata") or {}).get("cooperative_deadline_reached"),
    }
    view["executed_idea_confirmed"] = successful and candidate_consistent and generated_ready and not hash_error and not (requested and not program_hash)
    return view, worker_recipe


def compare_parents(views, recipes):
    index = {view["trial_id"]: view for view in views}
    pairs, conditional_pairs, rejected = [], [], []
    for child in views:
        if child["origin"] != "llm":
            continue
        parent_id = child["parent_id"]
        parent = index.get(parent_id)
        reasons, controls, differences = [], [], []
        if not parent:
            reasons.append("parent_not_recorded" if parent_id else "no_parent_id")
        else:
            if not child["executed_idea_confirmed"] or not parent["executed_idea_confirmed"]:
                reasons.append("both_executions_and_scores_must_be_confirmed")
            for name, value in child["execution_context"].items():
                before = parent["execution_context"][name]
                if value is None or before is None:
                    controls.append({"field": name, "reason": "not_recorded"})
                elif value != before:
                    controls.append({"field": name, "reason": "different"})
            if controls:
                reasons.append("execution_controls_do_not_match")
            differences = changed_components(recipes[parent_id], recipes[child["trial_id"]])
            if len(differences) != 1:
                reasons.append("no_executable_setting_changed" if not differences else "more_than_one_component_changed")
            metric = child["execution_context"]["metric"]
            if metric not in MINIMIZE | MAXIMIZE:
                reasons.append("unknown_metric_direction")
        nonbinding_caps = False
        if parent and reasons == ["execution_controls_do_not_match"] and controls == [{"field": "max_seconds", "reason": "different"}]:
            parent_cap = parent["execution_context"]["max_seconds"]
            candidate_cap = child["execution_context"]["max_seconds"]
            times = (parent["elapsed_seconds"], child["elapsed_seconds"])
            nonbinding_caps = (
                finite(parent_cap) and finite(candidate_cap) and min(parent_cap, candidate_cap) > 0
                and parent["cooperative_deadline_reached"] is False
                and child["cooperative_deadline_reached"] is False
                and all(finite(value) and 0 <= value < 0.9 * min(parent_cap, candidate_cap) for value in times)
            )
        if reasons and not nonbinding_caps:
            rejected.append({"trial_id": child["trial_id"], "parent_id": parent_id,
                             "reasons": reasons, "changed_components": differences, "control_mismatches": controls})
            continue
        delta = parent["score"] - child["score"] if metric in MINIMIZE else child["score"] - parent["score"]
        comparison = {
            "parent_id": parent_id, "trial_id": child["trial_id"], "parent_origin": parent["origin"],
            "changed_component": differences[0], "metric": metric, "parent_score": parent["score"],
            "candidate_score": child["score"], "metric_improvement": delta,
            "parent_best_iteration": parent["best_iteration"], "candidate_best_iteration": child["best_iteration"],
            "execution_context": child["execution_context"], "status": "matched_configured_internal_contrast",
        }
        if nonbinding_caps:
            comparison.update(
                status="configuration_matched_with_nonbinding_time_caps",
                time_cap_evidence={
                    "parent_max_seconds": parent_cap, "candidate_max_seconds": candidate_cap,
                    "cap_difference_seconds": candidate_cap - parent_cap,
                    "parent_elapsed_seconds": times[0], "candidate_elapsed_seconds": times[1],
                    "conservative_elapsed_threshold_seconds": 0.9 * min(parent_cap, candidate_cap),
                    "both_cooperative_deadline_reached_false": True,
                },
            )
            conditional_pairs.append(comparison)
        else:
            pairs.append(comparison)
    return {
        "status": ("matched_configured_internal_contrasts" if pairs else
                   "no strict matched comparison; conditional configuration matches available" if conditional_pairs else
                   "no matched comparison"),
        "count": len(pairs), "pairs": pairs, "unmatched_llm_candidates": rejected,
        "conditional_count": len(conditional_pairs),
        "configuration_matched_with_nonbinding_time_caps": conditional_pairs,
        "interpretation": "Строгие пары: ровно один параметр/feature-блок/программа отличается, остальные настройки и контроли, включая seed, split и time allowance, совпадают. Условные пары отличаются также time caps: обе deadline flags явно false, каждый elapsed<0.9*min(caps); значения caps показаны отдельно. Library-internal defaults/clamps не всегда сериализованы. Число итераций early stopping — результат, не контроль. Обе группы — наблюдаемые внутренние сравнения, не независимая причинная оценка.",
    }


def ensemble_summary(selection, views, refits, final_report):
    if not isinstance(selection, dict) or not selection.get("members"):
        return {"status": "selection_not_recorded", "llm_weight": None, "quality_delta_due_to_llm": None}
    index = {view["trial_id"]: view for view in views}
    llm_programs = {view["feature_code_sha256"] for view in views if view["origin"] == "llm" and view["feature_applied_to_trained_model"] and view["feature_code_sha256"]}
    successful_refits = {str(row.get("trial_id", "")).removeprefix("refit_") for row in refits if row.get("status") == "ok" and str(row.get("trial_id", "")).startswith("refit_")}
    members, problems = [], []
    weights = dict.fromkeys(ORIGINS, 0.0)
    generated_weight = llm_program_weight = llm_refit_weight = 0.0
    for member in selection["members"]:
        trial_id, weight = member.get("trial_id"), member.get("weight")
        if not finite(weight) or weight < 0:
            problems.append("invalid_member_weight")
            continue
        view = index.get(trial_id)
        source = view["origin"] if view else "unknown"
        applied = bool(view and view["feature_applied_to_trained_model"])
        uses_llm_program = applied and view["feature_code_sha256"] in llm_programs
        if not view or not view["successful_scored_trial"]:
            problems.append("member_missing_or_not_successfully_scored")
        weights[source] += weight
        generated_weight += weight if applied else 0
        llm_program_weight += weight if uses_llm_program else 0
        llm_refit_weight += weight if source == "llm" and trial_id in successful_refits else 0
        members.append({"trial_id": trial_id, "origin": source, "weight": weight,
                        "generated_features_applied": applied, "uses_recorded_llm_program": uses_llm_program,
                        "full_data_refit_confirmed": trial_id in successful_refits})
    total = sum(weights.values())
    if not math.isclose(total, 1.0, rel_tol=1e-8, abs_tol=1e-8):
        problems.append("weights_do_not_sum_to_one")
    return {
        "status": "invalid_selection_evidence" if problems else "ok",
        "selection_stage": "final_report" if final_report else "last_saved_selection",
        "weight_sum": total, "weights_by_origin": weights, "llm_weight": weights["llm"],
        "generated_feature_weight": generated_weight, "recorded_llm_program_weight": llm_program_weight,
        "llm_weight_with_confirmed_full_refit": llm_refit_weight, "members": members,
        "problems": sorted(set(problems)), "quality_delta_due_to_llm": None,
        "interpretation": "Вес — участие в сохранённом ансамбле, не прирост качества. builtin-потомок с LLM-кодом остаётся builtin; вес такого кода показан отдельно. Наличие выполненного transform не доказывает изменение численных признаков. Качество refit здесь не оценивается.",
    }


def analyze(directory):
    reader = Reader(directory)
    run, work_report = reader.locate_run()
    report = reader.read(run / "report.json", optional=True) or work_report or {}
    config = reader.read(run / "config.json", optional=True) or {}
    trials = reader.read(run / "trials.json")
    if not isinstance(trials, list) or any(not isinstance(row, dict) for row in trials):
        raise ValueError("trials.json должен содержать список записей")
    saved_selection = reader.read(run / "selection.json", optional=True)
    selection = report.get("selection") or saved_selection
    refits = reader.read(run / "refits.json", optional=True) or []
    offline = config.get("llm") is False or report.get("llm_enabled") is False
    views, recipes, seen = [], {}, set()
    for row in trials:
        trial_id = row.get("trial_id")
        if not isinstance(trial_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", trial_id) or trial_id in seen:
            raise ValueError("Отсутствующий, небезопасный или повторный trial_id")
        seen.add(trial_id)
        request = reader.read(run / "trials" / trial_id / "request.json", optional=True)
        view, settings = trial_record(row, request, config, report, offline)
        views.append(view)
        recipes[trial_id] = settings
    groups = {}
    for source in ORIGINS:
        subset = [view for view in views if view["origin"] == source]
        executed = [view for view in subset if view["executed_idea_confirmed"]]
        groups[source] = {
            "attempted_trials": len(subset), "training_confirmed": sum(view["training_confirmed"] for view in subset),
            "successful_scored_trials": sum(view["successful_scored_trial"] for view in subset),
            "executed_ideas_confirmed": len(executed),
            "distinct_executed_recipes": len({view["configured_recipe_sha256"] for view in executed}),
            "feature_requests": sum(view["feature_requested"] for view in subset),
            "feature_execution_attempts": sum(view["feature_execution_attempted"] for view in subset),
            "fresh_feature_executions": sum(view["feature_executed"] for view in subset),
            "feature_applications_to_trained_models": sum(view["feature_applied_to_trained_model"] for view in subset),
            "cached_feature_applications": sum(view["feature_cached"] and view["feature_applied_to_trained_model"] for view in subset),
            "distinct_applied_programs": len({view["feature_code_sha256"] for view in subset if view["feature_applied_to_trained_model"] and view["feature_code_sha256"]}),
            "unverified_feature_application_trials": sum(view["feature_application_unverified"] for view in subset),
        }
    return {
        "analyzer": "frankenml.llm_components.v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_directory": str(reader.root), "run_directory": str(run), "metric": report.get("metric"),
        "task_type": report.get("task_type"), "evaluation_scope": "recorded_internal_validation_only",
        "origin_attribution": "Явный origin=llm|builtin; старые записи без origin считаются builtin только при явном llm=false. Иначе unknown.",
        "legacy_offline_evidence": offline, "trial_count": len(views), "by_origin": groups,
        "llm_executed_ideas": groups["llm"]["executed_ideas_confirmed"],
        "llm_distinct_executed_recipes": groups["llm"]["distinct_executed_recipes"],
        "llm_activity_reported": report.get("llm_activity"),
        "ensemble": ensemble_summary(selection, views, refits, bool(report.get("selection"))),
        "parent_comparisons": compare_parents(views, recipes), "trials": views,
        "limitations": [
            "Подтверждённая идея означает оценённое обучение LLM-кандидата; для generated code дополнительно нужны feature_applied и training_completed. HTTP-запрос или feature_request не считаются выполнением.",
            "Счётчики не доказывают полезность, уникальность научной идеи или изменение данных; distinct recipes означает различие записанных исполняемых конфигураций.",
            "Исходные ответы, массивы предсказаний и outer-результаты не читались. Прирост финального качества из происхождения и весов не выводится.",
        ],
        "sources_sha256": reader.sources,
    }


def short_summary(result):
    llm = result["by_origin"]["llm"]
    ensemble = result["ensemble"]
    weight = ensemble.get("llm_weight")
    weight_text = "неизвестен" if weight is None else f"{weight:.6f}"
    return (
        f"Trials: {result['trial_count']}; подтверждённые LLM-идеи: {result['llm_executed_ideas']}; "
        f"LLM-признаки в обученных моделях: {llm['feature_applications_to_trained_models']}; "
        f"вес LLM в ансамбле: {weight_text}; "
        f"matched comparisons: {result['parent_comparisons']['count']} "
        f"(условных с неактивными caps: {result['parent_comparisons']['conditional_count']}; "
        f"{result['parent_comparisons']['status']})."
    )


def main():
    parser = argparse.ArgumentParser(description="Вклад реально исполненных LLM-предложений по внутренним JSON-артефактам")
    parser.add_argument("directory", type=Path, help="Каталог run с trials.json либо work с frankenml_runs")
    parser.add_argument("--output", type=Path, help="Записать JSON сюда; без аргумента JSON печатается в stdout")
    args = parser.parse_args()
    result = analyze(args.directory)
    encoded = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(encoded, end="")
        print(short_summary(result), file=sys.stderr)
    else:
        output = args.output.resolve()
        if output.name in ALLOWED_FILES or output.suffix.lower() != ".json":
            raise ValueError("--output должен быть новым именем .json, не именем исходного артефакта")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=output.parent, prefix=".llm-components-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(encoded)
        try:
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
        print(short_summary(result))
        print(f"JSON: {output}")


if __name__ == "__main__":
    main()
