#!/usr/bin/env python3
"""Summarize completed v13 artifacts without data, labels, training or API calls.

Reads the immutable comparison, final independent-reference JSON and saved
agent report/trial/refit/LLM-event metadata. It never imports agent code or ML
libraries. An LLM-origin model and a built-in mutation inheriting LLM code are
reported separately; provenance is not interpreted as a causal quality gain.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
MINIMIZE = {"rmse", "rmsle", "mae", "mse", "log_loss", "davies_bouldin"}


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hash(code):
    return hashlib.sha256(code.encode()).hexdigest() if isinstance(code, str) and code else None


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def improvement(value, baseline, metric):
    if not finite(value) or not finite(baseline):
        return None
    return baseline - value if metric in MINIMIZE else value - baseline


def clean(text):
    text = re.sub(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]+", r"\1[REDACTED]", text)
    return re.sub(r"\bsk-[A-Za-z0-9_-]{8,}\b", "[REDACTED]", text)


def decoded_response(text):
    """Parse public JSON response text; never execute generated feature code."""
    if not isinstance(text, str):
        return None
    for match in re.finditer(r"[\[{]", text):
        try:
            value, _ = json.JSONDecoder().raw_decode(text[match.start():])
            if isinstance(value, (dict, list)):
                return value
        except (ValueError, TypeError):
            continue
    return None


def response_codes(value):
    if isinstance(value, dict):
        if isinstance(value.get("feature_code"), str):
            yield value["feature_code"]
        if isinstance(value.get("candidate"), dict):
            yield from response_codes(value["candidate"])
        for candidate in value.get("candidates", []):
            if isinstance(candidate, dict) and isinstance(candidate.get("feature_code"), str):
                yield candidate["feature_code"]


def trace_llm_provenance(report, trials, events):
    """Attribute selected weights through direct origin, lineage and code SHA."""
    indexed = {r["trial_id"]: r for r in trials if isinstance(r, dict) and r.get("trial_id")}
    api_code_calls = defaultdict(list)
    requests = {e.get("call") for e in events if e.get("event") == "request"}
    for event in events:
        if (event.get("event") == "response" and event.get("status") == "ok"
                and event.get("call") in requests and event.get("response_model")):
            for code in response_codes(decoded_response(event.get("response"))):
                api_code_calls[code_hash(code)].append({"call": event.get("call"), "purpose": event.get("purpose")})
    accepted_codes = set()
    for event in events:
        if event.get("event") in {"feature_code", "repair_proposal"}:
            candidate = event.get("candidate") or {}
            value = code_hash(candidate.get("feature_code"))
            if value and not candidate.get("feature_code_rejected"):
                accepted_codes.add(value)
        elif event.get("event") == "proposals":
            for candidate in event.get("accepted", []):
                value = code_hash(candidate.get("feature_code"))
                if value:
                    accepted_codes.add(value)
    trained_sources = defaultdict(list)
    for record in indexed.values():
        value = code_hash(record.get("candidate", {}).get("feature_code"))
        if (record.get("origin") == "llm" and record.get("status") == "ok" and record.get("training_completed")
                and record.get("feature_applied") and value == record.get("feature_code_sha256")):
            trained_sources[value].append(record["trial_id"])
    verified = set(api_code_calls) & accepted_codes & set(trained_sources)
    direct_weight = code_weight = descendant_weight = union_weight = 0.
    members, missing_selected = [], []
    for selected in (report.get("selection") or {}).get("members", []):
        trial_id = selected.get("trial_id")
        record = indexed.get(trial_id, {})
        if not record:
            missing_selected.append(trial_id)
        candidate = record.get("candidate", selected.get("candidate", {}))
        weight = float(selected.get("weight", 0))
        direct = record.get("origin") == "llm"
        value = code_hash(candidate.get("feature_code"))
        carries_code = value in verified
        ancestors, visited = [], {trial_id}
        parent = candidate.get("parent_id")
        while parent and parent not in visited:
            visited.add(parent)
            source = indexed.get(parent)
            if source is None:
                break
            ancestors.append({"trial_id": parent, "origin": source.get("origin")})
            parent = source.get("candidate", {}).get("parent_id")
        descendant = not direct and any(a["origin"] == "llm" for a in ancestors)
        direct_weight += weight if direct else 0.
        code_weight += weight if carries_code else 0.
        descendant_weight += weight if descendant else 0.
        union_weight += weight if direct or carries_code or descendant else 0.
        members.append({"trial_id": trial_id, "family": candidate.get("family"), "weight": weight,
                        "direct_llm_origin": direct, "builtin_descendant_of_llm": descendant,
                        "verified_llm_generated_code": carries_code, "feature_code_sha256": value,
                        "feature_delta": record.get("feature_delta"), "ancestors": ancestors,
                        "code_source_trials": trained_sources.get(value, []),
                        "code_source_api_calls": api_code_calls.get(value, [])})
    return {"direct_llm_weight": direct_weight, "verified_llm_code_weight": code_weight,
            "builtin_llm_descendant_weight": descendant_weight, "any_llm_provenance_weight": union_weight,
            "verified_generated_code_hashes": sorted(verified), "selected_members": members,
            "missing_selected_trial_records": missing_selected,
            "limitation": "Overlapping code/direct/descendant weights are not additive. Provenance does not prove causal quality improvement."}


def saved_run_artifacts(comparison_path, case, mode):
    if Path(case).name != case or case in {".", ".."} or mode not in {"offline", "adaptive"}:
        raise ValueError("Unsafe case or mode path")
    root = comparison_path.resolve().parent
    task = root / "runs" / mode / case / "task"
    if not task.resolve().is_relative_to(root):
        raise ValueError("Run task resolves outside the comparison root")
    result = {"available": False, "report": {}, "trials": [], "refits": [], "events": [], "source_sha256": {}}
    report_path = task / "frankenml_report.json"
    if not report_path.is_file():
        result["error"] = "Saved report unavailable; total trial counts and inherited provenance remain unknown"
        return result
    if not report_path.resolve().is_relative_to(task.resolve()):
        raise ValueError("Report resolves outside task")
    report = read(report_path)
    work = Path(report.get("run_directory", ""))
    if not work.is_absolute() or not work.resolve().is_relative_to(task.resolve()):
        raise ValueError("Saved report points outside its task")
    result.update(available=True, report=report)
    result["source_sha256"][str(report_path)] = digest(report_path)
    for key, filename in (("trials", "trials.json"), ("refits", "refits.json"), ("events", "llm_events.jsonl")):
        path = work / filename
        if not path.is_file():
            continue
        if not path.resolve().is_relative_to(task.resolve()):
            raise ValueError("Saved artifact resolves outside task")
        values = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if key == "events" else read(path)
        if not isinstance(values, list):
            raise ValueError("Malformed saved trial or event list")
        result[key] = values
        result["source_sha256"][str(path)] = digest(path)
    expected = report.get("trials_attempted")
    if not (work / "trials.json").is_file() or (expected is not None and len(result["trials"]) != expected):
        result["available"] = False
        result["error"] = "Saved trial metadata missing or inconsistent with report; trial/provenance totals are unknown"
    return result


def count_if(records, predicate):
    return sum(bool(predicate(record)) for record in records)


def mode_summary(mode, saved):
    audit = mode.get("llm_audit", {})
    usage = audit.get("usage", {})
    failures = mode.get("failure_diagnostics", {})
    trials, refits = saved["trials"], saved["refits"]
    provenance = trace_llm_provenance(saved["report"], trials, saved["events"]) if saved["available"] else None
    all_trials = len(trials) if saved["available"] else None
    trial_success = count_if(trials, lambda r: r.get("status") == "ok") if saved["available"] else None
    counts = {"api_attempts": usage.get("calls_attempted", usage.get("calls")),
              "http_successes": usage.get("http_successful_calls"), "schema_valid_responses": usage.get("successful_calls"),
              "real_responses_audited": audit.get("real_responses"), "proposals_accepted": usage.get("proposals_accepted"),
              "llm_trials_attempted": audit.get("llm_trials"), "llm_trials_trained": audit.get("trained_llm_trials"),
              "all_trials_attempted": all_trials, "all_trials_successful": trial_success,
              "full_refits_attempted": len(refits) if saved["available"] else None,
              "full_refits_successful": count_if(refits, lambda r: r.get("status") == "ok") if saved["available"] else None,
              "generated_code_trained": audit.get("generated_feature_trained_trials"),
              "changed_generated_code_trained": audit.get("changed_generated_feature_trained_trials"),
              "verified_generated_code_hashes": len(provenance["verified_generated_code_hashes"]) if provenance else None,
              "feedback_entries": len(audit.get("feedback_evidence", [])),
              "feedback_distinct_trials": len({r["trial_id"] for r in audit.get("feedback_evidence", [])}),
              "diagnostic_feedback_trials": len(audit.get("diagnostic_feedback_trial_ids", [])),
              "execution_failure_feedback_trials": len(audit.get("execution_failure_feedback_trial_ids", [])),
              "repair_feedback_requests": len(audit.get("repair_error_feedback", [])),
              "api_error_responses": len(failures.get("api_errors", [])),
              "failed_trials": len(failures.get("failed_trials", [])),
              "trained_llm_trials_with_prior_measured_parent": audit.get("trained_llm_trials_with_prior_measured_parent")}
    selected_families = Counter()
    for member in (provenance or {}).get("selected_members", []):
        selected_families[member["family"]] += member["weight"]
    return {"passed": mode.get("passed") is True, "eligible": audit.get("eligible"),
            "outer_metrics": mode.get("outer_metrics", {}), "wall_seconds": mode.get("wall_seconds"),
            "llm_wall_seconds": usage.get("wall_seconds"), "counts": counts,
            "tokens": {"input_observed_including_cache": usage.get("prompt_tokens_observed"),
                       "output_observed": usage.get("completion_tokens_observed"),
                       "cached_input_observed": usage.get("cache_read_input_tokens_observed"),
                       "calls_without_complete_usage": usage.get("calls_without_complete_usage"),
                       "output_budget_charged": usage.get("output_budget_charged")},
            "models": {"requested": usage.get("model_requested", usage.get("requested_model")),
                       "observed": usage.get("response_models_observed", [])},
            "calls_by_purpose": usage.get("calls_by_purpose", {}), "gates": audit.get("gates", {}),
            "family_trials_successful": dict(Counter(r.get("candidate", {}).get("family") for r in trials if r.get("status") == "ok")),
            "selected_family_weights": dict(selected_families), "direct_llm_weight_harness": audit.get("selected_llm_weight"),
            "provenance": provenance, "lineage": audit.get("lineage", []), "failure_diagnostics": failures,
            "evaluation_error": mode.get("error"), "saved_artifacts_error": saved.get("error"),
            "source_sha256": saved["source_sha256"]}


def reference_summary(reference, metric):
    primary = reference.get("primary_method", reference.get("winner"))
    metric_value = reference.get("outer_metrics", {}).get(metric)
    secondary = reference.get("all_predeclared_methods", {})
    observed = [(method, scores.get(metric)) for method, scores in secondary.items() if finite(scores.get(metric))]
    best = ((min if metric in MINIMIZE else max)(observed, key=lambda item: item[1])) if observed else None
    run = reference.get("run_result", {})
    receipt = run.get("prediction_freeze", {})
    failures = []
    for trial in reference.get("trials", []):
        if not trial.get("completed"):
            failures.append({"method": trial.get("recipe"), "error": trial.get("error"), "returncode": trial.get("returncode")})
    for trial in receipt.get("details", {}).get("candidates", []):
        if trial.get("completed") is False:
            failures.append({"method": trial.get("method"), "error": trial.get("error")})
    recipes = reference.get("protocol", {}).get("recipes", [])
    return {"passed": reference.get("passed") is True, "primary_method": primary, "primary_metric": metric_value,
            "primary_selected_using_outer": reference.get("primary_selected_using_outer", False),
            "all_predeclared_methods": secondary,
            "best_observed_secondary_method": best[0] if best else None,
            "best_observed_secondary_metric": best[1] if best else None,
            "secondary_interpretation": "Descriptive outer maximum/minimum among preregistered methods; never substituted for the preselected primary",
            "wall_seconds": reference.get("wall_seconds", run.get("wall_seconds")),
            "contains_text_recipes": any(recipe.get("family") == "text" for recipe in recipes),
            "failed_candidates": failures, "error": reference.get("error", run.get("failure_reason")),
            "full_refit_complete": reference.get("full", {}).get("fit", {}).get("full_refit_complete", receipt.get("completed"))}


def load_reference(root, case):
    paths = [root / branch / case / "result.json" for branch in ("supervised", "special")]
    paths.append(root / case / "result.json")
    matches = [p for p in paths if p.is_file()]
    if len(matches) != 1:
        raise ValueError("Exactly one final reference result is required for " + case)
    path = matches[0]
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Reference result resolves outside its root")
    value = read(path)
    if value.get("case") != case or "passed" not in value:
        raise ValueError("Reference result is incomplete or belongs to another case")
    return value, path


def aggregate_mode(rows, mode):
    selected = [row["modes"][mode] for row in rows]
    counts = {}
    for key in sorted({k for item in selected for k in item["counts"]}):
        values = [item["counts"].get(key) for item in selected]
        counts[key] = sum(v for v in values if finite(v)) if all(finite(v) for v in values) else None
    tokens = {}
    for key in sorted({k for item in selected for k in item["tokens"]}):
        values = [item["tokens"].get(key) for item in selected]
        tokens[key] = {"observed_sum": sum(v for v in values if finite(v)),
                       "runs_with_field": sum(finite(v) for v in values), "runs_total": len(values)}
    return {"runs": len(selected), "passed": sum(item["passed"] for item in selected), "counts": counts,
            "tokens": tokens, "total_wall_seconds": sum(item["wall_seconds"] or 0 for item in selected),
            "total_llm_wall_seconds": sum(item["llm_wall_seconds"] or 0 for item in selected)}


def summarize(comparison_path, references_root):
    comparison = read(comparison_path)
    if not isinstance(comparison.get("cases"), list) or not comparison["cases"]:
        raise ValueError("A completed nonempty benchmark comparison is required")
    cases, sources = [], {str(comparison_path.resolve()): digest(comparison_path)}
    for original in comparison["cases"]:
        name, metric, task_type = original["case"], original["metric"], original["task_type"]
        if set(original.get("modes", {})) != {"offline", "adaptive"}:
            raise ValueError("Both completed modes are required for " + name)
        reference_raw, reference_path = load_reference(references_root, name)
        sources[str(reference_path.resolve())] = digest(reference_path)
        reference = reference_summary(reference_raw, metric)
        modes = {mode: mode_summary(values, saved_run_artifacts(comparison_path, name, mode))
                 for mode, values in original["modes"].items()}
        for values in modes.values():
            sources.update(values.pop("source_sha256"))
        off, on = (modes[mode]["outer_metrics"].get(metric) for mode in ("offline", "adaptive"))
        gain = improvement(on, off, metric)
        ref_gain = improvement(on, reference["primary_metric"], metric)
        family = task_type + ("_with_text" if reference["contains_text_recipes"] else "")
        cases.append({"case": name, "task_type": task_type, "task_family": family, "metric": metric,
                      "direction": "minimize" if metric in MINIMIZE else "maximize", "modes": modes, "reference": reference,
                      "same_inner_split": original.get("same_inner_split") is True,
                      "llm_eligible": modes["adaptive"]["eligible"] is True,
                      "paired_evidence_valid": all(m["passed"] for m in modes.values()) and original.get("same_inner_split") is True,
                      "adaptive_improvement_over_offline": gain,
                      "adaptive_relative_loss_reduction": gain / off if metric in MINIMIZE and finite(gain) and off else None,
                      "adaptive_improvement_over_primary_reference": ref_gain,
                      "adaptive_improvement_over_best_observed_secondary": improvement(on, reference["best_observed_secondary_metric"], metric)})
    families = {}
    for family in sorted({row["task_family"] for row in cases}):
        members = [row for row in cases if row["task_family"] == family]
        eligible = [r for r in members if r["llm_eligible"] and r["paired_evidence_valid"] and finite(r["adaptive_improvement_over_offline"])]
        families[family] = {"cases": [row["case"] for row in members], "valid_llm_pairs": len(eligible),
                            "wins": sum(r["adaptive_improvement_over_offline"] > 1e-12 for r in eligible),
                            "ties": sum(abs(r["adaptive_improvement_over_offline"]) <= 1e-12 for r in eligible),
                            "losses": sum(r["adaptive_improvement_over_offline"] < -1e-12 for r in eligible),
                            "primary_reference_comparisons": [{"case": r["case"], "metric": r["metric"],
                                "improvement_positive": r["adaptive_improvement_over_primary_reference"],
                                "evidence_valid": r["modes"]["adaptive"]["passed"] and r["reference"]["passed"]} for r in members],
                            "metric_values_not_pooled": True}
    return {"created_utc": datetime.now(timezone.utc).isoformat(), "comparison_passed": comparison.get("passed"),
            "suite_gates": comparison.get("suite_gates", {}), "archive_sha256": comparison.get("archive_sha256"),
            "protocol_sha256": comparison.get("protocol_sha256"), "sources_sha256": sources,
            "cases": cases, "task_families": families,
            "totals": {mode: aggregate_mode(cases, mode) for mode in ("offline", "adaptive")},
            "all_reference_runs_passed": all(row["reference"]["passed"] for row in cases),
            "anomaly_limitation": "Anomaly route has no supervised inner quality signal and intentionally disables LLM. Its duplicated modes measure the fixed label-free pipeline, not LLM self-improvement.",
            "limitations": ["One fixed outer split per task; no confidence intervals, repeated-seed or statistical-significance claim",
                            "Independent fixed portfolios are strong local references, not global SOTA or comparable public leaderboard submissions",
                            "Secondary reference best scores are observed outer diagnostics; primary recipes remain selected before outer evaluation",
                            "Direct-origin weight excludes built-in mutations inheriting LLM-generated code; provenance categories overlap",
                            "LLM-derived ancestry or generated-code weight does not prove a causal improvement; judge the complete paired outer run separately",
                            "Input tokens include provider-reported cached tokens; cache counts are not added twice; unknown usage is never replaced by zero",
                            "A failed agency gate can coexist with valid numerical predictions; such rows remain visible and are excluded from valid-LLM win/loss totals",
                            "Differently scaled metrics and heterogeneous tasks are not averaged into a synthetic competition score"]}


def number(value, digits=6, signed=False):
    return (f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}") if finite(value) else "—"


def cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def markdown(summary):
    lines = ["# Проверка агента с LLM на новых задачах", "",
             f"Замороженный архив: `{summary['archive_sha256']}`. Все значения прочитаны из сохранённых результатов; новых обучений и оценок нет.", "",
             "Положительная Δ означает улучшение LLM относительно указанного сравнения. Reference — заранее выбранный независимый основной метод.", "",
             "| Задача | Тип | Метрика | Без LLM | LLM | Δ к offline ↑ | Reference | Δ к reference ↑ | Проверки |",
             "|---|---|---|---:|---:|---:|---:|---:|---|"]
    for row in summary["cases"]:
        metric = row["metric"]
        off, on = (row["modes"][mode]["outer_metrics"].get(metric) for mode in ("offline", "adaptive"))
        status = "PASS" if row["paired_evidence_valid"] and row["reference"]["passed"] else "FAIL; см. причины"
        if not row["llm_eligible"]:
            status += "; LLM выключен"
        lines.append("| " + " | ".join(map(cell, [row["case"], row["task_family"], metric,
            number(off), number(on), number(row["adaptive_improvement_over_offline"], signed=True),
            number(row["reference"]["primary_metric"]), number(row["adaptive_improvement_over_primary_reference"], signed=True), status])) + " |")
    lines += ["", "Свидетельства работы LLM и происхождение финального ансамбля:", "",
              "| Задача | API успешно / попыток | LLM fits | Изменённый код: fits / SHA | Feedback trials | Токены input / output | Вес direct LLM | Вес LLM-кода | Вес любого LLM происхождения |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summary["cases"]:
        mode = row["modes"]["adaptive"]
        counts, tokens, provenance = mode["counts"], mode["tokens"], mode["provenance"] or {}
        lines.append("| " + " | ".join(map(cell, [row["case"],
            f"{counts['schema_valid_responses']} / {counts['api_attempts']}", counts["llm_trials_trained"],
            f"{counts['changed_generated_code_trained']} / {counts['verified_generated_code_hashes']}", counts["feedback_distinct_trials"],
            f"{tokens['input_observed_including_cache']} / {tokens['output_observed']}",
            number(provenance.get("direct_llm_weight"), 3), number(provenance.get("verified_llm_code_weight"), 3),
            number(provenance.get("any_llm_provenance_weight"), 3)])) + " |")
    lines += ["", "Веса происхождения пересекаются. Builtin-потомок с кодом, который создала LLM, не теряется из учёта; происхождение само по себе не доказывает прирост качества.", "",
              "Сравнение по семействам задач (только валидные пары с включённой LLM; шкалы метрик не смешиваются):", ""]
    for family, values in summary["task_families"].items():
        lines.append(f"- {family}: {values['valid_llm_pairs']} валидных пар; победы / равенства / ухудшения: {values['wins']} / {values['ties']} / {values['losses']}.")
    lines += ["", "Вторичные независимые методы — диагностические результаты, основной метод по ним не переизбирается:", "",
              "| Задача | Метод | Роль | Внешняя метрика |", "|---|---|---|---:|"]
    for row in summary["cases"]:
        reference = row["reference"]
        methods = reference["all_predeclared_methods"] or {reference["primary_method"]: {row["metric"]: reference["primary_metric"]}}
        for method, scores in methods.items():
            lines.append("| " + " | ".join(map(cell, [row["case"], method,
                "основной, выбран до outer" if method == reference["primary_method"] else "вторичный, diagnostic only",
                number(scores.get(row["metric"]))])) + " |")
    lines += ["", "Ошибки и неполные проверки:", ""]
    errors = 0
    for row in summary["cases"]:
        for mode_name, mode in row["modes"].items():
            failure = mode["failure_diagnostics"]
            parts = failure.get("failed_checks", []) + failure.get("failed_llm_gates", [])
            if parts or mode["evaluation_error"] or mode["saved_artifacts_error"]:
                lines.append(f"- {row['case']} / {mode_name}: " + cell(", ".join(parts) or mode["evaluation_error"] or mode["saved_artifacts_error"]))
                errors += 1
            if mode["counts"]["failed_trials"] or mode["counts"]["api_error_responses"]:
                lines.append(f"- {row['case']} / {mode_name}: failed trials={mode['counts']['failed_trials']}, API errors={mode['counts']['api_error_responses']}; детали сохранены в JSON.")
                errors += 1
        if not row["reference"]["passed"] or row["reference"]["failed_candidates"]:
            lines.append(f"- {row['case']} / reference: " + cell(row["reference"]["error"] or f"failed candidates={len(row['reference']['failed_candidates'])}"))
            errors += 1
    if not errors:
        lines.append("- В сохранённых отчётах ошибок обучения, API и проверок не зафиксировано.")
    lines += ["", "Ограничение поиска аномалий: " + summary["anomaly_limitation"], "", "Ограничения выводов:", ""]
    lines += ["- " + limitation for limitation in summary["limitations"]]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, default=ROOT / "experiments/v13_llm/holdout/comparison.json")
    parser.add_argument("--references-root", type=Path, default=ROOT / "experiments/v13_llm/references")
    parser.add_argument("--output-json", type=Path, default=ROOT / "experiments/v13_llm/summary.json")
    parser.add_argument("--output-md", type=Path, default=ROOT / "experiments/v13_llm/summary.md")
    args = parser.parse_args()
    for destination in (args.output_json, args.output_md):
        if destination.exists():
            raise FileExistsError("Summary outputs already exist; choose new paths for an additional audit")
    summary = summarize(args.comparison, args.references_root)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(clean(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)) + "\n")
    args.output_md.write_text(clean(markdown(summary)))
    print(json.dumps({"cases": len(summary["cases"]), "comparison_passed": summary["comparison_passed"],
                      "references_passed": summary["all_reference_runs_passed"], "json": str(args.output_json), "markdown": str(args.output_md)}))


if __name__ == "__main__":
    main()
