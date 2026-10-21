#!/usr/bin/env python3
"""Summarize two completed comparison JSONs, never raw data or evaluator arrays.

This is a report-only postprocessing tool. It imports no agent or benchmark
runner, calls no evaluator, and does not discover or read adjacent files.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re


MODES = ("previous_offline", "offline", "adaptive")
LOWER_IS_BETTER = {"rmse", "rmsle", "log_loss", "mae", "mse"}
HIGHER_IS_BETTER = {"roc_auc", "ndcg_at_10", "accuracy", "f1", "r2", "average_precision"}


def read_comparison(path):
    """Read only the explicitly supplied final JSON and retain its byte hash."""
    path = Path(path).resolve()
    if path.suffix != ".json":
        raise ValueError("Only explicit final comparison JSON files are accepted")
    raw = path.read_bytes()
    def invalid_constant(value):
        raise ValueError("Non-finite JSON constant: " + value)
    data = json.loads(raw, parse_constant=invalid_constant)
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise ValueError("Input is not a final comparison object")
    return data, {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}


def number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def clean_text(value, limit=1200):
    """Keep useful failure text without echoing obvious credential forms."""
    value = re.sub(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]+", r"\1[REDACTED]", str(value))
    value = re.sub(r"\b(?:oc_sk_|sk-)[A-Za-z0-9_-]{8,}\b", "[REDACTED]", value)
    return value[:limit]


def unique_cases(comparison, label):
    result = {}
    for row in comparison["cases"]:
        name = row.get("case") if isinstance(row, dict) else None
        if not isinstance(name, str) or not name or name in result:
            raise ValueError(label + " has a missing or repeated case identifier")
        result[name] = row
    return result


def positive_improvement(metric, candidate, baseline):
    if candidate is None or baseline is None:
        return None
    return (baseline - candidate) if metric in LOWER_IS_BETTER else (candidate - baseline)


def compact_failures(diagnostics):
    """No raw prompts, feature tables, provider headers, or tracebacks copied."""
    result = {}
    for key in ("failed_trials", "api_errors"):
        source = diagnostics.get(key, [])
        if not isinstance(source, list):
            source = []
        result[key] = [{k: clean_text(row[k]) if isinstance(row[k], str) else row[k]
                        for k in ("trial_id", "status", "origin", "call", "purpose", "http_status",
                                  "exception_type", "error", "elapsed_seconds", "family") if k in row}
                       for row in source if isinstance(row, dict)]
    return result


def llm_activity(mode):
    audit = mode.get("llm_audit", {})
    usage = audit.get("usage", {})
    counts = {key: number(usage.get(key)) for key in (
        "calls_attempted", "http_successful_calls", "successful_calls", "schema_errors",
        "truncated_responses", "prompt_tokens_observed", "completion_tokens_observed",
        "output_budget_charged", "calls_without_complete_usage")}
    if counts["calls_attempted"] is None:
        counts["calls_attempted"] = number(usage.get("calls"))
    failures = compact_failures(mode.get("failure_diagnostics", {}))
    return {"audit_passed": audit.get("passed") is True, "usage": counts,
            "failed_audit_gates": sorted(k for k, passed in audit.get("gates", {}).items() if passed is not True),
            "real_responses": number(audit.get("real_responses")),
            "trained_llm_trials": number(audit.get("trained_llm_trials")),
            "novel_llm_trials": number(audit.get("novel_relative_to_observed_builtin_trials")),
            "verified_claim_trials": number(audit.get("verified_evidence_claims_trained_trials")),
            "changed_generated_feature_trials": number(audit.get("changed_generated_feature_trained_trials")),
            "selected_llm_weight": number(audit.get("selected_llm_weight")),
            "selected_weight_scope": "direct_origin_only; excludes builtin descendants carrying LLM-generated code",
            "selected_llm_trial_ids": audit.get("selected_llm_trial_ids", []),
            "failed_claim_replay": [row for row in audit.get("trained_claim_replay", []) if row.get("passed") is not True],
            **failures}


def comparison_counts(rows, field):
    eligible = [row[field] for row in rows if row[field]["eligible"]]
    values = [item["improvement_positive"] for item in eligible]
    return {"eligible": len(values), "improved": sum(value > 0 for value in values),
            "worse": sum(value < 0 for value in values), "equal": sum(value == 0 for value in values),
            "excluded": len(rows) - len(values),
            "interpretation": "Signs on single fixed splits; no significance threshold or cross-metric average."}


def build_summary(agents, references):
    """Join primary references only; never choose a method from outer scores."""
    if not agents.get("protocol_sha256") or not agents.get("archive_sha256"):
        raise ValueError("Agent comparison has no sealed protocol/release identity")
    if (not references.get("protocol_sha256")
            or agents.get("reference_protocol_sha256") != references["protocol_sha256"]):
        raise ValueError("Agent and reference comparisons belong to different protocols")
    if agents.get("suite_gates", {}).get("all_reference_runs_completed_before_outer") is not True:
        raise ValueError("Final agent comparison does not attest the common completion barrier")
    source, controls = unique_cases(agents, "Agent comparison"), unique_cases(references, "Reference comparison")
    if len(source) != 4 or set(source) != set(controls):
        raise ValueError("The two comparisons must contain the same four frozen cases")
    rows = []
    for name, case in source.items():
        metric = case.get("metric")
        if metric not in LOWER_IS_BETTER | HIGHER_IS_BETTER:
            raise ValueError("Unknown metric direction: " + str(metric))
        if set(case.get("modes", {})) != set(MODES):
            raise ValueError("Every case requires exactly the three frozen agent modes")
        reference = controls[name]
        if reference.get("primary_selected_using_outer") is not False:
            raise ValueError("Primary reference must be selected without outer outcomes")
        ref_score = number(reference.get("outer_metrics", {}).get(metric))
        reference_valid = (reference.get("passed") is True and ref_score is not None
                           and isinstance(reference.get("primary_method"), str))
        reference_run = reference.get("run_result") or {}
        worker_failure = reference_run.get("worker_failure") or {}
        row = {"case": name, "task_type": case.get("task_type"), "metric": metric,
               "direction": "lower_is_better" if metric in LOWER_IS_BETTER else "higher_is_better",
               "reference": {"passed": reference_valid, "primary_method": reference.get("primary_method"),
                             "score": ref_score, "outer_metrics": reference.get("outer_metrics", {}),
                             "returncode": reference_run.get("returncode"),
                             "worker_error": clean_text(worker_failure.get("error", "")),
                             "all_predeclared_methods_descriptive_only": reference.get("all_predeclared_methods", {})},
               "same_current_inner_split": case.get("same_inner_split") is True, "modes": {}}
        for mode in MODES:
            item = case["modes"][mode]
            score = number(item.get("outer_metrics", {}).get(metric))
            valid = item.get("passed") is True and score is not None
            advantage = positive_improvement(metric, score, ref_score)
            row["modes"][mode] = {"passed": valid, "score": score,
                "outer_metrics": item.get("outer_metrics", {}), "wall_seconds": number(item.get("wall_seconds")),
                "score_error": clean_text(item["error"]) if item.get("error") else None,
                "reference_gap_positive_means_worse": -advantage if advantage is not None else None,
                "reference_comparison_eligible": valid and reference_valid,
                "failed_checks": item.get("failure_diagnostics", {}).get("failed_checks", []),
                "failed_trial_count": len(item.get("failure_diagnostics", {}).get("failed_trials", []))}
        for key, candidate, baseline, require_inner_pair in (
                ("adaptive_vs_offline", "adaptive", "offline", True),
                ("offline_vs_previous", "offline", "previous_offline", False),
                ("adaptive_vs_previous", "adaptive", "previous_offline", False)):
            current, previous = row["modes"][candidate], row["modes"][baseline]
            change = positive_improvement(metric, current["score"], previous["score"])
            row[key] = {"improvement_positive": change,
                        "eligible": current["passed"] and previous["passed"] and change is not None
                                    and (not require_inner_pair or row["same_current_inner_split"])}
        row["llm"] = llm_activity(case["modes"]["adaptive"])
        rows.append(row)
    paired = {key: comparison_counts(rows, key) for key in (
        "adaptive_vs_offline", "offline_vs_previous", "adaptive_vs_previous")}
    references_by_mode = {}
    for mode in MODES:
        values = [row["modes"][mode]["reference_gap_positive_means_worse"] for row in rows
                  if row["modes"][mode]["reference_comparison_eligible"]]
        references_by_mode[mode] = {"eligible": len(values), "better": sum(v < 0 for v in values),
                                    "worse": sum(v > 0 for v in values), "equal": sum(v == 0 for v in values),
                                    "excluded": len(rows) - len(values)}
    audited = sum(row["llm"]["audit_passed"] for row in rows)
    activity = {"cases_with_passed_audit": audited, "cases": len(rows),
                "direct_origin_selected_in_final_ensemble": sum((row["llm"]["selected_llm_weight"] or 0) > 0 for row in rows),
                "changed_generated_features_trained": sum(row["llm"]["changed_generated_feature_trials"] or 0 for row in rows)}
    complete = (agents.get("passed") is True and references.get("passed") is True
                and all(value is True for value in agents["suite_gates"].values())
                and all(row["reference"]["passed"] and all(mode["passed"] for mode in row["modes"].values())
                        and row["llm"]["audit_passed"] and row["same_current_inner_split"] for row in rows))
    paired_llm = paired["adaptive_vs_offline"]
    verdict = (f"Протокол {'пройден' if complete else 'не пройден полностью'}. "
               f"В допустимых парных сравнениях режим с LLM показал лучшую метрику на {paired_llm['improved']} из {paired_llm['eligible']} задач, "
               f"худшую на {paired_llm['worse']}, такую же на {paired_llm['equal']}; исключено {paired_llm['excluded']}. "
               f"Проверка реального исследовательского участия пройдена в {audited}/{len(rows)} случаях. "
               "Один split на задачу не подтверждает статистическую значимость, универсальный выигрыш, SOTA или уровень Kaggle Grandmaster.")
    limitations = list(dict.fromkeys(agents.get("limitations", []) + references.get("limitations", []) + [
        "This tool reads only the two final comparison JSONs and cannot independently re-audit their frozen inputs.",
        "Numeric scores from failed modes remain visible but are excluded from qualified win/loss counts.",
        "Positive reference gap means worse; gap units are the original metric, never cross-metric percentages.",
        "Secondary reference methods are descriptive; primary selection is never changed using outer outcomes.",
        "selected_llm_weight counts direct origin=llm only; builtin descendants may inherit LLM-generated code. See the separate code provenance audit. Neither weight measures causal quality contribution.",
        "No tuning or re-evaluation is performed by this report."]))
    return {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_passed": complete, "agent_protocol_sha256": agents["protocol_sha256"],
            "reference_protocol_sha256": references["protocol_sha256"],
            "archive_sha256": agents["archive_sha256"], "previous_archive_sha256": agents.get("previous_archive_sha256"),
            "suite_gates": agents.get("suite_gates", {}), "agent_evaluated_utc": agents.get("evaluated_utc"),
            "paired_comparisons": paired, "reference_comparisons": references_by_mode,
            "llm_activity": activity, "cases": rows, "verdict": verdict,
            "limitations": limitations, "outer_arrays_read_by_summarizer": False}


def cell(value):
    return clean_text(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def fmt(value, signed=False):
    return "—" if value is None else format(value, "+.6f" if signed else ".6f")


def markdown(summary):
    lines = ["# V15: итоговая проверка агента", "", summary["verdict"], "",
             "| Задача / метрика | v14 offline | v15 offline | v15 LLM | Primary reference | Изменение LLM к offline, плюс лучше | Отставание LLM от reference, плюс хуже |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    def score(item):
        return fmt(item["score"]) + (" †" if not item["passed"] else "")
    for row in summary["cases"]:
        modes = row["modes"]
        direction = "↓" if row["direction"] == "lower_is_better" else "↑"
        pair = row["adaptive_vs_offline"]
        lines.append("| " + " | ".join([cell(row["case"] + " / " + row["metric"] + " " + direction),
            *(score(modes[mode]) for mode in MODES), score(row["reference"]),
            fmt(pair["improvement_positive"], True) + (" †" if not pair["eligible"] else ""),
            fmt(modes["adaptive"]["reference_gap_positive_means_worse"], True)
            + (" †" if not modes["adaptive"]["reference_comparison_eligible"] else "")]) + " |")
    lines += ["", "† Не пройдены условия протокола или отсутствует результат; численное значение показано для диагностики и не учитывается как подтверждённая победа. Δ и gap указаны в единицах исходной метрики; усреднения разных метрик нет.", "",
              "| Задача | API попыток / HTTP OK / schema OK | Обучено LLM / новые / verified claims | Trials с изменившим признаки кодом | Вес прямых предложений LLM | Audit |",
              "|---|---:|---:|---:|---:|---|"]
    def count(value):
        return "?" if value is None else str(value)
    for row in summary["cases"]:
        llm = row["llm"]
        usage = llm["usage"]
        lines.append("| " + " | ".join([cell(row["case"]),
            " / ".join(count(usage[k]) for k in ("calls_attempted", "http_successful_calls", "successful_calls")),
            " / ".join(count(llm[k]) for k in ("trained_llm_trials", "novel_llm_trials", "verified_claim_trials")),
            count(llm["changed_generated_feature_trials"]), fmt(llm["selected_llm_weight"]),
            "PASS" if llm["audit_passed"] else "FAIL"]) + " |")
    lines += ["", "Primary recipes выбраны до внешней оценки; вторичные методы не заменяют их по результату. Вес прямых предложений учитывает только origin=llm: встроенные потомки также могут наследовать код LLM. Происхождение кода проверено отдельным аудитом; ни один из этих весов не измеряет причинный вклад в качество.", ""]
    for row in summary["cases"]:
        llm = row["llm"]
        lines.append(f"- **{cell(row['case'])}**: primary `{cell(row['reference']['primary_method'])}`. "
                     f"Ошибки API: {len(llm['api_errors'])}; неудачные trials: {len(llm['failed_trials'])}. "
                     f"Проваленные audit gates: {', '.join(map(cell, llm['failed_audit_gates'])) or 'нет'}.")
        for mode, values in row["modes"].items():
            if not values["passed"]:
                lines.append(f"  - {mode}: проваленные checks: {', '.join(map(cell, values['failed_checks'])) or 'нет данных'}; "
                             f"ошибка score: {cell(values['score_error'] or 'нет')}.")
        if not row["reference"]["passed"]:
            lines.append(f"  - Reference: exit {cell(row['reference']['returncode'])}; {cell(row['reference']['worker_error'])}.")
        for error in llm["api_errors"] + llm["failed_trials"]:
            descriptor = error.get("trial_id", "API call " + str(error.get("call", "?")))
            lines.append(f"  - {cell(descriptor)}: {cell(error.get('purpose', error.get('status', '')))} "
                         f"{cell(error.get('exception_type', ''))} — {cell(error.get('error', 'без текста ошибки'))}")
    failed = [key for key, value in summary["suite_gates"].items() if value is not True]
    lines += ["", "Проваленные общие gates: " + (", ".join(map(cell, failed)) or "нет") + ".", "",
              "Ограничения: один фиксированный holdout на задачу; LLM API может быть недетерминированным; reference ограничены общим CPU-бюджетом. Внешнее качество аномалий доступно только после завершения всех запусков. Наличие инструментов и проверенных цитат не удостоверяет свободные причинные объяснения LLM. Boosters и уровень Grandmaster этой проверкой не установлены.", "",
              "Источники отчёта:", ""]
    for label, source in summary.get("source_comparisons", {}).items():
        lines.append(f"- {cell(label)}: [{cell(Path(source['path']).name)}]({source['path']}); SHA256 `{source['sha256']}`.")
    lines += ["", "Отчёт не читает внешние массивы меток, CSV, prediction arrays, model files или credentials и не запускает обучение/оценку."]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-comparison", type=Path, required=True)
    parser.add_argument("--reference-comparison", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_root.resolve()
    targets = (output / "summary.json", output / "summary.md")
    if any(path.exists() for path in targets):
        raise FileExistsError("Summary already exists; choose a new output directory")
    agents, agent_source = read_comparison(args.agent_comparison)
    references, reference_source = read_comparison(args.reference_comparison)
    summary = build_summary(agents, references)
    summary["source_comparisons"] = {"agents": agent_source, "references": reference_source}
    output.mkdir(parents=True, exist_ok=True)
    targets[0].write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    targets[1].write_text(markdown(summary), encoding="utf-8")
    print(json.dumps({"summary": str(targets[0]), "markdown": str(targets[1]),
                      "protocol_passed": summary["protocol_passed"], "outer_arrays_read": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
