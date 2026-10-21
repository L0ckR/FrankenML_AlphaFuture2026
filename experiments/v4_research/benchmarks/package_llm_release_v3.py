"""Package v2 research evidence and the separately measured v3 platform solver.

No v2 full-public run is required or invented. V2's six primary runs retain their
original source SHA and verifier; the platform ZIP contains only the v3 source
used by the two new full-public runs. This tool performs no API call, training,
metric scoring, pickle loading, or raw-CSV copying.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
import zipfile

import build_llm_release as release
import llm_release_full_public as full_runner
import package_llm_release as previous

ROOT = Path(__file__).resolve().parents[1]
FINAL_REQUIRED = (
    "validation/source_change_manifest_v2.json",
    "validation/public_input_anonymous_access.json",
    "validation/public_input_provenance.json",
    "validation/approval_review_coder_v2.json",
    "validation/regression_llm2_legacy_ensemble_ablation.json",
    "validation/llm_usage_audit_final.json",
    "validation/platform_previous_zip_audit.json",
    "validation/current_drive_byte_comparison.json",
    "validation/requirements_submission_audit.json",
    "validation/requirements_previous_submission.patch",
    "validation/implementation_dependency_versions.json",
    "docs/sota_sources.md",
    "deliverables_llm/llm_comparison_v2.png",
    "deliverables_llm/llm_comparison_v2_data.json",
    "deliverables_llm/llm_comparison_v2_provenance.json",
)


def inspect_primary(build, payload):
    primary = release.primary_commitments(build["series"], build["primary"]["verification_path"])
    previous.require(primary == build["primary"], "Original v2 selection/provenance changed")
    protocol = previous.read_json(ROOT / "validation" / ("protocol_" + build["series"] + ".json"))
    inner = previous.read_json(ROOT / "benchmarks" / (build["series"] + "_inner_comparison.json"))
    outer = previous.read_json(ROOT / "benchmarks" / (build["series"] + "_development_comparison.json"))
    mapping = previous.primary_mapping(inner, outer)
    previous.require(mapping == primary["primary_variants"], "V2 primary variant mapping differs")
    source = build["benchmark_source_sha256"]
    runs = []
    for name, sha in primary["evidence_sha256"].items():
        payload.add_file(ROOT / name, expected_sha256=sha)
    for tag, variant in mapping.items():
        path = ROOT / "benchmarks" / (tag + "_summary.json")
        summary = previous.read_json(path)
        for row in previous.by_task(summary["runs"], tag).values():
            previous.require(row["tag"] == tag and row["variant"] == variant, "V2 row identity changed")
            runs.append(previous.inspect_run(row, summary["common_settings"], source, payload))
    verification = previous.read_json(ROOT / primary["verification_path"])
    previous.require(verification.get("successful_trial_scores_verified") == sum(row["successful_trial_count"] for row in runs),
                     "The primary verifier did not recompute every successful v2 trial score")
    reference = ROOT / "benchmarks/reference"
    manifest = previous.read_json(reference / "manifest.json")
    previous.require(manifest.get("series") == build["series"] and manifest.get("source_sha256") == source
                     and set(manifest.get("tags", [])) == set(mapping)
                     and verification.get("reference_manifest_sha256") == previous.digest(reference / "manifest.json"),
                     "Portable primary reference evidence changed after verification")
    payload.add_file(reference / "manifest.json")
    for item in [*manifest["files"], *manifest["artifact_files"]]:
        path = previous.required_file(item["path"])
        previous.require(path.stat().st_size == item["bytes"], "Committed primary evidence size changed")
        payload.add_file(path, expected_sha256=item["sha256"])
    for task in previous.TASKS:
        path = reference / (task + "_outer.npz")
        previous.require(previous.digest(path) == protocol["reference"]["tasks"][task]["outer_array_sha256"],
                         "Revealed primary outer bytes changed")
        payload.add_file(path)
        payload.add_file(reference / (task + "_inner.npz"))
    aborted = previous.inspect_aborted_v1(payload)
    previous.require(not set(mapping) & set(aborted["record"]["tags_excluded_from_primary_winner"]),
                     "Cancelled diagnostic tags entered final selection")
    pilots, pilot_provenance = previous.inspect_pilot(ROOT / "benchmarks/pilot_adaptive_r1_summary.json",
                                                      protocol, aborted, payload)
    coder = previous.inspect_coder_diagnostic(ROOT / "validation/coder_contract_v2", source, payload)
    return {"source_sha256": source, "source_snapshot": primary["benchmark_source_snapshot"],
            "baseline_source_sha256": previous.source_hash(ROOT / "benchmarks/baseline_source"),
            "protocol": protocol, "inner": inner, "outer": outer, "primary": mapping,
            "primary_runs": runs, "verification_path": primary["verification_path"],
            "pilot_runs": pilots, "pilot_provenance": pilot_provenance,
            "aborted_v1": aborted["runs"], "coder_diagnostic": coder}


def inspect_full_run(row, common, build, payload):
    label = str(row.get("tag")) + "/" + str(row.get("task"))
    source = build["release_source_sha256"]
    previous.require(row.get("task") in previous.TASKS and row.get("variant") == build["selected_variant"],
                     label + ": release task/mode differs")
    previous.require(row.get("status") == "completed" and row.get("completion_passed") is True
                     and row.get("returncode") == 0 and row.get("harness_timeout") is False,
                     label + ": release run did not complete")
    previous.verify_checks(row.get("gates"), full_runner.FULL_GATES, label)
    previous.require(set(row["gates"]) == full_runner.FULL_GATES, label + ": full gate inventory differs")
    previous.require(row.get("code_sha256") == row.get("code_sha256_after") == row.get("code_sha256_at_launch") == source,
                     label + ": release code provenance changed")
    previous.require(row.get("benchmark_source_sha256") == row.get("benchmark_source_sha256_after")
                     == build["benchmark_source_sha256"], label + ": historical v2 source was replaced")
    previous.require(row.get("actual_code_path") == build["actual_code_path"]
                     and row.get("process_working_directory") == build["release_source"],
                     label + ": executed source path differs")
    original_code = Path(row.get("actual_code_path_resolved", ""))
    previous.require(original_code.is_absolute() and original_code.name == "solution.py"
                     and original_code.parent.name == Path(build["release_source"]).name,
                     label + ": explicit launch path evidence is missing")
    expected_command = ["-B", "-u", build["actual_code_path"], row["task_directory"] + "/task.md"]
    previous.require(row.get("command_without_environment", [])[1:] == expected_command,
                     label + ": execution command differs from the release entrypoint")
    previous.require(row.get("behavioral_environment_overrides") == {}
                     and row.get("research_infrastructure_overrides") == release.INFRA_OVERRIDES,
                     label + ": selected behavior did not come from baked defaults")
    runtime = row.get("runtime") or {}
    previous.require(runtime.get("status") == "completed" and runtime.get("returncode") == 0
                     and previous.finite_number(runtime.get("wall_seconds"))
                     and 0 <= runtime["wall_seconds"] <= common["seconds"]
                     and runtime.get("budget_seconds") == common["seconds"], label + ": runtime/time budget failed")
    previous.require(runtime.get("threads") == 8 and 0 < len(set(runtime.get("affinity_cpus") or [])) <= 8,
                     label + ": CPU evidence failed")
    previous.require(runtime.get("memory_monitor_available") is True
                     and runtime.get("memory_limit_mb") == 6500
                     and previous.finite_number(runtime.get("peak_process_tree_rss_mb"))
                     and 0 < runtime["peak_process_tree_rss_mb"] <= 6500, label + ": memory evidence failed")
    directory = previous.local_path(row["task_directory"])
    previous.require(directory == ROOT / full_runner.WORK_PREFIX / row["task"] / row["tag"],
                     label + ": full task directory is not the isolated release path")
    run = previous.local_path(row["run_directory"])
    previous.require(run.parent == directory / "frankenml_runs", label + ": invalid canonical release run directory")
    evidence = row.get("evidence_sha256") or {}
    previous.require(bool(evidence), label + ": committed full evidence hashes are missing")
    for name, expected in evidence.items():
        path = previous.local_path(name)
        previous.require(path.is_relative_to(directory), label + ": full evidence escaped its task directory")
        payload.add_file(path, expected_sha256=expected)
    for name in ("frankenml_report.json", "frankenml_runtime.json", "task.md", "submission.csv", "data_dictionary.csv"):
        payload.add_file(directory / name)
    for name in (*previous.RUN_REQUIRED, "final_test_predictions.npz"):
        payload.add_file(run / name)
    report = previous.read_json(run / "report.json")
    previous.require(previous.read_json(directory / "frankenml_runtime.json") == runtime
                     and previous.digest(run / "report.json") == previous.digest(directory / "frankenml_report.json"),
                     label + ": canonical full report/runtime differs")
    previous.require(report.get("metric") == row.get("metric") and report.get("split_hash") == row.get("split_hash")
                     and report.get("training_rows") == row.get("training_rows")
                     and report.get("test_rows") == row.get("test_rows"), label + ": full task/split metadata differ")
    previous.require(previous.finite_number(row.get("internal_score"))
                     and (report.get("selection") or {}).get("score") == row["internal_score"],
                     label + ": reported internal selected score differs")
    mode = release.mode(build["selected_variant"])
    expected_config = {"seconds": 10620, "max_trials": 36, "threads": 8, "memory_mb": 6500,
                       "seed": 2026, "policy": "portfolio", "refit": True, "ensemble": True,
                       "llm": mode["llm_enabled"], "llm_loop": mode["loop"],
                       "llm_features": mode["features_enabled"], "llm_api_format": "anthropic_messages"}
    config = previous.read_json(run / "config.json")
    previous.require(all(config.get(name) == value for name, value in expected_config.items()),
                     label + ": actual release configuration differs from defaults plus infrastructure overrides")
    usage = report.get("llm_usage") or {}
    previous.require(all(usage.get(name) == value for name, value in (row.get("llm_usage") or {}).items()),
                     label + ": safe LLM usage differs from its original report")
    previous.require(usage.get("loop") == mode["loop"] and usage.get("features_enabled") == mode["features_enabled"]
                     and usage.get("api_format") == common["api_format"]
                     and usage.get("thinking_mode") == common["thinking_mode"]
                     and usage.get("proxy_enabled") is common["use_env_proxy"]
                     and usage.get("model_requested") == common["model_requested"], label + ": mode/transport differs")
    previous.require(usage.get("max_calls") == 8 and isinstance(usage.get("calls_attempted"), int)
                     and 0 <= usage["calls_attempted"] <= 8 and usage.get("max_output_tokens") == 18000
                     and previous.finite_number(usage.get("output_budget_charged"))
                     and 0 <= usage["output_budget_charged"] <= 18000, label + ": API budget failed")
    events = previous.read_events(run / "llm_events.jsonl")
    requests = [event for event in events if event.get("event") == "request"]
    responses = [event for event in events if event.get("event") == "response"]
    previous.require(len(requests) == len(responses) == usage["calls_attempted"]
                     and sum(event.get("status") == "ok" for event in responses) == usage["successful_calls"],
                     label + ": actual request/response count differs")
    previous.require(mode["llm_enabled"] or not requests, label + ": offline release contacted an LLM")
    submission = row.get("submission_validation") or {}
    previous.require(submission.get("valid") is True and submission.get("exact_identifier_order") is True
                     and submission.get("all_values_valid") is True and submission.get("rows") == row["test_rows"],
                     label + ": submission CSV validation failed")
    previous.require(previous.digest(directory / "submission.csv") == submission.get("sha256")
                     == row.get("submission_sha256"), label + ": submitted bytes changed")
    prediction = previous.local_path(row["prediction_artifact"])
    previous.require(prediction == run / "final_test_predictions.npz"
                     and previous.digest(prediction) == row.get("prediction_sha256")
                     and row.get("prediction_matches_submission") is True
                     and prediction.relative_to(ROOT).as_posix() in evidence,
                     label + ": full-refit prediction/CSV evidence changed")
    previous.require(row.get("official_test_metric") is None and row.get("independent_test") is False,
                     label + ": full public run incorrectly claims test quality")
    trials, refits = [previous.read_json(run / name) for name in ("trials.json", "refits.json")]
    previous.require(isinstance(trials, list) and isinstance(refits, list)
                     and 0 < len(trials) == report.get("trials_attempted") <= 36,
                     label + ": model trial count differs")
    for records, folder in ((trials, "trials"), (refits, "refits")):
        ids = set()
        for record in records:
            trial_id = record.get("trial_id")
            previous.require(isinstance(trial_id, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,199}", trial_id)
                             and trial_id not in ids, label + ": invalid/duplicate trial identifier")
            ids.add(trial_id)
            # Absolute historical record.path is never used as a locator.
            directory2 = run / folder / trial_id
            for name in ("candidate.json", "evidence.json"):
                payload.add_file(directory2 / name)
            previous.require(previous.read_json(directory2 / "candidate.json") == record["candidate"],
                             label + ": trial candidate changed")
            if record.get("status") == "ok":
                for name in ("predictions.npz", "request.json", "result.json", "execution.json", "trial_program.py"):
                    payload.add_file(directory2 / name)
                request = previous.read_json(directory2 / "request.json")
                previous.require(Path(request["package_root"]) == original_code.parent,
                                 label + ": worker imported a different release source")
            if record.get("candidate", {}).get("feature_code"):
                code = directory2 / "features.py"
                previous.require(previous.required_file(code).read_text(encoding="utf-8")
                                 == record["candidate"]["feature_code"], label + ": executed feature source differs")
                payload.add_file(code)
    members = (report.get("selection") or {}).get("members") or []
    by_id = {record["trial_id"]: record for record in refits}
    previous.require(bool(members) and all((by_id.get("refit_" + member["trial_id"]) or {}).get("status") == "ok"
                     and by_id["refit_" + member["trial_id"]].get("split_hash") == "full_training" for member in members),
                     label + ": not every selected member completed its all-training refit")
    previous.require(abs(sum(float(member["weight"]) for member in members) - 1.) <= 1e-10
                     and abs((row.get("refit_verification") or {}).get("successful_weight", 0) - 1.) <= 1e-10,
                     label + ": all-training refit weight differs")
    guard = (report.get("selection") or {}).get("selection_guard") or {}
    previous.require(guard == row.get("selection_guard") and guard.get("kind") == "final_only_builtin_pool_guard"
                     and previous.finite_number(guard.get("gain_vs_all_pool"))
                     and guard["gain_vs_all_pool"] >= -1e-10, label + ": final guard was absent or worsened its all-origin control")
    payload.add_tree(run, previous.RUN_EXTENSIONS)
    payload.add_file(ROOT / "benchmarks" / (row["tag"] + "_release_full_public_" + row["task"] + ".log"))
    return {"task": row["task"], "tag": row["tag"], "variant": row["variant"],
            "run_directory": run.relative_to(ROOT).as_posix(), "trial_count": len(trials),
            "successful_trial_count": sum(record["status"] == "ok" for record in trials),
            "selected_members": len(members), "refit_count": len(refits), "refit_weight": 1.,
            "api_requests": len(requests), "runtime_wall_seconds": runtime["wall_seconds"],
            "submission": directory / "submission.csv", "submission_sha256": submission["sha256"]}


def inspect_full(path, build, payload):
    path = previous.required_file(path)
    full = previous.read_json(path)
    linked = full.get("provenance") or {}
    previous.require(full.get("release_id") == "v3" and full.get("variant") == build["selected_variant"]
                     and full.get("variant_settings") == release.mode(build["selected_variant"]),
                     "The full-public series is not the selected v3 release")
    previous.require(linked.get("benchmark_source_sha256") == build["benchmark_source_sha256"]
                     and linked.get("release_source_sha256") == build["release_source_sha256"]
                     and linked.get("release_source") == build["release_source"]
                     and linked.get("actual_code_path") == build["actual_code_path"],
                     "Full-public execution used another source or conflated v2/v3 provenance")
    previous.require(linked.get("series") == build["series"] and linked.get("selected_tag") == build["selected_tag"]
                     and linked.get("selected_variant") == build["selected_variant"]
                     and linked.get("pre_outer_selected_tag") == build["primary"]["pre_outer_selected_tag"]
                     and linked.get("selection_stage") == "post_outer_development_selection",
                     "Full-public selection history differs")
    build_path = previous.local_path(linked["build_path"])
    previous.require(previous.digest(build_path) == linked.get("build_sha256"), "Full-public committed build changed")
    current_harness = previous.digest(Path(full_runner.__file__))
    previous.require(linked.get("release_full_harness_sha256") == current_harness
                     and linked.get("comparison_harness_sha256") == build["primary"]["comparison_harness_sha256"],
                     "The explicit release or original primary harness changed")
    for name, expected in linked.get("safe_helper_sha256", {}).items():
        previous.require(previous.digest(previous.required_file(name)) == expected, "Release runner helper changed")
    previous.require(linked.get("behavior_settings_source") == "baked_release_defaults"
                     and linked.get("research_infrastructure_overrides") == release.INFRA_OVERRIDES,
                     "Full-public behavior was supplied through unrecorded overrides")
    previous.require(linked.get("official_requirements_sha256") == release.OFFICIAL_REQUIREMENTS_SHA256
                     and linked.get("installed_used_package_versions") == build["requirements"]["used_runtime_package_versions"],
                     "Full-public installed used-package versions differ from the exact official manifest")
    previous.require(full.get("evaluation_scope") == full_runner.FULL_SCOPE
                     and full.get("independent_test") is False and full.get("official_test_metric") is None
                     and full.get("official_test_labels_loaded") is False
                     and full.get("sealed_or_outer_arrays_loaded") is False
                     and full.get("historical_v2_metrics_reassigned_to_release") is False,
                     "Full-public quality/access scope is incorrectly labelled")
    defaults = build["defaults"]
    common = full.get("common_settings") or {}
    expected = {"seconds": defaults["config"]["seconds"], "max_trials": defaults["config"]["max_trials"],
                "threads": 8, "memory_limit_mb": 6500, "seed": 2026, "policy": "portfolio",
                "refit": True, "ensemble": True, "temporal_history": True,
                "max_calls": defaults["planner"]["max_calls"], "max_output_tokens": defaults["planner"]["max_output_tokens"],
                **build["research_provider"]}
    previous.require(common == expected, "Full-public resource/API defaults differ")
    rows = []
    for row in previous.by_task(full.get("runs"), "v3 full-public").values():
        previous.require(row.get("tag") == full.get("tag") and row.get("release_full_harness_sha256_after") == current_harness,
                         "Full-public tag/harness changed during a task")
        reference = full["reference"]["tasks"][row["task"]]
        previous.require(row.get("input_sha256") == reference["input_sha256"]
                         and row.get("split_hash") == reference["expected_inner_split_hash"],
                         "Full-public input/split commitment differs")
        rows.append(inspect_full_run(row, common, build, payload))
    previous.require(full.get("total_calls_attempted") == sum(row["api_requests"] for row in rows),
                     "Full-public API aggregate differs")
    payload.add_file(path)
    payload.add_file(build_path)
    return full, rows, path.relative_to(ROOT).as_posix()


def inspect_context(args, payload):
    build = release.verify_build(args.build)
    context = inspect_primary(build, payload)
    full, full_runs, full_name = inspect_full(args.full_summary, build, payload)
    context.update(build=build, full=full, full_runs=full_runs, full_summary=full_name)
    for name in FINAL_REQUIRED:
        payload.add_file(ROOT / name)
    payload.add_file(ROOT / build["requirements"]["official_manifest_path"],
                     expected_sha256=release.OFFICIAL_REQUIREMENTS_SHA256)
    for name in (build["patch_path"], build["guard"]["manifest_path"], build["guard"]["test_report_path"],
                 build["guard"]["replay_report_path"], build["compatibility"]["manifest_path"],
                 build["compatibility"]["test_report_path"], build["compatibility"]["reviewed_patch_path"]):
        payload.add_file(ROOT / name)
    return context


def readme(context, *, platform=False):
    build = context["build"]
    command = "python solution.py task.md" if platform else "python " + build["actual_code_path"] + " /path/to/task.md"
    checks_command = "python -B benchmarks/package_llm_release_v3.py --check --full-summary " + context["full_summary"]
    primary_command = ("python -B benchmarks/verify_llm_results.py . --series " + build["series"]
                       + " --tags " + " ".join(context["primary"]) + " --expected-source-sha256 "
                       + build["benchmark_source_sha256"] + " --output ../llm_primary_verification_check.json")
    return f"""# FrankenML v3: автоматический запуск платформой

Платформа автоматически запускает solution.py из platform ZIP и передаёт путь
к описанию задачи первым позиционным аргументом. Ручная настройка не требуется.
Выбранный режим по умолчанию: **{build['selected_variant']}**. Одинаковый код и
настройки используются для обеих задач.
{'Эквивалентный вызов для справки:' if platform else 'Для справки: эквивалентный вызов итоговой версии из research ZIP:'}

    {command}

Переменные OPENAI_API_KEY, OPENAI_MODEL и OPENAI_BASE_URL предоставляет платформа;
пользователю не нужно задавать их вручную. Значения модели и endpoint не зашиты
в solver. Без дополнительных FRANKEN-переменных уже действуют: выбранный цикл,
features on, максимум 8 HTTP попыток, 18 000 выходных токенов, 10 620 секунд,
36 экспериментов, до 8 CPU, полный refit
выбранных моделей. На системе с меньшим cgroup память ограничивается автоматически.
Основной API по умолчанию соответствует baseline chat-completions.

## Два разных источника и две разные оценки

V2 research SHA: {build['benchmark_source_sha256']}.
V3 release SHA: {build['release_source_sha256']}.
Явный источник измеренных полных запусков: {build['actual_code_path']}.
Метаданные сборки: {context['full']['provenance']['build_path']}.
Точный патч: {build['patch_path']}.

Шесть primary v2 запусков, их первичный inner-выбор
{build['primary']['pre_outer_selected_tag']} и последующий выбор
{build['selected_tag']} сохранены без изменения. Последний выбор сделан по
повторно использованной выборке разработки: post_outer_development_selection.
Независимой оценки качества нет. Воспроизведение финального builtin-only guard
по сохранённым v2 prediction является отдельным анализом после эксперимента;
оно не становится новым primary запуском v3.

V3 содержит четыре явно учтённые группы изменений: финальную защиту builtin-pool,
выбранные значения конфигурации/лимитов, исправления разрешения объявленных
входных/выходных путей и восстановленный полный официальный requirements.txt.
Другие исходники сравниваются побайтно с v2.

Внутри platform ZIP requirements.txt совпадает с организаторским файлом
побайтно: 37 фиксированных пакетов, 748 байт, SHA256
{release.OFFICIAL_REQUIREMENTS_SHA256}.
Прежний ZIP содержал только 12 пакетов. Их версии совпадали, но комплект
не повторял полный официальный список; это исправлено и сохранено в audit.
Полные запуски сверяют фактические версии 12 используемых runtime-пакетов;
установка всего списка в этой среде не заявляется. Организаторская среда —
Python 3.12 со своим фиксированным набором зависимостей.

## Что измерено на полных открытых данных

Результаты: {context['full_summary']}. Выполнены два новых запуска именно v3
с полным обучающим train и официальным test без меток. Для каждого проверены
время, 8 CPU, 6 500 MiB в этой среде, полный refit всех выбранных членов ансамбля,
точный порядок идентификаторов CSV и число фактических HTTP запросов.
Качество официального test неизвестно; official_test_metric=null.

Исследовательская модель: qwen3.8-max через OpenCode Go. Только для этих
измерений добавлены инфраструктурные настройки:
FRANKEN_MEMORY_MB=6500, FRANKEN_LLM_API_FORMAT=anthropic_messages,
FRANKEN_LLM_THINKING=disabled, FRANKEN_LLM_USE_ENV_PROXY=1.
Режим, время, число trials и API budgets взяты из значений по умолчанию v3.
Результаты Go/Max не являются оценкой организаторской Qwen3.8-27B.
Интерфейс с одним позиционным путём задачи и чтение OPENAI_* отдельно проверены
без FRANKEN_* и без сети.

## Архив и воспроизводимость

{'Этот компактный ZIP содержит solution.py и пакет frankenml именно v3 в корне. Исследовательские данные и метрики находятся в отдельном research ZIP.' if platform else 'В корне research ZIP сохранён исторический solver v2, чтобы строгий primary verifier продолжал проверять его исходные шесть запусков. Для запуска выбранного релиза используйте явно указанный выше v3 code path.'}
Ключи, исходные train/test/sample CSV и model/input pickle в архив не входят.
Для повторного обучения требуются исходные открытые CSV. Проверка сохранённых
метрик использует только переносимые NPZ references, без API/обучения.

В распакованном research ZIP:

    {primary_command}
    {checks_command}

Первый вызов независимо пересчитывает все successful primary inner scores и
шесть final inner/outer metrics, а также проверяет общий inventory/payload SHA.
Второй выполняет metadata/source/config/full-runtime gates v3; метрики не считает.
Выходные файлы проверок следует сохранять вне распакованного архива.

Старый v1 остановлен из-за конфликта Coder JSON-схемы. Старый pilot — только
диагностика: его core сохранён точно, ранний harness snapshot не был сохранён.
V1 и pilot не участвуют в выборе победителя v2. Исправление Coder отдельно
проверено живым запросом и двумя сопоставленными fit; это не primary оценка.
"""


def collect(context, payload):
    previous.collect_files(context, payload, readme(context))
    build = context["build"]
    payload.add_tree(ROOT / build["release_source"], {".py", ".txt"})
    payload.add_tree(ROOT / "validation/release_guard_v3", {".py", ".json", ".patch", ".md"})
    payload.add_tree(ROOT / "validation/platform_compatibility_v3", {".py", ".json", ".patch", ".md"})
    for name in ("build_llm_release.py", "llm_release_full_public.py", "package_llm_release_v3.py"):
        payload.add_file(ROOT / "benchmarks" / name)


def verify_platform_contents(archive_path, source, expected_source, official_path):
    """Check actual ZIP member bytes, independent of an inventory claim."""
    source = Path(source)
    with zipfile.ZipFile(archive_path) as archive:
        calculated = hashlib.sha256()
        for path in previous.source_files(source):
            name = path.relative_to(source).as_posix()
            data = archive.read(name)
            previous.require(data == path.read_bytes(), "Platform ZIP differs from measured v3 source")
            calculated.update(path.name.encode())
            calculated.update(data)
        previous.require(calculated.hexdigest() == expected_source,
                         "Platform ZIP source SHA is not the measured release SHA")
        packaged_requirements = archive.read("requirements.txt")
        previous.require(hashlib.sha256(packaged_requirements).hexdigest() == release.OFFICIAL_REQUIREMENTS_SHA256
                         and packaged_requirements == Path(official_path).read_bytes(),
                         "The actual platform ZIP requirements differ from the complete official manifest")
    return {"source_sha256": expected_source, "requirements_sha256": release.OFFICIAL_REQUIREMENTS_SHA256,
            "requirements_bytes": len(packaged_requirements), "actual_zip_bytes_checked": True}


def package(args):
    payload = previous.Payload()
    context = inspect_context(args, payload)
    build = context["build"]
    if args.check:
        print(json.dumps({"status": "passed", "benchmark_source_sha256": build["benchmark_source_sha256"],
                          "release_source_sha256": build["release_source_sha256"], "primary_runs_verified": 6,
                          "full_public_runs_verified": 2, "api_calls": 0, "training_runs": 0,
                          "metric_scores_recomputed": 0}, indent=2))
        return 0
    collect(context, payload)
    output = args.outputdir.resolve()
    immutable = [(ROOT.parent / "deliverables").resolve(), (ROOT.parent / "alpha_automl").resolve()]
    previous.require(all(output != path and not output.is_relative_to(path) for path in immutable),
                     "Original archives and project are immutable")
    output.mkdir(parents=True, exist_ok=True)
    platform = previous.Payload()
    source = ROOT / build["release_source"]
    for path in [*previous.source_files(source), source / "requirements.txt"]:
        platform.add_file(path, name=path.relative_to(source).as_posix())
    platform.add_generated("RUN.txt", readme(context, platform=True))
    names = ("frankenml_solution_v3.zip", "frankenml_research_v3.zip",
             "regression_submission_v3.csv", "classification_submission_v3.csv",
             "artifact_manifest_llm_v3.json")
    with tempfile.TemporaryDirectory(prefix="v3-package-", dir=output) as temporary:
        staging = Path(temporary)
        with zipfile.ZipFile(staging / names[0], "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            platform.write(archive)
        with zipfile.ZipFile(staging / names[1], "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            files = payload.write(archive)
            manifest = {
                "schema_version": 2, "created_utc": datetime.now(timezone.utc).isoformat(),
                # The primary verifier's source means the historical root solver.
                "source_sha256": build["benchmark_source_sha256"],
                "benchmark_source_sha256": build["benchmark_source_sha256"],
                "release_source_sha256": build["release_source_sha256"],
                "baseline_source_sha256": context["baseline_source_sha256"],
                "series": build["series"], "tags": list(context["primary"]), "primary_variants": context["primary"],
                "source_snapshot": build["primary"]["benchmark_source_snapshot"],
                "release_source": build["release_source"], "actual_release_code_path": build["actual_code_path"],
                "release_build": context["full"]["provenance"]["build_path"],
                "release_build_sha256": context["full"]["provenance"]["build_sha256"],
                "core_python_file_count": len(previous.source_files(ROOT)),
                "release_core_python_file_count": len(previous.source_files(source)),
                "release_source_asset_count_with_requirements": len(previous.source_files(source)) + 1,
                "requirements_sha256": previous.digest(ROOT / "requirements.txt"),
                "requirements_sha256_role": "historical_research_root_v2",
                "benchmark_requirements_sha256": previous.digest(ROOT / "requirements.txt"),
                "release_requirements_sha256": previous.digest(source / "requirements.txt"),
                "official_requirements_sha256": release.OFFICIAL_REQUIREMENTS_SHA256,
                "requirements_in_core_source_hash": False,
                "selected_tag": build["selected_tag"], "selected_variant": build["selected_variant"],
                "pre_outer_selected_tag": build["primary"]["pre_outer_selected_tag"],
                "selection_stage": "post_outer_development_selection", "independent_test": False,
                "historical_v2_metrics_reassigned_to_release": False,
                "primary_runs_count": 6, "primary_source_role": "v2",
                "full_public_runs_count": 2, "full_public_source_role": "v3",
                "full_public_summary": context["full_summary"],
                "pilot_runs_count": len(context["pilot_runs"]), "pilot_provenance": context["pilot_provenance"],
                "cancelled_v1_runs": context["aborted_v1"], "coder_contract_diagnostic": context["coder_diagnostic"],
                "primary_actual_api_requests": sum(row["api_requests"] for row in context["primary_runs"]),
                "full_public_actual_api_requests": sum(row["api_requests"] for row in context["full_runs"]),
                "primary_total_supervisor_seconds": sum(row["runtime_wall_seconds"] for row in context["primary_runs"]),
                "full_public_total_supervisor_seconds": sum(row["runtime_wall_seconds"] for row in context["full_runs"]),
                "verification_report": context["verification_path"], "files": files,
                "payload_sha256": previous.payload_hash(files), "excluded_from_payload": [previous.MANIFEST],
                "payload_file_count": len(files), "payload_bytes": sum(row["bytes"] for row in files),
                "evidence_bytes_preserved": True, "original_absolute_paths_preserved_as_metadata": True,
                "reference_prefix": "benchmarks/reference", "array_bytes_hashed": True,
                "arrays_decoded_by_packager": False,
                "exclusions": ["raw train/test/sample_submission CSV", "fitted model/input pickle",
                               "credentials and temporary files", "virtual environments and bytecode"],
            }
            archive.writestr(previous.MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        release.verify_build(args.build)
        records = [previous.inspect_zip(staging / names[0], platform.entries),
                   previous.inspect_zip(staging / names[1], [*payload.entries, previous.MANIFEST])]
        # Prove which executable bytes actually occupy the platform ZIP root.
        platform_verification = verify_platform_contents(staging / names[0], source,
                                  build["release_source_sha256"], ROOT / release.OFFICIAL_REQUIREMENTS)
        for row in context["full_runs"]:
            name = row["task"] + "_submission_v3.csv"
            shutil.copyfile(row["submission"], staging / name)
            previous.require(previous.digest(staging / name) == row["submission_sha256"], "Final CSV changed during packaging")
            records.append({"name": name, "bytes": (staging / name).stat().st_size,
                            "sha256": row["submission_sha256"], "task": row["task"],
                            "selected_variant": build["selected_variant"], "source_sha256": build["release_source_sha256"]})
        artifact_manifest = {
            "schema_version": 2, "created_utc": datetime.now(timezone.utc).isoformat(),
            "source_sha256": build["release_source_sha256"],
            "benchmark_source_sha256": build["benchmark_source_sha256"],
            "release_source_sha256": build["release_source_sha256"],
            "selected_tag": build["selected_tag"], "selected_variant": build["selected_variant"],
            "research_payload_sha256": manifest["payload_sha256"], "artifacts": records,
            "platform_zip_verification": platform_verification,
        }
        (staging / names[-1]).write_text(json.dumps(artifact_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for name in names:
            (staging / name).replace(output / name)
    print(json.dumps({"status": "packaged", "benchmark_source_sha256": build["benchmark_source_sha256"],
                      "release_source_sha256": build["release_source_sha256"],
                      "research_payload_sha256": manifest["payload_sha256"],
                      "artifacts": [{key: value for key, value in row.items() if key != "members"} for row in records]},
                     ensure_ascii=False, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", default=release.BUILD_NAME)
    parser.add_argument("--full-summary", required=True, type=Path)
    parser.add_argument("--outputdir", default=ROOT.parent / "deliverables_llm_v3", type=Path)
    parser.add_argument("--check", action="store_true", help="Read-only metadata/source/full-runtime gates; no ZIP creation")
    args = parser.parse_args()
    try:
        return package(args)
    except (ValueError, previous.ReleaseError, OSError, KeyError, TypeError) as exc:
        print("V3 release packaging failed: " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
