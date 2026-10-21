"""Build/package the CLI-only v4 submission without changing measured v2/v3.

--build creates a separate immutable source snapshot; --verify-build is a
read-only check. Packaging reuses the frozen v3 evidence gates and additionally
requires two completed, no-API tiny v4 entrypoint checks. No API call, model fit,
metric recomputation, pickle loading, or raw input copying is performed here.
"""
from __future__ import annotations

import argparse
import ast
import copy
from datetime import datetime, timezone
import difflib
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import zipfile

import build_llm_release as release
import package_llm_release as previous
import package_llm_release_v3 as measured

ROOT = Path(__file__).resolve().parents[1]
SOURCE_NAME = "benchmarks/submission_source_v4"
BUILD_NAME = "validation/submission_build_v4.json"
OVERLAY_NAME = "validation/submission_cli_v4/manifest.json"
PATCH_NAME = "validation/submission_source_v4.patch"
INTEGRATION_NAME = "validation/submission_cli_v4/integration_tests.json"
README_NAME = "README_submission_v4.md"
REQUIRED_INTEGRATION_CHECKS = {
    "csv_row_count", "csv_id_order", "csv_values_valid", "training_successful",
    "full_refit_successful", "extra_args_ignored", "source_unchanged",
}


def require(condition, message):
    previous.require(condition, message)


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def stable_ast(node):
    return ast.dump(node, include_attributes=False)


def prove_cli_only(before, after):
    """Prove allowed AST changes and byte equality outside three edited spans."""
    old_text, new_text = before.decode("utf-8"), after.decode("utf-8")
    old_tree, new_tree = ast.parse(old_text), ast.parse(new_text)
    old_main = next(node for node in old_tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    new_main = next(node for node in new_tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    imports = [node for node in old_tree.body if isinstance(node, ast.Import)
               and [(name.name, name.asname) for name in node.names] == [("argparse", None)]]
    require(len(imports) == 1, "Measured v3 must have exactly one standalone argparse import")
    config_indexes = [index for index, node in enumerate(old_main.body)
                      if isinstance(node, ast.ImportFrom) and node.module == "frankenml.config"
                      and [(name.name, name.asname) for name in node.names] == [("Config", None)]]
    require(len(config_indexes) == 1 and config_indexes[0] > 0, "Measured CLI prefix boundary is ambiguous")
    prefix_end = config_indexes[0]
    task_old = [node for node in old_main.body if isinstance(node, ast.Assign)
                and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "task"]
    task_new = [node for node in new_main.body if isinstance(node, ast.Assign)
                and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "task"]
    require(len(task_old) == len(task_new) == 1, "Task assignment must be unambiguous")
    expected_old = ast.parse("task = Path(args.task).resolve()").body[0]
    expected_new = ast.parse('task = Path(sys.argv[1] if len(sys.argv) > 1 else "task.md").resolve()').body[0]
    require(stable_ast(task_old[0]) == stable_ast(expected_old)
            and stable_ast(task_new[0]) == stable_ast(expected_new), "The first-argument/default contract differs")
    expected_tree = copy.deepcopy(old_tree)
    expected_tree.body = [node for node in expected_tree.body
                          if not (isinstance(node, ast.Import)
                                  and [(name.name, name.asname) for name in node.names] == [("argparse", None)])]
    expected_main = next(node for node in expected_tree.body
                         if isinstance(node, ast.FunctionDef) and node.name == "main")
    expected_main.body = expected_main.body[prefix_end:]
    expected_main.body = [expected_new if isinstance(node, ast.Assign)
                         and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                         and node.targets[0].id == "task" else node for node in expected_main.body]
    require(stable_ast(expected_tree) == stable_ast(new_tree), "V4 changed AST outside the allowed CLI edits")
    old_lines, new_lines = old_text.splitlines(keepends=True), new_text.splitlines(keepends=True)
    edits = [
        (imports[0].lineno - 1, imports[0].end_lineno, []),
        (old_main.body[0].lineno - 1, old_main.body[prefix_end].lineno - 1, []),
        (task_old[0].lineno - 1, task_old[0].end_lineno,
         new_lines[task_new[0].lineno - 1:task_new[0].end_lineno]),
    ]
    for start, end, replacement in sorted(edits, reverse=True):
        old_lines[start:end] = replacement
    require("".join(old_lines).encode("utf-8") == after,
            "V4 changed bytes outside argparse import, CLI prefix, and task assignment")
    return {"only_argparse_import_removed": True, "only_cli_prefix_removed": True,
            "first_argument_or_default_task": True, "extra_arguments_not_parsed": True,
            "no_cli_environment_mutations": True, "all_other_ast_identical": True,
            "all_other_bytes_identical": True, "start_and_supervisor_timers_unchanged": True}


def relative_artifact(directory, value):
    value = Path(value)
    require(not value.is_absolute(), "Overlay evidence locators must be relative")
    path = (directory / value).resolve()
    require(path.is_relative_to(directory.resolve()) and path.is_file() and not path.is_symlink(),
            "Overlay evidence is missing, linked, or outside its directory")
    return path


def inspect_overlay(base, manifest_name=OVERLAY_NAME):
    path = release.local(manifest_name)
    record = previous.read_json(path)
    require(record.get("schema_version") == 1 and record.get("scope") == "baseline_first_positional_cli",
            "Unsupported v4 CLI overlay scope")
    require(record.get("base_source_sha256") == base["release_source_sha256"],
            "CLI overlay is not based on the measured v3 source")
    checks = record.get("checks") or {}
    require(bool(checks) and all(value is True for value in checks.values()), "CLI overlay checks did not pass")
    directory = path.parent
    overlay = relative_artifact(directory, record.get("overlay_path", "overlay/solution.py"))
    patched = overlay.read_bytes()
    original = (ROOT / base["release_source"] / "solution.py").read_bytes()
    require(record.get("files") == [{"path": "solution.py", "before_sha256": digest_bytes(original),
                                     "after_sha256": digest_bytes(patched)}],
            "V4 overlay must contain exactly the committed solution.py change")
    actual_overlay_files = {p.relative_to(overlay.parent).as_posix()
                            for p in overlay.parent.rglob("*") if p.is_file()}
    require(actual_overlay_files == {"solution.py"}, "Unexpected file in the CLI overlay")
    proof = prove_cli_only(original, patched)
    evidence = {}
    for field, fallback in (("patch", "unified_diff.patch"), ("test_report", "fixture_tests.json"),
                            ("test_script", "test_submission_cli.py"), ("test_log", "fixture_tests.log")):
        locator = record.get(field + "_path", record.get(field, record.get(field + "_file", fallback)))
        evidence_path = relative_artifact(directory, locator)
        require(record.get(field + "_sha256") == previous.digest(evidence_path),
                "CLI overlay " + field + " hash is missing or changed")
        evidence[evidence_path.relative_to(ROOT).as_posix()] = previous.digest(evidence_path)
    report_path = next(ROOT / name for name in evidence if Path(name).name == Path(
        record.get("test_report_path", record.get("test_report", "fixture_tests.json"))).name)
    report = previous.read_json(report_path)
    require((report.get("status") == "passed" or report.get("passed") is True)
            and isinstance(report.get("tests_run"), int) and report["tests_run"] > 0
            and report.get("failures") == 0 and report.get("errors") == 0
            and report.get("api_calls") == 0
            and report.get("model_training_runs", report.get("training_runs")) == 0,
            "CLI fixture report did not prove no-API/no-training success")
    evidence[path.relative_to(ROOT).as_posix()] = previous.digest(path)
    evidence[overlay.relative_to(ROOT).as_posix()] = previous.digest(overlay)
    return patched, {"manifest_path": path.relative_to(ROOT).as_posix(),
                     "manifest_sha256": previous.digest(path), "scope": record["scope"],
                     "evidence_sha256": evidence, "checks": proof, "fixture_tests_run": report["tests_run"]}


def cli_patch(before, after):
    return "".join(difflib.unified_diff(before.decode().splitlines(keepends=True),
                                       after.decode().splitlines(keepends=True),
                                       fromfile="measured_v3/solution.py", tofile="submission_v4/solution.py"))


def submission_assets(base, patched):
    assets = release.asset_map(ROOT / base["release_source"])
    require(len(assets) == 20 and sum(name.endswith(".py") for name in assets) == 19,
            "The measured v3 inventory must have 19 Python files and requirements")
    require(digest_bytes(assets["requirements.txt"]) == release.OFFICIAL_REQUIREMENTS_SHA256,
            "Measured v3 requirements differ from the complete official manifest")
    assets["solution.py"] = patched
    return assets


def build_submission(args):
    base = release.verify_build(args.v3_build)
    patched, overlay = inspect_overlay(base, args.overlay_manifest)
    assets = submission_assets(base, patched)
    source, record_path, patch_path = [ROOT / name for name in (SOURCE_NAME, BUILD_NAME, PATCH_NAME)]
    require(not source.exists() and not record_path.exists() and not patch_path.exists(),
            "V4 build already exists; immutable source/build/patch must not be overwritten")
    with tempfile.TemporaryDirectory(prefix="submission-v4-", dir=source.parent) as temporary:
        staging = Path(temporary) / "source"
        for name, data in assets.items():
            target = staging / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            if name.endswith(".py"):
                ast.parse(data, filename=name)
        release.exact_snapshot(staging, assets)
        source_sha = release.source_hash(staging)
        require(source_sha != base["release_source_sha256"], "V4 must have a separate source SHA")
        staging.rename(source)
    original_assets = release.asset_map(ROOT / base["release_source"])
    patch_path.write_text(cli_patch(original_assets["solution.py"], patched), encoding="utf-8")
    record = {
        "schema_version": 1, "status": "submission_source_frozen", "submission_id": "v4",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_source_sha256": base["benchmark_source_sha256"],
        "measured_release_source_sha256": base["release_source_sha256"],
        "submission_source_sha256": source_sha, "submission_source": SOURCE_NAME,
        "actual_code_path": SOURCE_NAME + "/solution.py", "measured_release_source": base["release_source"],
        "measured_build_path": release.relative(args.v3_build),
        "measured_build_sha256": previous.digest(release.local(args.v3_build)),
        "selected_tag": base["selected_tag"], "selected_variant": base["selected_variant"],
        "defaults": base["defaults"], "selection_stage": "post_outer_development_selection",
        "independent_test": False, "v3_full_measurements_reassigned_to_v4": False,
        "full_public_v4_measured": False, "requirements_in_core_source_hash": False,
        "requirements_sha256": release.OFFICIAL_REQUIREMENTS_SHA256,
        "official_requirements_path": release.OFFICIAL_REQUIREMENTS,
        "overlay": overlay, "patch_path": PATCH_NAME, "patch_sha256": previous.digest(patch_path),
        "builder_path": Path(__file__).relative_to(ROOT).as_posix(),
        "builder_sha256": previous.digest(Path(__file__)),
        "source_assets": [{"path": name, "measured_v3_sha256": digest_bytes(original_assets[name]),
                           "submission_v4_sha256": digest_bytes(data), "bytes": len(data),
                           "changed": original_assets[name] != data} for name, data in sorted(assets.items())],
        "checks": {"measured_v3_build_verified": True, "separate_source_sha": True,
                   "only_solution_changed": True, "nineteen_other_assets_byte_identical": True,
                   "exact_official_requirements": True, **overlay["checks"]},
        "api_calls": 0, "training_runs": 0,
    }
    release.atomic_json(record_path, record, exclusive=True)
    verify_submission_build(record_path)
    print(json.dumps({"status": record["status"], "build": BUILD_NAME, "submission_source": SOURCE_NAME,
                      "submission_source_sha256": source_sha, "measured_release_source_sha256": base["release_source_sha256"],
                      "api_calls": 0, "training_runs": 0}, indent=2))
    return 0


def verify_submission_build(build_name=BUILD_NAME):
    path = release.local(build_name)
    record = previous.read_json(path)
    require(record.get("schema_version") == 1 and record.get("status") == "submission_source_frozen"
            and record.get("submission_id") == "v4", "V4 submission build is not committed")
    base = release.verify_build(record["measured_build_path"])
    require(previous.digest(ROOT / record["measured_build_path"]) == record.get("measured_build_sha256"),
            "Historical measured v3 build changed")
    patched, overlay = inspect_overlay(base, record["overlay"]["manifest_path"])
    require(overlay == record["overlay"], "CLI overlay evidence changed after the build")
    assets = submission_assets(base, patched)
    require(record.get("submission_source") == SOURCE_NAME and record.get("actual_code_path") == SOURCE_NAME + "/solution.py"
            and record.get("measured_release_source") == base["release_source"], "V3/v4 source paths were conflated")
    release.exact_snapshot(ROOT / SOURCE_NAME, assets)
    require(record.get("submission_source_sha256") == release.source_hash(ROOT / SOURCE_NAME)
            and record.get("measured_release_source_sha256") == base["release_source_sha256"]
            and record.get("benchmark_source_sha256") == base["benchmark_source_sha256"], "Source provenance differs")
    require(record.get("defaults") == base["defaults"] and record.get("selected_tag") == base["selected_tag"]
            and record.get("selected_variant") == base["selected_variant"], "V4 changed selected ML behavior/defaults")
    require(record.get("v3_full_measurements_reassigned_to_v4") is False
            and record.get("full_public_v4_measured") is False and record.get("independent_test") is False
            and record.get("selection_stage") == "post_outer_development_selection", "Measurement/selection scope is false")
    original = release.asset_map(ROOT / base["release_source"])
    expected_rows = [{"path": name, "measured_v3_sha256": digest_bytes(original[name]),
                      "submission_v4_sha256": digest_bytes(data), "bytes": len(data),
                      "changed": original[name] != data} for name, data in sorted(assets.items())]
    require(record.get("source_assets") == expected_rows
            and [row["path"] for row in expected_rows if row["changed"]] == ["solution.py"], "V4 source diff inventory differs")
    require(record.get("requirements_sha256") == release.OFFICIAL_REQUIREMENTS_SHA256
            and (ROOT / SOURCE_NAME / "requirements.txt").read_bytes() == (ROOT / release.OFFICIAL_REQUIREMENTS).read_bytes(),
            "V4 requirements are not the exact complete official bytes")
    patch_path = release.local(record["patch_path"])
    require(patch_path.read_text(encoding="utf-8") == cli_patch(original["solution.py"], patched)
            and previous.digest(patch_path) == record.get("patch_sha256"), "V4 exact patch changed")
    require(previous.digest(release.local(record["builder_path"])) == record.get("builder_sha256"),
            "V4 builder/packager changed after the source commitment")
    require(bool(record.get("checks")) and all(value is True for value in record["checks"].values()), "V4 build checks failed")
    return record, base


def inspect_integration(path, build, payload):
    path = previous.required_file(path)
    record = previous.read_json(path)
    require(record.get("status") == "passed" and record.get("source_sha256") == build["submission_source_sha256"]
            and record.get("api_calls") == 0 and record.get("task_runs") == 2,
            "V4 must have two passed no-API tiny task checks on the final source")
    rows = previous.by_task(record.get("runs"), "v4 tiny entry checks")
    for task, row in rows.items():
        label = "v4 tiny " + task
        require(row.get("status") == "completed" and row.get("returncode") == 0,
                label + ": end-to-end task did not complete")
        require(row.get("source_sha256_before") == row.get("source_sha256_after") == build["submission_source_sha256"]
                and row.get("actual_code_path") == build["actual_code_path"], label + ": actual v4 code provenance differs")
        require(isinstance(row.get("extra_argv"), list) and bool(row["extra_argv"])
                and all(isinstance(value, str) for value in row["extra_argv"]), label + ": additional args were not exercised")
        previous.verify_checks(row.get("checks"), REQUIRED_INTEGRATION_CHECKS, label)
        require(row.get("api_calls") == 0 and isinstance(row.get("model_training_runs"), int)
                and row["model_training_runs"] > 0, label + ": real local training/no-API evidence missing")
        evidence = row.get("evidence_sha256") or {}
        require(bool(evidence), label + ": missing committed artifacts")
        for name, sha in evidence.items():
            artifact = previous.local_path(name)
            require(artifact.is_relative_to(ROOT / "validation/submission_cli_v4"),
                    label + ": evidence is outside its isolated validation directory")
            payload.add_file(artifact, expected_sha256=sha)
    payload.add_file(path)
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": previous.digest(path),
            "task_runs": 2, "api_calls": 0,
            "model_training_runs": sum(row["model_training_runs"] for row in rows.values()),
            "source_sha256": build["submission_source_sha256"]}


def readme(context, *, platform=False):
    build, v4 = context["build"], context["submission_build"]
    command = "python solution.py task.md" if platform else "python " + v4["actual_code_path"] + " /path/to/task.md"
    return f"""# FrankenML v4: решение для автоматического запуска

Платформа автоматически запускает solution.py и передаёт путь к описанию задачи
первым позиционным аргументом. Ручная настройка не требуется. При отсутствии
аргумента читается task.md из текущего каталога. Все аргументы после первого
игнорируются, как в baseline.py; они не превращаются в настройки ML или API.
Переменные OPENAI_API_KEY, OPENAI_MODEL и OPENAI_BASE_URL предоставляет платформа.
Модель, endpoint и ключ не зашиты в исходники.

Эквивалентный вызов для справки:

    {command}

Для загрузки на платформу предназначен frankenml_solution_v4.zip: solution.py,
пакет frankenml и полный официальный requirements.txt находятся в корне ZIP.
Одинаковый режим {v4['selected_variant']} включён по умолчанию для обеих задач:
LLM и код признаков включены; лимиты — 8 HTTP попыток, 18 000 выходных токенов,
10 620 секунд, 36 экспериментов и до 8 CPU. Включён финальный refit выбранных
моделей на полном train. Аргументы вроде --offline или --time-budget после пути
задачи игнорируются. Дополнительные FRANKEN-переменные для выбранного режима
не требуются.

Requirements совпадает с организаторским файлом побайтно: 37 фиксированных
пакетов, 748 байт, SHA256 {release.OFFICIAL_REQUIREMENTS_SHA256}.
Это проверяется по байтам внутри готового ZIP. Исторический ZIP содержал
12 пакетов; ошибка комплектации и восстановление полного списка задокументированы.
Версии 12 реально используемых пакетов проверены отдельно. Установка всех
37 пакетов в исследовательской среде не заявляется. Платформа использует Python 3.12.

## Три роли исходников и область измерений

V2 benchmark SHA: {build['benchmark_source_sha256']}.
Измеренный v3 SHA: {build['release_source_sha256']}.
Итоговый v4 SHA: {v4['submission_source_sha256']}.

В v4 изменён только solution.py: удалены argparse и изменения окружения из CLI,
путь выбирается точно по правилу первого аргумента baseline. Остальные 18 Python
файлов и requirements.txt побайтно совпадают с измеренным v3. Точный diff, AST-
проверка, неизменность START, таймеров и остального supervisor сохранены в
{BUILD_NAME} и {PATCH_NAME}. Настройки моделей, LLM-loop, feature code, selector,
refit и лимиты после чтения окружения не менялись.

Два полных запуска с реальной qwen3.8-max через OpenCode Go относятся к v3:
{context['full_summary']}. Выполнены полный train, официальный test без меток,
полный refit, проверки времени, памяти, порядка ID и фактических API requests.
Их времена, внутренние метрики и CSV не переименовываются в измерения v4.
Файлы regression_submission_measured_v3.csv и classification_submission_measured_v3.csv
содержат именно сохранённые результаты этих запусков. Качество официального test
неизвестно; official_test_metric=null.

V4 отдельно проверен двумя маленькими реальными локальными запусками с лишними
аргументами и без API: {context['integration']['path']}. Это проверка интерфейса,
обучения, полного refit и CSV, а не новое сравнение качества или замер полного
бюджета v4. Результаты Go/Max не являются оценкой организаторской Qwen3.8-27B.
Для измеренного Go API использовались только исследовательские transport,
thinking/proxy и ограничение памяти 6 500 MiB; платформе ручная настройка не нужна.

Шесть primary v2 запусков и оба этапа выбора сохранены: inner выбрал
{build['primary']['pre_outer_selected_tag']}, затем повторно использованные данные
разработки выбрали {build['selected_tag']}. Статус — post_outer_development_selection,
independent_test=false. Независимой оценки качества нет. Replay финального
builtin-pool guard — отдельный анализ на сохранённых кандидатах, не новый primary run.
Отменённый v1, ранний неуспешный smoke, pilot с отсутствующим ранним снимком harness
и отдельная живая проверка Coder сохранены как диагностики и не участвуют в выборе v2.

## Исследовательский архив

Корень frankenml_research_v4.zip содержит исторический v2 для его verifier.
Измеренный v3 сохранён в {build['release_source']}; итоговый v4 — в {SOURCE_NAME}.
Исторический README_llm.md описывает v3; данный README и README_submission_v4.md
описывают итоговый platform ZIP.
Корневой requirements.txt относится к v2; полный официальный файл лежит в
{SOURCE_NAME}/requirements.txt и reference/requirements_official.txt.
В manifest SHA зависимостей каждой роли указан отдельно от source SHA.

JSON/JSONL/NPZ сохраняются без переписывания байтов. Старые абсолютные пути —
метаданные; переносимые проверки используют относительную структуру архива.
Исходные train/test/sample CSV, модели, pickle, ключи и виртуальные окружения
не включены. Для повторного обучения нужны исходные CSV. Сохранённые метрики
можно проверить по reference-массивам без API и без обучения.

Из распакованного research ZIP, внешним Python-окружением:

    python -B benchmarks/verify_llm_results.py . --series {build['series']} --tags {' '.join(context['primary'])} --expected-source-sha256 {build['benchmark_source_sha256']} --output ../llm_primary_verification_check.json
    python -B benchmarks/package_submission_v4.py --verify-build
    python -B benchmarks/package_submission_v4.py --check --full-summary {context['full_summary']}

Первый вызов пересчитывает сохранённые primary метрики и проверяет payload.
Два последних проверяют исходники, точный CLI diff и доказательства запуска;
метрики не пересчитывают. Выходные отчёты сохраняйте вне каталога архива.
"""


def inspect_context(args, payload):
    v4, base = verify_submission_build(args.build_record)
    require(release.relative(args.v3_build) == v4["measured_build_path"], "Requested measured build differs")
    context = measured.inspect_context(SimpleNamespace(build=args.v3_build, full_summary=args.full_summary), payload)
    require(context["build"] == base, "Measured v3 context changed")
    integration = inspect_integration(args.integration_report, v4, payload)
    context.update(submission_build=v4, integration=integration)
    payload.add_file(ROOT / args.build_record)
    payload.add_file(ROOT / v4["patch_path"], expected_sha256=v4["patch_sha256"])
    for name, sha in v4["overlay"]["evidence_sha256"].items():
        payload.add_file(ROOT / name, expected_sha256=sha)
    return context


def collect(context, payload):
    previous.collect_files(context, payload, readme(context))
    payload.add_file(ROOT / README_NAME)
    for name in (context["build"]["release_source"], SOURCE_NAME):
        payload.add_tree(ROOT / name, {".py", ".txt"})
    for name in ("validation/release_guard_v3", "validation/platform_compatibility_v3", "validation/submission_cli_v4"):
        payload.add_tree(ROOT / name, {".py", ".json", ".jsonl", ".patch", ".log", ".md", ".txt", ".npz"})


def research_manifest(context, files):
    base, v4 = context["build"], context["submission_build"]
    return {
        "schema_version": 3, "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": base["benchmark_source_sha256"], "source_sha256_role": "historical_research_root_v2",
        "benchmark_source_sha256": base["benchmark_source_sha256"],
        "measured_release_source_sha256": base["release_source_sha256"],
        "submission_source_sha256": v4["submission_source_sha256"],
        "baseline_source_sha256": context["baseline_source_sha256"],
        "series": base["series"], "tags": list(context["primary"]), "primary_variants": context["primary"],
        "source_snapshot": base["primary"]["benchmark_source_snapshot"],
        "measured_release_source": base["release_source"], "submission_source": SOURCE_NAME,
        "actual_submission_code_path": v4["actual_code_path"],
        "measured_release_build": v4["measured_build_path"], "measured_release_build_sha256": v4["measured_build_sha256"],
        "submission_build": BUILD_NAME, "submission_build_sha256": previous.digest(ROOT / BUILD_NAME),
        "core_python_file_count": len(previous.source_files(ROOT)),
        "measured_release_python_file_count": 19, "submission_python_file_count": 19,
        "submission_source_asset_count_with_requirements": 20,
        "requirements_sha256": previous.digest(ROOT / "requirements.txt"),
        "requirements_sha256_role": "historical_research_root_v2",
        "benchmark_requirements_sha256": previous.digest(ROOT / "requirements.txt"),
        "measured_release_requirements_sha256": release.OFFICIAL_REQUIREMENTS_SHA256,
        "submission_requirements_sha256": release.OFFICIAL_REQUIREMENTS_SHA256,
        "official_requirements_sha256": release.OFFICIAL_REQUIREMENTS_SHA256,
        "requirements_in_core_source_hash": False,
        "selected_tag": base["selected_tag"], "selected_variant": base["selected_variant"],
        "pre_outer_selected_tag": base["primary"]["pre_outer_selected_tag"],
        "selection_stage": "post_outer_development_selection", "independent_test": False,
        "primary_runs_count": 6, "primary_source_role": "v2",
        "full_public_runs_count": 2, "full_public_source_role": "measured_v3",
        "full_public_summary": context["full_summary"], "submission_v4_full_public_runs_count": 0,
        "v3_full_measurements_reassigned_to_v4": False,
        "submission_tiny_entry_checks": context["integration"],
        "pilot_runs_count": len(context["pilot_runs"]), "pilot_provenance": context["pilot_provenance"],
        "cancelled_v1_runs": context["aborted_v1"], "coder_contract_diagnostic": context["coder_diagnostic"],
        "primary_actual_api_requests": sum(row["api_requests"] for row in context["primary_runs"]),
        "measured_v3_full_actual_api_requests": sum(row["api_requests"] for row in context["full_runs"]),
        "primary_total_supervisor_seconds": sum(row["runtime_wall_seconds"] for row in context["primary_runs"]),
        "measured_v3_full_total_supervisor_seconds": sum(row["runtime_wall_seconds"] for row in context["full_runs"]),
        "verification_report": context["verification_path"], "files": files,
        "payload_sha256": previous.payload_hash(files), "excluded_from_payload": [previous.MANIFEST],
        "payload_file_count": len(files), "payload_bytes": sum(row["bytes"] for row in files),
        "evidence_bytes_preserved": True, "original_absolute_paths_preserved_as_metadata": True,
        "reference_prefix": "benchmarks/reference", "arrays_decoded_by_packager": False,
        "exclusions": ["raw train/test/sample CSV", "fitted model/input pickle", "credentials",
                       "virtual environments and bytecode"],
    }


def package(args):
    require(args.full_summary is not None, "--full-summary is required for evidence checking or packaging")
    payload = previous.Payload()
    context = inspect_context(args, payload)
    base, v4 = context["build"], context["submission_build"]
    status = {"benchmark_source_sha256": base["benchmark_source_sha256"],
              "measured_release_source_sha256": base["release_source_sha256"],
              "submission_source_sha256": v4["submission_source_sha256"],
              "primary_runs_verified": 6, "measured_v3_full_runs_verified": 2,
              "submission_v4_tiny_runs_verified": 2, "submission_v4_full_runs": 0,
              "api_calls": 0, "training_runs": 0, "metric_scores_recomputed": 0}
    if args.check:
        print(json.dumps({"status": "passed", **status}, indent=2))
        return 0
    collect(context, payload)
    output = args.outputdir.resolve()
    immutable = [ROOT.parent / "deliverables", ROOT.parent / "deliverables_llm_v3", ROOT.parent / "alpha_automl"]
    require(all(output != path.resolve() and not output.is_relative_to(path.resolve()) for path in immutable),
            "Earlier source/archives must remain immutable")
    require(not output.is_relative_to(ROOT), "Final archives must be outside the research source tree")
    output.mkdir(parents=True, exist_ok=True)
    platform = previous.Payload()
    source = ROOT / SOURCE_NAME
    for path in [*previous.source_files(source), source / "requirements.txt"]:
        platform.add_file(path, name=path.relative_to(source).as_posix())
    platform.add_generated("RUN.txt", readme(context, platform=True))
    names = ("frankenml_solution_v4.zip", "frankenml_research_v4.zip", "regression_submission_measured_v3.csv",
             "classification_submission_measured_v3.csv", "artifact_manifest_submission_v4.json")
    require(not any((output / name).exists() for name in names), "Final v4 artifacts already exist; refusing overwrite")
    with tempfile.TemporaryDirectory(prefix="submission-v4-package-", dir=output) as temporary:
        staging = Path(temporary)
        with zipfile.ZipFile(staging / names[0], "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            platform.write(archive)
        with zipfile.ZipFile(staging / names[1], "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            files = payload.write(archive)
            manifest = research_manifest(context, files)
            archive.writestr(previous.MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        verify_submission_build(args.build_record)
        artifacts = [previous.inspect_zip(staging / names[0], platform.entries),
                     previous.inspect_zip(staging / names[1], [*payload.entries, previous.MANIFEST])]
        platform_check = measured.verify_platform_contents(staging / names[0], source, v4["submission_source_sha256"],
                                                           ROOT / release.OFFICIAL_REQUIREMENTS)
        platform_check.update(source_role="submission_v4", measured_full_source_role="v3")
        for row in context["full_runs"]:
            name = row["task"] + "_submission_measured_v3.csv"
            shutil.copyfile(row["submission"], staging / name)
            require(previous.digest(staging / name) == row["submission_sha256"], "Measured v3 CSV changed while packaging")
            artifacts.append({"name": name, "bytes": (staging / name).stat().st_size, "sha256": row["submission_sha256"],
                              "task": row["task"], "source_role": "measured_v3", "source_sha256": base["release_source_sha256"]})
        artifact_manifest = {"schema_version": 3, "created_utc": datetime.now(timezone.utc).isoformat(),
                             **status, "platform_artifact": names[0], "research_artifact": names[1],
                             "research_payload_sha256": manifest["payload_sha256"], "artifacts": artifacts,
                             "platform_zip_verification": platform_check}
        (staging / names[-1]).write_text(json.dumps(artifact_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for name in names:
            (staging / name).replace(output / name)
    print(json.dumps({"status": "packaged", **status, "research_payload_sha256": manifest["payload_sha256"],
                      "artifacts": [{key: value for key, value in row.items() if key != "members"} for row in artifacts]},
                     ensure_ascii=False, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--build", action="store_true", help="Create the immutable CLI-only v4 snapshot; no API/fit")
    actions.add_argument("--verify-build", action="store_true", help="Read-only source/CLI-diff check; no full-run access needed")
    actions.add_argument("--check", action="store_true", help="Read-only v2/v3 evidence and tiny v4 entrypoint gates")
    parser.add_argument("--v3-build", default=release.BUILD_NAME)
    parser.add_argument("--overlay-manifest", default=OVERLAY_NAME)
    parser.add_argument("--build-record", default=BUILD_NAME)
    parser.add_argument("--integration-report", default=INTEGRATION_NAME)
    parser.add_argument("--full-summary", type=Path)
    parser.add_argument("--outputdir", default=ROOT.parent / "deliverables_llm_v4", type=Path)
    args = parser.parse_args()
    try:
        if args.build:
            return build_submission(args)
        if args.verify_build:
            v4, base = verify_submission_build(args.build_record)
            print(json.dumps({"status": "passed", "submission_source_sha256": v4["submission_source_sha256"],
                              "measured_release_source_sha256": base["release_source_sha256"],
                              "api_calls": 0, "training_runs": 0}, indent=2))
            return 0
        return package(args)
    except (ValueError, previous.ReleaseError, OSError, KeyError, TypeError, StopIteration, SyntaxError) as exc:
        print("V4 submission failed: " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
