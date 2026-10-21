"""Package release code and portable experiment evidence without training.

Use --preverify after all measurements finish, verify the extracted research
archive, then build without the flag. Benchmark and release provenance remain
separate when a release policy was selected after viewing outer results.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("regression", "classification")
FINAL_TAGS = ("eval_portfolio", "eval_greedy", "eval_graph")
VERIFICATION_PATH = "benchmarks/evidence_verification.json"
EXCLUDED_FROM_PAYLOAD = ("release_manifest.json", VERIFICATION_PATH)
RUN_JSON = ("report.json", "config.json", "profile.json", "selection.json", "trials.json", "refits.json")
RUN_REQUIRED = (*RUN_JSON, "events.jsonl", "split.npz", "selected_predictions.npz")
TEXT_SUFFIXES = {".json", ".jsonl", ".log", ".md", ".txt", ".patch"}


class ReleaseError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ReleaseError(message)


def required_file(path):
    path = Path(path).resolve()
    require(path.is_relative_to(ROOT), f"Artifact is outside the project: {path}")
    require(path.is_file(), f"Required release artifact is missing: {path.relative_to(ROOT)}")
    return path


def reject_constant(value):
    raise ReleaseError(f"Non-finite JSON constant: {value}")


def parse_json(text):
    return json.loads(text, parse_constant=reject_constant)


def read_json(path):
    return parse_json(required_file(path).read_text(encoding="utf-8"))


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def core_files(directory):
    result = [required_file(directory / "solution.py"), *sorted((directory / "frankenml").glob("*.py"))]
    require(len(result) > 1, f"The frankenml package is missing under {directory}")
    return [required_file(path) for path in result]


def source_hash(core):
    # Identical name+bytes order to benchmark.source_hash(), independent of root.
    digest = hashlib.sha256()
    for path in sorted(core):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def archive_name(name):
    name = str(name)
    path = PurePosixPath(name)
    require(name and not path.is_absolute() and ".." not in path.parts and "\\" not in name,
            f"Unsafe archive member name: {name!r}")
    return path.as_posix()


def recorded_directory(value, expected_parent):
    require(isinstance(value, str) and bool(value), "A recorded run directory is missing")
    path = Path(value)
    path = (path if path.is_absolute() else ROOT / path).resolve()
    parent = Path(expected_parent).resolve()
    require(path.parent == parent and path.is_dir(),
            f"Run directory is outside its expected task or missing: {value}")
    return path


def successful_runtime(runtime, label):
    require(isinstance(runtime, dict) and runtime.get("status") == "completed"
            and runtime.get("returncode") == 0, f"{label}: runtime did not complete successfully")


def pair_index(rows, tags, label):
    require(isinstance(rows, list), f"{label}: expected a list")
    indexed = {}
    for row in rows:
        require(isinstance(row, dict), f"{label}: expected row objects")
        key = (row.get("tag"), row.get("task"))
        require(key not in indexed, f"{label}: duplicate task/tag pair {key}")
        indexed[key] = row
    require(set(indexed) == {(tag, task) for tag in tags for task in TASKS},
            f"{label}: exactly both tasks for each final tag are required")
    return indexed


def first_lightgbm(trials):
    for trial in trials:
        candidate = trial.get("candidate", {})
        if (candidate.get("family") == "lightgbm"
                and candidate.get("changed_component") in {None, "draft"}
                and not candidate.get("parent_id")
                and not candidate.get("feature_code")
                and not candidate.get("features", {}).get("temporal_history")
                and candidate.get("target_transform", "none") == "none"):
            return trial
    raise ReleaseError("The first initial LightGBM control is missing")


def inspect_run(task_dir, policy):
    report = read_json(task_dir / "frankenml_report.json")
    runtime = read_json(task_dir / "frankenml_runtime.json")
    successful_runtime(runtime, str(task_dir.relative_to(ROOT)))
    run = recorded_directory(report.get("run_directory"), task_dir / "frankenml_runs")
    for name in RUN_REQUIRED:
        required_file(run / name)
    require(read_json(run / "report.json") == report, "Task-level and run-level reports differ")
    config = read_json(run / "config.json")
    require(report.get("policy") == policy == config.get("policy"), "Recorded run policy differs")
    require(report.get("evaluation_kind") == "internal_validation_only", "Unexpected report quality scope")
    trials = read_json(run / "trials.json")
    refits = read_json(run / "refits.json")
    require(isinstance(trials, list) and bool(trials), "A completed run must contain trials")
    require(isinstance(refits, list), "Expected a list of refit attempts")
    control = first_lightgbm(trials)
    require(control.get("status") == "ok", "The initial LightGBM control failed")
    control_dir = recorded_directory(control.get("path"), run / "trials")
    control_predictions = required_file(control_dir / "predictions.npz")
    if any(row.get("status") == "ok" for row in refits):
        required_file(run / "final_test_predictions.npz")
    for records, folder in ((trials, "trials"), (refits, "refits")):
        for row in records:
            trial_dir = recorded_directory(row.get("path"), run / folder)
            required_file(trial_dir / "candidate.json")
            required_file(trial_dir / "evidence.json")
            if row.get("status") == "ok":
                required_file(trial_dir / "predictions.npz")
    return {"task_dir": task_dir, "run": run, "report": report, "runtime": runtime,
            "config": config, "control_predictions": control_predictions}


def test_gate(path, expected_digest, source_directory):
    gate = read_json(path)
    require(gate.get("source_sha256") == expected_digest, f"Test gate belongs to another source: {path.name}")
    tests = gate.get("tests", {})
    require(tests.get("tests_run", 0) > 0 and tests.get("failures") == 0 and tests.get("errors") == 0,
            f"The saved test gate did not pass: {path.name}")
    require(bool(gate.get("files")), f"Test gate has no source-file hashes: {path.name}")
    for relative, expected in gate["files"].items():
        require(sha256_file(required_file(source_directory / relative)) == expected,
                f"Test-gated source changed: {relative}")


def inspect_sources(frozen):
    benchmark_root = ROOT / "benchmarks/frozen_source"
    benchmark_core, release_core = core_files(benchmark_root), core_files(ROOT)
    benchmark_digest, release_digest = source_hash(benchmark_core), source_hash(release_core)
    require(benchmark_digest == frozen.get("source_sha256"), "Benchmark snapshot differs from freeze")
    selection = read_json(ROOT / "benchmarks/release_selection.json")
    require(selection.get("source_sha256") == release_digest
            and selection.get("benchmark_source_sha256") == benchmark_digest,
            "Release selection does not match benchmark/release source hashes")
    require(selection.get("pre_outer_selected_tag") == frozen.get("selected_tag"), "Original freeze choice was changed")
    require(selection.get("selected_tag") in FINAL_TAGS
            and selection.get("policy") == selection["selected_tag"].removeprefix("eval_"),
            "Invalid release tag/policy")
    require(selection.get("selection_stage") == "post_outer_development_selection"
            and selection.get("outer_is_independent_for_final_selection") is False
            and selection.get("independent_quality_estimate_for_final_release") is None,
            "The post-outer release must explicitly disclose selection dependence")
    old_by_name = {path.relative_to(benchmark_root).as_posix(): path for path in benchmark_core}
    new_by_name = {path.relative_to(ROOT).as_posix(): path for path in release_core}
    require(set(old_by_name) == set(new_by_name), "Benchmark and release have different source-file sets")
    for name in old_by_name:
        old, new = old_by_name[name].read_bytes(), new_by_name[name].read_bytes()
        if name == "frankenml/config.py":
            expected = old
            for before, after in (
                (b'policy: str = "graph"', b'policy: str = "portfolio"'),
                (b'os.environ.get("FRANKEN_POLICY", "graph")', b'os.environ.get("FRANKEN_POLICY", "portfolio")'),
            ):
                require(expected.count(before) == 1, "Unexpected frozen default-policy implementation")
                expected = expected.replace(before, after)
            require(new == expected and selection["policy"] == "portfolio",
                    "Release change exceeds the two declared policy-default substitutions")
        else:
            require(old == new, f"Undeclared production change: {name}")
    required_file(ROOT / "benchmarks/release_default.patch")
    test_gate(ROOT / "validation/benchmark_gate.json", benchmark_digest, benchmark_root)
    test_gate(ROOT / "validation/release_gate.json", release_digest, ROOT)
    return {"benchmark_core": benchmark_core, "core": release_core,
            "benchmark_source_sha256": benchmark_digest, "source_sha256": release_digest,
            "release_selection": selection, "release_selected": selection["selected_tag"],
            "policy": selection["policy"]}


def collect_context(preverify):
    # The explicit freeze gate precedes reading or including any outer artifact.
    frozen = read_json(ROOT / "benchmarks/freeze.json")
    tags = frozen.get("tags", [])
    require(len(tags) == len(FINAL_TAGS) and set(tags) == set(FINAL_TAGS),
            "Release requires exactly eval_portfolio, eval_greedy and eval_graph; preliminary tags are excluded")
    selected = frozen.get("selected_tag")
    require(selected in tags, "Original selected tag is not in the frozen comparison")
    context = inspect_sources(frozen)
    benchmark_digest = context["benchmark_source_sha256"]
    evidence = pair_index(frozen.get("selection_evidence"), tags, "Frozen selection evidence")
    runs = []
    for tag in tags:
        rows = read_json(ROOT / "benchmarks" / f"{tag}_summary.json")
        indexed = pair_index(rows, [tag], f"Summary {tag}")
        for task in TASKS:
            row = indexed[(tag, task)]
            require(row == evidence[(tag, task)], "A summary changed after the original freeze snapshot")
            require(row.get("returncode") == 0, f"{tag}/{task}: harness returncode is not zero")
            successful_runtime(row.get("runtime"), f"{tag}/{task}")
            require(row.get("code_sha256") == benchmark_digest == row.get("code_sha256_after"),
                    f"{tag}/{task}: before/after source hashes differ from benchmark snapshot")
            policy = tag.removeprefix("eval_")
            require(row.get("policy") == policy, "Final tag and measured policy differ")
            run = inspect_run(ROOT / "benchmarks/work" / task / tag, policy)
            require(run["runtime"] == row["runtime"], "Summary and task runtime differ")
            require(run["run"] == recorded_directory(row.get("run_directory"), run["task_dir"] / "frankenml_runs"),
                    "Summary and task report identify different runs")
            run.update(task=task, tag=tag, log=required_file(ROOT / "benchmarks" / f"{tag}_{task}.log"))
            runs.append(run)

    required_names = (
        "README.md", "requirements.txt", "docs/results.md", "benchmarks/manifest.json",
        "benchmarks/environment.json", "benchmarks/selection_rule.json", "benchmarks/outer_results.json",
        "benchmarks/final_comparison.json", "benchmarks/full_public_results.json", "benchmarks/unit_tests.log",
        "validation/sandbox_llm_venv_suite_summary.json", "validation/sandbox_llm_venv_resource_checks.jsonl",
        "validation/sandbox_llm_venv_tests.log",
    )
    for name in required_names:
        required_file(ROOT / name)
    require((ROOT / "docs/results.md").stat().st_size > 20, "The final results document is empty")
    pair_index(read_json(ROOT / "benchmarks/outer_results.json"), tags, "Outer results")
    read_json(ROOT / "benchmarks/final_comparison.json")
    rule = read_json(ROOT / "benchmarks/selection_rule.json")
    require(rule.get("declared_before_outer_reveal") is True, "The original selection rule lacks a pre-outer declaration")
    candidates = ("benchmarks/component_analysis.json", "docs/internal_components.json",
                  "benchmarks/internal_component_analysis.json")
    component_source = next((ROOT / name for name in candidates if (ROOT / name).is_file()), None)
    require(component_source is not None, "The internal component analysis is missing")
    component = read_json(component_source)
    require(set(component.get("tags", [])) == set(tags), "Component analysis covers different tags")
    local = component.get("local_selection", {})
    require(local.get("status") == "recommended_from_internal_metrics_only"
            and local.get("recommended_tag") == selected,
            "Original freeze does not match the recorded INTERNAL selection rule")
    mock = read_json(ROOT / "validation/sandbox_llm_venv_suite_summary.json")
    require(mock.get("status") == "passed" and mock.get("failures") == 0 and mock.get("errors") == 0,
            "The saved isolated-code/LLM protocol suite did not pass")

    full = read_json(ROOT / "benchmarks/full_public_results.json")
    require(full.get("code_sha256") == context["source_sha256"]
            and full.get("selected_tag") == context["release_selected"] and full.get("policy") == context["policy"],
            "Full-public runs do not use the release source and selected policy")
    full_rows = full.get("runs", [])
    require(len(full_rows) == 2 and {row.get("task") for row in full_rows} == set(TASKS),
            "Both full-public runs must complete before packaging")
    full_runs = []
    for row in full_rows:
        task = row["task"]
        successful_runtime(row.get("runtime"), f"full-public/{task}")
        run = inspect_run(ROOT / "data" / task, context["policy"])
        require(run["runtime"] == row["runtime"], "Full-public result and task runtime differ")
        require(run["run"] == recorded_directory(row.get("run_directory"), run["task_dir"] / "frankenml_runs"),
                "Full-public result and report identify different runs")
        submission = required_file(run["task_dir"] / "submission.csv")
        check = row.get("submission_validation", {})
        require(all(check.get(key) is True for key in ("valid", "exact_identifier_order", "all_values_valid")),
                f"Full-public submission validation did not pass: {task}")
        require(check.get("submission_sha256") == sha256_file(submission)
                and check.get("submission_bytes") == submission.stat().st_size,
                f"Full-public submission changed since validation: {task}")
        require(check.get("test_rows") == run["report"].get("test_rows")
                and check.get("train_rows") == run["report"].get("training_rows"),
                f"Full-public row counts differ: {task}")
        run.update(task=task, submission=submission, submission_sha256=check["submission_sha256"],
                   log=required_file(ROOT / "benchmarks" / f"full_public_{task}.log"))
        full_runs.append(run)
    context.update(frozen=frozen, tags=tags, selected=selected, runs=runs, full_runs=full_runs,
                   component_source=component_source,
                   verification=None if preverify else read_json(ROOT / VERIFICATION_PATH))
    return context


def normalized_bytes(path, normalize):
    raw = path.read_bytes()
    if not normalize:
        return raw, raw
    text = raw.decode("utf-8").replace(str(ROOT), ".")
    if path.suffix == ".json":
        parse_json(text)
    elif path.suffix == ".jsonl":
        for line in text.splitlines():
            if line.strip():
                parse_json(line)
    return raw, text.encode("utf-8")


class Payload:
    def __init__(self):
        self.entries = {}

    def add_file(self, path, name=None, normalize=None):
        path = required_file(path)
        name = archive_name(name or path.relative_to(ROOT).as_posix())
        if normalize is None:
            normalize = path.suffix in TEXT_SUFFIXES or (path.suffix == ".py" and bool({"trials", "refits"} & set(path.parts)))
        item = {"source": path, "normalize": normalize}
        if name in self.entries:
            require(self.entries[name] == item, f"Conflicting archive member: {name}")
        self.entries[name] = item

    def add_text(self, name, text):
        name = archive_name(name)
        require(name not in self.entries, f"Duplicate generated archive member: {name}")
        self.entries[name] = {"generated": text.encode("utf-8")}

    def write(self, archive):
        files = []
        for name, item in sorted(self.entries.items()):
            if "source" in item:
                source = item["source"]
                raw, encoded = normalized_bytes(source, item["normalize"])
                source_name = source.relative_to(ROOT).as_posix()
            else:
                raw = encoded = item["generated"]
                source_name = "generated:" + name
            compression = zipfile.ZIP_STORED if Path(name).suffix in {".npz", ".png"} else zipfile.ZIP_DEFLATED
            archive.writestr(name, encoded, compress_type=compression)
            files.append({"path": name, "source_path": source_name,
                          "source_sha256": hashlib.sha256(raw).hexdigest(),
                          "archive_sha256": hashlib.sha256(encoded).hexdigest(), "bytes": len(encoded)})
        return files


def add_run(payload, run):
    directory, task_dir = run["run"], run["task_dir"]
    for name in ("frankenml_report.json", "frankenml_runtime.json", "task.md"):
        payload.add_file(task_dir / name)
    for name in RUN_REQUIRED:
        payload.add_file(directory / name)
    if (directory / "final_test_predictions.npz").is_file():
        payload.add_file(directory / "final_test_predictions.npz")
    for folder in ("trials", "refits"):
        for path in sorted((directory / folder).rglob("*")):
            if path.is_file() and path.suffix in {".json", ".jsonl", ".npz", ".py", ".log", ".txt"}:
                payload.add_file(path)
    payload.add_file(run["control_predictions"],
                     (directory.relative_to(ROOT) / "initial_control_predictions.npz").as_posix())
    payload.add_file(run["log"])


ARCHIVE_README = """# Содержимое исследовательского архива

Выполняйте команды из корня распакованного архива. Относительная структура
benchmarks/work и data сохранена, поэтому внутренний анализ не требует
редактирования путей. README.md описывает установку окружения и новый запуск.

Исходные train/test/data_dictionary/sample_submission CSV не включены;
скачайте их по ссылкам docs/sources.md. Описания task.md, итоговые submissions
и измеренные run-артефакты сохранены. Повторное обучение выполняйте в отдельной
копии, чтобы сохранить исходные доказательства.

Пересчёт внутренних сравнений без обучения и без чтения outer:

    python benchmarks/analyze_components.py --tags eval_portfolio eval_greedy eval_graph --output ../internal_components_recomputed.json

Независимая проверка целостности из другого каталога:

    PYTHONDONTWRITEBYTECODE=1 python benchmarks/verify_evidence.py . --output ../verification_check.json

Явно разрешённый пересчёт уже раскрытых внешних метрик:

    PYTHONDONTWRITEBYTECODE=1 python benchmarks/verify_evidence.py . --score-outer --output ../verification_with_outer.json

Новые отчёты записываются за пределами архива; окружение Python для проверки
также удобнее создать вне него. Это сохраняет инвентарь зафиксированных файлов.

Для benchmark.py score_outer нужны материализованные development CSV, которых
в архиве нет. Verifier проверяет сохранённые предсказания и sealed-ответы без
исходных CSV. Исходный pre-outer freeze выбрал eval_graph. Последующий релиз
portfolio выбран после просмотра outer: этот outer уже служил выбору релиза
и не является независимой оценкой его качества. Различие записано в
benchmarks/release_selection.json. Исходники экспериментов сохранены отдельно
в benchmarks/frozen_source; корневые исходники относятся к релизу.
Для повтора точной версии экспериментальной серии создайте отдельный рабочий
каталог с solution.py и frankenml из benchmarks/frozen_source, перенесите туда
скрипты benchmarks, тесты и requirements.txt и подготовьте исходные CSV по README.

ML-модели и временные обучающие pickle исключены. Пути request.json к удалённым
входам остаются сведениями об исполнении; отдельный trial_program.py требует
восстановления данных. Для воспроизведения поиска используйте solution.py,
записанные конфигурации и версии зависимостей.

release_manifest.json содержит исходный и архивный SHA256 каждого payload-файла.
Корень проекта заменён на '.' в JSON, JSONL, журналах и документации; пути
окружения вне проекта могут оставаться сведениями об исходной системе.
source_artifacts_sha256 из отчёта анализа относятся к исходным байтам;
archive_sha256 в manifest — к переносимым копиям после нормализации.

Сборка --preverify предназначена для первоначальной проверки. Финальная
сборка требует passed evidence_verification.json с пересчётом outer и тем же
payload_sha256. Сам manifest и verification JSON исключены из payload-хеша,
чтобы добавить подтверждение без циклического хеша.
"""


def make_payload(context):
    payload = Payload()
    for path in context["core"] + context["benchmark_core"]:
        payload.add_file(path, normalize=False)
    for name in ("README.md", "requirements.txt"):
        payload.add_file(ROOT / name)
    for folder in ("docs", "tests"):
        for path in sorted((ROOT / folder).rglob("*")):
            if (path.is_file() and "__pycache__" not in path.parts
                    and path.suffix in {".py", ".md", ".png", ".svg", ".json", ".html", ".pdf", ".txt"}):
                payload.add_file(path)
    for path in sorted((ROOT / "benchmarks").glob("*.py")):
        payload.add_file(path, normalize=False)
    for name in ("manifest.json", "environment.json", "selection_rule.json", "freeze.json",
                 "release_selection.json", "release_default.patch", "outer_results.json",
                 "full_public_results.json", "unit_tests.log", "final_comparison.json"):
        payload.add_file(ROOT / "benchmarks" / name)
    payload.add_file(context["component_source"], "benchmarks/component_analysis.json")
    for task in TASKS:
        payload.add_file(ROOT / "benchmarks/sealed" / f"{task}_outer.npz")
    for name in ("benchmark_gate.json", "release_gate.json", "sandbox_llm_venv_suite_summary.json",
                 "sandbox_llm_venv_resource_checks.jsonl", "sandbox_llm_venv_tests.log"):
        payload.add_file(ROOT / "validation" / name)
    for tag in context["tags"]:
        payload.add_file(ROOT / "benchmarks" / f"{tag}_summary.json")
    for run in context["runs"]:
        add_run(payload, run)
    for run in context["full_runs"]:
        add_run(payload, run)
        payload.add_file(run["submission"])
    payload.add_text("ARCHIVE_README.md", ARCHIVE_README)
    return payload


def payload_hash(files):
    encoded = "".join(f"{row['path']}\0{row['archive_sha256']}\n"
                      for row in sorted(files, key=lambda item: item["path"]))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def validate_verification(report, context, digest):
    require(isinstance(report, dict) and report.get("status") == "passed" and report.get("ok") is True,
            "Final packaging requires passed evidence_verification.json; use --preverify for the first build")
    require(report.get("source_sha256") == context["source_sha256"]
            and report.get("release_source_sha256") == context["source_sha256"]
            and report.get("benchmark_source_sha256") == context["benchmark_source_sha256"],
            "Verification used different benchmark/release sources")
    require(report.get("frozen_tags") == context["tags"] and report.get("selected_tag") == context["selected"],
            "Verification used another original freeze")
    require(report.get("release_selected_tag") == context["release_selected"]
            and report.get("release_selection_status") == "post_outer_selection",
            "Verification does not preserve the post-outer release selection scope")
    require(report.get("runs_verified") == 6 and report.get("outer_scored") is True,
            "Final verification must cover all six frozen runs and explicitly score outer")
    require(report.get("full_public_runs_verified") == 2 and report.get("payload_verified") is True,
            "Final verification must cover both full-public runs and every payload byte")
    for name in ("source_hash", "frozen_selection", "runtime_success", "code_consistency", "split_consistency",
                 "budget_consistency", "artifact_consistency", "outer_metrics", "release_provenance", "full_public_runtime"):
        require(report.get("checks", {}).get(name) is True, f"Required verification check did not pass: {name}")
    require(not report.get("errors"), "Verification report contains errors")
    require(report.get("payload_sha256") == digest,
            "Payload changed after verification; rebuild --preverify and verify again")


def check_zip(path, required_members):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), f"Duplicate members in {path.name}")
        for name in names:
            archive_name(name)
        require(set(required_members).issubset(names), f"Required ZIP members missing from {path.name}")
        require(archive.testzip() is None, f"ZIP integrity check failed: {path.name}")


def package(output, preverify=False):
    context = collect_context(preverify)
    payload = make_payload(context)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    produced = ("frankenml_solution.zip", "frankenml_research.zip",
                "regression_submission.csv", "classification_submission.csv")
    with tempfile.TemporaryDirectory(prefix="frankenml-release-", dir=output) as temporary:
        staging = Path(temporary)
        platform = Payload()
        for path in context["core"]:
            platform.add_file(path, normalize=False)
        platform.add_file(ROOT / "requirements.txt")
        platform.add_text("RUN.txt", "FrankenML — исходный код для платформы\n\n"
                          "Python 3.12, зависимости из requirements.txt организатора.\n"
                          "Запуск: python solution.py /absolute/path/to/task.md\n"
                          "Результат: submission.csv рядом с task.md.\n"
                          f"Политика релиза: {context['policy']}; source SHA256: {context['source_sha256']}.\n"
                          "Политика выбрана после просмотра локального outer; независимый финальный score неизвестен.\n"
                          "Используются OPENAI_API_KEY, OPENAI_MODEL, OPENAI_BASE_URL организатора.\n"
                          "Без них работает ML-only fallback, явно отмеченный в отчёте.\n"
                          "Лимит по умолчанию: 10620 секунд от запуска, максимум 8 CPU.\n"
                          "Полный успех: runtime.status=completed и runtime.returncode=0.\n"
                          "Документация и численные доказательства: frankenml_research.zip.\n")
        with zipfile.ZipFile(staging / produced[0], "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            platform.write(archive)
        with zipfile.ZipFile(staging / produced[1], "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            files = payload.write(archive)
            digest = payload_hash(files)
            verification_sha256 = None
            if not preverify:
                validate_verification(context["verification"], context, digest)
                _, encoded = normalized_bytes(ROOT / VERIFICATION_PATH, True)
                archive.writestr(VERIFICATION_PATH, encoded)
                verification_sha256 = hashlib.sha256(encoded).hexdigest()
            manifest = {
                "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                "stage": "preverify" if preverify else "final", "source_sha256": context["source_sha256"],
                "release_source_sha256": context["source_sha256"],
                "benchmark_source_sha256": context["benchmark_source_sha256"],
                "frozen_tags": context["tags"], "selected_tag": context["selected"],
                "release_selected_tag": context["release_selected"], "release_selection_status": "post_outer_selection",
                "files": files, "payload_sha256": digest, "excluded_from_payload": list(EXCLUDED_FROM_PAYLOAD),
                "verification_report_sha256": verification_sha256,
            }
            archive.writestr("release_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False))
        require(source_hash(context["core"]) == context["source_sha256"], "Release source changed during packaging")
        require(source_hash(context["benchmark_core"]) == context["benchmark_source_sha256"],
                "Benchmark source snapshot changed during packaging")
        check_zip(staging / produced[0], {"solution.py", "frankenml/__init__.py", "requirements.txt", "RUN.txt"})
        check_zip(staging / produced[1], {"README.md", "docs/results.md", "release_manifest.json",
                                        "benchmarks/freeze.json", "benchmarks/release_selection.json"})
        for run in context["full_runs"]:
            destination = staging / f"{run['task']}_submission.csv"
            shutil.copyfile(run["submission"], destination)
            require(sha256_file(destination) == run["submission_sha256"],
                    f"Submission changed during packaging: {run['task']}")
        records = [{"name": name, "bytes": (staging / name).stat().st_size,
                    "sha256": sha256_file(staging / name), "stage": "preverify" if preverify else "final"}
                   for name in produced]
        (staging / "artifact_manifest.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
        # Complete all gates and ZIP checks before replacing a prior deliverable.
        for name in (*produced, "artifact_manifest.json"):
            (staging / name).replace(output / name)
    print(json.dumps({"stage": "preverify" if preverify else "final", "payload_sha256": digest,
                      "artifacts": records}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "deliverables")
    parser.add_argument("--preverify", action="store_true",
                        help="Initial complete-evidence build before independent archive verification")
    arguments = parser.parse_args()
    try:
        package(arguments.output, preverify=arguments.preverify)
    except (ReleaseError, OSError, json.JSONDecodeError) as error:
        parser.exit(2, f"Package rejected: {error}\n")
