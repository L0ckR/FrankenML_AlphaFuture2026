"""Package the frozen v5 and the evidence for the repeated-zero investigation."""
from __future__ import annotations

import ast
import datetime
import hashlib
import json
from pathlib import Path
import re
import urllib.parse
import zipfile

BASE = Path(__file__).resolve().parent
DEST = BASE.parent / "deliverables_v5"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    DEST.mkdir(exist_ok=True)
    public = json.loads((BASE / "public_smoke_v5/summary.json").read_text())
    targeted = json.loads((BASE / "runtime_forensics/v5_integrity_tests.json").read_text())
    assert public["passed"] and targeted["passed"]
    source = BASE / "v5"
    source_files = sorted(source.rglob("*.py")) + [source / "requirements.txt", source / "RUN.txt"]
    py_inventory = {str(p.relative_to(source)): sha(p.read_bytes()) for p in source_files if p.suffix == ".py"}
    assert py_inventory | {"requirements.txt": sha((source / "requirements.txt").read_bytes())} == public["source_inventory_before"] == public["source_inventory_after"]
    assert (source / "requirements.txt").read_bytes() == (BASE / "official/requirements.txt").read_bytes()
    for p in source_files:
        if p.suffix == ".py":
            ast.parse(p.read_text(), feature_version=(3, 12))
    solution = DEST / "frankenml_solution_v5.zip"
    with zipfile.ZipFile(solution, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in source_files:
            z.write(p, p.relative_to(source).as_posix())
    with zipfile.ZipFile(solution) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(set(z.namelist())) == 22
        assert "solution.py" in z.namelist() and "requirements.txt" in z.namelist()
        for p in source_files:
            assert z.read(p.relative_to(source).as_posix()) == p.read_bytes()
    official = json.loads((BASE / "official/contract_audit.json").read_text())
    dependency = json.loads((BASE / "dependency_audit.json").read_text())
    manifest = {
        "created_at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "submission_archive": solution.name, "submission_archive_sha256": sha(solution.read_bytes()),
        "submission_archive_bytes": solution.stat().st_size,
        "submission_archive_members": len(source_files),
        "python_files": len(py_inventory), "source_inventory": py_inventory,
        "requirements_sha256": sha((source / "requirements.txt").read_bytes()),
        "exact_source_measured_in_both_public_runs": True,
        "official_source_files_unchanged_count": len(official["files_checked"]),
        "all_official_files_unchanged": official["all_12_unchanged"],
        "official_sources_checked_utc": official["checked_utc"],
        "dependency_resolution_succeeded": dependency["resolution_succeeded"],
        "all_37_dependency_pins_satisfied": dependency["all_pins_satisfied"],
        "full_platform_image_reproduced": False,
        "targeted_checks": len(targeted["checks"]), "targeted_checks_passed": targeted["passed"],
        "public_run_checks": sum(len(r["checks"]) for r in public["runs"]),
        "public_run_checks_passed": public["passed"],
        "new_api_calls": 0,
        "official_grading_run_observed": False,
        "latest_zero_score_root_cause_confirmed": False,
        "confirmed_code_defects": ["pure_emergency_prior_accepted_as_success", "engine_nonzero_exit_suppressed_by_csv_presence"],
        "unchanged_ml_behavior_scope": "models, features, split, ensemble, LLM client, portfolio recipes and default budgets",
    }
    (DEST / "verification_v5.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    reg, cls = public["runs"]
    report = f'''РАЗБОР ПОВТОРНОГО НУЛЕВОГО БАЛЛА И ИСПРАВЛЕНИЕ V5
20 октября 2026 года

Главный вывод

Подтверждены две ошибки в моём контроле завершения v4: чисто аварийный CSV
считался успешным решением; ненулевой код движка мог подавляться наличием CSV.
Обе ошибки воспроизведены на неизменённых исходниках выданной v4.
При этом ранее выданные два CSV, полученные полными запусками v3, корректны
по формату, ID и восстановлению из обученных ансамблей. Какой именно файл
создан внутри последней проверки платформы, без её журнала или CSV неизвестно.
Исправление этих дефектов не доказывает причину конкретного нулевого балла
и не устанавливает качество на скрытых метках.

1. Что было проверено именно в выданных файлах

Восстановлен frankenml_solution_v4.zip с SHA256
4205f47ef6addbaee0fe35bcee9e4f7e7ec7279c621b3490799993193bda431b.
Байты совпадают с архивом, сохранённым при предыдущей передаче.

Регрессионный CSV: 22449 строк, заголовок id,site_eui.
Классификационный CSV: 41166 строк, заголовок id,attack_cat.
В обоих: ноль расхождений в порядке ID относительно свежих test.csv;
ноль отсутствующих, лишних и повторных ID; нет пустых/недопустимых значений.
Классификация содержит исходные строковые названия, предсказаны все 10 классов.

Регрессионные значения точно совпали с независимо восстановленной смесью
трёх сохранённых full-refit NPZ: максимальное расхождение 0.
В классификации ни одна из 41166 меток не отличается от argmax смеси
в правильном порядке классов. Численная погрешность смеси вероятностей
относительно сохранённого NPZ не более 3.33e-16.
Это не копии sample_submission и не постоянные аварийные предсказания.
У регрессии 22179 различных значений, диапазон примерно 14.80–440.19.

Доказательства: output_forensics/current_official_csv_validation.json,
output_forensics/csv_prediction_reconstruction.json.
Скрипт output_forensics/audit_outputs.py пересчитывает смесь по включённым
сохранённым NPZ; для него нужны numpy/pandas/scikit-learn из разрешённого
окружения. Свежие большие исходные train/test берутся из папки организаторов.

2. Воспроизведение ошибок v4

Первый сценарий специально ограничен одним LightGBM trial в окружении,
где LightGBM отсутствует. Это проверка обработки отказа, а не утверждение
об установленном окружении платформы. Trial получает ModuleNotFoundError,
успешных моделей 0, selection=null. В submission.csv остаются 20 одинаковых
значений 6.4875. Но solution.py возвращает 0 и status=completed.

Во втором сценарии каталогом занято имя итогового frankenml_report.json.
Это специально внесённая ошибка файловой системы. Движок получает
IsADirectoryError и возвращает 1, а solution.py снова возвращает 0,
поскольку уже существует свежий аварийный CSV.

Код v4 сначала вызывал Engine._fallback(), а затем принимал наличие свежего
файла как достаточное условие успеха. Проверка существования CSV не доказывала
ни успешное обучение, ни правильное завершение движка. Это моя ошибка.

Доказательства: runtime_forensics/silent_failure_result.json,
runtime_forensics/masked_engine_error_result.json, соответствующие .py
для воспроизведения и файлы маленьких тестовых задач.

3. Что меняет v5

Изменены solution.py и frankenml/engine.py, добавлен
frankenml/submission_state.py. RUN.txt обновлён отдельно как инструкция.

Аварийный prior записывается только в диагностический каталог текущего
запуска, как emergency_prior.csv. Объявленный submission.csv публикуется
после успешного обучения. Для него сохраняются ID текущего запуска, путь
и SHA задачи, путь/SHA/размер фактического CSV и сведения о выбранных моделях.
Проверяется, что каждая модель действительно завершила обучение; для full
refit проверяется реальный статус full_training. Веса и кодировка классов
в ML-части не изменены.

Чужой/старый запуск, изменённые байты CSV, изменённые сведения о происхождении
и чистый prior не принимаются как успех. Ошибка движка возвращается наружу
ненулевым кодом даже при наличии корректного обученного CSV. Краткие ошибки
последних trial теперь видны в stderr, а не только во внутренних журналах.

При собственном дедлайне может использоваться подтверждённый ответ уже
обученной модели; этот статус называется deadline_with_trained_checkpoint.
Данная ветка проверена чтением кода, отдельного испытания с дедлайном нет.
Агрегированные счётчики training читаются из последнего снимка trials.json
и могут отстать при внезапной остановке. Подтверждённые участники конкретного
CSV и фактическое состояние их refit перечислены в submission_provenance.

Модели, признаки, разбиение, выбор ансамбля, LLM-клиент и настройки поиска
сохранены от v4. Исправление касается публикации результата и ошибок.
Точный diff: runtime_forensics/v5_runtime_changes.patch.

4. Проверка исправления

Все 15 целевых проверок прошли. В частности:
- отсутствующий LightGBM: код 1, no_trained_submission, CSV для платформы
  не опубликован, причина видна в stderr;
- настоящий fit и полный refit: код 0, 20 непостоянных корректных ответов;
- ошибка записи отчёта после настоящего fit/refit: код движка 1 и внешний
  код 1, хотя обученный CSV сам по себе корректен;
- изменённые CSV, manifest и сведения другого запуска отклоняются.

Независимый reviewer восстановил значения двух маленьких обученных CSV
из соответствующих refit-NPZ: максимальное расхождение 0.

Дополнительно выполнены два настоящих запуска именно исходников финальной
v5 на полных публичных train и официальных test без меток. Исходные task.md
использованы побайтно. Запуск сделан из постороннего рабочего каталога,
лишние аргументы после пути не меняют настройки, как требует baseline.
Поиск сокращён до 4 экспериментов, 300 секунд и 8 CPU; LLM выключена только
в этом исследовательском запуске. Полный refit включён.

Регрессия:
  успешных trial: {reg['trials_successful']} из 4;
  выбранных моделей / успешных полных refit: 2 / 2;
  полный train: 53308 строк, ответы: {reg['output_rows']} строк;
  время supervisor: {reg['runtime']['wall_seconds']:.3f} с;
  пик RSS дерева процессов: {reg['runtime']['peak_process_tree_rss_mb']:.2f} MiB;
  проверка происхождения CSV и полного refit: пройдена.

Классификация:
  успешных trial: {cls['trials_successful']} из 4;
  выбранных моделей / успешных полных refit: 2 / 2;
  полный train: 87670 строк, ответы: {cls['output_rows']} строк;
  время supervisor: {cls['runtime']['wall_seconds']:.3f} с;
  пик RSS дерева процессов: {cls['runtime']['peak_process_tree_rss_mb']:.2f} MiB;
  проверка происхождения CSV и полного refit: пройдена.

По 20 проверок каждого публичного запуска прошли, 40 из 40.
Это проверка исполнения при сокращённом поиске, а не новый результат
сравнения качества и не замер полного 36-trial LLM-бюджета. Новых API-вызовов 0.
Часть ML-окружения установлена заново: 12 реально используемых библиотек
точно по разрешённым версиям, pip check пройден. Образ платформы неизвестен.
Файлы: public_smoke_v5/summary.json, runtime_forensics/v5_integrity_tests.json,
output_forensics/v5_independent_review.json, ml_environment.json.

5. Requirements и актуальность официальных файлов

requirements.txt в v4 и v5 побайтно совпадает с текущим официальным файлом:
37 закреплённых пакетов, 748 байт, SHA256
9173b0388532fbd2a709e4f4b3029e3b9ccab685fce43a85261ffa1ba95efbe6.

Полный pip dry-run с --ignore-installed разрешил все 37 закреплённых
версий и 133 дистрибутива с транзитивными зависимостями, код 0.
Предположение о конфликте openai/langchain-openai не подтвердилось;
метаданные точного wheel требуют openai>=1.68.2,<2.0.0.
Это не полная установка всех 37 библиотек и не проверка Docker-образа.
Менять requirements по результатам этой проверки оснований нет.

Все 12 официальных файлов повторно скачаны и сравнены по SHA256.
По состоянию на 20 октября 2026, 14:13:59 МСК изменений не обнаружено.
В PDF официальный requirements обозначен как список доступных библиотек;
явного требования переустанавливать весь список из ZIP не найдено.
Моё прежнее объяснение нуля сокращённым списком нельзя считать установленной
причиной без журнала сборки.

Источник: https://drive.google.com/drive/folders/1eUjfuovujgEoUbtotU9uRGWLo-RacY3T
Доказательства: official/contract_audit.json, dependency_audit.json,
full_requirements_resolution.log, dependency_resolution_metadata.json.
Последний содержит точные версии и зависимости из pip report без описаний
пакетов и ссылок; SHA полного исходного report сохранён в его заголовке.

6. Что загружать и чего пока не установлено

Архив для платформы: {solution.name}
Размер: {solution.stat().st_size} байт.
SHA256: {sha(solution.read_bytes())}
Внутри 20 Python-файлов, requirements.txt и RUN.txt; solution.py в корне.
Проверены байты внутри готового ZIP, CRC и синтаксис Python 3.12.
Они совпадают с исходниками обоих новых запусков и целевых проверок.

Платформа сама передаёт путь к task.md; ручная настройка не нужна.
Одинаковый ZIP используется для обеих задач. По умолчанию сохранены
10620 секунд, 36 экспериментов, legacy+portfolio и подключение LLM
из OPENAI_API_KEY/OPENAI_MODEL/OPENAI_BASE_URL платформы.

Архив аудита не является посылкой. Его маленькие/сокращённые диагностические
CSV не предлагаются как улучшенные финальные предсказания.

Чтобы установить причину последнего нулевого балла, нужны статус и stderr
этого запуска либо созданный им CSV/frankenml_runtime.json, если платформа
их показывает. Корректное исполнение также может получить 0 по нормированной
метрике, если качество не выше baseline. Скрытых меток и официальных RMSE/F1
в этом аудите нет. Нельзя честно выбирать между этой причиной и ошибкой
исполнения по одному числу 0.
'''
    (DEST / "zero_score_audit_v5.txt").write_text(report, encoding="utf-8")

    included = {}
    def include(p, name=None):
        p = Path(p)
        if p.is_file() and not p.is_symlink():
            included[name or p.relative_to(BASE).as_posix()] = p

    for subtree in ["v4", "v5", "runtime_forensics", "output_forensics", "public_smoke_v5"]:
        for p in (BASE / subtree).rglob("*"):
            if p.suffix in {".py", ".json", ".jsonl", ".csv", ".npz", ".log", ".patch", ".txt", ".md"} and "__pycache__" not in p.parts:
                include(p)
    for rel in ["run_public_smoke_v5.py", "build_v5_delivery.py", "ml_environment.json", "ml_env_install.log", "dependency_audit.json", "dependency_conflicts.json", "dependency_resolution_metadata.json", "full_requirements_resolution.log", "official/contract_audit.json", "official/baseline.py", "official/requirements.txt", "official/regression_task.md", "official/classification_task.md", "official/regression/data_dictionary.csv", "official/classification/data_dictionary.csv", "restored/frankenml_solution_v4.zip", "restored/regression_submission_measured_v3.csv", "restored/classification_submission_measured_v3.csv"]:
        include(BASE / rel)
    for task in ["regression", "classification"]:
        work = BASE / "research/benchmarks/release_full_public_work" / task / "llm3_full_legacy"
        include(work / "submission.csv")
        run = next((work / "frankenml_runs").iterdir())
        for name in ["selection.json", "profile.json", "final_test_predictions.npz"]:
            include(run / name)
        for member in json.loads((run / "selection.json").read_text())["members"]:
            refit = run / "refits" / ("refit_" + member["trial_id"])
            for name in ["predictions.npz", "evidence.json"]:
                include(refit / name)
    include(DEST / "zero_score_audit_v5.txt", "AUDIT.txt")
    include(DEST / "verification_v5.json", "verification_v5.json")
    include(solution, solution.name)
    # Transfer credentials and runtime helpers are intentionally never selected.
    blocked = re.compile(rb"oc_sk_[A-Za-z0-9_-]{12,}|X-Amz-Signature=[0-9a-f]{16,}|X-Goog-Signature=[0-9a-f]{16,}", re.I)
    inventory = []
    for name, p in sorted(included.items()):
        data = p.read_bytes()
        if blocked.search(data):
            raise RuntimeError("Potential transfer or API credential in selected evidence: " + name)
        for raw_url in re.findall(rb"https?://[^\s\"'<>]+", data):
            url = urllib.parse.urlsplit(raw_url.decode("utf-8", errors="ignore"))
            sensitive_query = {k.lower() for k in urllib.parse.parse_qs(url.query)} & {
                "x-amz-signature", "x-goog-signature", "sig", "signature", "access_token", "token", "authorization"}
            if url.username or url.password or sensitive_query:
                raise RuntimeError("Authenticated URL in selected evidence: " + name)
        inventory.append({"path": name, "bytes": len(data), "sha256": sha(data)})
    audit = DEST / "frankenml_zero_score_audit_v5.zip"
    with zipfile.ZipFile(audit, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name, p in sorted(included.items()):
            z.write(p, name)
        z.writestr("evidence_inventory.json", json.dumps(inventory, indent=2) + "\n")
    with zipfile.ZipFile(audit) as z:
        assert z.testzip() is None
        for member in inventory:
            assert sha(z.read(member["path"])) == member["sha256"]
    result = {
        "solution": {"name": solution.name, "bytes": solution.stat().st_size, "sha256": sha(solution.read_bytes())},
        "audit": {"name": audit.name, "bytes": audit.stat().st_size, "sha256": sha(audit.read_bytes()), "members": len(inventory) + 1},
        "checks": {"solution_zip_byte_identity": True, "both_zip_crc": True, "evidence_member_hashes": True,
                   "official_requirements_byte_identity": True, "source_matches_measured_v5": True,
                   "secret_and_transfer_url_scan": "no_matches"},
    }
    (DEST / "delivery_checks_v5.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
