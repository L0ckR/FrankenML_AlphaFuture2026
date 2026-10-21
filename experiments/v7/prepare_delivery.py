"""Summarize completed root-copy checks and retain their reproducible evidence."""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import zipfile
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "deliverables"
INTEGRATION = ROOT / "reproduction" / "v7_platform_integration_local"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    frozen = read(ROOT / "source_frozen_v7.json")
    previous = read(ROOT / "reproduction" / "v6_root_only" / "result.json")
    review = read(ROOT / "review" / "independent_review_results.json")
    assert review["static_pass"] and all(review["checks"].values())
    suite = read(INTEGRATION / "summary.json")
    runs = suite["runs"]
    assert len(runs) == 3 and all(r["passed"] for r in runs)
    assert previous["returncode"] == 1 and previous["expected_missing_frankenml"]
    assert not previous["submission_created"]
    archive = Path(frozen["archive"])
    assert sha(archive) == frozen["archive_sha256"]
    assert suite["archive_sha256"] == frozen["archive_sha256"]
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == 20
        assert all("/" not in n and "\\" not in n and (n.endswith(".py") or n == "requirements.txt")
                   for n in z.namelist())
        for name, digest in frozen["files"].items():
            assert hashlib.sha256(z.read(name)).hexdigest() == digest
        assert z.read("requirements.txt") == (ROOT.parent / "upload" / "requirements.txt").read_bytes()
        assert not any(re.search(rb"oc_sk_[A-Za-z0-9_-]+|sk-proj-[A-Za-z0-9_-]{20,}", z.read(n))
                       for n in z.namelist())
    compact_runs = []
    for result in runs:
        runtime = result["runtime"]
        compact_runs.append({
            "task": result["task"], "exit_code": result["returncode"],
            "wall_seconds": result["wall_seconds"],
            "peak_process_tree_rss_mib": runtime["peak_process_tree_rss_mb"],
            "checks_passed": result["checks_passed"], "checks_total": result["checks_total"],
            "training": runtime["training"], "measured_selected_refit_rows": result["measured_selected_refit_rows"],
            "submission_sha256": result["submission_sha256"],
            "submission_path": runtime["output_path"],
            "llm_roles": result["llm_roles"], "real_llm": False,
        })
    summary = {
        "created_moscow": datetime.now(ZoneInfo("Europe/Moscow")).isoformat(),
        "submission": frozen,
        "previous_v6_root_copy_reproduction": previous,
        "independent_review": review,
        "integration": compact_runs,
        "checks_passed": sum(r["checks_passed"] for r in runs),
        "checks_total": sum(r["checks_total"] for r in runs),
        "external_llm_calls": 0,
        "official_platform_submission_performed": False,
        "limitations": [
            "The organizer's documented root-copy and command were reproduced locally; its exact Docker image was not.",
            "Public tests used four actual ML trials and a 300-second budget per task, not the full 10620-second production default.",
            "The local HTTP server returned predefined protocol fixtures; the organizer's real LLM was not queried.",
            "This environment does not implement Landlock; those conditional isolation checks could not execute.",
            "The newly supplied copy rule explains the reproduced import failure; historical platform logs are unavailable.",
            "Output contract success is not a measured official score or a guarantee of positive hidden-task performance.",
        ],
    }
    (OUT / "verification_v7.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    lines = [
        "FrankenML v7: исправление структуры ZIP под фактический загрузчик",
        "Дата: " + summary["created_moscow"], "",
        "ФАЙЛ ДЛЯ ЗАГРУЗКИ НА ПЛАТФОРМУ",
        archive.name, f"Размер: {archive.stat().st_size} байт.",
        "SHA256: " + frozen["archive_sha256"],
        "20 файлов в корне: solution.py, 18 frankenml_*.py и requirements.txt.",
        "Папок и других типов файлов в посылке нет. Архив проверен по CRC и SHA256 каждого файла.",
        "requirements.txt побайтно совпадает с предоставленным организаторским файлом (748 байт).",
        "SHA256 requirements: " + frozen["files"]["requirements.txt"], "",
        "ВОСПРОИЗВЕДЁННЫЙ ДЕФЕКТ ПРЕДЫДУЩЕЙ ПОСЫЛКИ",
        "По новой инструкции платформа копирует только корневые .py и requirements.txt.",
        "Из v6 при таком копировании остаются только solution.py и requirements.txt; пакет frankenml/ пропускается.",
        f"Команда python3 solution.py task.md завершилась за {previous['wall_seconds']:.3f} сек с exit code 1:",
        "    from frankenml.config import Config",
        "    ModuleNotFoundError: No module named 'frankenml'",
        "До вызовов LLM и обучения программа не дошла. submission.csv не появился.",
        "Это локально воспроизведённый отказ по указанному правилу загрузки. Исторических логов платформы нет.",
        "Прежние проверки с полной распаковкой ZIP не воспроизводили этот шаг загрузчика.", "",
        "ИСПРАВЛЕНИЕ",
        "Все модули перенесены в корень, например frankenml/config.py -> frankenml_config.py.",
        "Исправлены 29 относительных и 5 абсолютных импортов, команды трёх дочерних модулей и trial_program.py.",
        "Исправлены два вычисления каталога исходников и разрешения на чтение плоских Python-модулей в Landlock.",
        "Параметры моделей, валидация, метрики, AutoResearch и API-клиент остаются как в v6.",
        f"Независимое ревью: {review['static_checks_passed']}/{review['static_checks_total']}; AST всех 19 Python-файлов эквивалентен v6 после нормализации только перечисленных изменений.", "",
        "ПРОВЕРКА ЧЕРЕЗ ТОЧНУЮ КОМАНДУ ПЛАТФОРМЫ",
        "В каждый новый каталог задачи скопированы только разрешённые корневые файлы ZIP и входные данные.",
        "Команда: python3 solution.py task.md. Рабочая папка совпадает с папкой task.md.",
        "Унаследованный PYTHONPATH отсутствовал. Импорты всех модулей проверены из копии в папке задачи.",
        "Python 3.12, 8 CPU, локальный предел памяти 6500 MiB; публичные тесты — 4 эксперимента и 300 секунд.",
        "Использованы версии реально необходимых библиотек из исходного requirements.txt.",
        "LLM в публичных проверках заменена локальным HTTP-сервером с заданными тестом ответами.",
        "Код признаков действительно исполняется в отдельном процессе, после него действительно обучаются модели.",
        "Предписанная тестом функция сохраняет исходные признаки и добавляет два; это не открытие реальной LLM.", "",
    ]
    for result in compact_runs:
        lines += [result["task"] + ":",
            f"  exit code {result['exit_code']}; полное время {result['wall_seconds']:.3f} сек; пик RSS {result['peak_process_tree_rss_mib']:.2f} MiB;",
            f"  проверки {result['checks_passed']}/{result['checks_total']}; успешных моделей {result['training']['trials_successful']};",
            "  фактические строки полного fit выбранных моделей: " + str([r["training_rows"] for r in result["measured_selected_refit_rows"]]) + ";",
            "  SHA256 submission.csv: " + result["submission_sha256"], ""]
    lines += [
        f"Всего интеграционных проверок: {summary['checks_passed']}/{summary['checks_total']}.",
        "CSV регрессии: 22449 строк, id/site_eui. Классификации: 41166 строк, id/attack_cat.",
        "Проверены порядок id, строки/колонки шаблона, отсутствие пропусков, числовая корректность/имена классов.",
        "Все выбранные модели публичных задач переобучены на всех 53308/87670 строках train.",
        "Данные и исходники после запусков сохранили исходные хеши.", "",
        "ГРАНИЦЫ ПРОВЕРКИ",
        "Реальный API организатора и точный Docker-образ не воспроизведены. Официального сабмита в этом разборе нет.",
        "Landlock в текущем окружении возвращает Function not implemented; его отдельные runtime-проверки пропущены честно.",
        "Изоляция сгенерированной функции и запуск дочерних процессов проверены в фактических интеграциях.",
        "Рабочий лимит production остаётся 10620 секунд (2 часа 57 минут), максимум 36 экспериментов.",
        "Указанное время тестов относится к короткой проверке исполнения, а не ко всему поиску с настоящей LLM.",
        "Исправление упаковки устраняет воспроизведённый import-отказ, но не является измерением официального балла.",
        "v7_audit.zip — материалы диагностики; этот архив не предназначен для загрузки на платформу.",
    ]
    (OUT / "v7_verification.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    selected = {}
    def add(path, name=None):
        if path.is_file() and not path.is_symlink():
            selected[name or str(path.relative_to(ROOT))] = path
    for name in ["build_flat_submission.py", "prepare_delivery.py", "source_frozen_v7.json", "v6_to_v7.patch"]:
        add(ROOT / name)
    for file in (ROOT / "source").glob("*"):
        add(file)
    for file in (ROOT / "review").rglob("*"):
        if file.suffix in {".py", ".json", ".txt"} and "__pycache__" not in file.parts:
            add(file)
    for file in (ROOT / "reproduction" / "v6_root_only").glob("*"):
        add(file)
    add(ROOT / "reproduction" / "reproduce_root_copy.py")
    add(ROOT / "reproduction" / "REPRODUCTION.txt")
    add(ROOT / "reproduction" / "run_flat_integration.py")
    for file in INTEGRATION.rglob("*"):
        if file.is_file() and file.suffix in {".py", ".json", ".jsonl", ".txt", ".md", ".csv"}:
            if any(part in {"participants", "__pycache__", "mpl_config", "review_taskdir"} for part in file.relative_to(INTEGRATION).parts):
                continue
            add(file)
    add(OUT / "verification_v7.json", "verification_v7.json")
    add(OUT / "v7_verification.txt", "v7_verification.txt")
    add(ROOT.parent / "v6_investigation" / "deliverables" / "frankenml_solution_v6.zip", "previous/frankenml_solution_v6.zip")
    add(ROOT.parent / "upload" / "baseline.py", "official_contract/baseline.py")
    add(ROOT.parent / "upload" / "requirements.txt", "official_contract/requirements.txt")
    audit_path = OUT / "v7_audit.zip"
    with zipfile.ZipFile(audit_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, path in sorted(selected.items()):
            z.write(path, arcname=name)
    with zipfile.ZipFile(audit_path) as z:
        assert z.testzip() is None
    delivery = {p.name: {"path": str(p), "bytes": p.stat().st_size, "sha256": sha(p)}
                for p in [archive, OUT / "v7_verification.txt", audit_path]}
    (OUT / "delivery_manifest.json").write_text(json.dumps(delivery, indent=2) + "\n")
    print(json.dumps(delivery, indent=2))


if __name__ == "__main__":
    main()
