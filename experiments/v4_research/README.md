# FrankenML v4: решение для автоматического запуска

Платформа автоматически запускает solution.py и передаёт путь к описанию задачи
первым позиционным аргументом. Ручная настройка не требуется. При отсутствии
аргумента читается task.md из текущего каталога. Все аргументы после первого
игнорируются, как в baseline.py; они не превращаются в настройки ML или API.
Переменные OPENAI_API_KEY, OPENAI_MODEL и OPENAI_BASE_URL предоставляет платформа.
Модель, endpoint и ключ не зашиты в исходники.

Эквивалентный вызов для справки:

    python benchmarks/submission_source_v4/solution.py /path/to/task.md

Для загрузки на платформу предназначен frankenml_solution_v4.zip: solution.py,
пакет frankenml и полный официальный requirements.txt находятся в корне ZIP.
Одинаковый режим legacy включён по умолчанию для обеих задач:
LLM и код признаков включены; лимиты — 8 HTTP попыток, 18 000 выходных токенов,
10 620 секунд, 36 экспериментов и до 8 CPU. Включён финальный refit выбранных
моделей на полном train. Аргументы вроде --offline или --time-budget после пути
задачи игнорируются. Дополнительные FRANKEN-переменные для выбранного режима
не требуются.

Requirements совпадает с организаторским файлом побайтно: 37 фиксированных
пакетов, 748 байт, SHA256 9173b0388532fbd2a709e4f4b3029e3b9ccab685fce43a85261ffa1ba95efbe6.
Это проверяется по байтам внутри готового ZIP. Исторический ZIP содержал
12 пакетов; ошибка комплектации и восстановление полного списка задокументированы.
Версии 12 реально используемых пакетов проверены отдельно. Установка всех
37 пакетов в исследовательской среде не заявляется. Платформа использует Python 3.12.

## Три роли исходников и область измерений

V2 benchmark SHA: 1ea86c65244d141a32a20fd32e948fad655ba3d302722e2c973f7de01214d781.
Измеренный v3 SHA: 6fad28ccf4dcb46553fe753c0d159071fad2f60c9cb1d4c866de9aac5836a379.
Итоговый v4 SHA: 60ce295fe22899ef9d220d2cb7bbe0fbd45e2b55b4e8d5fcc29866680184fd33.

В v4 изменён только solution.py: удалены argparse и изменения окружения из CLI,
путь выбирается точно по правилу первого аргумента baseline. Остальные 18 Python
файлов и requirements.txt побайтно совпадают с измеренным v3. Точный diff, AST-
проверка, неизменность START, таймеров и остального supervisor сохранены в
validation/submission_build_v4.json и validation/submission_source_v4.patch. Настройки моделей, LLM-loop, feature code, selector,
refit и лимиты после чтения окружения не менялись.

Два полных запуска с реальной qwen3.8-max через OpenCode Go относятся к v3:
benchmarks/llm3_full_legacy_release_full_public_results.json. Выполнены полный train, официальный test без меток,
полный refit, проверки времени, памяти, порядка ID и фактических API requests.
Их времена, внутренние метрики и CSV не переименовываются в измерения v4.
Файлы regression_submission_measured_v3.csv и classification_submission_measured_v3.csv
содержат именно сохранённые результаты этих запусков. Качество официального test
неизвестно; official_test_metric=null.

V4 отдельно проверен двумя маленькими реальными локальными запусками с лишними
аргументами и без API: validation/submission_cli_v4/integration_tests.json. Это проверка интерфейса,
обучения, полного refit и CSV, а не новое сравнение качества или замер полного
бюджета v4. Результаты Go/Max не являются оценкой организаторской Qwen3.8-27B.
Для измеренного Go API использовались только исследовательские transport,
thinking/proxy и ограничение памяти 6 500 MiB; платформе ручная настройка не нужна.

Шесть primary v2 запусков и оба этапа выбора сохранены: inner выбрал
llm2_adaptive, затем повторно использованные данные
разработки выбрали llm2_legacy. Статус — post_outer_development_selection,
independent_test=false. Независимой оценки качества нет. Replay финального
builtin-pool guard — отдельный анализ на сохранённых кандидатах, не новый primary run.
Отменённый v1, ранний неуспешный smoke, pilot с отсутствующим ранним снимком harness
и отдельная живая проверка Coder сохранены как диагностики и не участвуют в выборе v2.

## Исследовательский архив

Корень frankenml_research_v4.zip содержит исторический v2 для его verifier.
Измеренный v3 сохранён в benchmarks/release_source_v3; итоговый v4 — в benchmarks/submission_source_v4.
Исторический README_llm.md описывает v3; данный README и README_submission_v4.md
описывают итоговый platform ZIP.
Корневой requirements.txt относится к v2; полный официальный файл лежит в
benchmarks/submission_source_v4/requirements.txt и reference/requirements_official.txt.
В manifest SHA зависимостей каждой роли указан отдельно от source SHA.

JSON/JSONL/NPZ сохраняются без переписывания байтов. Старые абсолютные пути —
метаданные; переносимые проверки используют относительную структуру архива.
Исходные train/test/sample CSV, модели, pickle, ключи и виртуальные окружения
не включены. Для повторного обучения нужны исходные CSV. Сохранённые метрики
можно проверить по reference-массивам без API и без обучения.

Из распакованного research ZIP, внешним Python-окружением:

    python -B benchmarks/verify_llm_results.py . --series llm_comparison_v2 --tags llm2_offline llm2_legacy llm2_adaptive --expected-source-sha256 1ea86c65244d141a32a20fd32e948fad655ba3d302722e2c973f7de01214d781 --output ../llm_primary_verification_check.json
    python -B benchmarks/package_submission_v4.py --verify-build
    python -B benchmarks/package_submission_v4.py --check --full-summary benchmarks/llm3_full_legacy_release_full_public_results.json

Первый вызов пересчитывает сохранённые primary метрики и проверяет payload.
Два последних проверяют исходники, точный CLI diff и доказательства запуска;
метрики не пересчитывают. Выходные отчёты сохраняйте вне каталога архива.
