# V22: быстрая проверка отбора LLM-изменений

Статус: проект протокола. Обучения, API и внешняя оценка не запускались. Freeze разрешён после завершения правок/тестов исходников и фиксации SHA нового архива.

Сравниваются шесть новых попыток: актуальный V22 с MiniMax, тот же V22 без LLM, предыдущий V21 rev1 с MiniMax; каждая ветка на исходной classification shift и Waveform v1. Источник V21 — `submissions/frankenml_solution_v21_rev1_experimental_flat.zip`, SHA `b7928c6cb0f0a932176ef73a97a6fa685876be9fe2824df7f2102d9ec25f5a10`. Актуальный архив: `submissions/frankenml_solution_v22_flat.zip`, SHA должен быть передан явно после проверки сборки.

Исходная классификация ранее раскрыта и остаётся диагностической. Waveform v1 присутствовала только в подготовке входов/constructor preflight; в найденных ранее зафиксированных планах, receipts и оценках её нет. Локальная история проверена двумя агентами без чтения ответов. После этой серии Waveform больше нельзя называть нетронутым holdout.

Настройки одинаковы: 600 секунд на запуск, 72 основных trials, `policy=portfolio` как штатная политика релизов, seed `20261028`, 8 CPU, 32768 MiB на дерево процессов, 8 вызовов MiniMax, 48000 учитываемых выходных токенов, context 18000, 8 дополнительных fits. MiniMax — только `minimax-m3.1-flash-free`, OpenCode Go; fallback модели/платного маршрута нет. Ключ берётся из окружения только для двух live-веток и не сохраняется.

По два запуска одновременно: исходная классификация всегда CPU 0–7, Waveform всегда CPU 8–15. Порядок трёх batches: current live, current offline, previous V21 live. Один case сохраняет CPU pool между всеми режимами. Файловая блокировка пула предотвращает наложение ручных запусков разных веток. Весь процесс подготовки task, imports, API, search, refit и prediction входит в 600-секундный deadline. Внешний supervisor наблюдает aggregate RSS и affinity.

Это общий host, а не два выделенных сервера: MemTotal 60823.9 MiB, MemAvailable при preflight 55242.8 MiB. Потолки двух процессов суммарно 65536 MiB не обеспечены физической резервацией. Два одновременных запуска разрешены явно с этой оговоркой. Каждому batch предшествует проверка хотя бы 32768 MiB доступной памяти и наличия обоих CPU pools. Никаких дополнительных тяжёлых задач параллельно. Peak RSS, wall и снимки свободной памяти сохраняются.

Входы берутся из `experiments/v21_rev1_comparison_inputs_r2/data_manifest.json` (SHA `e810b8eedefbb68f950abb39ff363fc377665842930fc1d4e8092d2addec8b18`). Подготовленные canonical matrices не подаются агенту; прежний train-side контракт фиксирует входы и ожидаемые индексы. Оба реальных Engine обязаны сохранить точно те же train/validation/confirmation indices. Источник canonical contract — V21; source ZIP V22 фиксируется отдельно.

Metadata-only preflight:

| Задача | Bundle bytes | X train | X test rows | Train/valid/confirmation |
|---|---:|---:|---:|---:|
| original_classification_shift | 29153661 | 74509 × 42 | 13161 | 47373 / 11916 / 15220 |
| waveform_v1 | 1197769 | 3750 × 21 | 1250 | 2400 / 600 / 750 |

Сравнение использует exact measured executor `.local_setup/v21_threadfix_release/scripts/run_v21_agent_comparison.py` и его десять зависимостей. Для независимых evidence checks используются заранее исправленные `.local_setup/v21_audit_compat/{legacy_adapter,research_adapter,v20_adapter}.py`. Их SHA входят в новый план, вместе с runner и тестом: 16 dependency files. Исходные файлы V21 и его результаты не меняются. Старый runtime inventory запечатывает те же Python/source/native/distributions; V22 ZIP фиксируется дополнительно. Исключённые bytecode caches не выдаются за полную побитовую фиксацию runtime.

Технические gates проверяют источник, публичные входы, фактические внутренние разбиения, лимиты, полный refit, CSV, API/feedback/research provenance. Наличие ответа LLM, обучение нового LLM-рецепта, реально исполненный generated code, финальный вес прямых LLM-моделей, вес потомков и вес точного LLM-кода публикуются отдельно. Нулевой финальный вес не считается технической ошибкой. Для результата «LLM против offline» требуется успешный ответ и хотя бы один реально обученный новый LLM-рецепт; простое назначение live-процесса или одни API-попытки недостаточны. Одновременно сохраняется обычное сравнение назначенных режимов.

Все шесть окончательных receipts, включая ошибки, проверяются до внешних ответов. Оценка выполняется единожды, после технического аудита всех попыток. Все три ветки и обе задачи остаются в отчёте; автоматического retry или подбора split/seed по внешним метрикам нет. Выигрыш режима и selected ancestry не доказывают причинную пользу конкретного признака. Это локальный быстрый контроль одного seed, не баллы Boosters и не доказательство SOTA.

Проверки до freeze: 11 синтетических protocol tests PASS. Actual metadata preflight выполнен с запрещёнными `numpy.load` и `pickle.load`: 0 fits, 0 API, внешние массивы не читались.

## Точные команды

Все команды из `/home/lockr/projects/FrankenML_AlphaFuture2026`. Для `freeze` и live `suite` root предоставляет в окружении уже проверенную identity MiniMax: `OPENAI_MODEL`, `OPENAI_BASE_URL`, `FRANKEN_LLM_PROVIDER_HEADERS=opencode_go`, `FRANKEN_LLM_API_FORMAT=chat_completions`; ключ нужен только запуску live и не печатается.

```bash
.venv/bin/python scripts/run_v22_llm_selection.py preflight --manifest experiments/v21_rev1_comparison_inputs_r2/data_manifest.json

.venv/bin/python scripts/run_v22_llm_selection.py freeze \
  --archive submissions/frankenml_solution_v22_flat.zip \
  --archive-sha256 REVIEWED_V22_SHA256 \
  --previous-archive submissions/frankenml_solution_v21_rev1_experimental_flat.zip \
  --manifest experiments/v21_rev1_comparison_inputs_r2/data_manifest.json \
  --runtime-seal experiments/v21_rev1_runtime/runtime_seal.json \
  --deps-path /home/lockr/.codex/worktrees/agent-cleaning-cv-models/FrankenML_AlphaFuture2026/.local_setup/v21_deps \
  --output experiments/v22_llm_selection_20261022/quick600

.venv/bin/python scripts/run_v22_llm_selection.py verify \
  --protocol experiments/v22_llm_selection_20261022/quick600/comparison_plan.json

.venv/bin/python scripts/run_v22_llm_selection.py suite \
  --protocol experiments/v22_llm_selection_20261022/quick600/comparison_plan.json

.venv/bin/python scripts/run_v22_llm_selection.py evaluate \
  --protocol experiments/v22_llm_selection_20261022/quick600/comparison_plan.json
```

После freeze исходники архива и все dependency files неизменны до завершения шести запусков и оценки. При таком составе теоретический потолок исполнения — три batches по десять минут плюс проверки; фактическое время зависит от раннего завершения.
