# Два коротких запуска финальной точки входа v4

**Команды подготовлены, но автором overlay не запускались.** Root выполняет их
последовательно после окончания измерений v3 и сборки `submission_source_v4`.
Исходный v3 и его evidence остаются неизменными.

Рабочий каталог для команд — корень проекта `alpha_automl_llm`. Используется
готовая `.venv` с Python 3.12. `env -i` исключает реальные API credentials;
offline и лимиты задаются окружением для этой проверки. На платформе эти
исследовательские команды вручную задавать не требуется: она вызывает entry
и передаёт путь сама.

## Регрессия

```bash
env -i PATH=/usr/bin:/bin PYTHONDONTWRITEBYTECODE=1 FRANKEN_LLM=0 FRANKEN_SECONDS=60 FRANKEN_MAX_TRIALS=2 FRANKEN_THREADS=1 FRANKEN_MEMORY_MB=1024 .venv/bin/python -B benchmarks/submission_source_v4/solution.py validation/submission_cli_v4/integration_fixtures/regression/task.md --unknown-platform-flag fixture --time-budget 1
```

## Классификация

```bash
env -i PATH=/usr/bin:/bin PYTHONDONTWRITEBYTECODE=1 FRANKEN_LLM=0 FRANKEN_SECONDS=60 FRANKEN_MAX_TRIALS=2 FRANKEN_THREADS=1 FRANKEN_MEMORY_MB=1024 .venv/bin/python -B benchmarks/submission_source_v4/solution.py validation/submission_cli_v4/integration_fixtures/classification/task.md ignored-extra-positional --offline --policy invalid --no-refit
```

Для каждого запуска ожидаются `returncode=0`, `runtime.status=completed`,
`budget_seconds=60`, `threads=1`, не более двух trials и ноль HTTP-вызовов.
Все аргументы после пути должны игнорироваться, включая прежние CLI-флаги.
Данные содержат 120 строк train и 36 строк test. `submission.csv` должен
содержать столбцы `id,target`, ровно 36 строк и исходный порядок строковых ID.
Для классификации допустимы `normal`, `event_A`, `event_B`; для регрессии —
конечные числа. Ожидаемые пути и SHA входов записаны в `integration_fixtures.json`.

Это **два запуска агента**, каждый с лимитом двух trials. Число реальных model
fits с учётом финальных refit следует брать из журналов; оно не обязано равняться
двум. Сохранить фактические stdout/runtime/report, CSV checks и source SHA до/после
в `integration_tests.json`. Обучения и итоговые метрики этими подготовленными
командами ещё не подтверждены.
