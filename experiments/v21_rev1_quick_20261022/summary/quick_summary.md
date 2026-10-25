# V21: короткое сравнение

Завершено 18/18; технически PASS 14, FAIL 4.

Качество из единожды опубликованной оценки; без повторного вычисления метрик.

| Задача | Метрика | Агент + LLM | Агент без LLM | FLAML | LAMA restricted | v19 rev1 без LLM |
|---|---|---:|---:|---:|---:|---:|
| original_regression | rmse ↓ | 42.348449 | 41.532978 | 59.952079 | — | 40.445695 |
| original_classification_shift | macro_f1 ↑ | 0.652613 | 0.652613 | 0.509584 | — | 0.647355 |
| banknote_authentication | macro_f1 ↑ | — | 0.994026 | 0.997010 | 1.000000 | не запланирован |
| grid_stability | rmse ↓ | — | 0.006751 | 0.006968 | 0.007290 | не запланирован |

LLM-сравнение считается полученным только при сохранённом ответе провайдера; назначенная, но отключённая LLM показана отдельно.

- original_regression: loss; ответ провайдера: True.
- original_classification_shift: tie; ответ провайдера: True.
- banknote_authentication: unavailable_due_to_failed_attempt; ответ провайдера: True.
- grid_stability: unavailable_due_to_failed_attempt; ответ провайдера: True.

Технический статус и фактическое исполнение:

| Задача | Ветка | Статус | Исполнение, с | Primary ok/all | Refit ok/all | Полный refit |
|---|---|---|---:|---:|---:|---|
| original_regression | Агент + LLM | PASS | 228.2 | 15/15 | 3/3 | True |
| original_regression | Агент без LLM | PASS | 129.3 | 15/15 | 3/3 | True |
| original_regression | FLAML | PASS | 201.9 | —/— | 1/1 | True |
| original_regression | LAMA restricted | FAIL | 5.3 | —/— | —/— | False |
| original_regression | v19 rev1 без LLM | PASS | 215.4 | 57/57 | 3/3 | True |
| original_classification_shift | Агент без LLM | PASS | 183.2 | 5/7 | 3/3 | True |
| original_classification_shift | FLAML | PASS | 216.6 | —/— | 1/1 | True |
| original_classification_shift | LAMA restricted | FAIL | 5.3 | —/— | —/— | False |
| original_classification_shift | v19 rev1 без LLM | PASS | 158.9 | 6/6 | 3/3 | True |
| original_classification_shift | Агент + LLM | PASS | 170.1 | 3/3 | 3/3 | True |
| banknote_authentication | FLAML | PASS | 12.7 | —/— | 1/1 | True |
| banknote_authentication | LAMA restricted | PASS | 84.9 | —/— | 0/0 | False |
| banknote_authentication | Агент + LLM | FAIL | 219.6 | 34/34 | 1/1 | True |
| banknote_authentication | Агент без LLM | PASS | 209.2 | 200/200 | 1/1 | True |
| grid_stability | Агент + LLM | FAIL | 198.2 | 18/19 | 3/3 | True |
| grid_stability | Агент без LLM | PASS | 227.7 | 76/77 | 3/3 | True |
| grid_stability | FLAML | PASS | 224.7 | —/— | 1/1 | True |
| grid_stability | LAMA restricted | PASS | 219.4 | —/— | 0/0 | False |

Действия агента (не доказательство их полезности):

| Задача | LLM ответы valid/HTTP/attempts | Direct LLM fits | Вес direct / любой LLM | Optuna asks/observed off; on | Startup порог/study off; on |
|---|---:|---:|---:|---:|---:|
| original_regression | 1/1/2 | 0 | 0.000 / 0.000 | 0/0; 2/2 | 8; 8 |
| original_classification_shift | 1/1/1 | 0 | 0.000 / 0.000 | 0/0; 0/0 | 8; 8 |
| banknote_authentication | 3/3/4 | 1 | 0.000 / 0.000 | 200/81; 25/23 | 8; 8 |
| grid_stability | 2/2/2 | 0 | 0.000 / 0.000 | 65/65; 10/10 | 8; 8 |

Использование бюджета по сохранённым событиям:

- original_regression/optuna_llm: finished на 227.9 с; сохранённый остаток 64.1 с; primary 15. Причина остановки из этих чисел не выводится.
- original_regression/optuna_llm: observed=2, warm_started=1; их общая сумма ниже startup-порога 8 на study. Выход в адаптивный TPE не подтверждён.
- original_regression/optuna_offline: finished на 129.1 с; сохранённый остаток 162.9 с; primary 15. Причина остановки из этих чисел не выводится.
- original_regression/optuna_offline: Optuna asks=0; исполнение предложений Optuna не подтверждено.
- original_classification_shift/optuna_offline: finished на 182.9 с; сохранённый остаток 109.1 с; primary 7. Причина остановки из этих чисел не выводится.
- original_classification_shift/optuna_offline: Optuna asks=0; исполнение предложений Optuna не подтверждено.
- original_classification_shift/optuna_llm: finished на 169.6 с; сохранённый остаток 122.4 с; primary 3. Причина остановки из этих чисел не выводится.
- original_classification_shift/optuna_llm: Optuna asks=0; исполнение предложений Optuna не подтверждено.
- banknote_authentication/optuna_llm: finished на 219.2 с; сохранённый остаток 72.8 с; primary 34. Причина остановки из этих чисел не выводится.
- banknote_authentication/optuna_offline: finished на 208.6 с; сохранённый остаток 83.4 с; primary 200. Причина остановки из этих чисел не выводится.
- grid_stability/optuna_llm: finished на 197.7 с; сохранённый остаток 94.3 с; primary 19. Причина остановки из этих чисел не выводится.
- grid_stability/optuna_offline: finished на 227.2 с; сохранённый остаток 64.8 с; primary 77. Причина остановки из этих чисел не выводится.

Сохранённые ошибки:

- original_regression/optuna_llm, API 2: error; TimeoutError
- original_regression/lightautoml, первичная ошибка backend: stage=search_refit_prediction; TypeError: Cannot interpret 'CategoricalDtype(categories=['State_1', 'State_10', 'State_2', 'State_4', 'State_6',                   'State_8'], , ordered=False, categories_dtype=object)' as a data type
- original_regression/lightautoml: all_audits_completed, backend_checks_passed, backend_exact_shared_loader, backend_no_confirmation_search, backend_no_validation_replacement, backend_result_success, exit_zero, validation_trained_limitation_disclosed
- original_regression/lightautoml: FileNotFoundError: [Errno 2] No such file or directory: '/home/lockr/projects/FrankenML_AlphaFuture2026/experiments/v21_rev1_quick_20261022/runs/lightautoml/original_regression/backend/submission.csv'
- original_classification_shift/lightautoml, первичная ошибка backend: stage=search_refit_prediction; TypeError: '<' not supported between instances of 'int' and 'NoneType'
- original_classification_shift/lightautoml: all_audits_completed, backend_checks_passed, backend_exact_shared_loader, backend_no_confirmation_search, backend_no_validation_replacement, backend_result_success, exit_zero, validation_trained_limitation_disclosed
- original_classification_shift/lightautoml: FileNotFoundError: [Errno 2] No such file or directory: '/home/lockr/projects/FrankenML_AlphaFuture2026/experiments/v21_rev1_quick_20261022/runs/lightautoml/original_classification_shift/backend/submission.csv'
- banknote_authentication/optuna_llm: research_evidence_integrity
- banknote_authentication/optuna_llm, API 4: error; TimeoutError
- grid_stability/optuna_llm: llm_evidence_integrity

Пропуски обозначают неизвестные значения. Число Optuna asks не доказывает выход из случайного startup: порог действует отдельно в каждой study. Веса происхождения пересекаются и не складываются.

LAMA ограничен фиксированными деревьями и не делает полного refit. Старый v19 — диагностический контроль с возможными отличиями split/policy. Исходные задачи ранее раскрыты. 300 секунд — потолок пилота; метрики разных шкал не усредняются. Это не подтверждение SOTA или баллов Boosters.
