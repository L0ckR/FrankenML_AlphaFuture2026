# V15: итоговая проверка агента

Протокол пройден. В допустимых парных сравнениях режим с LLM показал лучшую метрику на 1 из 4 задач, худшую на 2, такую же на 1; исключено 0. Проверка реального исследовательского участия пройдена в 4/4 случаях. Один split на задачу не подтверждает статистическую значимость, универсальный выигрыш, SOTA или уровень Kaggle Grandmaster.

| Задача / метрика | v14 offline | v15 offline | v15 LLM | Primary reference | Изменение LLM к offline, плюс лучше | Отставание LLM от reference, плюс хуже |
|---|---:|---:|---:|---:|---:|---:|
| mq2008_rank / ndcg_at_10 ↑ | 0.812252 | 0.797320 | 0.797320 | 0.813934 | +0.000000 | +0.016615 |
| cardio_anomaly / roc_auc ↑ | 0.936412 | 0.936412 | 0.918941 | 0.933824 | -0.017471 | +0.014882 |
| wine_red / rmse ↓ | 0.632418 | 0.632418 | 0.632427 | 0.637191 | -0.000010 | -0.004764 |
| druglib_text / roc_auc ↑ | 0.827808 | 0.827808 | 0.833085 | 0.832424 | +0.005277 | -0.000661 |

† Не пройдены условия протокола или отсутствует результат; численное значение показано для диагностики и не учитывается как подтверждённая победа. Δ и gap указаны в единицах исходной метрики; усреднения разных метрик нет.

| Задача | API попыток / HTTP OK / schema OK | Обучено LLM / новые / verified claims | Trials с изменившим признаки кодом | Вес прямых предложений LLM | Audit |
|---|---:|---:|---:|---:|---|
| mq2008_rank | 8 / 6 / 6 | 6 / 6 / 6 | 0 | 0.000000 | PASS |
| cardio_anomaly | 3 / 1 / 1 | 1 / 1 / 1 | 0 | 0.250000 | PASS |
| wine_red | 6 / 6 / 6 | 5 / 5 / 5 | 5 | 0.315000 | PASS |
| druglib_text | 6 / 5 / 5 | 3 / 3 / 3 | 2 | 0.000000 | PASS |

Primary recipes выбраны до внешней оценки; вторичные методы не заменяют их по результату. Вес прямых предложений учитывает только origin=llm: встроенные потомки также могут наследовать код LLM. Происхождение кода проверено отдельным аудитом; ни один из этих весов не измеряет причинный вклад в качество.

- **mq2008_rank**: primary `catboost`. Ошибки API: 2; неудачные trials: 0. Проваленные audit gates: нет.
  - API call 1: feature_hypothesis TimeoutError — TimeoutError
  - API call 5: planner TimeoutError — TimeoutError
- **cardio_anomaly**: primary `if_ecod_rank`. Ошибки API: 2; неудачные trials: 0. Проваленные audit gates: нет.
  - API call 1: feature_hypothesis TimeoutError — TimeoutError
  - API call 3: planner TimeoutError — TimeoutError
- **wine_red**: primary `extra_trees`. Ошибки API: 0; неудачные trials: 0. Проваленные audit gates: нет.
- **druglib_text**: primary `word_char_linear`. Ошибки API: 1; неудачные trials: 0. Проваленные audit gates: нет.
  - API call 3: planner TimeoutError — TimeoutError

Проваленные общие gates: нет.

Ограничения: один фиксированный holdout на задачу; LLM API может быть недетерминированным; reference ограничены общим CPU-бюджетом. Внешнее качество аномалий доступно только после завершения всех запусков. Наличие инструментов и проверенных цитат не удостоверяет свободные причинные объяснения LLM. Boosters и уровень Grandmaster этой проверкой не установлены.

Источники отчёта:

- agents: [comparison.json](/home/lockr/projects/FrankenML_AlphaFuture2026/experiments/v15_holdout/agents/comparison.json); SHA256 `85dada2e1abba53e8fce52c1ce932e0a640398d4ce4fc84dd11f424e79fb7477`.
- references: [comparison.json](/home/lockr/projects/FrankenML_AlphaFuture2026/experiments/v15_holdout/references/comparison.json); SHA256 `bb307f66ad6234382dd0e726fbf1e890c3fd0c86f25f15844925e2f9e061961b`.

Отчёт не читает внешние массивы меток, CSV, prediction arrays, model files или credentials и не запускает обучение/оценку.
