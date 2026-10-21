# v18 rev3: причины новой серии и границы проверки

Статус документа: подтверждённые причины остановки rev2; исправления rev3 внесены, полный набор 491 теста прошёл за 22.139 секунды. Архив и протокол rev3 зафиксированы; результаты живого сравнения пока неизвестны. Источники — сохранённые внутренние JSON/JSONL, аудит точных архивов и квитанция остановки. Внешние ответы не читались; quality evaluation rev2 не выполнялась.

## Что произошло с rev2

Серия `experiments/v18_rev2_full_budget_20261021` остановлена 21 октября 2026 в 22:03:34 UTC после обнаружения общих дефектов исполнения и передачи доказательств. [Квитанция остановки](../experiments/v18_rev2_full_budget_20261021/suite_aborted.json) фиксирует `aborted_due_to_confirmed_generic_defects`, `outer_labels_opened=false`, `new_cases_started=false` и `completed_comparison=false`.

| Задача | Режим | Финальный статус процесса | Exit code |
| --- | --- | --- | --- |
| original_regression | offline | completed | 0 |
| original_regression | adaptive | completed | 0 |
| original_classification_shift | offline | signal_15 | 143 |
| original_classification_shift | adaptive | signal_15 | 143 |

Существуют четыре `harness_receipt.json`. Их `completed=true` означает финализацию квитанции исполнителем; у прерванной классификации это не подтверждение успешного окончания обучения, final review или refit. Драйвер остановили до новых задач, классификационные процессы завершили через supervisor SIGTERM, затем сохранили квитанции. Superconductivity, Online Shoppers, News Title и Pendigits в rev2 не запускались.

Архив, план и старые run artifacts сохраняются без переписывания. Завершённый [внутренний аудит регрессии](../experiments/v18_rev2_full_budget_20261021/ORIGINAL_REGRESSION_INNER_AUDIT.md) остаётся действительным описанием её исполнения, но не является внешним сравнением качества. Прерванная классификация описана в [частичном аудите](../experiments/v18_rev2_full_budget_20261021/behavior_audit_original_classification/partial_behavior_audit.md); её checkpoint-selection не превращается в финальный результат.

## Три подтверждённых дефекта

### 1. Тип числового параметра менялся до обучения

В adaptive-классификации `t013_71ac06fd` запросил `histgb.max_features=1.0` как float. Worker request сохранил float, однако `_clean_parameters` преобразовал его в int `1`; этот тип также попал в effective configuration. sklearn 1.5.2 требует здесь float в `(0, 1]` и остановил fit с `InvalidParameterError`. `training_completed=false`: качество гипотезы не измерялось. Следующий `t014_bd9af6ee` повторил ту же ошибку исполнения с другим рецептом.

Причина — `_bounded_number`: после преобразования к float выражение `min(upper, max(lower, result))` может вернуть целочисленную границу при равенстве. Ветка вещественного результата не приводила итог обратно к float. Это дефект runtime-нормализации; semantic fingerprint не был источником именно этого преобразования.

Для ExtraTrees проблема шире проверки конструктора: `max_features=1.0` означает все признаки, а `max_features=1` — один признак; `max_samples` и `min_samples_split` также имеют разные значения для доли и целого количества. Поэтому исправление должно сохранять типы по контракту семейства, затем согласовать worker, effective recipe, overrides, semantic identity и effective diff. Простое превращение всех единиц в float изменило бы корректные целочисленные запросы. [Подробные воспроизведения и ограничения](../experiments/v18_rev2_full_budget_20261021/typed_parameter_audit/findings.md).

### 2. Последняя ошибка терялась при упаковке контекста

В planner call 8 осталась лишь запись ledger о `t013`, семействе histgb и `worker_execution`. Последний неуспешный рецепт и конкретный `InvalidParameterError` не дошли до запроса. Упаковщик предпочитал два успешных parent record и удалял остальные evidence rows под ограничением размера. В этом запросе `can_start_research=false`, поэтому отдельный `inspect_trial` уже не был доступным способом восстановить причину. Следующая гипотеза столкнулась с той же ошибкой нормализации.

Проверки всех 16 доставленных рецептов и 16 компактных диагностик классов совпали с исходными записями; это не доказывает сохранение нужных записей. Требуется отдельный ограниченный блок последней execution failure: ID, успешный parent, family/status, класс и сообщение ошибки, типизированные requested/effective изменения и хеши рецептов. Если точный рецепт не помещается, отсутствие должно быть явным; неуспешный trial нельзя объявлять допустимым успешным parent. Проверять нужно окончательный payload, включая ситуацию без доступных research calls. [Сохранённый разбор call 8](../experiments/v18_rev2_full_budget_20261021/behavior_audit_original_classification/failure_context_findings.json).

### 3. Final review использовал несогласованные множества видимых ID и coverage

В завершённой adaptive-регрессии резерв сработал: отдельный шестой вызов review был выполнен после 72 primary trials, получил свежий research result и вернул ответ. Ответ имел статус `rejected_evidence`, который сохраняется.

Есть реальная ошибка LLM: одна из 16 структурированных ссылок указала `t070_9878530b:parent_comparison.utility_delta` вместо доставленного `t070_9875530b:parent_comparison.utility_delta`. Числовое значение совпадало, но fact ID неизвестен; строгое отклонение правильно. Остальные 15 claims прошли.

Отдельный дефект валидатора: `reviewed_trial_ids` проверялись только по полным `evidence` records. ID из реально доставленных `parent_comparisons` и research action при этом исключались, хотя их факты могли присутствовать в каталоге. Кроме того, required-coverage вычислялся с зависимостью от валидности всех прочих ID. Обязательные последние `t019_965fe8f8` и `research_000` были перечислены и правильно процитированы, но записанный флаг coverage оказался false.

Общий фикс должен брать разрешённые ID из доверенных полей окончательно доставленного payload, проверять required-coverage независимо и оставлять строгую проверку точных fact ID/значений. Доставленный ID не разрешает придумывать факт; неизвестная ссылка или опечатка по-прежнему отклоняет весь review. Не допускаются fuzzy correction и переименование исторического результата в PASS. [Неизменяемое предложение по контракту](../experiments/v18_rev2_full_budget_20261021/review_scope_followup_proposal.md).

## Унаследованная numeric-ошибка и отдельный регресс refit

Numeric-дефект присутствует в точных ZIP v7, v17 и rev2. Исходник `_bounded_number` имеет одинаковый SHA256 `dcec21719bb00fb285d5c32d9e049e1784104f3f37ca52792db29813b98340e6`; соответствующие AST-ветки `max_features`, `max_samples` и `min_samples_*` также совпадают. Поэтому эта находка не доказывает новый дефект v17 и не объясняет сама по себе исторические ноль баллов Boosters.

Другое изменение действительно появилось между v7 и v17: complete-only refit мог заменить сильный сохранённый ансамбль слабым доступным подмножеством без сравнения с исходным результатом на уже имеющихся внутренних предсказаниях. В отдельном синтетическом control-flow воспроизведении v7 сохранял сильный компонент после неудачного refit, а v17 публиковал лишь слабый: Macro-F1 1 → 0. Это доказательство программного пути с заданными предсказаниями, не реконструкция платформенного запуска. [Аудит точных архивов и последующий guard v18](../experiments/v17_platform_zero_20261021/classification_audit.md).

Проверка публикации была добавлена до rev2. В обоих завершённых регрессионных runs rev2 она реально отклонила по два худших частичных состава, после чего опубликовала полный ансамбль из трёх refit. Это наблюдение живого исполнения guard; оно не подтверждает скрытое качество и не устанавливает причину платформенного нуля. Numeric-типизация, потеря failure-context и review scope — отдельные причины текущей доработки rev3.

## Что должно быть подтверждено перед новым сравнением

Исправления выполняются общими механизмами: типизированные параметры и идентичность рецепта; защищённый failure-context; единый набор доставленных review ID и независимая coverage; согласованные вспомогательные вызовы. Изменять рецепты под результаты новых четырёх задач оснований нет: эти задачи ещё не запускались и их evaluator labels не открывались.

После завершения изменений нужны независимый code review и проверки фактического поведения: count/fraction значения в runtime и identity; последний failed trial в окончательном payload под лимитом; сравнения и research-only ID в review; независимая required-coverage при посторонней ошибке; сохранение отклонения точной опечатки. Все 491 тест прошли, включая 29 новых проверок runtime-типов, контекста ошибок и final review. Независимый code review блокирующих ошибок не обнаружил: дополнительно прошли 54 синтетические проверки окончательного final-review payload. [Квитанция](../experiments/v18_rev3_full_budget_20261022/independent_review.json).

После исправлений зафиксирован [новый протокол rev3](../experiments/v18_rev3_full_budget_20261022/comparison_plan.json): те же шесть случаев × offline/adaptive, всего 12 новых запусков. Частичные результаты rev2 не подставляются вместо новых runs. Раскрытие outer допускается только после завершения предусмотренной серии и проверки её квитанций. Старые планы, предложения, архивы и run artifacts не переписываются; текущая запись не является новым подписанным протоколом или подтверждением запуска rev3.

## Зафиксированные источники

| Артефакт | SHA256 |
| --- | --- |
| Архив rev2 | `f4ea8858db0d60a94fe17d69005a64328882e32e59aaac82223dca319822d2a7` |
| [План rev2](../experiments/v18_rev2_full_budget_20261021/comparison_plan.json) | `f2e8ed58d16ebcc2d16d5b03f7e7e2c2be87ffcda88f4f339589193ff0e419fc` |
| [Квитанция остановки](../experiments/v18_rev2_full_budget_20261021/suite_aborted.json) | `4fe3d7f77bc99b306788fb6500c7ae6244fcd784187ceaeeb401b8b29e3b2fe5` |
| [Numeric evidence](../experiments/v18_rev2_full_budget_20261021/typed_parameter_audit/evidence.json) | `8c6bd88f2c16f37da71174890ac33bea9b171fd7124d24d37cb7d6af7381d834` |
| [Failure-context evidence](../experiments/v18_rev2_full_budget_20261021/behavior_audit_original_classification/failure_context_findings.json) | `3889bf9397ca560e9287c3bff8917d465c05f02b7c5bca3070482baca2f79f7c` |
| [Завершённый внутренний аудит регрессии](../experiments/v18_rev2_full_budget_20261021/ORIGINAL_REGRESSION_INNER_AUDIT.md) | `c9625c87f46ebb8576a7da360dff854428974d97690c1ed74306583ba3daeb63` |
| [Предложение по review scope](../experiments/v18_rev2_full_budget_20261021/review_scope_followup_proposal.md) | `79e844dfd8d209f040a0c328264bff53fdb8deb1790c2c0e5bacd8a3ce13a828` |
