# Передача отказов в следующий LLM-запрос

Статус подготовки: **изолированная поправка, затем независимо рассмотрена и интегрирована root в отдельную v19_rev2 после завершения и оценки замороженной v19_rev1**. [Запись интеграции](../../v19_rev2_release/integration.json), [проверки релиза](../../v19_rev2_release/release_verification.json). Приложенный verification.json сохраняет состояние до интеграции. Основа — точная текущая v19_rev1; все 34 исходных файла и requirements.txt проверены по SHA-256. Candidate находится в `.local_setup/v19_feedback_candidate`. Полный реальный прогон исправления не проводился; его качество не измерено. Результаты завершённой v19_rev1 относятся только к прежнему архиву.

Дополнительное ревью нашло и затем устранило вытеснение обязательного факта финального review при 8k/toolkit-off. Начальный patch и его 71 тест сохранены как история; финальная сборка применяет также [отдельный followup](review_coverage_followup/README.md). В нём 73 целевых проверки, неизменный validator и явно отмеченные старые ограничения тесного контекста.

## Подтверждённый разрыв

В завершённой Appliances-паре три предложения из calls 4/5/6 повторили `parent_id=t008_71e298d0` с `target_transform=none`. Parser допустил предложение, но `ExperimentGraph.enqueue` отклонил его как `builtin_duplicate`: эффективный fingerprint `9cbf4d7cca52c0a1` уже принадлежал измеренному `t000_626acf70`. Следующие фактически отправленные контексты calls 5/6/7 содержат пустой `recent_proposal_rejections`; причины и fingerprint нет и в других полях. SHA каждого сохранённого payload пересчитан и совпадает. Компактные факты и SHA журналов сохранены в [live_evidence.json](live_evidence.json); сырые prompts, ответы и данные здесь не копируются.

Причина установлена по коду, а не выведена из качества модели:

1. `ExperimentGraph.enqueue` записывает `last_enqueue_rejections`. Следующий `observe` их не стирает.
2. `Engine._ask` передавал эти записи через `context.recent_proposal_rejections`.
3. `Planner._compact_payload` помещал весь этот context в `budget`; отдельный верхний `recent_proposal_rejections` брался из другого, parser-only списка.
4. При ограничении контекста `bound_payload` оставлял в `budget` только скалярные поля и очищал верхний список отказов. Специального указания на пропуск queue feedback не было.
5. Следующий `_chat` содержит текущий контекст, а не всю прежнюю переписку или журнал. Поэтому сохранённое на диске событие не означает доставленную обратную связь.

Это реальная потеря обратной связи. Она не доказывает, что именно она вызвала каждое повторное предложение, ухудшила внешний score или объясняет платформенный ноль.

## Узкая поправка

Меняются только `frankenml_engine.py`, `frankenml_llm.py`, `frankenml_context.py`; добавляется один тестовый файл. Graph, модели, admission policy, порядок поиска, бюджет, правила выбора и оценка рецептов не меняются.

- Engine сохраняет identity именно свежего успешного planner request до research/queue boundary и передаёт реальные queue rejections в общий recorder. Унаследованный `candidate.evidence_audit.call` не используется. У post-codegen отказа без доказанного свежего request call/hash остаются `null`.
- Parser и очередь используют общий хвост: stage, reason, semantic fingerprint при наличии, parent reference, request identity, индекс элемента ответа и компактное описание изменения. Для parent override показывается эффективная разница, для parser rejection — запрошенные настройки. Полный исходный код в этот summary не переносится: только hash/reference.
- Дедуплицируется повторная запись одного события, а не одинаковые попытки разных calls или разных элементов одного ответа. При нескольких предложениях с одним semantic fingerprint родитель не угадывается: `proposal_match=ambiguous`, parent отсутствует, каждая отклонённая запись имеет собственный индекс. Actual graph diff остаётся доступным.
- В памяти остаются пять последних полных компактных записей, в контексте — до трёх; при сильном ограничении сохраняется последняя. Общий observed count, visible/omitted count и hash списка event IDs явно описывают пропуски. Полная запись дополнительно журналируется как `proposal_rejection_feedback`.
- Под давлением первая изменённая настройка и identity сохраняются, дополнительные изменения и детали помечаются пропущенными; `record_id` связывает summary с полной записью журнала. Старые необязательные evidence могут быть убраны с явными ID/hash. Последняя execution failure, отрицательный secondary summary и обязательные review facts проверяются тестами.

Отказ описывается как результат допуска к выполнению, **не как измеренный проигрыш модели**. Hash всей истории обозначен именно как hash всех record IDs, а не только невидимой части. Неоднозначный legacy batch и отсутствующая provenance отражаются явно.

## Проверка и воспроизведение

[verification.json](verification.json): **71 тест PASS** — 9 новых, 28 context, 31 evidence/memory/serialization, 3 coder-semantic. Новые тесты используют реальный `Engine._ask`, `Planner.propose/review`, Graph и настоящий упаковщик SDK-запроса с замоканным транспортом. Покрыты 8k/18k × toolkit off/on, parser→следующий запрос, queue→feedback, повторные calls, legacy batch, неизвестный fingerprint, длинные намерения, отрицательные folds и execution failure. Нет API, обучения ML-моделей или чтения реальных arrays/outer labels.

Изолированный независимый reproducer не обучает модель и не вызывает API. Для baseline сначала распакуйте неизменяемый `submissions/frankenml_solution_v19_rev1_flat.zip` в `src/` нового каталога `/tmp/frankenml-v19-rev1-feedback`; текущая рабочая копия уже содержит rev2. Candidate — сохранённая изолированная копия рассмотренных исходников:

```bash
taskset -c 0 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python experiments/v19_interface_fix/rejection_feedback/reproduce_feedback.py \
  --source-root /tmp/frankenml-v19-rev1-feedback --output /tmp/rejection_baseline.json

taskset -c 0 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python experiments/v19_interface_fix/rejection_feedback/reproduce_feedback.py \
  --source-root .local_setup/v19_feedback_candidate --output /tmp/rejection_candidate.json
```

В [baseline_reproduction.json](baseline_reproduction.json) synthetic toolkit-on/8k теряет причину после упаковки; те же входные метаданные в [candidate_reproduction.json](candidate_reproduction.json) её сохраняют. Остальные три комбинации reproducer также сохраняют feedback; это не утверждение, что любая старая упаковка всегда теряла его.

Сохранённый [v19_rejection_feedback.patch](v19_rejection_feedback.patch) включает три source-файла и новый тест; `git apply --check` прошёл на точной основе rev1 до интеграции. SHA patch и каждого изменённого файла записаны в verification. Копия [test_rejection_feedback_v19.py](test_rejection_feedback_v19.py) приложена для review; тест импортирует существующие synthetic fixtures из `tests/test_evidence_wire_v19.py`.

Проверка подтверждает транспорт обратной связи и неизменность admission на синтетических входах. Она не подтверждает, что LLM правильно использует каждый отказ, не повторит идею после усечения истории или улучшит итоговое качество. Это можно измерить только отдельным будущим протоколом; завершённая v19_rev1 не является измерением данного patch.
