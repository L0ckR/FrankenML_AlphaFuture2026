# Проверка агента с LLM на новых задачах

Замороженный архив: `5278ad6e4a7b52d2a304b116fe55d8ab780f622dfe10f72a5079935a3fbf70ca`. Все значения прочитаны из сохранённых результатов; новых обучений и оценок нет.

Положительная Δ означает улучшение LLM относительно указанного сравнения. Reference — заранее выбранный независимый основной метод.

| Задача | Тип | Метрика | Без LLM | LLM | Δ к offline ↑ | Reference | Δ к reference ↑ | Проверки |
|---|---|---|---:|---:|---:|---:|---:|---|
| youtube_spam | classification_with_text | roc_auc | 0.997160 | 0.997160 | +0.000000 | 0.997160 | +0.000000 | PASS |

Свидетельства работы LLM и происхождение финального ансамбля:

| Задача | API успешно / попыток | LLM fits | Изменённый код: fits / SHA | Feedback trials | Токены input / output | Вес direct LLM | Вес LLM-кода | Вес любого LLM происхождения |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| youtube_spam | 4 / 6 | 2 | 1 / 1 | 6 | 25878 / 19721 | 0.000 | 0.000 | 0.000 |

Веса происхождения пересекаются. Builtin-потомок с кодом, который создала LLM, не теряется из учёта; происхождение само по себе не доказывает прирост качества.

Сравнение по семействам задач (только валидные пары с включённой LLM; шкалы метрик не смешиваются):

- classification_with_text: 1 валидных пар; победы / равенства / ухудшения: 0 / 1 / 0.

Вторичные независимые методы — диагностические результаты, основной метод по ним не переизбирается:

| Задача | Метод | Роль | Внешняя метрика |
|---|---|---|---:|
| youtube_spam | word_char_linear | основной, выбран до outer | 0.997160 |

Ошибки и неполные проверки:

- youtube_spam / adaptive: failed trials=1, API errors=2; детали сохранены в JSON.

Ограничение поиска аномалий: Anomaly route has no supervised inner quality signal and intentionally disables LLM. Its duplicated modes measure the fixed label-free pipeline, not LLM self-improvement.

Ограничения выводов:

- One fixed outer split per task; no confidence intervals, repeated-seed or statistical-significance claim
- Independent fixed portfolios are strong local references, not global SOTA or comparable public leaderboard submissions
- Secondary reference best scores are observed outer diagnostics; primary recipes remain selected before outer evaluation
- Direct-origin weight excludes built-in mutations inheriting LLM-generated code; provenance categories overlap
- LLM-derived ancestry or generated-code weight does not prove a causal improvement; judge the complete paired outer run separately
- Input tokens include provider-reported cached tokens; cache counts are not added twice; unknown usage is never replaced by zero
- A failed agency gate can coexist with valid numerical predictions; such rows remain visible and are excluded from valid-LLM win/loss totals
- Differently scaled metrics and heterogeneous tasks are not averaged into a synthetic competition score
