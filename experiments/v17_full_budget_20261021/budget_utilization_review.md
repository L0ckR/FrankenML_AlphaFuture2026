# v17: использование полного бюджета — независимый аудит

## Область и ограничения

Проверены завершённые `offline/original_regression` и `offline/original_classification_shift` из нового протокола 10620 секунд / 72 trial / 8 CPU / 26000 MiB / seed 20261025. Исходники v17 и условия сравнения не изменялись. Внешние evaluator labels, prediction arrays и comparison не открывались. Использованы JSON с внутренними результатами, журнал событий и замороженный код. Adaptive-запуски в этот аудит использования бюджета не включены.

Реконструкция очереди импортировала `frankenml_search.py` непосредственно из каталога выполненного run; его байты и байты `frankenml_engine.py` сверены с ZIP v17. Она только сформировала рецепты, вычислила semantic fingerprints и проверила очередь по сохранённым records. Никаких fit, новых предсказаний или чтения target/feature таблиц при реконструкции не было.

## Наблюдения: offline-регрессия

- Процесс завершён за **137,38 с**, технический pre-outer audit — PASS. Выполнено **39/39 успешных trial** и **3/3 полных refit**; лимит поиска был 72.
- Журнал содержит `search_exhausted` на **130,040 с** после `t038_d064ee63`. После финального ансамбля/refit `finished` записан на 136,940 с; внутренний остаток бюджета — **10475,060 с**. По внешнему wall time использовано около **1,29%** разрешённых 10620 секунд.
- В config сохранены 10620 с, 72 trial, 720 с на один trial, 8 потоков, policy `portfolio`, LLM выключена. В runtime подтверждены CPU 0–7 и 26000 MiB. API-вызовов, research actions и LLM-рецептов нет.
- Первые **16** рецептов без parent — девять базовых regression drafts и семь автоматически предложенных исторических вариантов. Затем проверены **23 мутации**, все LightGBM. Всего: 31 LightGBM, пять CatBoost и по одному ExtraTrees, XGBoost, HistGradientBoosting.
- Время отдельного trial: 1,682–20,418 с; сумма trial elapsed — 125,115 с. Refits получили около 10471,847 с доступного времени; `budget_excluded=[]`, все три завершены. Неполный refit, timeout и резерв финального обучения не объясняют остановку.

## Почему закончилась очередь регрессии

В `ExperimentGraph.next` для policy `portfolio` после исчерпания доступных drafts расширяются только выбранный `_parent` и оставшиеся родители из `ranked[:5]`. `_parent` также выбирает среди top-5; его оценка сочетает внутреннюю utility, число прошлых попыток, прогресс wall budget и измеренную стоимость модели. Попадание в эту пятёрку определяется одиночной внутренней метрикой, а не вкладом в ансамбль.

В конце фактического запуска top-5: `t025_5821dd96`, `t028_176ab056`, `t021_b853918c`, `t024_85ff3af7`, `t031_6391afeb`. Все — LightGBM. Лучшие представители прочих семейств занимают места 20 (CatBoost), 31 (XGBoost), 36 (HistGradientBoosting), 39 (ExtraTrees). Ни один рецепт других семейств не получил дочерней мутации. При этом XGBoost `t011_d7f9e63b` включён в финальный ансамбль: полезность для смеси сама по себе не даёт ему места в top-5 для расширения.

Реконструкция конечного состояния дала:

| Проверка сформированных рецептов | Результат |
| --- | ---: |
| Начальные drafts / ещё не посещённые | 16 / 0 |
| Номинальные мутации пяти лучших родителей | 45 |
| Уникальные effective configurations среди этих мутаций | 18 |
| Ещё не посещённые среди этих 18 | **0** |
| `graph.next(130.04/10620, 720)` | **None** |

LightGBM-банк мутаций конечен: четыре фиксированных сочетания capacity/regularization, один вариант randomized thresholds, три изменения признаков, смена target transform. Idempotent изменения и разные пути к одинаковому effective config устраняются semantic deduplication. Policy `portfolio` не применяет `cross_branch`, доступный только policy `graph`. После исчерпания пяти лучших родителей нет автоматического расширения на более низкие места, рестарта, нового random/HPO поколения или повышения training budget. Offline не может получить новый рецепт от LLM; Engine после `None` пишет `search_exhausted` и выходит из цикла.

Это **локальное исчерпание текущего набора родителей**, а не доказательство, что все доступные гипотезы проверены. Дополнительная генерация мутаций от всех 39 уже измеренных родителей — только анализ, не фактический поиск — дала 332 номинальных варианта, 186 уникальных конфигураций, **161 ещё не посещённую**: 109 LightGBM, 34 CatBoost, семь XGBoost, четыре HistGradientBoosting и семь ExtraTrees. Все 161 проходят текущий фильтр ожидаемой стоимости при allowance 720 с. Они не обучались; их работоспособность и качество не установлены.

Фильтр стоимости в `next` требует `expected_cost <= 0.8 * allowance`, здесь порог 576 с. Измеренные family estimates составляют 2,418–20,418 с. Значит, в реконструированном конечном состоянии стоимость не исключает новые варианты за пределами top-5. Порядок случайного перемешивания мутаций может отличаться от полного исторического replay, но множества fingerprints и отсутствие нового элемента в конечной top-5 от него не зависят.

## Дополнение: offline-классификация

Классификация завершилась за **1588,575 с** (около **14,96%** выделенного времени). Все **41/41 trial** успешны, все **3/3 refit** полные; pre-outer audit — PASS. `search_exhausted` записан на **1509,599 с**, `finished` — на 1588,167 с с внутренним остатком **9023,833 с**. Config и runtime подтверждают тот же лимит 10620 с / 72 trial / 8 CPU / 26000 MiB; API и research actions — ноль.

Начальная очередь содержит **девять** drafts: восемь базовых и один conditional domain weighting. Затем выполнены **32 мутации** — 13 HistGradientBoosting и 19 XGBoost. Всего проверено 14 HistGradientBoosting, 20 XGBoost, четыре LightGBM, два CatBoost и один ExtraTrees. В журнале не было неуспешных trial. Длительность trial — 4,592–225,474 с, сумма — 1495,888 с; модели классификации фактически требовали больше времени, чем регрессионные.

Конечная top-5: `t012_364f1f28`, `t013_32206a3a`, `t015_37898bc4` (HistGradientBoosting, одинаковый inner Macro-F1 0,618023623758569), `t028_78643c40` и `t005_fea5f84d` (XGBoost). Равенство метрики не является доказательством идентичности предсказаний; массивы для такого сравнения не открывались. Лучший LightGBM занимает место 12, ExtraTrees — 27, CatBoost — 38.

| Реконструкция классификационной очереди | Результат |
| --- | ---: |
| Начальные drafts / ещё не посещённые | 9 / 0 |
| Номинальные мутации пяти лучших родителей | 41 |
| Уникальные effective configurations этих мутаций | 31 |
| Ещё не посещённые среди них | **0** |
| `graph.next((1509.599+8)/10620, 720)` | **None** |

Для классификации банк добавляет четыре значения class weighting и три изменения признаков; XGBoost также имеет три фиксированных варианта capacity. Отдельной ветки изменения capacity для HistGradientBoosting в `_mutations` нет, хотя соответствующие параметры доступны явным LLM-рецептам. Три HistGradientBoosting в top-5 дают 21 номинальный вариант, два XGBoost — ещё 20. После semantic deduplication новых вариантов у этой пятёрки не осталось.

Генерация от всех 41 измеренных родителей без обучения дала 376 номинальных вариантов, 171 уникальную конфигурацию и **137 ещё не посещённых**: восемь HistGradientBoosting, 53 XGBoost, 47 LightGBM, десять ExtraTrees и 19 CatBoost. Все проходят текущую оценку стоимости при allowance 720 с; family estimates 9,806–178,697 с ниже порога 576 с. Это только перечень неиспытанных конфигураций, не свидетельство улучшения или их успешного fit.

Для полного refit доступно 9088,386 с; `budget_excluded=[]`, все выбранные модели опубликованы после полного обучения. Финальный ансамбль включает HistGradientBoosting `t012_364f1f28`, ExtraTrees `t003_517cce7b` и HistGradientBoosting `t008_b26d343c`. Таким образом, полезный для ансамбля ExtraTrees, как XGBoost в регрессии, не получил ни одной мутации: его одиночная внутренняя метрика не позволила попасть в пятёрку родителей. Исчерпание wall budget, лимит 72 trial и refit reserve не стали причиной остановки.

В обеих offline-задачах реконструкция подтверждает один механизм: конечная пятёрка родителей больше не даёт новых effective configurations, а автоматического перехода к остальным родителям нет. Это ограничение поиска установленной версии, а не доказательство отсутствия полезных дальнейших экспериментов. Ни код, ни условия текущего сравнения на основании этого наблюдения не менялись.

## Что означает дополнительное время

10620 секунд и 72 trial — верхние границы, а не обязанность продолжать до них. Увеличение seconds не расширяет сам банк мутаций, не снимает top-5 ограничение и не повышает фиксированные параметры моделей. Бустинги выбирают фактическое число итераций по внутренней валидации. Поэтому дополнительное разрешённое время само по себе не гарантирует более глубокий поиск или рост качества.

Более длинный wall budget может изменить траекторию через progress в оценке родителей и доступный fit allowance; измеренная стоимость и случайный порядок также влияют на выбор. Такой эффект не означает монотонного улучшения. Возможное будущее расширение к другим семействам, ансамблевым участникам или дополнительным гипотезам требует отдельной версии и проверки; в текущем замороженном сравнении оно не применяется. Метрики исходных задач остаются ранее раскрытой диагностикой, а не новым независимым holdout.

## Хеши использованных свидетельств

| Файл | SHA-256 |
| --- | --- |
| `submissions/frankenml_solution_v17_flat.zip` | `969dc9d68767cdb3f7f5eda2a69f431b7facfd7aaf1fce8adea7e501b0e66210` |
| `experiments/v17_full_budget_20261021/runs/offline/original_regression/result.json` | `87fad7bb84effb6418882bb51a4494a9c6a9da62732fa398096d767c1b6c034a` |
| `experiments/v17_full_budget_20261021/runs/offline/original_regression/trials.json` | `60aedbcf5565f345f707a7d864a47bf4c733783e1e1908545f4fc45c02b8215a` |
| `experiments/v17_full_budget_20261021/runs/offline/original_regression/report.json` | `fe4045712999024260e215502c2178a933de672d72173ab60fbae3a2b259f478` |
| `experiments/v17_full_budget_20261021/runs/offline/original_regression/task/frankenml_runs/20261021T183948_71e911fadcd44babbf6e4c407e0ae5f0/events.jsonl` | `86a827003b418e57be4e489019d4663fbe273aa70cba5c1e51a771297bdb019a` |
| `experiments/v17_full_budget_20261021/runs/offline/original_regression/task/frankenml_runs/20261021T183948_71e911fadcd44babbf6e4c407e0ae5f0/config.json` | `15aff23a3076f5b1f1bcddeb7c3860b2961b7edef6f6cb4177d98b141f0fa30c` |
| `experiments/v17_full_budget_20261021/runs/offline/original_regression/task/frankenml_runs/20261021T183948_71e911fadcd44babbf6e4c407e0ae5f0/profile.json` | `7469d341b6ae0b0c5081805fb2bf1250ec0cbae6e7df33e037d62e9a4f1f7ce0` |
| `experiments/v17_full_budget_20261021/runs/offline/original_regression/task/frankenml_runs/20261021T183948_71e911fadcd44babbf6e4c407e0ae5f0/refit_plan.json` | `ad50f7643bdb1001fbfb5e65298ef75e478d6d4dd0a64bed35bb010e83ce0e7c` |
| `experiments/v17_full_budget_20261021/runs/offline/original_regression/task/frankenml_search.py` | `28171c1271cc3b1b61c1b744e926a42f11bca1b53f4ea214ecea2882beac69c7` |
| `experiments/v17_full_budget_20261021/runs/offline/original_regression/task/frankenml_engine.py` | `fe28fdd0204c070117441ae528aab986ceed3260cd3827dbe0d2a852a3616579` |
| `experiments/v17_full_budget_20261021/runs/offline/original_classification_shift/result.json` | `10c2325cb596bb734e801e94c96fbbbf74d1611454645e48a253cdc4be6396a5` |
| `experiments/v17_full_budget_20261021/runs/offline/original_classification_shift/trials.json` | `4d55f6123bb64fee89f1e21b994b9f40f5af94e4139f6d6aad3741ddb4860047` |
| `experiments/v17_full_budget_20261021/runs/offline/original_classification_shift/report.json` | `5d5c68ab01a5bcc6a842b35089aab5989fb28891f1d105a147b0a347f36bc9ec` |
| `experiments/v17_full_budget_20261021/runs/offline/original_classification_shift/task/frankenml_runs/20261021T185732_f0f9c7438d054e91933ef5d143914958/events.jsonl` | `e42aaa103606dbc1d1511800dda0224eb7b4b72e65eb8575f9cab80d9f131b2d` |
| `experiments/v17_full_budget_20261021/runs/offline/original_classification_shift/task/frankenml_runs/20261021T185732_f0f9c7438d054e91933ef5d143914958/config.json` | `15aff23a3076f5b1f1bcddeb7c3860b2961b7edef6f6cb4177d98b141f0fa30c` |
| `experiments/v17_full_budget_20261021/runs/offline/original_classification_shift/task/frankenml_runs/20261021T185732_f0f9c7438d054e91933ef5d143914958/profile.json` | `3e83c4dca924cb6588f4f15b1de8a87c2271212385d9377848340adda5f76745` |
| `experiments/v17_full_budget_20261021/runs/offline/original_classification_shift/task/frankenml_runs/20261021T185732_f0f9c7438d054e91933ef5d143914958/refit_plan.json` | `67348504f466060ac9cecc41bb872f601af54779c71b726fe2c0bddd64c68f31` |
| `experiments/v17_full_budget_20261021/runs/offline/original_classification_shift/task/frankenml_search.py` | `28171c1271cc3b1b61c1b744e926a42f11bca1b53f4ea214ecea2882beac69c7` |
| `experiments/v17_full_budget_20261021/runs/offline/original_classification_shift/task/frankenml_engine.py` | `fe28fdd0204c070117441ae528aab986ceed3260cd3827dbe0d2a852a3616579` |
