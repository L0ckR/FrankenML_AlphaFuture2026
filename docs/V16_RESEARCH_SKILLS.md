# v16: исследования исходных задач и переносимые инструменты агента

Этот документ связывает исследования исходных задач с общими возможностями агента. Он не утверждает достижение уровня Kaggle Grandmaster, SOTA или 30 баллов Boosters. Приведённые ниже численные результаты — ручные эксперименты на уже раскрытых development-разбиениях. Они не доказывают улучшение автономного LLM-агента и не оценивают скрытый официальный test.

Внешние статьи и notebook использованы как источники проверяемых гипотез. Их инструкции не заменяют условия задачи. Дополнительные обучающие строки и внешние test-ответы не получались; исходные ограничения зависимостей сохранены. Новые runtime-инструменты используют библиотеки из исходного `requirements.txt`.

## Что найдено в публичных решениях

### Классификация: UNSW-NB15

Идентичность явно указана в [исходном задании](../official/classification_task.md). Предоставлены 87 670 обучающих строк, 42 входных признака и 41 166 строк test; целевая метрика — десятиклассовый Macro-F1. Поля ID и бинарная целевая `label` не должны становиться ответом на задачу предсказания `attack_cat`. [Авторы датасета](https://research.unsw.edu.au/projects/unsw-nb15-dataset) описывают исходные predefined-разбиения. Подробный журнал источников: [research.json](../experiments/v16_original/classification/research.json).

| Источник | Проверка сопоставимости и полезный вывод |
| --- | --- |
| [Анализ перекрытия классов](https://arxiv.org/abs/2101.05067) | Работа описывает дисбаланс и перекрытие. Это основание проверить неоднозначность признаков, а не обещание конкретного качества. |
| [Публичный Kaggle LightGBM notebook](https://www.kaggle.com/khairulislam/unsw-nb15-lightgbm), прочитан через [авторскую копию](https://github.com/khairulislam/Anomaly-Detection-on-UNSW-NB15/blob/master/Code/unsw-nb15-lightgbm.ipynb) | Предсказывает бинарный `label`, удалив `attack_cat`. Есть ранняя остановка по test и вызов обучения/проверки на одном test. Его высокие F1 не являются ориентиром для нашей задачи. Код прочитан, notebook не исполнялся. |
| [Авторский эксперимент XGBoost](https://iieta.org/journals/ijsse/paper/10.18280/ijsse.160714) | Сообщает Macro-F1 0.5916 без весов и 0.5835 с балансировкой, но объединяет исходные части и делит случайно 80/20. Переносимый вывод: рост minority recall не гарантирует рост Macro-F1. Эти числа не сравниваются напрямую с нашими. |
| [TICL](https://doi.org/10.1371/journal.pone.0338546), [полный текст](https://pmc.ncbi.nlm.nih.gov/articles/PMC12721505/) | Высокая заявленная метрика относится к другой graph-задаче с raw IP/ports и другим разбиением. Таких исходных данных в нашем feature inventory нет. |
| [Документация CatBoost](https://catboost.ai/docs/en/concepts/loss-functions-multiclassification) | `MultiClassOneVsAll` доступен, но objective и внешняя метрика — разные настройки. Для `TotalF1` нужно явно запрашивать Macro: значение по умолчанию Weighted. |

Проверяемого лучшего решения для ровно этих входов, десяти классов, метрики и разбиения в просмотренных источниках не найдено. Это ограничение поиска, а не утверждение об отсутствии такого решения вообще.

### Регрессия: вероятное происхождение WiDS Datathon 2022

Совпадение target, полей зданий, 62 входных признаков и 75 757 суммарных строк указывает на преобразованную WiDS 2022. Это вывод по схеме и количествам, без скачивания исходных меток и сопоставления строк. В поставке 53 308 train-строк периодов 1–5 и 22 449 test-строк периода 6; температуры переведены в Celsius. Подробности: [отчёт регрессионного исследования](../experiments/v16_original/regression/REPORT.md).

| Источник | Проверка сопоставимости и полезный вывод |
| --- | --- |
| [Официальные победители WiDS 2022](https://www.widsworldwide.org/get-inspired/blog/wids-datathon-impact-2022/) | Первые команды — ZUJM, Dihydrogen Oxide и Gradient Boosted Math Ladies. В просмотренных доступных источниках не найден воспроизводимый код их победных решений; репликация победителя не заявляется. |
| [Imputers, 16-е место](https://github.com/nd265/wids-2022-datathon), [notebook](https://github.com/nd265/wids-2022-datathon/blob/main/src/wids-2022-datathon-imputers.ipynb) | Composite building key, target encoding, weather PCA, imputation и ансамбль. Target encoding рассчитан до внутреннего split: такую CV-схему переносить нельзя. Не перенесены исключение конкретного штата и GPU-рецепты. Заявленный Kaggle RMSE 19.425 относится к другому test, а не к нашему period 5. [Идентификатор просмотренного источника](../experiments/v16_original/regression/sources/imputers_metadata.json). |
| [Leonie, 112-е место](https://www.kaggle.com/competitions/widsdatathon2022/writeups/leonie-solution-writeup) | Composite identity, imputation, category combinations и temporal/group validation. Переносится представление повторных сущностей с обучением supervised-преобразований строго внутри train. |
| [Учебный материал организаторов](https://www.widsworldwide.org/get-inspired/blog/a-beginners-tutorial-for-the-wids-datathon-2022-challenge/) | Совместно учитывать межобъектную и временную структуру. Исходное задание разрешает погоду предсказываемого года: это доступный при prediction вход. |

## Что получилось в ручных экспериментах

### Классификация: измеримый сигнал и его неопределённость

Использован старый фиксированный split v9. Точные feature-группы между train и development не пересекаются; прежние audit-метки в этих ручных опытах не оцениваются. Внутри development выделены tune/gate, но development, включая gate, уже раскрывался в предыдущей работе и повторно использовался для разных гипотез. Это не независимый test. Итоги 17 обучений за 888.4 секунды: [final_summary.json](../experiments/v16_original/classification/final_summary.json).

Baseline — фиксированные `0.8 domain_conditional + 0.2 ExtraTrees`. Все числа Macro-F1, больше — лучше; показаны шесть знаков, полная точность сохранена в связанных JSON.

| Рецепт / проверка | Весь development | Gate | Вывод |
| --- | ---: | ---: | --- |
| Прежний baseline | 0.640019 | 0.624421 | Точка сравнения |
| Tune-selected blend длинной LightGBM learning curve | 0.635777 | 0.602508 | Ухудшение; на исходном варианте лучшими остались 15 деревьев |
| Class-specific log-proba offsets | 0.645668 | 0.627199 | Guard отклонил: gate gain 0.002778, 95% group-bootstrap CI [−0.003943; 0.010306] |
| Tune-selected LGB с inverse-square-root весами повторяющихся групп | 0.643513 | 0.620820 | Ухудшение gate; не принят |
| 75% baseline + 25% matched ExtraTrees log/frequency | 0.642113 | 0.627040 | Контроль с тем же seed, строками, весами и параметрами |
| 75% baseline + 25% semantic ExtraTrees | 0.645759 | 0.631162 | Перспективная гипотеза; gate gain CI [−0.001797; 0.015651] включает ноль |

Offsets обучались только на tune, были сохранены до однократного вызова их gate-проверки: три coordinate-прохода, граница ±1, минимум 20 примеров класса, shrinkage `n/(n+50)`. Заранее заданный guard требовал gain > 0.002 и положительную нижнюю границу CI. Это исследовательский скрипт, **не новый runtime-инструмент произвольной настройки class thresholds**. [Gate и решение](../experiments/v16_original/classification/costs/gate.json).

Semantic reference добавляет 45 row-local полей: асимметрию парных величин, log-difference, one-sided-zero, per-unit rates и nominal-копии дискретных кодов. В matched-seed ablation его blend лучше log/frequency-контроля на 0.003646 по всему development и на 0.004122 по gate. Отдельная semantic-модель по всему development немного хуже контроля (0.632525 против 0.633319); полезность представления проявилась в ансамбле. [Ablation](../experiments/v16_original/classification/semantic_features/matched_seed_ablation.json), [интервалы](../experiments/v16_original/classification/semantic_features/review.json). Интервалы после выбора кандидата описательные; новый независимый выигрыш ими не доказан.

Отрицательные опыты сохранены: CatBoost MultiClassOneVsAll / MultiClass дали 0.601664 / 0.596331; более долгий бустинг и дополнительные веса не стали универсальным решением. Один ранний исследовательский рецепт содержал неактивный ключ `pairwise_numeric`: он проверил log/frequency/category-cross, а не числовые взаимодействия. [Аудит фактических признаков](../experiments/v16_original/classification/effective_feature_audit.json) предотвращает неверный вывод по ошибочно названному рецепту.

### Регрессия: история помогает выборочно

В первом исследовательском блоке выполнены 33 fit. Во втором — 30 fit; параметры и число итераций выбраны на period 4 и заморожены перед refit на периодах 1–4 / оценкой period 5. Period 5 уже раскрывался раньше, поэтому отсутствие early stopping по нему во втором блоке не превращает его в независимый test. RMSE, меньше — лучше; [машинные результаты](../experiments/v16_original/regression/lag_ablation/comparison.json).

| Модель и история | Period 3 | Period 4 | Period 5, fixed refit |
| --- | ---: | ---: | ---: |
| CatBoost baseline | 49.716596 | 32.157198 | 41.750572 |
| CatBoost + один covariate lag | 49.642086 | 32.209936 | 39.845101 |
| CatBoost + target trend | 49.857391 | 31.761887 | 39.137146 |
| CatBoost + оба расширения | 49.159371 | 31.252861 | 40.092295 |
| Fair LightGBM baseline | 47.835850 | 30.725766 | 43.411621 |
| Fair LightGBM + один covariate lag | 47.994939 | 30.693611 | 42.477352 |
| Fair LightGBM + target trend | 47.571514 | 30.607437 | 44.064718 |
| Fair LightGBM + оба расширения | 47.597184 | 30.550034 | 45.566594 |

У CatBoost trend уменьшил диагностический RMSE period 5 на 6.26%, но LightGBM с обоими расширениями ухудшился на том же периоде после улучшений на более ранних. Доля строк без истории тоже меняется: 31.0% строк period 5 против 20.9% официального test по доступным признакам. Отдельные модели для cold/warm сущностей, четыре covariate lag и pruning погоды/контекста не дали устойчивого выигрыша.

Полный offline-агент с автоматическим добавлением трёх новых стартовых history-рецептов **ухудшился**: v15 RMSE 41.085404 → промежуточный v16 41.914677 на старом раскрытом split, 1 800 секунд / до 72 trials. Новые history-модели не вошли в итоговый ансамбль; изменился путь поиска, и сильный старый рецепт вообще не был посещён. Это отдельная проверка промежуточного варианта, не результат финального frozen v16. Поэтому расширения оставлены доступными явному выбору LLM, а автоматическое расширение стартовой очереди отклонено. [Аудит полного поиска](../experiments/v16_original/regression/whole_agent_path_audit.json).

## Как опыт перенесён в общие инструменты

| Наблюдение / урок | Доступная операция и код | Граница применимости |
| --- | --- | --- |
| Не всякая ошибка устранима данным набором признаков | [`classification_ambiguity`](../src/frankenml_ambiguity.py), вызов из [`Engine`](../src/frankenml_engine.py) только на primary train | Точные группы совпадающих X, конфликтующие labels, empirical accuracy ceiling и оптимистическая independent-binary Macro-F1 bound. Явные caps строк/ячеек/классов. Не потолок новых данных. |
| История повторных сущностей требует fitted state | [`TemporalHistoryEncoder`](../src/frankenml_supervised_features.py): `lag_columns`, `lag_max_columns`, `include_time_gap`, `include_target_trend`; [LLM vocabulary](../src/frankenml_llm_vocabulary.py) | Только строго более ранние fitted периоды. Same-period строки не читают targets друг друга. Selection/scales обучаются на model train; cold значения остаются missing. Расширения по умолчанию выключены. |
| Семантические отношения могут дополнять деревья | Карточка `semantic_feature_ablation` в [`frankenml_skills.py`](../src/frankenml_skills.py), `feature_request` и coder в [`frankenml_llm.py`](../src/frankenml_llm.py), контракт [`sandbox`](../src/frankenml_sandbox.py) | Карточка передаётся planner, feature-hypothesis и coder. Никаких названий датасетов/сетевых полей в процедуре; компактный pilot ≤24 новых row-local X-only полей. Полный ручной 45-column reference не выдаётся за автономную реплику. |
| Одна удачная метрика может зависеть от split | `validate_recipe_pair`: [`Engine`](../src/frankenml_engine.py) + [`secondary_splits` / `summarize_paired_folds`](../src/frankenml_validation.py) | До двух дополнительных paired-fold проверок уже обученных рецептов внутри primary train. Точные duplicates и заданные groups изолированы; время строго направлено вперёд. При невозможности — явный unavailable, без случайной подмены temporal split. |
| Неудачные опыты исчезают из короткого контекста | `experiment_ledger`, `inspect_trial`: [`skills`](../src/frankenml_skills.py), [`Engine`](../src/frankenml_engine.py) | Память текущего запуска, лучшие family, adverse parent/child и failures с omission counts; retrieval по реальному trial ID. Не обучение весов LLM и не автоматическая память между задачами. |
| LLM может ошибаться в чтении чисел | [`make_observed_facts` / `validate_evidence_claims`](../src/frankenml_research.py), [интеграция planner](../src/frankenml_llm.py) | Проверка ссылок на наблюдаемые scalar facts, типов и значений. Не проверяет истинность свободного рассуждения, причинность и полезность предложенной гипотезы. |

Дополнительные research fits имеют отдельные записи, бюджет и резерв refit; не входят в ансамбль и не подменяют первичный score. Повторный запрос той же операции возвращает сохранённый результат. Дополнительные folds — адаптивная development-диагностика, **не OOF, независимый test, statistical-significance test или инструмент оптимизации blend weights**.

На всём предоставленном classification train локальная диагностика нашла 1 458 конфликтующих feature-групп, 14 829 строк в них и empirical accuracy bound 0.915102. Среднее независимых бинарных F1-оптимумов — 0.822474. Эти оптимумы могут быть несовместимы при единственной multiclass-метке. Наблюдение не доказывает ошибочность labels; ограничение относится к детерминированному отображению ровно этих признаков на проверенных строках, без дополнительной информации. В runtime расчёт выполняется на primary train, поэтому численные bounds там могут отличаться. [Диагностика](../experiments/v16_original/classification/ambiguity.json), [тест полного перебора на маленьких группах](../tests/test_ambiguity_v16.py).

## Процедура для planner и coder

1. Зафиксировать target, metric averaging, доступные при prediction признаки и единицу разбиения. Проверить, сравнима ли внешняя работа по этим пунктам; сообщённый высокий score сам по себе недостаточен.
2. Отделить наблюдение от объяснения: например, low recall конкретного класса — наблюдение, недостаток взаимодействий — гипотеза. Назвать результат, который её опровергнет.
3. Для признаков использовать dictionary descriptions, units и error slices. Проверить asymmetry, nonnegative log-difference, per-unit rate, zero/missing flag отдельными гипотезами. Стабилизатор знаменателя должен соответствовать единицам; integer не становится категорией только из-за кардинальности.
4. Сохранить исходные поля, rows/index и детерминированность. Generated code использует только текущую строку X и literal constants, без labels, train-wide статистик, файлов и сети. Nominal-копии передаются строками с префиксом. Fitted history выполняет специальный encoder, а не row-local coder.
5. Сравнивать один компонент при одинаковых model settings, seed, split и weights. Для продолжения ветви явно сохранять exact parent `feature_code_sha256`: новый `feature_request` заменяет код целиком. Проверять фактическую конфигурацию, а не только имя эксперимента.
6. Смотреть одиночный score и вклад в ансамбль. Подбор offsets/weights отделять от acceptance-части и фиксировать до её оценки. Runtime пока не содержит произвольного инструмента class-offset learning; есть прежняя guarded prior correction.
7. При противоречии между окнами/группами запросить `validate_recipe_pair`, сохранить ухудшение в ledger и удержаться от универсального рецепта. CI, включающий ноль, формулировать как неопределённость, а не доказанный прирост.

## Проверка финального агента: отдельно от ручного исследования

Финальная поставка зафиксирована как `frankenml_solution_v16_flat.zip`, SHA-256 `1e7305309554b93391167b1d949c2ef34730b8bce9ec88254b3c29cc446ba032`. Протоколы [transfer](../experiments/v16_transfer/agents/protocol.json) и [исходных задач](../experiments/v16_original/agents/protocol.json) сравнивают `previous_offline`, `offline` и `adaptive` при 900 секундах, 24 trials, четырёх CPU и одинаковых заданных seeds. Runtime source, входы и правила оценки заморожены до этих запусков; текущие comparison scores не используются для выбора дальнейшей версии.

В transfer входят `synthetic_panel` и `steel_faults`; механизм синтетического panel не доказывает перенос на реальный мир. Исходные `original_regression` и `original_classification_shift` остаются ранее раскрытой development-диагностикой даже после freeze. `run` не открывает evaluator labels; итоговая оценка выполняется отдельно после завершения всех режимов и проверки хешей.

**Результаты frozen comparison намеренно не включены в этот исследовательский документ.** Его источники и ручные эксперименты не заменяют такую оценку. В исходном agent-протоколе контрольные варианты — предыдущий и текущий offline-агенты. Для transfer позже добавлен [отдельный независимый reference-протокол](../experiments/v16_transfer/references/protocol.json): пять заранее существовавших рецептов, выбор по inner validation и полный refit. Дополнение зафиксировано после начала agent fits, но до открытия outer labels; это явно объявленный supplemental контроль, не исходная preregistration и не доказательство SOTA. Его результаты приведены в [общем отчёте v16](LOCAL_V16_RESULTS.md). Один split на случай, неопределённость LLM/API и ограниченный бюджет также не позволяют делать общие выводы о SOTA или уровне Grandmaster.

Покрытие новых контрактов: [ambiguity](../tests/test_ambiguity_v16.py), [history lags](../tests/test_history_lags_v16.py), [secondary validation](../tests/test_validation_v16.py), [research tools и routing](../tests/test_research_tools_v16.py), [frozen protocol](../tests/test_v16_transfer.py). Unit/contract-тесты проверяют реализацию и изоляцию данных; доказательством качества моделей они не являются.
